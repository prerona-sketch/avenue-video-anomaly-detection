"""Phase 2E & 2F (Revised — Low-Memory Streaming): Inference latency, throughput,
batch-size scaling, memory profiling, MACs/FLOPs, determinism, and edge-case
reliability audit.

Read-only against E:\\detection\\Avenue Dataset and checkpoint.
All outputs saved exclusively inside benchmark_test/results/.
No training, fine-tuning, weight updates, checkpoint saves, or subprocess calls.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn

REPO_DIR = Path(r"c:\Users\TANISHA\avenue-video-anomaly-detection")
DATA_DIR = Path(r"E:\detection\Avenue Dataset")
MODEL_PATH = DATA_DIR / "avenue_3d_autoencoder.pth"
TEST_DIR = DATA_DIR / "testing_videos"
OUT_DIR = REPO_DIR / "benchmark_test" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Safety guard: best-effort safeguard to abort an experiment cleanly if system
# free RAM drops below this threshold. It is NOT a guarantee against OS memory
# exhaustion or sudden OOM spikes from external processes or PyTorch allocators.
MIN_AVAIL_RAM_MIB = 256.0
CLIP_LEN = 16
FRAME_SIZE = (64, 64)
MAX_POOL_CLIPS = 64  # 64 * 3 * 16 * 64 * 64 * 4 bytes = 48.0 MiB FP32 max


class Conv3DAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(
                64, 32, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(
                32, 16, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(
                16, 3, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def avail_ram_mib() -> float:
    return psutil.virtual_memory().available / (1024**2)


def check_memory_ok(min_mib: float = MIN_AVAIL_RAM_MIB) -> tuple[bool, float]:
    avail = avail_ram_mib()
    return avail >= min_mib, avail


def mem_snapshot(proc: psutil.Process) -> dict:
    mi = proc.memory_info()
    vm = psutil.virtual_memory()
    return {
        "rss_bytes": int(mi.rss),
        "rss_mib": round(mi.rss / (1024**2), 3),
        "vms_bytes": int(mi.vms),
        "vms_mib": round(mi.vms / (1024**2), 3),
        "sys_avail_gib": round(vm.available / (1024**3), 3),
        "sys_used_pct": float(vm.percent),
    }


def latency_stats_ms(samples_sec: list[float]) -> dict:
    arr = np.asarray(samples_sec, dtype=np.float64) * 1000.0
    return {
        "count": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
        "total_sec": float(np.sum(samples_sec)),
    }


def compute_exact_macs_flops(model: nn.Module, input_shape=(1, 3, 16, 64, 64)) -> dict:
    """Analytically count MACs for Conv3d and ConvTranspose3d using forward hooks."""
    layer_stats = []
    hooks = []

    def make_hook(name: str):
        def hook(module, inp, out):
            if isinstance(module, nn.Conv3d):
                _, c_out, t_out, h_out, w_out = out.shape
                k_t, k_h, k_w = module.kernel_size
                c_in = module.in_channels // module.groups
                macs = c_out * t_out * h_out * w_out * c_in * k_t * k_h * k_w
                layer_stats.append(
                    {
                        "layer": name,
                        "type": "Conv3d",
                        "out_shape": list(out.shape),
                        "macs": int(macs),
                    }
                )
            elif isinstance(module, nn.ConvTranspose3d):
                _, c_in, t_in, h_in, w_in = inp[0].shape
                c_out = module.out_channels // module.groups
                k_t, k_h, k_w = module.kernel_size
                macs = t_in * h_in * w_in * c_in * c_out * k_t * k_h * k_w
                layer_stats.append(
                    {
                        "layer": name,
                        "type": "ConvTranspose3d",
                        "out_shape": list(out.shape),
                        "macs": int(macs),
                    }
                )

        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d)):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    x = torch.zeros(input_shape)
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()
        del x

    total_macs = sum(s["macs"] for s in layer_stats)
    return {
        "input_shape": list(input_shape),
        "total_macs_per_clip": int(total_macs),
        "total_gmacs_per_clip": total_macs / 1e9,
        "approx_flops_2x_macs_per_clip": int(total_macs * 2),
        "approx_gflops_per_clip": (total_macs * 2) / 1e9,
        "layers": layer_stats,
    }


def make_batch_on_the_fly(pool_u8: np.ndarray, batch_size: int, batch_idx: int) -> torch.Tensor:
    """Build a single FP32 batch tensor [B, 3, 16, 64, 64] on the fly from uint8 pool."""
    n_pool = pool_u8.shape[0]
    idxs = [(batch_idx * batch_size + j) % n_pool for j in range(batch_size)]
    arr_u8 = pool_u8[idxs]  # (B, 3, 16, 64, 64) uint8
    return torch.from_numpy(arr_u8).float().div_(255.0)


def main() -> None:
    proc = psutil.Process()
    report: dict = {
        "config": {
            "min_avail_ram_mib_guard": MIN_AVAIL_RAM_MIB,
            "guard_disclaimer": (
                "Best-effort safeguard checked before potentially large allocations; "
                "NOT a guarantee against OS memory exhaustion or OOM."
            ),
            "max_pool_clips": MAX_POOL_CLIPS,
            "pool_storage_dtype": "uint8",
            "streaming_video_buffer_clips": 1,
            "batch_generation_mode": "on_the_fly",
            "batch_sweep_timing_scope": (
                "model_forward_plus_mse_score_only_excludes_batch_construction_and_preprocessing"
            ),
        },
        "memory_profile": {},
        "macs_flops": {},
        "end_to_end_b1_all_21_videos": {},
        "batch_size_sweep": [],
        "thread_sweep": [],
        "reliability": {},
        "warnings_and_errors": [],
    }

    # Memory stage 1: idle (before model creation)
    gc.collect()
    report["memory_profile"]["1_idle_before_model"] = mem_snapshot(proc)

    model = Conv3DAutoencoder()
    report["memory_profile"]["2_after_model_init"] = mem_snapshot(proc)

    mem_ok_load, avail_load = check_memory_ok()
    if not mem_ok_load:
        msg = (
            f"Aborted before checkpoint load: available RAM {avail_load:.1f} MiB "
            f"< guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
        )
        report["warnings_and_errors"].append(msg)
        report["end_to_end_b1_all_21_videos"] = {"status": "skipped_low_memory", "is_partial": True, "aborted_reason": msg}
        (OUT_DIR / "phase2ef_perf_memory_reliability.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(f"WARNING: {msg}")
        return

    state = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    del state
    gc.collect()
    report["memory_profile"]["3_after_checkpoint_load"] = mem_snapshot(proc)

    # Exact MACs / FLOPs
    report["macs_flops"] = compute_exact_macs_flops(model)

    # ------------------------------------------------------------------
    # Stage A: Streaming end-to-end timed breakdown across all 21 videos
    # Holds only ONE 16-frame float32 buffer (~0.75 MiB) at a time.
    # ------------------------------------------------------------------
    print("Benchmarking streaming end-to-end pipeline across all 21 test videos (B=1)...")
    t_decode_total = 0.0
    t_preproc_total = 0.0
    t_fwd_total = 0.0
    t_score_total = 0.0
    per_clip_fwd_sec: list[float] = []
    per_clip_score_sec: list[float] = []
    per_clip_fwd_plus_score_sec: list[float] = []
    per_video_e2e_sec: list[float] = []
    peak_rss_during_e2e = proc.memory_info().rss
    total_frames_decoded = 0
    total_clips_scored = 0
    videos_attempted = 0
    videos_completed = 0
    interrupted_video: dict | None = None
    nan_outputs = 0
    inf_outputs = 0
    nan_scores = 0
    inf_scores = 0
    short_video_checks: dict[str, dict] = {}
    stage_a_aborted_reason: str | None = None

    # Compact uint8 pool for Stages B/C/D: <= 64 clips * 196,608 bytes = <= 12.0 MiB
    clip_pool_u8: list[np.ndarray] = []

    # Reusable single-clip buffers
    clip_buf_u8 = np.empty((CLIP_LEN, FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    clip_buf_f32 = np.empty((CLIP_LEN, FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.float32)

    psutil.cpu_percent(interval=None)  # prime
    t_e2e_start = time.perf_counter()

    with torch.no_grad():
        for vp in sorted(TEST_DIR.glob("*.avi")):
            mem_ok, avail = check_memory_ok()
            if not mem_ok:
                msg = (
                    f"Stage A stopped before {vp.name}: available RAM "
                    f"{avail:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                )
                stage_a_aborted_reason = msg
                report["warnings_and_errors"].append(msg)
                print(f"  WARNING: {msg}")
                break

            cap = None
            tv0 = time.perf_counter()
            video_frames = 0
            video_clips = 0
            buf_idx = 0
            videos_attempted += 1
            try:
                cap = cv2.VideoCapture(str(vp))
                if not cap.isOpened():
                    msg = f"Stage A failed to open video: {vp.name}"
                    interrupted_video = {
                        "video": vp.name,
                        "frames_decoded": 0,
                        "complete_clips_scored": 0,
                        "trailing_frames": 0,
                        "elapsed_sec": float(time.perf_counter() - tv0),
                        "reason": msg,
                    }
                    report["warnings_and_errors"].append(msg)
                    print(f"  WARNING: {msg}")
                    continue

                while True:
                    td0 = time.perf_counter()
                    ret, frame = cap.read()
                    t_decode_total += time.perf_counter() - td0
                    if not ret:
                        break
                    video_frames += 1

                    # Immediately preprocess frame and drop raw 640x360 BGR frame
                    tp0 = time.perf_counter()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(rgb, FRAME_SIZE)
                    clip_buf_u8[buf_idx] = resized
                    clip_buf_f32[buf_idx] = resized
                    clip_buf_f32[buf_idx] *= 1.0 / 255.0
                    t_preproc_total += time.perf_counter() - tp0
                    del frame, rgb, resized

                    buf_idx += 1
                    if buf_idx == CLIP_LEN:
                        tp1 = time.perf_counter()
                        clip = (
                            torch.from_numpy(clip_buf_f32)
                            .permute(3, 0, 1, 2)
                            .unsqueeze(0)
                            .contiguous()
                        )
                        t_preproc_total += time.perf_counter() - tp1

                        if (
                            len(clip_pool_u8) < MAX_POOL_CLIPS
                            and (video_clips % 14 == 0 or vp.name in ("08.avi", "18.avi", "21.avi"))
                        ):
                            clip_pool_u8.append(np.transpose(clip_buf_u8, (3, 0, 1, 2)).copy())

                        recon = None
                        err_t = None
                        try:
                            tf0 = time.perf_counter()
                            recon = model(clip)
                            dt_f = time.perf_counter() - tf0
                            t_fwd_total += dt_f

                            ts0 = time.perf_counter()
                            err_t = torch.mean((clip - recon) ** 2)
                            err = err_t.item()
                            dt_s = time.perf_counter() - ts0
                            t_score_total += dt_s

                            per_clip_fwd_sec.append(dt_f)
                            per_clip_score_sec.append(dt_s)
                            per_clip_fwd_plus_score_sec.append(dt_f + dt_s)
                            video_clips += 1
                            total_clips_scored += 1

                            if bool(torch.isnan(recon).any()):
                                nan_outputs += 1
                            if bool(torch.isinf(recon).any()):
                                inf_outputs += 1
                            if np.isnan(err):
                                nan_scores += 1
                            if np.isinf(err):
                                inf_scores += 1
                        finally:
                            del clip, recon, err_t

                        buf_idx = 0
                        rss_now = proc.memory_info().rss
                        if rss_now > peak_rss_during_e2e:
                            peak_rss_during_e2e = rss_now

                if vp.name == "01.avi":
                    report["memory_profile"]["4_during_streaming_video01"] = mem_snapshot(proc)
                if vp.name in ("08.avi", "21.avi"):
                    short_video_checks[vp.name] = {
                        "frames": int(video_frames),
                        "complete_clips": int(video_clips),
                        "trailing_frames": int(buf_idx),
                    }
                videos_completed += 1
                per_video_e2e_sec.append(time.perf_counter() - tv0)

            except (MemoryError, RuntimeError) as e:
                msg = f"Stage A error on {vp.name}: {type(e).__name__}: {e}"
                stage_a_aborted_reason = msg
                interrupted_video = {
                    "video": vp.name,
                    "frames_decoded": int(video_frames),
                    "complete_clips_scored": int(video_clips),
                    "trailing_frames": int(buf_idx),
                    "elapsed_sec": float(time.perf_counter() - tv0),
                    "reason": msg,
                }
                report["warnings_and_errors"].append(msg)
                print(f"  ERROR: {msg}")
                break
            finally:
                total_frames_decoded += video_frames
                if cap is not None:
                    cap.release()
                gc.collect()

    t_e2e_total = time.perf_counter() - t_e2e_start
    cpu_pct_e2e = psutil.cpu_percent(interval=None)
    del clip_buf_u8, clip_buf_f32
    gc.collect()
    report["memory_profile"]["5_after_b1_e2e_inference"] = mem_snapshot(proc)
    report["memory_profile"]["peak_rss_during_e2e_mib"] = round(peak_rss_during_e2e / (1024**2), 3)

    unaccounted_sec = t_e2e_total - (t_decode_total + t_preproc_total + t_fwd_total + t_score_total)
    report["end_to_end_b1_all_21_videos"] = {
        "status": "partial_aborted" if stage_a_aborted_reason else ("ok" if videos_completed == 21 else "partial"),
        "is_partial": bool(stage_a_aborted_reason or videos_completed < 21),
        "expected_videos": 21,
        "aborted_reason": stage_a_aborted_reason,
        "torch_num_threads": torch.get_num_threads(),
        "videos_attempted": videos_attempted,
        "videos_completed": videos_completed,
        "interrupted_video": interrupted_video,
        "frames_decoded": total_frames_decoded,
        "frames_scored_in_complete_clips": total_clips_scored * CLIP_LEN,
        "clips_scored": total_clips_scored,
        "total_wall_sec": t_e2e_total,
        "decode_sec": t_decode_total,
        "preprocess_sec": t_preproc_total,
        "forward_sec": t_fwd_total,
        "score_calc_sec": t_score_total,
        "other_overhead_sec": unaccounted_sec,
        "avg_cpu_util_pct_across_e2e": cpu_pct_e2e,
        "e2e_clips_per_sec": (total_clips_scored / t_e2e_total) if t_e2e_total > 0 else None,
        "e2e_frames_per_sec_scored": (
            (total_clips_scored * CLIP_LEN) / t_e2e_total if t_e2e_total > 0 else None
        ),
        "e2e_frames_per_sec_decoded": (
            total_frames_decoded / t_e2e_total if t_e2e_total > 0 else None
        ),
        "e2e_ms_per_clip": (
            (t_e2e_total / total_clips_scored) * 1000.0 if total_clips_scored > 0 else None
        ),
        "e2e_ms_per_frame_scored": (
            (t_e2e_total / (total_clips_scored * CLIP_LEN)) * 1000.0
            if total_clips_scored > 0
            else None
        ),
        "fwd_only_clips_per_sec": (total_clips_scored / t_fwd_total) if t_fwd_total > 0 else None,
        "fwd_only_frames_per_sec": (
            (total_clips_scored * CLIP_LEN) / t_fwd_total if t_fwd_total > 0 else None
        ),
        "fwd_plus_score_clips_per_sec": (
            total_clips_scored / (t_fwd_total + t_score_total)
            if (t_fwd_total + t_score_total) > 0
            else None
        ),
        "fwd_plus_score_frames_per_sec": (
            (total_clips_scored * CLIP_LEN) / (t_fwd_total + t_score_total)
            if (t_fwd_total + t_score_total) > 0
            else None
        ),
        "clip_forward_latency": latency_stats_ms(per_clip_fwd_sec) if per_clip_fwd_sec else None,
        "clip_score_latency": latency_stats_ms(per_clip_score_sec) if per_clip_score_sec else None,
        "clip_fwd_plus_score_latency": (
            latency_stats_ms(per_clip_fwd_plus_score_sec) if per_clip_fwd_plus_score_sec else None
        ),
        "per_clip_forward_ms_per_frame_mean": (
            (t_fwd_total / (total_clips_scored * CLIP_LEN)) * 1000.0
            if total_clips_scored > 0
            else None
        ),
        "nan_recon_clips": nan_outputs,
        "inf_recon_clips": inf_outputs,
        "nan_scores": nan_scores,
        "inf_scores": inf_scores,
    }
    if total_clips_scored > 0:
        print(
            f"  E2E B=1 [{'PARTIAL' if report['end_to_end_b1_all_21_videos']['is_partial'] else 'OK'} "
            f"{videos_completed}/21 completed, {videos_attempted} attempted]: "
            f"{t_e2e_total:.2f}s total | "
            f"decode={t_decode_total:.2f}s preproc={t_preproc_total:.2f}s "
            f"fwd={t_fwd_total:.2f}s score={t_score_total:.2f}s"
        )
        print(
            f"  E2E FPS (scored): {(total_clips_scored * CLIP_LEN) / t_e2e_total:.2f} | "
            f"Fwd+score FPS: {(total_clips_scored * CLIP_LEN) / (t_fwd_total + t_score_total):.2f}"
        )

    if not clip_pool_u8:
        msg = "No clips collected into benchmark pool; skipping Stages B, C, and D."
        report["warnings_and_errors"].append(msg)
        print(f"  WARNING: {msg}")
    else:
        pool_u8 = np.stack(clip_pool_u8, axis=0)  # (N, 3, 16, 64, 64) uint8
        del clip_pool_u8
        gc.collect()
        n_pool = int(pool_u8.shape[0])
        pool_mib = pool_u8.nbytes / (1024**2)
        report["config"]["actual_pool_clips"] = n_pool
        report["config"]["actual_pool_bytes"] = int(pool_u8.nbytes)
        report["config"]["actual_pool_mib"] = round(pool_mib, 3)
        print(f"Compact uint8 real-clip pool: shape={tuple(pool_u8.shape)} ({pool_mib:.2f} MiB)")

        # ------------------------------------------------------------------
        # Stage B: Batch-size sweep (B = 1, 4, 8, 16, 32)
        # On-the-fly batch generation: only ONE batch tensor alive at a time.
        # Note: batch construction/normalization is OUTSIDE forward+score timing.
        # ------------------------------------------------------------------
        print("Running batch-size sweep (B = 1, 4, 8, 16, 32) with on-the-fly batches...")
        default_threads = torch.get_num_threads()
        for bs in [1, 4, 8, 16, 32]:
            gc.collect()
            mem_ok, avail = check_memory_ok()
            if not mem_ok:
                msg = (
                    f"Batch sweep B={bs} skipped: available RAM "
                    f"{avail:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                )
                report["batch_size_sweep"].append(
                    {"batch_size": bs, "threads": default_threads, "status": "skipped_low_memory", "error": msg}
                )
                report["warnings_and_errors"].append(msg)
                print(f"  B={bs:2d}: SKIPPED (low memory: {avail:.1f} MiB free)")
                continue

            rss_before = proc.memory_info().rss / (1024**2)
            peak_rss = rss_before
            b = None
            r = None
            scores_t = None
            try:
                target_batches = max(12, min(20, (128 + bs - 1) // bs))

                # Warmup (2 batches, created & discarded on the fly)
                with torch.no_grad():
                    for wi in range(2):
                        b = make_batch_on_the_fly(pool_u8, bs, wi)
                        r = model(b)
                        _ = torch.mean((b - r) ** 2, dim=(1, 2, 3, 4))
                        del b, r
                        b = None
                        r = None

                fwd_times: list[float] = []
                score_times: list[float] = []
                total_times: list[float] = []
                aborted_low_mem = None
                psutil.cpu_percent(interval=None)
                with torch.no_grad():
                    for bi in range(target_batches):
                        mem_ok_iter, avail_iter = check_memory_ok()
                        if not mem_ok_iter:
                            aborted_low_mem = (
                                f"Aborted at batch {bi}/{target_batches}: available RAM "
                                f"{avail_iter:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                            )
                            report["warnings_and_errors"].append(f"Batch sweep B={bs}: {aborted_low_mem}")
                            break

                        b = make_batch_on_the_fly(pool_u8, bs, bi)
                        t0 = time.perf_counter()
                        r = model(b)
                        t1 = time.perf_counter()
                        scores_t = torch.mean((b - r) ** 2, dim=(1, 2, 3, 4))
                        _ = scores_t.tolist()
                        t2 = time.perf_counter()

                        fwd_times.append(t1 - t0)
                        score_times.append(t2 - t1)
                        total_times.append(t2 - t0)
                        del b, r, scores_t
                        b = None
                        r = None
                        scores_t = None

                        cur_rss = proc.memory_info().rss / (1024**2)
                        if cur_rss > peak_rss:
                            peak_rss = cur_rss

                cpu_u = psutil.cpu_percent(interval=None)
                rss_after = proc.memory_info().rss / (1024**2)
                n_timed = len(total_times)
                if n_timed == 0:
                    report["batch_size_sweep"].append(
                        {
                            "batch_size": bs,
                            "threads": default_threads,
                            "status": "skipped_low_memory",
                            "error": aborted_low_mem,
                        }
                    )
                    print(f"  B={bs:2d}: SKIPPED ({aborted_low_mem})")
                else:
                    b_stats = latency_stats_ms(total_times)
                    f_stats = latency_stats_ms(fwd_times)
                    total_clips_b = n_timed * bs
                    total_sec_b = sum(total_times)
                    rec = {
                        "batch_size": bs,
                        "threads": default_threads,
                        "timing_scope": (
                            "model_forward_plus_mse_score_only_excludes_batch_construction_and_preprocessing"
                        ),
                        "status": "partial_low_memory" if aborted_low_mem else "ok",
                        "aborted_reason": aborted_low_mem,
                        "num_batches": n_timed,
                        "target_batches": target_batches,
                        "total_clips_timed": total_clips_b,
                        "batch_latency_fwd_plus_score": b_stats,
                        "batch_latency_fwd_only": f_stats,
                        "ms_per_clip": (total_sec_b / total_clips_b) * 1000.0,
                        "ms_per_frame": (total_sec_b / (total_clips_b * CLIP_LEN)) * 1000.0,
                        "clips_per_sec": total_clips_b / total_sec_b,
                        "frames_per_sec": (total_clips_b * CLIP_LEN) / total_sec_b,
                        "cpu_util_pct": cpu_u,
                        "rss_before_mib": round(rss_before, 3),
                        "rss_peak_mib": round(peak_rss, 3),
                        "rss_after_mib": round(rss_after, 3),
                    }
                    report["batch_size_sweep"].append(rec)
                    print(
                        f"  B={bs:2d} [{rec['status']}]: batch_p50={b_stats['p50_ms']:7.2f}ms, "
                        f"ms/clip={rec['ms_per_clip']:6.2f}, fwd+score FPS={rec['frames_per_sec']:7.1f}, "
                        f"peak_RSS={rec['rss_peak_mib']:.1f} MiB, CPU={cpu_u:.1f}%"
                    )
            except (MemoryError, RuntimeError) as e:
                msg = f"{type(e).__name__}: {e}"
                report["batch_size_sweep"].append(
                    {"batch_size": bs, "threads": default_threads, "status": "failed", "error": msg}
                )
                report["warnings_and_errors"].append(f"Batch sweep B={bs} failed: {msg}")
                print(f"  B={bs:2d}: FAILED - {msg}")
            finally:
                del b, r, scores_t
                gc.collect()

        # ------------------------------------------------------------------
        # Stage C: Thread-count sweep (1, 4, 8, 16) at B=1 and B=8 (on the fly)
        # ------------------------------------------------------------------
        print("Running PyTorch CPU thread sweep (1, 4, 8, 16) at B=1 and B=8...")
        try:
            for n_thr in [1, 4, 8, 16]:
                torch.set_num_threads(n_thr)
                for bs in [1, 8]:
                    gc.collect()
                    mem_ok, avail = check_memory_ok()
                    if not mem_ok:
                        msg = (
                            f"Thread sweep threads={n_thr} B={bs} skipped: "
                            f"available RAM {avail:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                        )
                        report["thread_sweep"].append(
                            {"threads": n_thr, "batch_size": bs, "status": "skipped_low_memory", "error": msg}
                        )
                        report["warnings_and_errors"].append(msg)
                        print(f"  threads={n_thr:2d}, B={bs}: SKIPPED (low memory)")
                        continue

                    b = None
                    r = None
                    try:
                        n_batches = 12
                        with torch.no_grad():
                            for wi in range(2):
                                b = make_batch_on_the_fly(pool_u8, bs, wi)
                                r = model(b)
                                del b, r
                                b = None
                                r = None

                        ts: list[float] = []
                        aborted_thr_mem = None
                        with torch.no_grad():
                            for bi in range(n_batches):
                                mem_ok_t, avail_t = check_memory_ok()
                                if not mem_ok_t:
                                    aborted_thr_mem = (
                                        f"Aborted at batch {bi}/{n_batches}: available RAM "
                                        f"{avail_t:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                                    )
                                    report["warnings_and_errors"].append(
                                        f"Thread sweep threads={n_thr} B={bs}: {aborted_thr_mem}"
                                    )
                                    break
                                b = make_batch_on_the_fly(pool_u8, bs, bi)
                                t0 = time.perf_counter()
                                r = model(b)
                                _ = torch.mean((b - r) ** 2, dim=(1, 2, 3, 4)).tolist()
                                ts.append(time.perf_counter() - t0)
                                del b, r
                                b = None
                                r = None

                        if not ts:
                            report["thread_sweep"].append(
                                {
                                    "threads": n_thr,
                                    "batch_size": bs,
                                    "status": "skipped_low_memory",
                                    "error": aborted_thr_mem,
                                }
                            )
                            print(f"  threads={n_thr:2d}, B={bs}: SKIPPED ({aborted_thr_mem})")
                            continue

                        tot_c = len(ts) * bs
                        tot_s = sum(ts)
                        rec = {
                            "threads": n_thr,
                            "batch_size": bs,
                            "timing_scope": (
                                "model_forward_plus_mse_score_only_excludes_batch_construction_and_preprocessing"
                            ),
                            "status": "partial_low_memory" if aborted_thr_mem else "ok",
                            "aborted_reason": aborted_thr_mem,
                            "num_batches": len(ts),
                            "target_batches": n_batches,
                            "ms_per_clip": (tot_s / tot_c) * 1000.0,
                            "frames_per_sec": (tot_c * CLIP_LEN) / tot_s,
                            "batch_p50_ms": latency_stats_ms(ts)["p50_ms"],
                        }
                        report["thread_sweep"].append(rec)
                        print(
                            f"  threads={n_thr:2d}, B={bs} [{rec['status']}]: {rec['ms_per_clip']:6.2f} ms/clip, "
                            f"{rec['frames_per_sec']:7.1f} fwd+score FPS"
                        )
                    except (MemoryError, RuntimeError) as e:
                        msg = f"{type(e).__name__}: {e}"
                        report["thread_sweep"].append(
                            {"threads": n_thr, "batch_size": bs, "status": "failed", "error": msg}
                        )
                        report["warnings_and_errors"].append(
                            f"Thread sweep threads={n_thr} B={bs} failed: {msg}"
                        )
                        print(f"  threads={n_thr:2d}, B={bs}: FAILED - {msg}")
                    finally:
                        del b, r
                        gc.collect()
        finally:
            torch.set_num_threads(default_threads)

        # ------------------------------------------------------------------
        # Stage D: Reliability / determinism / B=1 vs B=8 check (low memory)
        # ------------------------------------------------------------------
        print("Running reliability & determinism checks...")
        try:
            mem_ok, avail = check_memory_ok()
            if not mem_ok:
                msg = (
                    f"Stage D skipped: available RAM {avail:.1f} MiB "
                    f"< guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                )
                report["reliability"] = {"status": "skipped_low_memory", "error": msg}
                report["warnings_and_errors"].append(msg)
                print(f"  SKIPPED ({msg})")
            else:
                sample_n = min(64, n_pool)
                cmp_bs = 8
                s_run1: list[float] = []
                s_run2: list[float] = []
                s_batched: list[float] = []
                chunk_sizes_completed: list[int] = []
                expected_chunks = (sample_n + cmp_bs - 1) // cmp_bs
                completed_chunks = 0
                batch_aborted_reason: str | None = None

                with torch.no_grad():
                    for i in range(sample_n):
                        x1 = torch.from_numpy(pool_u8[i : i + 1]).float().div_(255.0)
                        y1 = model(x1)
                        s_run1.append(torch.mean((x1 - y1) ** 2).item())
                        del y1
                        y2 = model(x1)
                        s_run2.append(torch.mean((x1 - y2) ** 2).item())
                        del x1, y2

                    for i in range(0, sample_n, cmp_bs):
                        mem_ok_c, avail_c = check_memory_ok()
                        if not mem_ok_c:
                            batch_aborted_reason = (
                                f"Stage D batched (max B={cmp_bs}) chunk {completed_chunks}/{expected_chunks} "
                                f"(clip index {i}/{sample_n}) stopped: available RAM "
                                f"{avail_c:.1f} MiB < guard {MIN_AVAIL_RAM_MIB:.1f} MiB"
                            )
                            report["warnings_and_errors"].append(batch_aborted_reason)
                            print(f"  WARNING: {batch_aborted_reason}")
                            break
                        chunk = torch.from_numpy(pool_u8[i : i + cmp_bs]).float().div_(255.0)
                        chunk_len = int(chunk.shape[0])
                        ychunk = model(chunk)
                        s_batched.extend(
                            torch.mean((chunk - ychunk) ** 2, dim=(1, 2, 3, 4)).tolist()
                        )
                        chunk_sizes_completed.append(chunk_len)
                        completed_chunks += 1
                        del chunk, ychunk

                r1 = np.asarray(s_run1, dtype=np.float64)
                r2 = np.asarray(s_run2, dtype=np.float64)
                rb = np.asarray(s_batched, dtype=np.float64)
                completed_clips_batched = int(len(rb))
                batch_cmp_complete = batch_aborted_reason is None and completed_clips_batched == sample_n

                # Synthetic short-video edge case (< 16 frames)
                short_clips_count = 10 // CLIP_LEN

                report["reliability"] = {
                    "status": "ok" if batch_cmp_complete else "partial_low_memory",
                    "determinism_sample_clips": sample_n,
                    "batch_compare_max_size": cmp_bs,
                    "batch_comparison_chunk_sizes": chunk_sizes_completed,
                    "batch_comparison_complete": batch_cmp_complete,
                    "batch_comparison_chunks_completed": completed_chunks,
                    "batch_comparison_chunks_expected": expected_chunks,
                    "batch_comparison_clips_completed": completed_clips_batched,
                    "batch_comparison_aborted_reason": batch_aborted_reason,
                    "repeat_run_max_abs_diff": float(np.max(np.abs(r1 - r2))),
                    "repeat_run_exact_match": bool(np.array_equal(r1, r2)),
                    "b1_vs_batched_max_abs_diff": (
                        float(np.max(np.abs(r1[:completed_clips_batched] - rb)))
                        if completed_clips_batched > 0
                        else None
                    ),
                    "b1_vs_batched_mean_abs_diff": (
                        float(np.mean(np.abs(r1[:completed_clips_batched] - rb)))
                        if completed_clips_batched > 0
                        else None
                    ),
                    "b1_vs_batched_scope": (
                        "all_sample_clips"
                        if batch_cmp_complete
                        else f"partial_prefix_{completed_clips_batched}_of_{sample_n}_clips"
                    ),
                    "short_real_videos": short_video_checks,
                    "synthetic_10_frame_video_complete_clips": short_clips_count,
                    "synthetic_10_frame_behavior": (
                        "skipped (0 complete 16-frame clips) in original non-overlapping pipeline"
                    ),
                    "nan_in_determinism_sample": int(np.isnan(r1).sum()),
                    "inf_in_determinism_sample": int(np.isinf(r1).sum()),
                }
        except (MemoryError, RuntimeError) as e:
            msg = f"{type(e).__name__}: {e}"
            report["reliability"] = {"status": "failed", "error": msg}
            report["warnings_and_errors"].append(f"Stage D failed: {msg}")
            print(f"  Stage D FAILED: {msg}")
        finally:
            del pool_u8
            gc.collect()

    report["memory_profile"]["6_post_inference_after_gc"] = mem_snapshot(proc)

    out_json = OUT_DIR / "phase2ef_perf_memory_reliability.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PHASE 2E/2F SUMMARY ===")
    print(
        f"MACs/clip: {report['macs_flops']['total_macs_per_clip']:,} "
        f"({report['macs_flops']['total_gmacs_per_clip']:.4f} GMACs, "
        f"~{report['macs_flops']['approx_gflops_per_clip']:.4f} GFLOPs)"
    )
    if report["reliability"].get("status") in ("ok", "partial_low_memory"):
        print(
            f"Reliability status: {report['reliability']['status']} | "
            f"Repeat-run max abs diff: {report['reliability']['repeat_run_max_abs_diff']:.3e} "
            f"(exact={report['reliability']['repeat_run_exact_match']})"
        )
        b_diff = report["reliability"]["b1_vs_batched_max_abs_diff"]
        b_diff_str = f"{b_diff:.3e}" if b_diff is not None else "N/A"
        print(
            f"B=1 vs batched (chunks={report['reliability']['batch_comparison_chunk_sizes']}) "
            f"max abs diff: {b_diff_str} ({report['reliability']['b1_vs_batched_scope']})"
        )
    print(f"Warnings/errors: {len(report['warnings_and_errors'])}")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
