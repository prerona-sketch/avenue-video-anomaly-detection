# Phase 2 Read-Only Benchmark & Checkpoint Audit Report — `avenue-video-anomaly-detection`

> **Scope & Safety Statement:** This report consolidates the strictly read-only Phase 2 audit of the existing trained checkpoint (`E:\detection\Avenue Dataset\avenue_3d_autoencoder.pth`) and dataset (`E:\detection\Avenue Dataset`). **No retraining, fine-tuning, weight modification, dataset mutation, package installation, or original repository file modification was performed.** All generated scripts, CSVs, JSON artifacts, and this report reside exclusively inside `benchmark_test/` (excluded by `.gitignore`).

---

## 1. Environment & Hardware Context

Measured during Phase 2A (`benchmark_test/results/phase2a_integrity_audit.json`, `2026-12-26T14:45:45Z`):

| Component | Value |
| --- | --- |
| Operating System | `Windows-11-10.0.26300-SP0` (AMD64) |
| CPU | `AMD Ryzen 7 5700U with Radeon Graphics` |
| Cores | `8` physical / `16` logical |
| Total Physical RAM | `15.326 GiB` (`16,455,815,168` bytes) |
| Available Physical RAM (Phase 2A start) | `1.138 GiB` (`92%` load) |
| Available Physical RAM (Phase 2E/2F start) | `1.095 GiB` (`92.9%` load) |
| GPU / CUDA | None (`torch.cuda.is_available() == False`, CPU-only) |
| Python | `3.13.5` (64-bit) |
| PyTorch | `2.9.1+cpu` (default `torch.get_num_threads() == 8`) |
| OpenCV (`cv2`) | `4.11.0` |
| NumPy | `2.2.2` |
| SciPy | `1.16.1` |
| scikit-learn | `1.7.1` |
| psutil | `6.1.1` |
| Repository commit | `d169e0aac05f68e2d8f8c0d22ffb3451a3306b85` (`main`) |
| `git status` (repo) | Only unstaged change: `.gitignore` adds `benchmark_test/` |

---

## 2. Project Classification & Benchmark Artifact Index

- **Classification:** AI / Machine Learning — Computer Vision (Unsupervised Reconstruction-Based Video Anomaly Detection using a 3D Convolutional Autoencoder, `Conv3DAutoencoder`, `140,995` trainable parameters).
- **Primary artifacts generated in Phase 2:**
  - `benchmark_test/scripts/phase2a_integrity_audit.py`
  - `benchmark_test/scripts/phase2b_reproduce.py`
  - `benchmark_test/scripts/phase2cdg_frame_pervideo_baselines.py`
  - `benchmark_test/scripts/phase2ef_perf_memory_reliability.py`
  - `benchmark_test/results/phase2a_integrity_audit.json`
  - `benchmark_test/results/phase2a_train_dataset_manifest.csv`
  - `benchmark_test/results/phase2a_test_dataset_manifest.csv`
  - `benchmark_test/results/phase2b_reproduction.json`
  - `benchmark_test/results/phase2b_clip_scores.csv`
  - `benchmark_test/results/phase2b_leaked_val_clip_scores.csv`
  - `benchmark_test/results/phase2cdg_summary.json`
  - `benchmark_test/results/phase2d_per_video_metrics.csv`
  - `benchmark_test/results/phase2c_frame_scores.csv`
  - `benchmark_test/results/phase2ef_perf_memory_reliability.json`

---

## 3. Dataset Integrity Audit (Phase 2A — Measured)

Source: `E:\detection\Avenue Dataset` (`0` errors across all `16` training videos, `21` testing videos, and `21` label masks).

### 3.1 Folder Counts & Sizes

| Folder | Pattern | Files | Total Bytes | Total MiB |
| --- | --- | ---: | ---: | ---: |
| `training_videos` | `*.avi` | `16` | `153,634,142` | `146.517` |
| `testing_videos` | `*.avi` | `21` | `160,929,890` | `153.475` |
| `training_vol` *(unused)* | `*.mat` | `16` | `250,944,614` | `239.319` |
| `testing_vol` *(unused for labels)* | `*.mat` | `21` | `250,695,750` | `239.082` |
| `ground_truth_demo/testing_label_mask` | `*_label.mat` | `21` | `14,244,795` | `13.585` |
| `results` *(copy of repo results)* | `*` | `4` | `499,740` | `0.477` |

### 3.2 Decoded Video & Annotation Totals

- **Training set (`01.avi`–`16.avi`):** `16` videos, `25.0 FPS`, `640×360` BGR `uint8`, **`15,328` decoded frames** (`cap_frame_count == decoded_frame_count` for all 16), **`949` complete non-overlapping 16-frame clips** (`144` trailing training frames dropped).
- **Testing set (`01.avi`–`21.avi` + `1_label.mat`–`21_label.mat`):** `21` videos, `25.0 FPS`, `640×360` BGR `uint8`, **`15,324` decoded frames** matching all 21 `volLabel` masks (`(360, 640)` `uint8`, values `{0, 1}`).
  - Anomalous frames: **`3,712` (`24.22%`)**; Normal frames: **`11,612` (`75.78%`)**.
  - Complete non-overlapping 16-frame clips: **`947` clips** covering **`15,152` frames** (`280` anomalous clips, `667` normal clips).
  - **Trailing frames silently dropped by non-overlapping `16`-frame chunking: `172` frames (`1.12%`), of which `58` frames (`1.56%` of all `3,712` anomalous frames) are anomalous** across 8 videos: `07.avi` (`13/13`), `08.avi` (`4/4`), `14.avi` (`11/11`), `16.avi` (`4/4`), `17.avi` (`10/10`), `18.avi` (`6/6`), `19.avi` (`8/8`), and `21.avi` (`2/12`).
- **Representative `*_vol.mat` check:** `testing_vol/vol01.mat` `(120, 160, 1439)` `uint8` (`4..253`), `testing_vol/vol08.mat`, and `training_vol/vol01.mat` (`8..254`, `1364` nonzero frames) are grayscale video volumes, not binary anomaly masks.

### 3.3 Repo vs. External Copy SHA-256 Check

| Relative Path | Exact SHA-256 Match |
| --- | --- |
| `avenue_anomaly_detection.py` | `true` (`18de6da6...dc68`) |
| `results/evaluation_results.csv` | `true` (`6cb5cdb2...d743`) |
| `results/roc_curve.png` | `true` (`28ade582...b01f`) |
| `results/confusion_matrix.png` | `true` (`629e9f05...9f41`) |
| `results/anomaly_scores.png` | `true` (`fa14a862...1300`) |
| `avenue_anomaly_detection_clean.ipynb` | `false` (repo `1,131,557` bytes vs. external `1,129,421` bytes — delta `2,136` bytes matches the `2,136` lines, consistent with CRLF vs. LF line endings; not diffed line-by-line) |

---

## 4. Checkpoint Integrity Audit (Phase 2A — Measured)

- **Path:** `E:\detection\Avenue Dataset\avenue_3d_autoencoder.pth`
- **File size:** `569,211` bytes (`555.87 KiB` / `0.543 MiB`)
- **Modified timestamp (UTC):** `2026-10-28T16:47:27.334508+00:00`
- **SHA-256:** `b9862ae5dc37b6e13cefd81588b9dd4469f4bc2db3a04feb0073ade870a754d0` *(pre-run measurement in Phase 2A; not re-hashed after Phase 2E/2F because no additional post-run commands were requested)*
- **Safe loading:** `torch.load(..., map_location="cpu", weights_only=True)` succeeded (`weights_only_load_ok: true`).
- **Format & compatibility:** `collections.OrderedDict` with `12` FP32 tensors (`encoder.{0,2,4}.{weight,bias}`, `decoder.{0,2,4}.{weight,bias}`). `load_state_dict(..., strict=True)` passed with `missing_keys=[]`, `unexpected_keys=[]`.
- **Parameter count:** **`140,995`** (`563,980` bytes theoretical FP32 weights; `5,231` bytes PyTorch archive overhead).
- **Numerical health:** **`0` NaN values, `0` Inf values** across all `12` tensors.

---

## 5. Previously Reported Accuracy vs. Verified Phase 2 Measurements

To avoid conflation, this section explicitly separates **(a) previously reported repo metrics**, **(b) exact Phase 2B reproduction**, **(c) new Phase 2C frame-level measurements**, and **(d) new Phase 2G non-trained baselines**.

### 5.1 Previously Reported Metrics (Repository Artifacts)

| Source | Protocol | Threshold Type | Reported Metrics | Validity Note |
| --- | --- | --- | --- | --- |
| `results/evaluation_results.csv` & notebook cell 34 | Clip-level, non-overlapping `16`-frame clips (`947` clips, `172` trailing frames dropped) | `0.0036701627541333437` (`p95` of `196` clips from last 20% of the 16 training videos) | ROC-AUC `0.8564`, P `0.5553`, R `0.7893`, F1 `0.6519`, `TN=490, FP=177, FN=59, TP=221` | **Data leakage:** All `196` "validation" clips were included in the `949` training clips. Not frame-level Avenue protocol. |
| Notebook cell 30 *(not in CSV)* | Same `947` clip-level scores | `0.003733` (Youden's J maximized on test labels, `>=`) | ROC-AUC `0.8564`, P `0.5794`, R `0.7821`, F1 `0.6657`, `TN=508, FP=159, FN=61, TP=219` | **Oracle threshold** tuned directly on test labels; not valid for deployment claims. |

### 5.2 Phase 2B — Exact Reproduction of Existing Clip-Level Evaluation (Measured)

Runtime: `38.50 s` (`benchmark_test/results/phase2b_reproduction.json`). All `13` fields in `results/evaluation_results.csv` reproduced with **`abs_diff == 0.0`**:

- **Videos / Clips / Frames:** `21` videos, `947` clips (`280` anomalous, `667` normal), `15,152` frames used, `172` trailing frames dropped (`58` anomalous).
- **Threshold-free clip-level metrics (newly measured in Phase 2B):**
  - ROC-AUC: **`0.856415`** (exact match to original `0.8564146498179481`)
  - PR-AUC (Average Precision): **`0.708069`**
  - EER *(diagnostic summary of ROC curve, not a deployment threshold)*: **`0.234049`**
- **Leaked `p95` threshold check (`0.0036701627541333437`):**
  - Precision **`0.555276`**, Recall **`0.789286`**, F1 **`0.651917`**, Accuracy **`0.750792`**, Specificity **`0.734633`**, FPR **`0.265367`**, Balanced Accuracy **`0.761959`**
  - `TN=490, FP=177, FN=59, TP=221`
  - Exact ties at threshold: **`0`** (so `>` and `>=` produce identical predictions on this checkpoint and dataset).
- **Raw clip MSE range:** min `0.001943`, median `0.003427`, mean `0.003757`, max `0.015172`; `0` NaN / `0` Inf scores.
- **Reproduced leaked validation stats (`196` clips):** mean `0.002488`, median `0.002349`, `p95=0.003670`, `p99=0.006231`, false alarms `> p95`: `10/196` (`5.10%`).

### 5.3 Phase 2C — Frame-Level Evaluation Using Existing Checkpoint (Measured)

No retraining and **no test-label threshold tuning** (`benchmark_test/results/phase2cdg_summary.json`). Scores are global raw MSE values (no per-video min-max normalization, to avoid leaking future test-video extrema).

| Method | Frames (`n`) | Anom / Norm | ROC-AUC | PR-AUC | EER | NaN / Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Non-overlap clip MSE broadcast (complete clips only) | `15,152` | `3,654 / 11,498` | `0.862576` | `0.667848` | `0.221820` | `0 / 0` |
| B: Non-overlap clip MSE broadcast + tail clip `[N-16:N]` | `15,324` | `3,712 / 11,612` | `0.863501` | `0.670933` | `0.220418` | `0 / 0` |
| C: Non-overlap per-frame MSE + tail clip `[N-16:N]` | `15,324` | `3,712 / 11,612` | `0.862634` | `0.669467` | `0.221206` | `0 / 0` |
| D (clip-avg): Sliding-window `stride=4` averaged clip MSE | `15,324` | `3,712 / 11,612` | `0.865417` | `0.674265` | `0.224329` | `0 / 0` |
| D (frame-avg): Sliding-window `stride=4` averaged per-frame MSE | `15,324` | `3,712 / 11,612` | **`0.865969`** | **`0.676148`** | `0.223715` | `0 / 0` |

*Timing note (Phase 2C batched `B=16` inference inside `phase2cdg_frame_pervideo_baselines.py`):* non-overlapping + tail took `2.87 s`; `stride=4` (`3,775` windows) took `9.16 s`. Sliding-window **`stride=1`** and **pixel-level AUC** were **not executed** in Phase 2.

### 5.4 Phase 2G — Non-Trained Baseline Comparison (Measured)

Computed on identical `64×64` RGB `[0, 1]` test frames with **no training** (mean frame derived strictly from the `16` training videos, `15,328` frames, in `11.09 s`):

| Level | Model / Baseline | ROC-AUC | PR-AUC | EER |
| --- | --- | ---: | ---: | ---: |
| Frame (`15,324`) | `Conv3DAutoencoder` (Method D, `stride=4` per-frame MSE) | **`0.865969`** | **`0.676148`** | **`0.223715`** |
| Frame (`15,324`) | Inter-frame pixel difference MSE *(non-trained)* | `0.815034` | `0.618733` | `0.267189` |
| Frame (`15,324`) | Training-set mean-frame MSE *(non-trained)* | `0.824531` | `0.674066` | `0.279101` |
| Clip (`947`) | `Conv3DAutoencoder` (non-overlapping clip MSE) | **`0.856415`** | **`0.708069`** | **`0.234049`** |
| Clip (`947`) | Inter-frame pixel difference MSE, clip avg *(non-trained)* | `0.824732` | `0.671065` | `0.244367` |
| Clip (`947`) | Training-set mean-frame MSE, clip avg *(non-trained)* | `0.801285` | `0.680002` | `0.305745` |

*Key observation:* On frame-level PR-AUC, the non-trained training-mean-frame baseline (`0.6741`) nearly ties the trained 3D autoencoder (`0.6761`, `+0.0021`), while the autoencoder leads on frame-level ROC-AUC (`+0.0414` vs. mean-frame, `+0.0509` vs. inter-frame diff) and EER (`−0.0554` vs. mean-frame, `−0.0435` vs. inter-frame diff).

---

## 6. Per-Video Evaluation Breakdown (Phase 2D — Measured)

Source: `benchmark_test/results/phase2d_per_video_metrics.csv`. `N/A` denotes single-class videos where ROC-AUC/PR-AUC is mathematically undefined. `Clip F1 @ p95` uses the **leaked** validation threshold (`0.003670`) strictly as a diagnostic of the original pipeline's per-video errors.

| Video | Frames | Clips (tail) | Anom Frames (%) | Trail Anom | Clip AUC | Frame AUC (`s4`) | Frame PR-AUC (`s4`) | Diff AUC | Mean-Frame AUC | Clip FP / FN (`p95`) | Clip F1 (`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01.avi` | 1439 | 89 (15) | 408 (28.35%) | 0 | 0.7955 | 0.8788 | 0.8191 | 0.8842 | 0.8948 | 18 / 10 | 0.6111 |
| `02.avi` | 1211 | 75 (11) | 89 (7.35%) | 0 | 0.7536 | 0.7541 | 0.1611 | 0.8713 | 0.7338 | **65** / 0 | 0.1558 |
| `03.avi` | 923 | 57 (11) | 87 (9.43%) | 0 | 0.8086 | 0.8241 | 0.2508 | 0.9134 | 0.7000 | 2 / 7 | **0.0000** |
| `04.avi` | 947 | 59 (3) | 93 (9.82%) | 0 | 0.9926 | 0.9885 | 0.9005 | 0.9982 | 0.9447 | 1 / 2 | 0.8000 |
| `05.avi` | 1007 | 62 (15) | 318 (31.58%) | 0 | 0.9837 | 0.9879 | 0.9693 | 0.9775 | 0.9378 | 4 / 1 | 0.8889 |
| `06.avi` | 1283 | 80 (3) | 429 (33.44%) | 0 | 0.9572 | 0.9827 | 0.9688 | 0.9507 | 0.9704 | 3 / 8 | 0.8070 |
| `07.avi` | 605 | 37 (13) | 123 (20.33%) | **13** | 0.9206 | 0.9746 | 0.9566 | 0.9742 | 0.9608 | 10 / 2 | 0.5385 |
| `08.avi` | 36 | 2 (4) | 36 (100.0%) | **4** | N/A | N/A | N/A | N/A | N/A | 0 / 0 | 1.0000 |
| `09.avi` | 1175 | 73 (7) | 289 (24.60%) | 0 | 0.9357 | 0.9289 | 0.8053 | 0.8069 | 0.6382 | 19 / 0 | 0.7467 |
| `10.avi` | 841 | 52 (9) | 133 (15.81%) | 0 | 0.6523 | **0.6747** | 0.2029 | 0.4428 | 0.6012 | 16 / 0 | 0.6522 |
| `11.avi` | 472 | 29 (8) | 144 (30.51%) | 0 | 0.8798 | 0.8648 | 0.7495 | 0.8199 | 0.8352 | 8 / 0 | 0.7647 |
| `12.avi` | 1271 | 79 (7) | 190 (14.95%) | 0 | 0.8795 | 0.8466 | 0.3646 | 0.7430 | 0.8618 | 4 / 10 | 0.5000 |
| `13.avi` | 549 | 34 (5) | 75 (13.66%) | 0 | 0.9286 | 0.8999 | 0.6939 | 0.8935 | 0.8865 | 7 / 1 | 0.5556 |
| `14.avi` | 507 | 31 (11) | 74 (14.60%) | **11** | 0.8533 | 0.8906 | 0.5304 | 0.8690 | 0.7744 | 6 / 0 | 0.6667 |
| `15.avi` | 1001 | 62 (9) | 90 (8.99%) | 0 | 0.9940 | **0.9949** | 0.9414 | 0.9569 | 0.9986 | 4 / 0 | 0.7500 |
| `16.avi` | 740 | 46 (4) | 109 (14.73%) | **4** | 0.6484 | **0.6682** | 0.3136 | 0.3930 | 0.6335 | 0 / 6 | 0.2500 |
| `17.avi` | 426 | 26 (10) | 384 (90.14%) | **10** | 0.8333 | 0.8132 | 0.9789 | 0.9304 | 0.2951 | 2 / 0 | 0.9600 |
| `18.avi` | 294 | 18 (6) | 294 (100.0%) | **6** | N/A | N/A | N/A | N/A | N/A | 0 / 6 | 0.8000 |
| `19.avi` | 248 | 15 (8) | 140 (56.45%) | **8** | 0.7407 | 0.7289 | 0.7856 | 0.6545 | 0.8878 | 6 / 0 | 0.7500 |
| `20.avi` | 273 | 17 (1) | 154 (56.41%) | 0 | 0.5606 | **0.5919** | 0.7567 | 0.5754 | 0.5441 | 2 / 6 | 0.5556 |
| `21.avi` | 76 | 4 (12) | 53 (69.74%) | **2** | N/A | 0.9762 | 0.9879 | 1.0000 | 0.6120 | 0 / 0 | 1.0000 |

- **Strongest sequences (`frame_s4_auc`):** `15.avi` (`0.9949`), `04.avi` (`0.9885`), `05.avi` (`0.9879`), `06.avi` (`0.9827`), `21.avi` (`0.9762`), `07.avi` (`0.9746`).
- **Weakest sequences (`frame_s4_auc`):** `20.avi` (`0.5919`), `16.avi` (`0.6682`), `10.avi` (`0.6747`), `19.avi` (`0.7289`), `02.avi` (`0.7541`, also causes `65/177 = 36.7%` of all clip-level false positives at `p95`).
- **Note on `03.avi`:** `0/7` anomalous clips detected at `p95` (`F1 = 0.0000`), despite `0.8241` frame-level AUC, because `03.avi` scores sit below the global `0.003670` threshold (`mean = 0.002818`).

---

## 7. Performance, Throughput, Latency & Compute Cost (Phase 2E — Measured)

Source: `benchmark_test/results/phase2ef_perf_memory_reliability.json`. Executed **once** with `0` warnings, `0` errors, `0` memory-guard interruptions, and **`21 / 21` videos completed**.

> **Important scope note:** Phase 2E benchmarks **inference speed, memory, and numerical reliability only**. It does **not** evaluate detection accuracy and does **not** score the `172` dropped trailing frames.

### 7.1 Benchmark Methodology

- **Stage A (Streaming end-to-end, `B=1`, `8` CPU threads):** Reusable single-clip buffers (`clip_buf_u8`, `clip_buf_f32`, combined `< 1 MiB`), decoding and resizing `640×360 → 64×64` frame by frame without holding entire videos in RAM.
- **Stage B (Batch-size sweep, `B = 1, 4, 8, 16, 32`, `8` threads):** On-the-fly batch generation from a compact `64`-clip `uint8` pool (`12.0 MiB`, `64 × 3 × 16 × 64 × 64`). **`2` warmup batches**, then `12–20` timed batches per size. **Timing scope: `model_forward_plus_mse_score_only_excludes_batch_construction_and_preprocessing`.**
- **Stage C (Thread sweep, `1, 4, 8, 16` threads at `B=1` and `B=8`):** On-the-fly batches, `2` warmup batches, `12` timed batches per config. Same `fwd+score` timing scope.
- **Memory safety guard:** Best-effort `256.0 MiB` available-RAM guard checked at `8` call sites (before checkpoint load, each Stage A video, each Stage B size and iteration, each Stage C config and iteration, Stage D start, and each Stage D chunk). Guard is a safeguard, not a guarantee against OS memory exhaustion.

### 7.2 Analytical Compute Cost (`MACs` Measured via Forward Hooks; `FLOPs` Calculated as `2 × MACs`)

Input shape: `(1, 3, 16, 64, 64)`.

| Layer | Type | Output Shape | MACs |
| --- | --- | --- | ---: |
| `encoder.0` | `Conv3d` | `(1, 16, 8, 32, 32)` | `10,616,832` |
| `encoder.2` | `Conv3d` | `(1, 32, 4, 16, 16)` | `14,155,776` |
| `encoder.4` | `Conv3d` | `(1, 64, 2, 8, 8)` | `7,077,888` |
| `decoder.0` | `ConvTranspose3d` | `(1, 32, 4, 16, 16)` | `7,077,888` |
| `decoder.2` | `ConvTranspose3d` | `(1, 16, 8, 32, 32)` | `14,155,776` |
| `decoder.4` | `ConvTranspose3d` | `(1, 3, 16, 64, 64)` | `10,616,832` |
| **Total / clip** | — | — | **`63,700,992` (`0.0637 GMACs`)** |

- **Calculated approx. FLOPs (`2 × MACs`)/clip:** `127,401,984` (`~0.1274 GFLOPs`; excludes ReLU/Sigmoid/bias/MSE elementwise ops).

### 7.3 Stage A — End-to-End Streaming Breakdown (`B=1`, `8` threads, `21/21` videos)

- **Frames decoded:** `15,324` | **Frames scored:** `15,152` (`947` complete clips) | **Average CPU util:** `76.1%`
- **Wall-clock time breakdown (`16.968 s` total):**

| Stage Component | Time (s) | Share of Total (%) |
| --- | ---: | ---: |
| Video decode (`cap.read`) | `6.517` | `38.4%` |
| Preprocess (`BGR→RGB`, resize `64×64`, `/255`, tensor) | `2.765` | `16.3%` |
| Model forward pass | `5.258` | `31.0%` |
| Anomaly score (`torch.mean((x - recon)**2)`) | `0.274` | `1.6%` |
| Other loop/GC/accounting overhead | `2.154` | `12.7%` |
| **Total** | **`16.968`** | **`100.0%`** |

- **Throughput (measured):**
  - End-to-end (scored frames): **`892.96 FPS`** (`55.81 clips/s`, `17.92 ms/clip`, `1.12 ms/frame`)
  - End-to-end (decoded frames): **`903.10 FPS`**
  - Forward-only: **`2,881.80 FPS`** (`180.11 clips/s`, `0.347 ms/frame`)
  - Forward + score: **`2,739.01 FPS`** (`171.19 clips/s`)
- **Per-clip latency (`n = 947`, measured):**

| Operation | Mean (ms) | Std (ms) | Min (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward only | `5.552` | `1.091` | `4.109` | **`5.375`** | **`7.062`** | **`9.245`** | `17.191` |
| MSE score calc | `0.289` | `0.373` | `0.197` | `0.254` | `0.388` | `0.685` | `11.094` |
| Forward + score | `5.842` | `1.197` | `4.351` | **`5.655`** | **`7.417`** | **`9.724`** | `18.675` |

### 7.4 Stage B — Batch-Size Sweep (`8` threads, `fwd+score` only, excludes batch construction & preprocessing)

| Batch Size | Batches (Clips) | Batch p50 (ms) | Batch p95 (ms) | Batch p99 (ms) | Fwd-only p50 (ms) | ms/clip | ms/frame | clips/s | fwd+score FPS | Peak RSS (MiB) | CPU (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 20 (20) | `5.44` | `6.19` | `6.67` | `5.17` | `5.47` | `0.342` | `182.87` | `2,925.9` | `247.5` | `58.9%` |
| `4` | 20 (80) | `8.73` | `12.62` | `12.82` | `7.91` | `2.26` | `0.142` | `441.53` | `7,064.5` | `263.2` | `67.0%` |
| `8` | 16 (128) | `17.72` | `19.82` | `19.86` | `15.39` | `2.22` | `0.139` | `450.54` | `7,208.6` | `278.3` | `71.0%` |
| `16` | 12 (192) | `31.95` | `37.82` | `37.91` | `27.64` | `2.05` | `0.128` | `488.38` | `7,814.2` | `312.7` | `63.5%` |
| `32` | 12 (384) | `63.88` | `65.81` | `65.88` | `55.63` | `2.00` | `0.125` | `499.10` | **`7,985.6`** | `372.2` | `66.7%` |

Throughput gains largely flatten between `B=16` (`7,814.2 FPS`) and `B=32` (`7,985.6 FPS`, only `+2.2%` higher FPS for `+59.5 MiB` RSS).

### 7.5 Stage C — PyTorch CPU Thread Sweep (`12` batches/config, `fwd+score` only)

| Threads | `B=1` p50 (ms) | `B=1` ms/clip | `B=1` fwd+score FPS | `B=8` p50 (ms) | `B=8` ms/clip | `B=8` fwd+score FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `9.30` | `8.88` | `1,801.6` | `55.96` | `7.17` | `2,232.9` |
| `4` | `5.34` | `5.59` | `2,862.4` | `20.65` | `2.59` | `6,173.6` |
| `8` | `5.12` | `5.27` | **`3,034.5`** | `16.45` | `2.06` | `7,755.4` |
| `16` | `5.43` | `5.68` | `2,816.8` | `16.26` | `2.06` | **`7,785.3`** |

Scaling plateaus at `8` threads (matching the `8` physical cores of the Ryzen 7 5700U): `16` threads slightly slows `B=1` (`−7.2%` FPS) and adds `< 0.4%` at `B=8`.

---

## 8. Memory Profile & Reliability (Phase 2F — Measured)

### 8.1 Process Memory Snapshots

| Stage | RSS (MiB) | VMS (MiB) | System Free (GiB) | System Used (%) |
| --- | ---: | ---: | ---: | ---: |
| `1_idle_before_model` | `201.109` | `660.023` | `1.095` | `92.9%` |
| `2_after_model_init` | `202.418` | `692.098` | `1.095` | `92.9%` |
| `3_after_checkpoint_load` | `203.785` | `692.316` | `1.096` | `92.8%` |
| `4_during_streaming_video01` | `250.027` | `745.660` | `1.043` | `93.2%` |
| Peak RSS during Stage A (`B=1`, 21 videos) | **`264.598`** | — | — | — |
| `5_after_b1_e2e_inference` | `245.527` | `740.770` | `1.176` | `92.3%` |
| Peak RSS during Stage B (`B=32`) | **`372.160`** | — | — | — |
| `6_post_inference_after_gc` | **`400.480`** | `987.781` | `1.093` | `92.9%` |

*Note:* Post-`gc.collect()` RSS remained at `400.480 MiB` after Stages B–D (an observed fact; likely in-process memory arena retention by PyTorch/oneDNN/MKL allocators after `B=32`, though not profiled with a native heap tracer).

### 8.2 Reliability, Determinism & Edge-Case Checks

- **Stage A NaN/Inf (`947` clips):** `0` NaN recon, `0` Inf recon, `0` NaN scores, `0` Inf scores.
- **Stage D status:** **`ok`** (`0` warnings/errors).
- **Repeat-run determinism (`64` real clips, `B=1` twice):** max abs diff = **`0.000e+00`** (`repeat_run_exact_match: true`).
- **`B=1` vs. batched consistency (`chunks = [8, 8, 8, 8, 8, 8, 8, 8]`, `8/8` chunks, `64/64` clips, `all_sample_clips`):** max abs diff = **`9.313e-10`**, mean abs diff = **`2.292e-10`**.
- **Short real videos:** `08.avi` (`36` frames → `2` complete clips, `4` trailing frames), `21.avi` (`76` frames → `4` complete clips, `12` trailing frames).
- **Synthetic `10`-frame video check (`10 // 16`):** `0` complete clips (skipped by original non-overlapping pipeline).
- **Determinism sample NaN/Inf:** `0` / `0`.

---

## 9. Limitations, Defects & Unmeasured Experiments

1. **Performance benchmark does not validate accuracy:** Phase 2E/2F measures latency, throughput, memory, and determinism only. It does not prove detection quality and ignores the `172` dropped trailing frames.
2. **Data leakage in existing threshold:** The repo's `results/evaluation_results.csv` threshold (`0.003670`) is the `p95` of `196` clips drawn from the **same `16` training videos** used to train on all `949` clips.
3. **Oracle threshold in notebook cell 30:** `0.003733` maximizes Youden's J directly on test labels and must not be reported as a deployable operating point.
4. **Non-standard evaluation protocol & dropped frames:** The repo reports **clip-level ROC-AUC (`0.8564`)** rather than standard Avenue frame-level ROC-AUC, and silently discards **`172` trailing test frames (`58` anomalous)** across `8` videos.
5. **High system memory load during runs:** Host physical RAM was `92.3%–93.2%` utilized (`1.04–1.18 GiB` free), which can introduce background scheduling jitter and explains why the `256 MiB` best-effort safeguard was used.
6. **Batch/thread sweep scope excludes I/O:** Stage B/C FPS (`up to 7,985.6 FPS` at `B=32`) reflects `model forward + MSE score` on pre-buffered `uint8` clips converted on the fly outside the timer — **not** real-time video-decode FPS (`892.96 FPS` end-to-end at `B=1`).
7. **Post-run checkpoint hash not re-verified:** The checkpoint SHA-256 was measured in Phase 2A (`b9862ae5...54d0`). It was loaded strictly with `torch.load(..., weights_only=True)` in later stages, and not re-hashed afterward per the restriction against running extra post-run commands.
8. **Missing/untested items (not estimated or invented):**
   - `stride=1` sliding-window frame-level ROC-AUC (only `stride=4` and non-overlapping variants were run)
   - Pixel-level localization AUC
   - Leak-free retrained model & non-leaked threshold (retraining was explicitly not authorized)
   - GPU throughput/latency (host has no CUDA GPU)
   - Training wall-clock duration and per-epoch convergence curve (not persisted in repo)
   - Post-`B=32` native heap/arena leak profiling (`400.48 MiB` RSS after GC)
9. **Repository hygiene gaps:** No `README.md`, no `requirements.txt`, hardcoded `E:\detection\Avenue Dataset` paths, no random seed before `shuffle=True`, `torch.load` omits `weights_only=True`, inconsistent `>=` vs. `>` threshold operators (`0` ties observed), hardcoded `"test_videos": 21`, and checkpoint excluded from Git.

---

## 10. Distinction Between Measured, Calculated & Unmeasured Quantities

- **Directly measured:** All file sizes, frame/clip/mask counts, SHA-256 hashes, `Conv3DAutoencoder` parameter count (`140,995`), NaN/Inf counts, ROC-AUC/PR-AUC/EER, confusion matrices, per-video metrics, baseline scores, `MACs/clip` (`63,700,992` via forward hooks), wall-clock timings, latencies (`mean/std/min/p50/p95/p99/max`), FPS, CPU%, RSS/VMS, and determinism/batch-consistency diffs.
- **Analytically calculated from measured values:** Theoretical FP32 weight size (`140,995 × 4 = 563,980` bytes), `approx_flops = 2 × MACs` (`127,401,984`), derived confusion-matrix rates (Accuracy, Specificity, FPR, Balanced Accuracy), and percentage time shares / deltas.
- **Unmeasured / Not estimated:** `stride=1` frame-level AUC, pixel-level AUC, GPU timings, training runtime, leak-free retrained threshold metrics, and native allocator breakdown of the `400.48 MiB` post-GC RSS.

---

## 11. Reproducibility Instructions

From the repository root (`C:\Users\TANISHA\avenue-video-anomaly-detection`) with read-only access to `E:\detection\Avenue Dataset`:

```powershell
python benchmark_test/scripts/phase2a_integrity_audit.py
python benchmark_test/scripts/phase2b_reproduce.py
python benchmark_test/scripts/phase2cdg_frame_pervideo_baselines.py
python benchmark_test/scripts/phase2ef_perf_memory_reliability.py
```

All four scripts are read-only against the dataset, checkpoint, and original repository files, and write outputs exclusively inside `benchmark_test/results/`.
