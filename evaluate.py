"""Frame-level evaluation of an existing checkpoint. Never trains or saves weights."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from common import Conv3DAutoencoder, frame_scores, read_video

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, type=Path, help="Avenue Dataset folder")
p.add_argument("--checkpoint", required=True, type=Path)
p.add_argument("--out", default=Path("eval_output"), type=Path)
p.add_argument("--percentile", default=95.0, type=float)
a = p.parse_args()

model = Conv3DAutoencoder()
model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True))
model.eval()

# Threshold comes from normal training videos only; test labels are never used for it.
train = sorted((a.data / "training_videos").glob("*.avi"))
test = sorted((a.data / "testing_videos").glob("*.avi"))
if not train or not test:
    raise SystemExit("No videos found. Check --data.")
calib = np.concatenate([frame_scores(model, read_video(v)) for v in train])
threshold = float(np.percentile(calib, a.percentile))

a.out.mkdir(parents=True, exist_ok=True)
scores, labels, rows = [], [], ["video,frame,score,label,alert"]
for v in test:
    s = frame_scores(model, read_video(v))
    mask_file = a.data / "ground_truth_demo" / "testing_label_mask" / f"{int(v.stem)}_label.mat"
    y = np.array([int(m.any()) for m in loadmat(mask_file)["volLabel"][0]])
    if len(y) != len(s):
        raise SystemExit(f"{v.name}: {len(s)} frames but {len(y)} labels")
    scores.append(s)
    labels.append(y)
    rows += [f"{v.name},{i},{x:.8f},{t},{int(x > threshold)}" for i, (x, t) in enumerate(zip(s, y))]

s, y = np.concatenate(scores), np.concatenate(labels)
tn, fp, fn, tp = confusion_matrix(y, s > threshold, labels=[0, 1]).ravel()
report = (f"frames: {len(y)}\nROC-AUC: {roc_auc_score(y, s):.4f}\n"
          f"AP: {average_precision_score(y, s):.4f}\nthreshold: {threshold:.6f}\n"
          f"precision: {tp / max(tp + fp, 1):.4f}\nrecall: {tp / max(tp + fn, 1):.4f}\n"
          f"false-alarm rate: {fp / max(fp + tn, 1):.4f}\n")
(a.out / "frame_scores.csv").write_text("\n".join(rows))
(a.out / "metrics.txt").write_text(report)
print(report)
