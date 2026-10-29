# %%
from pathlib import Path

DATA_DIR = Path(r"E:\detection\Avenue Dataset")

for folder_name in [
    "training_videos",
    "testing_videos",
    "testing_vol",
    "training_vol"
]:
    folder = DATA_DIR / folder_name

    print(f"\n--- {folder_name} ---")

    if not folder.exists():
        print("Folder not found:", folder.resolve())
        continue

    files = sorted(folder.iterdir())

    print("Number of items:", len(files))

    for item in files[:10]:
        print(item.name, "|", "folder" if item.is_dir() else "file")


# %%
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(r"E:\detection\Avenue Dataset")

video_path = DATA_DIR / "training_videos" / "01.avi"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video:", video_path.name)
print("Total frames:", total_frames)
print("FPS:", fps)
print("Resolution:", width, "x", height)
print("Duration:", round(total_frames / fps, 2), "seconds")

success, frame = cap.read()
cap.release()

if success:
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 5))
    plt.imshow(frame)
    plt.title("Avenue Training Video - First Frame")
    plt.axis("off")
    plt.show()
else:
    print("Could not read the first frame.")


# %%
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(r"E:\detection\Avenue Dataset")
VIDEO_PATH = DATA_DIR / "training_videos" / "01.avi"

FRAME_SIZE = (64, 64)
CLIP_LENGTH = 16

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

frames = []

while True:
    success, frame = cap.read()

    if not success:
        break

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize to 64 x 64
    frame = cv2.resize(frame, FRAME_SIZE)

    # Normalize pixel values to [0, 1]
    frame = frame.astype(np.float32) / 255.0

    frames.append(frame)

cap.release()

frames = np.stack(frames)

print("Frames shape:", frames.shape)
print("Pixel range:", frames.min(), "to", frames.max())


# %%
clips = []

for start in range(0, len(frames) - CLIP_LENGTH + 1, CLIP_LENGTH):
    clip = frames[start:start + CLIP_LENGTH]

    # (T, H, W, C) -> (C, T, H, W)
    clip = np.transpose(clip, (3, 0, 1, 2))

    clips.append(clip)

clips = np.stack(clips)

# Convert to PyTorch tensor
clips = torch.from_numpy(clips)

print("Clips shape:", clips.shape)
print("Data type:", clips.dtype)
print("Pixel range:", clips.min().item(), "to", clips.max().item())


# %%
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DATA_DIR = Path(r"E:\detection\Avenue Dataset")
TRAIN_DIR = DATA_DIR / "training_videos"

FRAME_SIZE = (64, 64)
CLIP_LENGTH = 16

# Store clips as uint8 to save memory.
all_clips = []
video_clip_counts = {}

video_paths = sorted(TRAIN_DIR.glob("*.avi"))

print("Training videos found:", len(video_paths))

for video_path in video_paths:
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path.name)
        continue

    video_frames = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, FRAME_SIZE)
        video_frames.append(frame)

    cap.release()

    if len(video_frames) < CLIP_LENGTH:
        print("Skipping short video:", video_path.name)
        continue

    video_frames = np.stack(video_frames)
    clip_count = 0

    for start in range(
        0, len(video_frames) - CLIP_LENGTH + 1, CLIP_LENGTH
    ):
        clip = video_frames[start:start + CLIP_LENGTH]

        # (T, H, W, C) -> (C, T, H, W)
        clip = np.transpose(clip, (3, 0, 1, 2))

        all_clips.append(clip)
        clip_count += 1

    video_clip_counts[video_path.name] = clip_count
    print(f"{video_path.name}: {clip_count} clips")

print("\nTotal clips:", len(all_clips))

class AvenueTrainDataset(Dataset):
    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip = torch.from_numpy(self.clips[idx].copy())
        return clip.float() / 255.0

train_dataset = AvenueTrainDataset(all_clips)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

print("Dataset size:", len(train_dataset))
print("Number of batches:", len(train_loader))


# %%

batch = next(iter(train_loader))

print("Batch shape:", batch.shape)
print("Data type:", batch.dtype)
print("Minimum:", batch.min().item())
print("Maximum:", batch.max().item())

# %%
import torch
import torch.nn as nn

class Conv3DAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder: compress the video clip
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        # Decoder: reconstruct the video clip
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(
                64, 32, kernel_size=3,
                stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(
                32, 16, kernel_size=3,
                stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(
                16, 3, kernel_size=3,
                stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


device = torch.device("cpu")

model = Conv3DAutoencoder().to(device)

print(model)


# %%
#  small batch to test the model
sample_batch = next(iter(train_loader)).to(device)

model.eval()

with torch.no_grad():
    reconstructed = model(sample_batch)

print("Input shape:", sample_batch.shape)
print("Reconstructed shape:", reconstructed.shape)
print("Output range:",
      reconstructed.min().item(),
      "to",
      reconstructed.max().item())

assert reconstructed.shape == sample_batch.shape

print("Model shape test passed!")


# %%
import torch.nn as nn
import torch.optim as optim

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for batch in train_loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = criterion(reconstructed, batch)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * batch.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}], "
        f"Loss: {epoch_loss:.6f}"
    )

# %%
MODEL_PATH = DATA_DIR / "avenue_3d_autoencoder.pth"

torch.save(model.state_dict(), MODEL_PATH)

print("Model saved to:", MODEL_PATH)

# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch

TEST_DIR = DATA_DIR / "testing_videos"
TEST_VIDEO = TEST_DIR / "01.avi"

cap = cv2.VideoCapture(str(TEST_VIDEO))
test_frames = []

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (64, 64))
    test_frames.append(frame)

cap.release()

test_frames = np.stack(test_frames)
print("Test video frames:", len(test_frames))

# %%
test_clips = []

for start in range(0, len(test_frames) - 16 + 1, 16):
    clip = test_frames[start:start + 16]
    clip = np.transpose(clip, (3, 0, 1, 2))
    test_clips.append(clip)

test_clips = np.stack(test_clips).astype(np.float32) / 255.0
test_clips = torch.from_numpy(test_clips)

test_scores = []

model.eval()

with torch.no_grad():
    for i in range(len(test_clips)):
        clip = test_clips[i:i + 1].to(device)

        reconstructed = model(clip)

        error = torch.mean((clip - reconstructed) ** 2).item()
        test_scores.append(error)

print("Number of test clips:", len(test_scores))
print("First 10 anomaly scores:", test_scores[:10])

# %%
plt.figure(figsize=(12, 4))
plt.plot(test_scores)
plt.xlabel("Clip index")
plt.ylabel("Reconstruction MSE")
plt.title("Anomaly Scores - Avenue Test Video 01")
plt.grid(True)
plt.show()

# %%
from pathlib import Path

TEST_VOL_DIR = DATA_DIR / "testing_vol"

print("Files in testing_vol:")

for path in sorted(TEST_VOL_DIR.iterdir()):
    print(path.name, path.stat().st_size, "bytes")

# %%
from scipy.io import loadmat

mat_files = sorted(TEST_VOL_DIR.glob("*.mat"))

print("Number of annotation files:", len(mat_files))

if len(mat_files) > 0:
    mat = loadmat(mat_files[0])

    print("First file:", mat_files[0].name)
    print("Keys:", [key for key in mat.keys()
                     if not key.startswith("__")])

    for key, value in mat.items():
        if not key.startswith("__"):
            print(
                key,
                "shape:", getattr(value, "shape", None),
                "dtype:", getattr(value, "dtype", None)
            )

# %%
from scipy.io import loadmat
import numpy as np

annotation_path = TEST_VOL_DIR / "vol01.mat"
mat = loadmat(annotation_path)

vol = mat["vol"]

print("Annotation shape:", vol.shape)
print("Unique values:", np.unique(vol))
print("Minimum:", vol.min())
print("Maximum:", vol.max())

# Count anomalous pixels in each frame
anomalous_pixels = np.sum(vol > 0, axis=(0, 1))

print("First 10 frames' anomalous pixel counts:")
print(anomalous_pixels[:10])

print("Frames containing anomalous pixels:",
      np.sum(anomalous_pixels > 0))

# %%
import matplotlib.pyplot as plt

frame_index = 0

plt.figure(figsize=(6, 4))
plt.imshow(vol[:, :, frame_index], cmap="gray")
plt.title(f"Ground-truth annotation: frame {frame_index + 1}")
plt.axis("off")
plt.show()

# %%
from scipy.io import loadmat
import numpy as np

mat = loadmat(TEST_VOL_DIR / "vol01.mat")
vol = mat["vol"]

print("Shape:", vol.shape)
print("Data type:", vol.dtype)
print("Minimum:", vol.min())
print("Maximum:", vol.max())
print("Unique values (first 30):", np.unique(vol)[:30])

# Inspect several frames
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, idx in zip(axes, [0, 100, 500]):
    ax.imshow(vol[:, :, idx], cmap="gray")
    ax.set_title(f"Frame {idx + 1}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %%
for path in sorted(DATA_DIR.iterdir()):
    if path.is_dir():
        print(f"\n{path.name}/")
        for item in sorted(path.iterdir())[:10]:
            print("  ", item.name)

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

vol = loadmat(TEST_VOL_DIR / "vol01.mat")["vol"]

print("Shape:", vol.shape)
print("Data type:", vol.dtype)
print("Minimum:", vol.min())
print("Maximum:", vol.max())
print("Unique values (first 30):", np.unique(vol)[:30])

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, idx in zip(axes, [0, 100, 500]):
    ax.imshow(vol[:, :, idx], cmap="gray")
    ax.set_title(f"Frame {idx + 1}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %%
from pathlib import Path

GT_DIR = DATA_DIR / "ground_truth_demo"
MASK_DIR = GT_DIR / "testing_label_mask"

print("Ground-truth folder exists:", GT_DIR.exists())
print("Mask folder exists:", MASK_DIR.exists())

if GT_DIR.exists():
    for path in sorted(GT_DIR.iterdir()):
        print(path.name)

    MASK_DIR = GT_DIR / "testing_label_mask"
    print("\nMask folder exists:", MASK_DIR.exists())

    if MASK_DIR.exists():
        for path in sorted(MASK_DIR.iterdir())[:10]:
            print(path.name)

# %%
from scipy.io import loadmat
import numpy as np

if MASK_DIR.exists():
    mask_files = sorted(MASK_DIR.glob("*.mat"))
    print("Number of mask files:", len(mask_files))

    if mask_files:
        sample = loadmat(mask_files[0])
        print("Sample file:", mask_files[0].name)

        for key, value in sample.items():
            if not key.startswith("__"):
                print(
                    key,
                    "shape:", getattr(value, "shape", None),
                    "dtype:", getattr(value, "dtype", None)
                )

# %%
from scipy.io import loadmat
import numpy as np

sample = loadmat(MASK_DIR / "10_label.mat")
vol_label = sample["volLabel"]

print("Overall shape:", vol_label.shape)
print("Element type:", type(vol_label[0, 0]))

first_label = vol_label[0, 0]

print("First element shape:", getattr(first_label, "shape", None))
print("First element dtype:", getattr(first_label, "dtype", None))
print("First element contents:")
print(first_label)

# %%
import matplotlib.pyplot as plt
import numpy as np

first_mask = vol_label[0, 0]

print("Minimum pixel value:", first_mask.min())
print("Maximum pixel value:", first_mask.max())
print("Unique pixel values:", np.unique(first_mask)[:20])
print("Number of unique values:", len(np.unique(first_mask)))

plt.figure(figsize=(10, 5))
plt.imshow(first_mask, cmap="gray")
plt.title("Ground-Truth Mask: First Frame")
plt.axis("off")
plt.show()

# %%
import numpy as np
import matplotlib.pyplot as plt

# Extract all frame masks
all_masks = vol_label[0]

print("Number of frames:", len(all_masks))

# Count nonzero pixels in every frame
nonzero_pixels = [
    np.count_nonzero(mask)
    for mask in all_masks
]

print("Frames containing annotations:",
      sum(count > 0 for count in nonzero_pixels))

print("Maximum nonzero pixels in one frame:",
      max(nonzero_pixels))

# Find the first frame with an annotation
annotated_frames = [
    i for i, count in enumerate(nonzero_pixels)
    if count > 0
]

if annotated_frames:
    frame_idx = annotated_frames[0]
    print("First annotated frame:", frame_idx)

    plt.figure(figsize=(8, 5))
    plt.imshow(all_masks[frame_idx], cmap="gray")
    plt.title(f"Ground-Truth Mask: Frame {frame_idx}")
    plt.axis("off")
    plt.show()
else:
    print("No annotated pixels found in this file.")

# %%
# Count annotated frames and total abnormal pixels

annotated_frames = sum(
    np.any(mask > 0) for mask in all_masks
)

total_frames = len(all_masks)

print("Total frames:", total_frames)
print("Frames containing anomalies:", annotated_frames)
print(
    "Percentage of annotated frames:",
    round(annotated_frames / total_frames * 100, 2), "%"
)

# %%
import cv2
from scipy.io import loadmat

TEST_VIDEO_DIR = DATA_DIR / "testing_videos"

video_files = sorted(TEST_VIDEO_DIR.glob("*.avi"))
mask_files = sorted(MASK_DIR.glob("*_label.mat"))

print("Number of testing videos:", len(video_files))
print("Number of annotation files:", len(mask_files))

print("\nFirst 5 video files:")
for path in video_files[:5]:
    print(path.name)

print("\nFirst 5 annotation files:")
for path in mask_files[:5]:
    print(path.name)

# Check the matching pair for video 10
video10 = TEST_VIDEO_DIR / "10.avi"
label10 = MASK_DIR / "10_label.mat"

cap = cv2.VideoCapture(str(video10))
video10_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

label_data = loadmat(label10)
label10_frames = len(label_data["volLabel"][0])

print("\nVideo 10 frame count:", video10_frames)
print("Video 10 annotation frame count:", label10_frames)

# %%
for video_path in sorted(TEST_VIDEO_DIR.glob("*.avi")):
    video_number = int(video_path.stem)

    label_path = MASK_DIR / f"{video_number}_label.mat"

    print(
        video_path.name,
        "->",
        label_path.name,
        "| Exists:", label_path.exists()
    )

# %%
import cv2
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from pathlib import Path

# Paths
TEST_VIDEO_DIR = DATA_DIR / "testing_videos"
MASK_DIR = DATA_DIR / "ground_truth_demo" / "testing_label_mask"
MODEL_PATH = DATA_DIR / "avenue_3d_autoencoder.pth"

device = torch.device("cpu")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

all_scores = []
all_labels = []
video_results = []

for video_path in sorted(TEST_VIDEO_DIR.glob("*.avi")):
    video_number = int(video_path.stem)
    label_path = MASK_DIR / f"{video_number}_label.mat"

    if not label_path.exists():
        print("Missing annotation:", label_path.name)
        continue

    cap = cv2.VideoCapture(str(video_path))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (64, 64))
        frames.append(frame)

    cap.release()

    # Ground-truth masks: one mask per frame
    mat = loadmat(label_path)
    masks = mat["volLabel"][0]
    frame_count = min(len(frames), len(masks))

    frames = np.asarray(frames[:frame_count], dtype=np.float32) / 255.0
    masks = masks[:frame_count]

    n_clips = frame_count // 16

    if n_clips == 0:
        print("Skipping short video:", video_path.name)
        continue

    usable_frames = n_clips * 16
    frames = frames[:usable_frames]
    masks = masks[:usable_frames]

    scores = []
    labels = []

    with torch.no_grad():
        for i in range(n_clips):
            start = i * 16
            end = start + 16

            # [T, H, W, C] -> [1, C, T, H, W]
            clip = torch.from_numpy(frames[start:end])
            clip = clip.permute(3, 0, 1, 2).unsqueeze(0).to(device)

            reconstructed = model(clip)
            error = torch.mean((clip - reconstructed) ** 2).item()
            scores.append(error)

            clip_masks = masks[start:end]
            is_anomalous = any(np.any(mask > 0) for mask in clip_masks)
            labels.append(int(is_anomalous))

    all_scores.extend(scores)
    all_labels.extend(labels)

    video_results.append({
        "video": video_path.name,
        "frames": frame_count,
        "clips": n_clips,
        "anomalous_clips": sum(labels)
    })

    print(
        f"{video_path.name}: {n_clips} clips, "
        f"{sum(labels)} anomalous clips"
    )

print("\nTotal clips:", len(all_scores))
print("Total anomalous clips:", sum(all_labels))

if len(set(all_labels)) == 2:
    auc = roc_auc_score(all_labels, all_scores)
    print(f"Clip-level ROC-AUC: {auc:.4f}")
else:
    print("ROC-AUC cannot be calculated: labels contain only one class.")


# %%
import cv2
from scipy.io import loadmat

for video_path in sorted(TEST_VIDEO_DIR.glob("*.avi")):
    video_number = int(video_path.stem)
    label_path = MASK_DIR / f"{video_number}_label.mat"

    cap = cv2.VideoCapture(str(video_path))
    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    labels = loadmat(label_path)["volLabel"][0]
    label_frames = len(labels)

    print(
        f"{video_path.name}: "
        f"video={video_frames} frames, "
        f"annotations={label_frames} frames, "
        f"complete clips={min(video_frames, label_frames) // 16}"
    )

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

scores = np.asarray(all_scores)
labels = np.asarray(all_labels)

# ROC curve
fpr, tpr, thresholds = roc_curve(labels, scores)
auc = roc_auc_score(labels, scores)

# Select threshold maximizing TPR - FPR
best_idx = np.argmax(tpr - fpr)
best_threshold = thresholds[best_idx]

predictions = (scores >= best_threshold).astype(int)

precision = precision_score(labels, predictions, zero_division=0)
recall = recall_score(labels, predictions, zero_division=0)
f1 = f1_score(labels, predictions, zero_division=0)
tn, fp, fn, tp = confusion_matrix(
    labels, predictions, labels=[0, 1]
).ravel()

print(f"ROC-AUC:   {auc:.4f}")
print(f"Threshold: {best_threshold:.6f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], "--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Avenue Anomaly Detection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# %%
print("DATA_DIR:", DATA_DIR)
print("Training video folder exists:",
      (DATA_DIR / "training_videos").exists())

print("Number of training videos:",
      len(list((DATA_DIR / "training_videos").glob("*.avi"))))

print("Model saved:",
      (DATA_DIR / "avenue_3d_autoencoder.pth").exists())

# %%
import cv2
import numpy as np
import torch
from pathlib import Path

TRAIN_VIDEO_DIR = DATA_DIR / "training_videos"
device = torch.device("cpu")

model.eval()

validation_scores = []

for video_path in sorted(TRAIN_VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (64, 64))
        frames.append(frame)

    cap.release()

    if len(frames) < 16:
        continue

    frames = np.asarray(frames, dtype=np.float32) / 255.0
    n_clips = len(frames) // 16
    frames = frames[:n_clips * 16]

    # Reserve the last 20% of complete clips for validation
    split_idx = int(n_clips * 0.8)
    validation_start = split_idx * 16

    val_frames = frames[validation_start:]

    with torch.no_grad():
        for i in range(0, len(val_frames) - 15, 16):
            clip = torch.from_numpy(val_frames[i:i + 16])
            clip = clip.permute(3, 0, 1, 2).unsqueeze(0).to(device)

            reconstructed = model(clip)
            error = torch.mean((clip - reconstructed) ** 2).item()
            validation_scores.append(error)

    print(
        f"{video_path.name}: "
        f"{n_clips - split_idx} validation clips"
    )

validation_scores = np.asarray(validation_scores)

print("\nTotal validation clips:", len(validation_scores))
print("Mean reconstruction error:", validation_scores.mean())
print("Median reconstruction error:", np.median(validation_scores))
print("95th percentile:", np.percentile(validation_scores, 95))
print("99th percentile:", np.percentile(validation_scores, 99))


# %%
threshold = float(np.percentile(validation_scores, 95))

print(f"Selected threshold: {threshold:.6f}")

normal_false_alarms = np.sum(validation_scores > threshold)
false_alarm_rate = normal_false_alarms / len(validation_scores)

print("Validation clips above threshold:", normal_false_alarms)
print(f"Validation false-alarm rate: {false_alarm_rate:.2%}")

# %%
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
import numpy as np

scores = np.asarray(all_scores)
labels = np.asarray(all_labels)

# Fixed threshold chosen from normal validation clips
predictions = (scores > threshold).astype(int)

precision = precision_score(labels, predictions, zero_division=0)
recall = recall_score(labels, predictions, zero_division=0)
f1 = f1_score(labels, predictions, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    labels, predictions, labels=[0, 1]
).ravel()

auc = roc_auc_score(labels, scores)

print(f"Validation-selected threshold: {threshold:.6f}")
print(f"Test ROC-AUC: {auc:.4f}")
print(f"Test precision: {precision:.4f}")
print(f"Test recall: {recall:.4f}")
print(f"Test F1-score: {f1:.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# %%

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

RESULTS_DIR = DATA_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

scores = np.asarray(all_scores)
labels = np.asarray(all_labels)
predictions = (scores > threshold).astype(int)

# 1. ROC curve
fpr, tpr, _ = roc_curve(labels, scores)
auc = roc_auc_score(labels, scores)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], "--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Avenue Anomaly Detection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=300)
plt.show()
plt.close()

# 2. Confusion matrix
cm = confusion_matrix(labels, predictions, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Anomalous"]
)

display.plot(values_format="d")
plt.title("Confusion Matrix - Avenue Test Set")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300)
plt.show()
plt.close()

# 3. Anomaly scores over the complete test set
plt.figure(figsize=(12, 5))
plt.plot(scores, label="Reconstruction error")
plt.axhline(
    threshold,
    linestyle="--",
    label=f"Validation threshold = {threshold:.6f}"
)
plt.xlabel("Test clip index")
plt.ylabel("Mean squared reconstruction error")
plt.title("Anomaly Scores - Avenue Test Set")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "anomaly_scores.png", dpi=300)
plt.show()
plt.close()

tn, fp, fn, tp = cm.ravel()

from sklearn.metrics import precision_score, recall_score, f1_score

results = pd.DataFrame([{
    "test_videos": 21,
    "test_clips": len(scores),
    "anomalous_clips": int(labels.sum()),
    "normal_clips": int((labels == 0).sum()),
    "threshold": float(threshold),
    "roc_auc": float(auc),
    "precision": precision_score(labels, predictions, zero_division=0),
    "recall": recall_score(labels, predictions, zero_division=0),
    "f1_score": f1_score(labels, predictions, zero_division=0),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}])

results.to_csv(RESULTS_DIR / "evaluation_results.csv", index=False)

print("Saved files:")
for path in sorted(RESULTS_DIR.iterdir()):
    print(path.name)


# %%



