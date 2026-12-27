from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

CLIP, SIZE = 16, (64, 64)


class Conv3DAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 16, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, 3, 2, 1), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(64, 32, 3, 2, 1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose3d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose3d(16, 3, 3, 2, 1, output_padding=1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), SIZE))
    cap.release()
    if len(frames) < CLIP:
        raise RuntimeError(f"Fewer than {CLIP} readable frames: {path}")
    return np.stack(frames)


def window_starts(n, stride=4):
    starts = list(range(0, n - CLIP + 1, stride))
    if starts[-1] != n - CLIP:  # cover the last frames too
        starts.append(n - CLIP)
    return starts


@torch.no_grad()
def frame_scores(model, frames, batch=8):
    """Mean reconstruction error per frame, averaged over overlapping windows."""
    total, count = np.zeros(len(frames)), np.zeros(len(frames))
    starts = window_starts(len(frames))
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        x = np.stack([frames[s:s + CLIP] for s in chunk])
        x = torch.from_numpy(x).permute(0, 4, 1, 2, 3).float() / 255.0
        err = ((x - model(x)) ** 2).mean(dim=(1, 3, 4)).numpy()
        for s, e in zip(chunk, err):
            total[s:s + CLIP] += e
            count[s:s + CLIP] += 1
    return total / count
