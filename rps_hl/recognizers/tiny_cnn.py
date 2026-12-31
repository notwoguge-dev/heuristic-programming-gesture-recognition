"""从随机权重训练的轻量卷积网络。作者 杨林。"""
from pathlib import Path
import cv2
import numpy as np
from ..types import ALL_LABELS, TARGET_LABELS, LABEL_ZH, FrameDecision

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "tiny_rps.pt"
SIZE = 64


def network():
    from torch import nn
    blocks = []
    channels = 3
    for width in (12, 24, 32, 48):
        blocks.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*blocks, nn.Flatten(), nn.Dropout(.25),
                         nn.Linear(48 * 4 * 4, len(ALL_LABELS)))


def resize(frame):
    return cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def background(frames):
    return np.median([resize(f) for f in frames[::max(1, len(frames)//20)]],
                     axis=0).astype(np.float32)


def features(frame, bg):
    # Continuous channels only. No hand detector, masks or external features.
    bgr = resize(frame).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    local = gray - cv2.GaussianBlur(gray, (0, 0), 2.0)
    chroma = bgr[:, :, 2] - bgr[:, :, 1]
    delta = np.max(np.abs(bgr - bg), axis=2)
    return np.clip(np.stack([local/32, (chroma-np.median(chroma))/22,
                             (delta-np.median(delta))/55]), -2, 2)


class TinyCNN:
    version = "CNN"
    description = "自训六类卷积网络，连续稳定确认"
    stable_s = .35
    max_gap_s = .20

    def __init__(self, path=WEIGHTS):
        import torch
        torch.set_num_threads(1)
        self.model = network()
        data = torch.load(path, weights_only=True, map_location="cpu")
        if tuple(data["labels"]) != ALL_LABELS:
            raise ValueError("模型类别与当前识别器不一致")
        self.model.load_state_dict(data["state"])
        self.model.eval()

    def reset(self, calib_frames, calib_timestamps):
        self.bg = background(calib_frames)
        self.last = self.since = self.candidate = None

    def step(self, roi_bgr, rel_t):
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(features(roi_bgr, self.bg)).unsqueeze(0)
            probs = self.model(x).softmax(1)[0]
        idx = int(probs.argmax())
        label = ALL_LABELS[idx]
        raw = label if label in TARGET_LABELS else None
        if (self.last is None or not 0 <= rel_t-self.last <= self.max_gap_s
                or raw != self.candidate or raw is None):
            self.candidate, self.since = raw, rel_t
        self.last = rel_t
        elapsed = rel_t - self.since
        ok = raw is not None and elapsed >= self.stable_s
        reason = f"CNN {LABEL_ZH[label]} ({float(probs[idx]):.2f})"
        if raw and not ok:
            reason = "等待稳定确认：" + reason
        return FrameDecision(raw if ok else None, ok, label != "empty", reason,
                             raw_gesture=raw, metrics={"class": label, "score": float(probs[idx]),
                                                      "stable_s": round(elapsed, 4)})
