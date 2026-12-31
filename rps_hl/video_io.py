"""Camera opening, ROI geometry, and lossless ROI recording/loading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
import json
import cv2
import numpy as np


DEFAULT_CAM_INDEX = 0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30.0
DEFAULT_ROI_SIZE = 280
# Default ROI placed on right side of mirrored view (comfortable for right hand)
DEFAULT_ROI = (330, 100, DEFAULT_ROI_SIZE, DEFAULT_ROI_SIZE)  # x, y, w, h


def open_camera(
    index: int = DEFAULT_CAM_INDEX,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: float = DEFAULT_FPS,
    backend: str = "dshow",
) -> tuple[cv2.VideoCapture, str]:
    """Open laptop webcam preferring CAP_DSHOW on Windows for ~1.3s startup."""
    apis = (
        [("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("CAP_ANY", cv2.CAP_ANY)]
        if backend.lower() == "dshow"
        else [("CAP_MSMF", cv2.CAP_MSMF), ("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_ANY", cv2.CAP_ANY)]
    )
    for name, api in apis:
        cap = cv2.VideoCapture(index, api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            return cap, name
        cap.release()
    raise RuntimeError(f"无法打开摄像头 index={index}，请检查权限或是否被其他程序占用。")


def crop_roi(frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    fh, fw = frame_bgr.shape[:2]
    x = max(0, min(x, fw - w))
    y = max(0, min(y, fh - h))
    return frame_bgr[y : y + h, x : x + w].copy()


def create_lossless_writer(
    path: Path,
    frame_size: tuple[int, int],
    fps: float = DEFAULT_FPS,
) -> tuple[cv2.VideoWriter, str]:
    """Create a lossless FFV1 AVI writer (falls back to MJPG if unavailable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("FFV1", "HFYU", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), frame_size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"无法初始化视频写入器：{path}")


@dataclass
class LoadedSession:
    session_dir: Path
    meta: dict
    timestamps: np.ndarray  # shape (N,), float64
    video_path: Path

    @property
    def num_frames(self) -> int:
        return int(len(self.timestamps))

    def read_all_frames(self) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开录像文件：{self.video_path}")
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append(frame)
        finally:
            cap.release()
        return frames

    def iter_frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开录像文件：{self.video_path}")
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts = float(self.timestamps[idx]) if idx < len(self.timestamps) else idx / 30.0
                yield idx, ts, frame
                idx += 1
        finally:
            cap.release()

    def get_calibration_slice(self) -> tuple[int, int]:
        cal = self.meta["calibration"]
        return int(cal["start_frame"]), int(cal["end_frame"])


def load_session(session_dir: str | Path) -> LoadedSession:
    sdir = Path(session_dir)
    meta_path = sdir / "session_meta.json"
    ts_path = sdir / "timestamps.npy"
    video_path = sdir / "roi.avi"
    if not meta_path.exists() or not ts_path.exists() or not video_path.exists():
        raise FileNotFoundError(
            f"场次目录不完整（需包含 session_meta.json / timestamps.npy / roi.avi）：{sdir}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    timestamps = np.load(ts_path)
    return LoadedSession(
        session_dir=sdir,
        meta=meta,
        timestamps=timestamps,
        video_path=video_path,
    )
