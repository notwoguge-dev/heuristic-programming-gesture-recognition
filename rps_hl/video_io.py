"""Camera opening, timeout-safe reading, ROI geometry, lossless IO, and session integrity checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
import json
import time
import cv2
import numpy as np


DEFAULT_CAM_INDEX = 0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30.0
DEFAULT_ROI_SIZE = 280
# Default ROI placed on right side of mirrored view (comfortable for right hand)
DEFAULT_ROI = (330, 100, DEFAULT_ROI_SIZE, DEFAULT_ROI_SIZE)  # x, y, w, h

DEFAULT_READ_TIMEOUT_S = 3.0
DEFAULT_MAX_CONSECUTIVE_FAILURES = 30


class SessionIntegrityError(ValueError):
    """Raised when a recorded session fails frame/timestamp/interval integrity checks."""


class CameraReadTimeoutError(RuntimeError):
    """Raised when camera frame reads fail continuously past threshold or timeout."""


class CameraReader:
    """Timeout-safe wrapper around cv2.VideoCapture with guaranteed resource release."""

    def __init__(
        self,
        cap: Any,
        timeout_s: float = DEFAULT_READ_TIMEOUT_S,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        retry_sleep_s: float = 0.01,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s 必须为正数。")
        if max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures 必须为正整数。")
        self._cap = cap
        self.timeout_s = float(timeout_s)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.retry_sleep_s = float(retry_sleep_s)
        self._clock = clock
        self._sleeper = sleeper
        self._released = False

    def read(self) -> np.ndarray:
        """Read a single non-empty BGR frame, raising CameraReadTimeoutError on persistent failure."""
        if self._released:
            raise CameraReadTimeoutError("摄像头资源已释放，无法继续读取。")

        failures = 0
        first_fail_t: float | None = None
        while True:
            ok, frame = self._cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                return frame

            failures += 1
            now = self._clock()
            if first_fail_t is None:
                first_fail_t = now
            elapsed = now - first_fail_t
            if failures >= self.max_consecutive_failures or elapsed >= self.timeout_s:
                raise CameraReadTimeoutError(
                    f"摄像头连续读取失败（{failures} 次，耗时 {elapsed:.2f}s），已超时退出。"
                )
            if self.retry_sleep_s > 0:
                self._sleeper(self.retry_sleep_s)

    def get(self, prop_id: int) -> float:
        return float(self._cap.get(prop_id))

    @property
    def is_released(self) -> bool:
        return self._released

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._cap.release()

    def __enter__(self) -> "CameraReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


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


def _require_int(mapping: dict[str, Any], key: str, context: str) -> int:
    if not isinstance(mapping, dict) or key not in mapping:
        raise SessionIntegrityError(f"场次元数据缺少必要整数字段：{context}.{key}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise SessionIntegrityError(
            f"场次元数据字段类型异常（期望整数）：{context}.{key}={val!r}"
        )
    return int(val)


def get_trial_frame_bounds(tr: dict[str, Any]) -> tuple[int, int, int, int]:
    """Extract half-open frame bounds (prepare_start, hold_start, retract_start, end)."""
    ctx = f"trial[{tr.get('trial_idx', '?')}]"
    p_f = _require_int(tr, "prepare_start_frame", ctx)
    h_f = _require_int(tr, "hold_start_frame", ctx)
    r_f = _require_int(tr, "retract_start_frame", ctx)
    e_f = _require_int(tr, "end_frame", ctx)
    return p_f, h_f, r_f, e_f


def validate_session_integrity(
    session: "LoadedSession",
    num_decoded_frames: int | None = None,
) -> None:
    """Strictly validate video/timestamp alignment, calibration range, and trial frame bounds.

    Never silently truncates; raises SessionIntegrityError on any anomaly.
    """
    ts = session.timestamps
    if not isinstance(ts, np.ndarray) or ts.ndim != 1:
        raise SessionIntegrityError("timestamps.npy 必须是一维数组。")
    n_ts = int(len(ts))
    if n_ts <= 0:
        raise SessionIntegrityError("timestamps.npy 为空，场次无效。")
    if not np.all(np.isfinite(ts)):
        raise SessionIntegrityError("timestamps.npy 包含 NaN 或无穷大时间戳。")
    if n_ts > 1 and np.any(np.diff(ts) < 0):
        raise SessionIntegrityError("timestamps.npy 存在时间倒退（非单调递增）。")

    if num_decoded_frames is not None:
        if num_decoded_frames <= 0:
            raise SessionIntegrityError("视频解码帧数为 0，场次无效。")
        if num_decoded_frames != n_ts:
            raise SessionIntegrityError(
                f"视频解码帧数（{num_decoded_frames}）与时间戳数量（{n_ts}）不一致，禁止静默截断。"
            )

    if not isinstance(session.meta, dict):
        raise SessionIntegrityError("session_meta.json 根节点必须为对象。")

    cal = session.meta.get("calibration")
    if not isinstance(cal, dict):
        raise SessionIntegrityError("session_meta.json 缺少 calibration 区间定义。")
    cal_start = _require_int(cal, "start_frame", "calibration")
    cal_end = _require_int(cal, "end_frame", "calibration")
    if not (0 <= cal_start < cal_end <= n_ts):
        raise SessionIntegrityError(
            f"校准帧区间非法：[{cal_start}, {cal_end})，有效帧范围 [0, {n_ts})。"
        )

    trials = session.meta.get("trials")
    if not isinstance(trials, list) or len(trials) == 0:
        raise SessionIntegrityError("session_meta.json 缺少有效的 trials 动作区间列表。")

    prev_end = cal_end
    for i, tr in enumerate(trials):
        if not isinstance(tr, dict):
            raise SessionIntegrityError(f"trials[{i}] 必须为对象。")
        p_f, h_f, r_f, e_f = get_trial_frame_bounds(tr)
        ctx = f"trial[{tr.get('trial_idx', i)}]"
        if not (cal_end <= p_f <= h_f <= r_f <= e_f <= n_ts):
            raise SessionIntegrityError(
                f"{ctx} 帧区间越界或乱序：prep={p_f}, hold={h_f}, retract={r_f}, end={e_f}，"
                f"允许范围 [{cal_end}, {n_ts}]。"
            )
        if p_f >= e_f:
            raise SessionIntegrityError(f"{ctx} 总帧区间为空：[{p_f}, {e_f})。")
        if tr.get("valid", True) and h_f >= r_f:
            raise SessionIntegrityError(f"{ctx} 有效片段的保持阶段帧区间为空：[{h_f}, {r_f})。")
        if p_f < prev_end:
            raise SessionIntegrityError(
                f"{ctx} 与前序区间重叠：prepare_start_frame={p_f} < prev_end={prev_end}。"
            )
        prev_end = e_f


def locate_frame_phase(
    session: "LoadedSession",
    frame_idx: int,
) -> tuple[str, dict[str, Any] | None]:
    """Classify a frame index using half-open intervals [start, end).

    Returns `(phase, trial_dict_or_None)` where phase is one of:
    `"calib"`, `"prepare"`, `"hold"`, `"retract"`, `"other"`.
    """
    cal_start, cal_end = session.get_calibration_slice()
    if cal_start <= frame_idx < cal_end:
        return "calib", None

    for tr in session.meta["trials"]:
        p_f, h_f, r_f, e_f = get_trial_frame_bounds(tr)
        if p_f <= frame_idx < e_f:
            if frame_idx < h_f:
                return "prepare", tr
            if frame_idx < r_f:
                return "hold", tr
            return "retract", tr
    return "other", None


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
        frames = self.read_all_frames()
        validate_session_integrity(self, num_decoded_frames=len(frames))
        for idx, frame in enumerate(frames):
            yield idx, float(self.timestamps[idx]), frame

    def get_calibration_slice(self) -> tuple[int, int]:
        cal = self.meta.get("calibration")
        if not isinstance(cal, dict):
            raise SessionIntegrityError("session_meta.json 缺少 calibration 区间定义。")
        return (
            _require_int(cal, "start_frame", "calibration"),
            _require_int(cal, "end_frame", "calibration"),
        )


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
