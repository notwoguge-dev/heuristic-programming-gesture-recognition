"""Pretrained neural-network control using Google MediaPipe Tasks GestureRecognizer.

Explicitly separated from the zero-neural-network Heuristic Learning track (A / B).
External training data/weights: official `gesture_recognizer.task` bundle (palm detector +
21-point hand landmark CNN + gesture classifier).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np

from ..types import FrameDecision


DEFAULT_MODEL_PATH = Path("models") / "gesture_recognizer.task"

MP_TO_RPS = {
    "Closed_Fist": "rock",
    "Victory": "scissors",
    "Open_Palm": "paper",
}


class MediaPipeGestureRecognizer:
    """Off-the-shelf MediaPipe GestureRecognizer (VIDEO mode, default thresholds, zero local tuning)."""

    version = "MP"
    description = "预训练神经网络对照：MediaPipe GestureRecognizer 官方模型（默认阈值，逐帧确认）"

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: str = "VIDEO",
    ) -> None:
        self.model_path = Path(model_path)
        self.min_hand_detection_confidence = float(min_hand_detection_confidence)
        self.min_hand_presence_confidence = float(min_hand_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.running_mode = running_mode.upper()
        self._recognizer: Any = None
        self._last_ts_ms: int = -1

    def _close_recognizer(self) -> None:
        if self._recognizer is not None:
            try:
                self._recognizer.close()
            except Exception:
                pass
            self._recognizer = None

    def _ensure_recognizer(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"未找到 MediaPipe 官方模型文件：{self.model_path}。"
                "请先下载 gesture_recognizer.task。"
            )
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        mode = (
            mp_vision.RunningMode.VIDEO
            if self.running_mode == "VIDEO"
            else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            num_hands=1,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)
        return self._recognizer

    def reset(
        self,
        calib_frames: list[np.ndarray],
        calib_timestamps: list[float],
    ) -> None:
        # Pretrained NN does not require empty-box background subtraction,
        # but we recreate the VIDEO tracker cleanly per session to prevent cross-session state leakage.
        self._close_recognizer()
        self._last_ts_ms = -1
        self._ensure_recognizer()

    def step(self, roi_bgr: np.ndarray, rel_t: float) -> FrameDecision:
        import mediapipe as mp

        rec = self._ensure_recognizer()
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.running_mode == "VIDEO":
            ts_ms = int(round(float(rel_t) * 1000.0))
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms
            result = rec.recognize_for_video(mp_image, ts_ms)
        else:
            result = rec.recognize(mp_image)

        h, w = roi_bgr.shape[:2]
        has_hand = bool(result.hand_landmarks)
        mp_category = None
        mp_score = 0.0
        handedness = None
        overlay: dict[str, Any] = {}

        if has_hand:
            lm_list = result.hand_landmarks[0]
            pts = np.array([[int(round(lm.x * w)), int(round(lm.y * h))] for lm in lm_list], dtype=np.int32)
            hull = cv2.convexHull(pts)
            x, y, bw, bh = cv2.boundingRect(pts)
            overlay = {
                "hull": hull,
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "center": (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))),
            }

        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name

        if result.gestures and result.gestures[0]:
            top = result.gestures[0][0]
            mp_category = top.category_name
            mp_score = float(top.score)

        gesture = MP_TO_RPS.get(mp_category) if mp_category is not None else None
        if not has_hand:
            reason = "MediaPipe 未检测到手部"
        elif gesture is not None:
            reason = f"MediaPipe: {mp_category} ({mp_score:.2f})"
        elif mp_category and mp_category != "None":
            reason = f"MediaPipe 识别为非目标类 {mp_category} ({mp_score:.2f})"
        else:
            reason = f"MediaPipe 检测到手但无目标手势 ({mp_score:.2f})"

        return FrameDecision(
            gesture=gesture,
            confirmed=(gesture is not None),
            has_hand=has_hand,
            raw_gesture=gesture,
            reason=reason,
            metrics={
                "mp_category": mp_category,
                "mp_score": round(mp_score, 4),
                "handedness": handedness,
                "num_hands": len(result.hand_landmarks) if result.hand_landmarks else 0,
            },
            debug_overlay=overlay,
        )

    def __del__(self) -> None:
        self._close_recognizer()


class MediaPipeStableRecognizer(MediaPipeGestureRecognizer):
    """Same off-the-shelf MediaPipe NN with Version B's exact 0.35s stability confirmation."""

    version = "MP_S"
    description = "预训练神经网络对照（含同款 0.35s 稳定确认）：MediaPipe GestureRecognizer + B 版时序去抖"
    stable_s = 0.35
    max_gap_s = 0.20

    def reset(
        self,
        calib_frames: list[np.ndarray],
        calib_timestamps: list[float],
    ) -> None:
        super().reset(calib_frames, calib_timestamps)
        self._candidate: str | None = None
        self._since: float | None = None
        self._last_t: float | None = None

    def step(self, roi_bgr: np.ndarray, rel_t: float) -> FrameDecision:
        d = super().step(roi_bgr, rel_t)
        if (
            self._last_t is None
            or not (0.0 <= rel_t - self._last_t <= self.max_gap_s)
            or d.gesture != self._candidate
            or d.gesture is None
        ):
            self._candidate = d.gesture
            self._since = rel_t
        self._last_t = rel_t
        elapsed = rel_t - self._since
        d.metrics["stable_s"] = round(elapsed, 4)
        if d.gesture and elapsed < self.stable_s:
            d.confirmed = False
            d.gesture = None
            d.reason = "等待稳定确认：" + d.reason
        return d
