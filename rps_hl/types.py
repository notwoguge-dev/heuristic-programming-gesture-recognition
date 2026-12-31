"""Core data types and recognizer protocol with strict blind-interface isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol
import numpy as np


TARGET_LABELS = ("rock", "scissors", "paper")
NEGATIVE_LABELS = ("empty", "relaxed", "cup")
ALL_LABELS = TARGET_LABELS + NEGATIVE_LABELS

LABEL_ZH = {
    "rock": "石头",
    "scissors": "剪刀",
    "paper": "布",
    "empty": "空框",
    "relaxed": "随手",
    "cup": "拿杯",
}

GESTURE_ZH = {
    "rock": "石头",
    "scissors": "剪刀",
    "paper": "布",
    None: "没看清",
}


@dataclass
class FrameDecision:
    """Per-frame output of a recognizer.

    Recognizers only receive raw ROI BGR frames and relative timestamps.
    """

    gesture: Optional[str]  # "rock" | "scissors" | "paper" | None
    confirmed: bool  # True when this frame triggers/locks an output
    has_hand: bool  # Separate hand-presence judgment before classification
    reason: str  # Short human-readable Chinese explanation for practice/replay UI
    raw_gesture: Optional[str] = None  # Pre-smoothing / pre-debounce classification
    metrics: dict[str, Any] = field(default_factory=dict)
    debug_mask: Optional[np.ndarray] = None  # uint8 0/255 mask (ROI size)
    debug_overlay: dict[str, Any] = field(default_factory=dict)

    def to_log_dict(self, frame_idx: int, rel_t: float) -> dict[str, Any]:
        """Serialize numeric/text diagnostics only (never raw images)."""
        return {
            "frame_idx": int(frame_idx),
            "rel_t": round(float(rel_t), 4),
            "has_hand": bool(self.has_hand),
            "raw_gesture": self.raw_gesture if self.raw_gesture is not None else self.gesture,
            "gesture": self.gesture,
            "confirmed": bool(self.confirmed),
            "reason": self.reason,
            "metrics": self.metrics,
        }


class Recognizer(Protocol):
    """Strict blind interface for all gesture recognizer versions (A, B, ...).

    Implementations MUST NOT read capture manifests, filenames, labels, or trial timings.
    """

    version: str
    description: str

    def reset(
        self,
        calib_frames: list[np.ndarray],
        calib_timestamps: list[float],
    ) -> None:
        """Initialize / calibrate background state from empty-box frames."""
        ...

    def step(self, roi_bgr: np.ndarray, rel_t: float) -> FrameDecision:
        """Process one ROI BGR frame at relative timestamp `rel_t` (seconds)."""
        ...
