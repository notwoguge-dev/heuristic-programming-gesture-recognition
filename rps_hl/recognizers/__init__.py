"""Recognizer version registry."""

from __future__ import annotations

from typing import Callable
from ..types import Recognizer
from .version_a import VersionARecognizer
from .tiny_cnn import TinyCNN
from .fusion import Fusion
from .version_b import VersionB1Recognizer, VersionB2Recognizer, VersionBRecognizer
from .mediapipe_nn import MediaPipeGestureRecognizer, MediaPipeStableRecognizer


_REGISTRY: dict[str, Callable[[], Recognizer]] = {
    "A": VersionARecognizer,
    "CNN": TinyCNN,
    "FUSION": Fusion,
    "B1": VersionB1Recognizer,
    "B2": VersionB2Recognizer,
    "B": VersionBRecognizer,
    "MP": MediaPipeGestureRecognizer,
    "MP_S": MediaPipeStableRecognizer,
}


def register_recognizer(version: str, factory: Callable[[], Recognizer]) -> None:
    _REGISTRY[version] = factory


def list_recognizers() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_recognizer(version: str) -> Recognizer:
    key = version.strip()
    if key not in _REGISTRY:
        available = ", ".join(list_recognizers())
        raise KeyError(f"未知识别器版本 '{version}'，当前可用版本：{available}")
    return _REGISTRY[key]()
