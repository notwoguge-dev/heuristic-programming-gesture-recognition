"""启发式迭代后的融合决策识别器 FUSION_HL。作者 杨林。

严格遵守工程与算法边界：
- 仅修改融合决策逻辑，不改动冻结的 VersionB2Recognizer（B2）、TinyCNN 权重或 MediaPipe。
- 每次推理仅使用统一空框校准帧、当前及历史画面、相对时间，以及双分支当时可计算的数值。
- 读取未平滑的几何分类与冻结 CNN 完整 6 类概率分布，最终统一执行 0.35s 连续确认（断帧 > 0.20s 重置）。
- 通过 register_fusion_hl() 在新进程内动态注册，不修改受旧冻结清单保护的 __init__.py。
"""

from __future__ import annotations

from typing import Any
import numpy as np
import torch

from . import register_recognizer
from .tiny_cnn import TinyCNN, features as cnn_features
from .version_b import VersionB2Recognizer
from ..types import ALL_LABELS, FrameDecision


def combine_hl(
    hl_raw: str | None,
    metrics: dict[str, Any],
    probs: dict[str, float],
) -> tuple[str | None, str]:
    """Combine unsmoothed geometry output and frozen 6-class CNN probabilities.

    Returns `(candidate_gesture, rule_tag)`.
    """
    if not probs:
        return None, "no_probs"

    label = max(ALL_LABELS, key=lambda k: probs.get(k, 0.0))
    score = float(probs.get(label, 0.0))

    # 1. Explicit negative classes from CNN always veto unless overridden by nothing
    if label in ("cup", "empty"):
        return None, f"cnn_veto_{label}"

    # 2. Rock: guard against cup confusion using P(rock)-P(cup) margin + fist silhouette
    if label == "rock":
        p_rock = float(probs.get("rock", 0.0))
        p_cup = float(probs.get("cup", 0.0))
        rock_cup_margin = p_rock - p_cup
        if hl_raw == "rock":
            if p_rock >= 0.45 and rock_cup_margin >= 0.25:
                return "rock", "rock_agree_margin"
            return None, "rock_cup_uncertain"
        if hl_raw is None:
            sections = metrics.get("sections", [])
            s1 = sections.count(1)
            sol = float(metrics.get("solidity", 0.0))
            asp = float(metrics.get("aspect", 0.0))
            defs = int(metrics.get("defect_count", 0))
            # Compact unbroken single-blob fist profile when lighting erodes solidity below 0.80
            if (
                p_rock >= 0.45
                and rock_cup_margin >= 0.25
                and s1 >= 7
                and sol >= 0.68
                and 0.55 <= asp <= 1.20
                and defs <= 2
            ):
                return "rock", "rock_fist_margin_rescue"
            if p_rock >= 0.70 and s1 >= 6 and sol >= 0.70 and 0.55 <= asp <= 1.20:
                return "rock", "rock_high_conf_rescue"
        return None, "rock_conflict_or_weak"

    # 3. Direct agreement for scissors / paper
    if hl_raw == label:
        return hl_raw, f"agree_{hl_raw}"

    # 4. Scissors complement: unmistakable V-shape + CNN falls back to relaxed with scissors runner-up
    if hl_raw == "scissors" and label == "relaxed":
        sections = metrics.get("sections", [])
        s2 = sections.count(2)
        pdr = float(metrics.get("peak_depth_ratio", 0.0))
        defs = int(metrics.get("defect_count", 0))
        p_scis = float(probs.get("scissors", 0.0))
        p_rel = float(probs.get("relaxed", 0.0))
        p_rock = float(probs.get("rock", 0.0))
        p_paper = float(probs.get("paper", 0.0))
        p_cup = float(probs.get("cup", 0.0))
        if (
            s2 >= 5
            and pdr >= 0.30
            and defs <= 2
            and p_scis >= 0.14
            and p_scis > max(p_rock, p_paper, p_cup)
            and p_rel < 0.80
            and p_rock < 0.15
            and p_cup < 0.15
        ):
            return "scissors", "scissors_v_runnerup"
        return None, "scissors_relaxed_reject"

    # 5. Paper complement: spread fingers + CNN falls back to relaxed without strong veto
    if hl_raw == "paper" and label == "relaxed":
        sections = metrics.get("sections", [])
        s3 = sum(1 for n in sections if n >= 3)
        defs = int(metrics.get("defect_count", 0))
        pdr = float(metrics.get("peak_depth_ratio", 0.0))
        p_paper = float(probs.get("paper", 0.0))
        p_rel = float(probs.get("relaxed", 0.0))
        p_cup = float(probs.get("cup", 0.0))
        p_rock = float(probs.get("rock", 0.0))
        if p_rel < 0.75 and defs >= 3 and p_paper >= 0.08:
            return "paper", "paper_relaxed_uncertain"
        if (
            defs >= 4
            and s3 >= 5
            and pdr >= 0.28
            and p_paper >= 0.08
            and p_rel < 0.90
            and p_cup < 0.10
            and p_rock < 0.10
        ):
            return "paper", "paper_strong_spread"
        return None, "paper_relaxed_reject"

    return None, "conflict_reject"


class FusionHL:
    """Heuristically refined fusion of frozen B2 geometry + frozen TinyCNN 6-class probabilities."""

    version = "FUSION_HL"
    description = "启发式学习融合决策（B2 几何 + 冻结 CNN 完整 6 类概率裕度与分歧互补，统一 0.35s 稳定确认）"
    stable_s = 0.35
    max_gap_s = 0.20

    def __init__(self) -> None:
        self.hl = VersionB2Recognizer()
        self.cnn = TinyCNN()
        self.last: float | None = None
        self.candidate: str | None = None
        self.since: float | None = None

    def reset(
        self,
        calib_frames: list[np.ndarray],
        calib_timestamps: list[float],
    ) -> None:
        for rec in (self.hl, self.cnn):
            rec.reset(calib_frames, calib_timestamps)
        self.last = None
        self.candidate = None
        self.since = None

    def _cnn_probs(self, roi_bgr: np.ndarray) -> dict[str, float]:
        with torch.inference_mode():
            x = torch.from_numpy(cnn_features(roi_bgr, self.cnn.bg)).unsqueeze(0)
            probs = self.cnn.model(x).softmax(1)[0].numpy()
        return {ALL_LABELS[i]: float(probs[i]) for i in range(len(ALL_LABELS))}

    def step(self, roi_bgr: np.ndarray, rel_t: float) -> FrameDecision:
        hand = self.hl.step(roi_bgr, rel_t)
        probs = self._cnn_probs(roi_bgr)
        cnn_label = max(ALL_LABELS, key=lambda k: probs[k])
        cnn_score = probs[cnn_label]

        g, rule = combine_hl(hand.raw_gesture, hand.metrics, probs)
        if (
            self.last is None
            or not (0.0 <= rel_t - self.last <= self.max_gap_s)
            or g is None
            or g != self.candidate
        ):
            self.since, self.candidate = rel_t, g
        self.last = rel_t
        duration = rel_t - self.since
        confirmed = g is not None and duration >= self.stable_s
        msg = f"HL {hand.raw_gesture or '-'} / CNN {cnn_label} {cnn_score:.2f} [{rule}]"
        return FrameDecision(
            gesture=g if confirmed else None,
            confirmed=confirmed,
            has_hand=hand.has_hand,
            reason=msg,
            raw_gesture=g,
            metrics={
                "hl": hand.raw_gesture,
                "cnn": cnn_label,
                "score": round(cnn_score, 4),
                "rule": rule,
                "p_rock": round(probs["rock"], 4),
                "p_scissors": round(probs["scissors"], 4),
                "p_paper": round(probs["paper"], 4),
                "p_relaxed": round(probs["relaxed"], 4),
                "p_cup": round(probs["cup"], 4),
                "stable_s": round(duration, 4),
            },
            debug_mask=hand.debug_mask,
            debug_overlay=hand.debug_overlay,
        )


def register_fusion_hl() -> None:
    """Register FUSION_HL in the active process without editing frozen __init__.py."""
    register_recognizer("FUSION_HL", FusionHL)
