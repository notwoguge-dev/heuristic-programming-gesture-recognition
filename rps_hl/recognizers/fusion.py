"""融合未平滑的几何分类和 CNN，最后统一确认。作者 杨林。"""
from .version_b import VersionB2Recognizer
from .tiny_cnn import TinyCNN
from ..types import FrameDecision


def combine(hl, metrics, label, score, policy="complement"):
    if policy == "agree":
        return hl if hl == label else None
    if policy != "complement":
        raise ValueError(policy)
    if label in ("cup", "empty"):
        return None
    # 拿杯与握拳轮廓相似。只有网络明确支持握拳才允许补判。
    if label == "rock":
        if score < .70:
            return None
        if hl == "rock":
            return "rock"
        if (hl is None and metrics.get("sections", []).count(1) >= 6
                and metrics.get("solidity", 0) >= .70
                and .55 <= metrics.get("aspect", 0) <= 1.2):
            return "rock"
        return None
    if hl == label:
        return hl
    # 张掌与放松的混淆只在网络不确定且指缝清晰时交给几何分支。
    if (hl == "paper" and label == "relaxed" and score < .75
            and metrics.get("defect_count", 0) >= 3):
        return "paper"
    return None


class Fusion:
    version = "FUSION"
    description = "手形几何与自训 CNN 融合，统一稳定确认"
    stable_s = .35
    max_gap_s = .20

    def __init__(self, policy="complement"):
        self.policy = policy
        self.hl = VersionB2Recognizer()
        self.cnn = TinyCNN()

    def reset(self, calib_frames, calib_timestamps):
        for rec in (self.hl, self.cnn):
            rec.reset(calib_frames, calib_timestamps)
        self.last = self.candidate = self.since = None

    def step(self, roi_bgr, rel_t):
        hand = self.hl.step(roi_bgr, rel_t)
        pred = self.cnn.step(roi_bgr, rel_t)
        label, score = pred.metrics["class"], pred.metrics["score"]
        g = combine(hand.raw_gesture, hand.metrics, label, score, self.policy)
        if (self.last is None or not 0 <= rel_t-self.last <= self.max_gap_s
                or g is None or g != self.candidate):
            self.since, self.candidate = rel_t, g
        self.last = rel_t
        duration = rel_t - self.since
        confirmed = g is not None and duration >= self.stable_s
        msg = f"HL {hand.raw_gesture or '-'} / CNN {label} {score:.2f}"
        return FrameDecision(g if confirmed else None, confirmed, hand.has_hand,
                             msg, raw_gesture=g,
                             metrics={"hl": hand.raw_gesture, "cnn": label,
                                      "score": score, "stable_s": round(duration, 4)},
                             debug_mask=hand.debug_mask, debug_overlay=hand.debug_overlay)
