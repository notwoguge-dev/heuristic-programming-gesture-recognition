"""Frozen Baseline Version A recognizer (pure OpenCV + NumPy, no neural nets).

Algorithm overview (per 研究方案.md):
1. Empty-box background calibration via per-pixel median of blurred calibration frames.
2. Static background difference (max abs BGR diff > fixed threshold) + morphological cleanup.
3. Explicit hand-presence validation (area ratio, aspect ratio, extent, solidity) before classifying.
4. Convex hull + convexity defects with fixed pixel depth threshold & acute valley angle.
5. Direct single-frame confirmation (simple baseline for later HL stability/normalization ablations).
"""

from __future__ import annotations

import math
from typing import Any
import cv2
import numpy as np

from ..types import FrameDecision


class VersionARecognizer:
    version = "A"
    description = "冻结初版 A：静态空框背景差分 + 形态学去噪 + 固定像素阈值凸缺陷 + 逐帧直接确认"

    def __init__(
        self,
        diff_thresh: float = 28.0,
        min_fg_ratio: float = 0.04,
        max_fg_ratio: float = 0.72,
        defect_depth_px: float = 18.0,
        defect_max_angle_deg: float = 95.0,
        defect_min_leg_px: float = 18.0,
        rock_min_solidity: float = 0.80,
        rock_max_fg_ratio: float = 0.45,
    ) -> None:
        self.diff_thresh = float(diff_thresh)
        self.min_fg_ratio = float(min_fg_ratio)
        self.max_fg_ratio = float(max_fg_ratio)
        self.defect_depth_px = float(defect_depth_px)
        self.defect_max_angle_deg = float(defect_max_angle_deg)
        self.defect_min_leg_px = float(defect_min_leg_px)
        self.rock_min_solidity = float(rock_min_solidity)
        self.rock_max_fg_ratio = float(rock_max_fg_ratio)

        self._bg_bgr: np.ndarray | None = None
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def reset(
        self,
        calib_frames: list[np.ndarray],
        calib_timestamps: list[float],
    ) -> None:
        if not calib_frames:
            raise ValueError("校准帧不能为空，无法建立背景模型。")
        step = max(1, len(calib_frames) // 25)
        sampled = [cv2.GaussianBlur(f, (5, 5), 0) for f in calib_frames[::step]]
        stack = np.stack(sampled, axis=0)
        self._bg_bgr = np.median(stack, axis=0).astype(np.float32)

    def _segment_foreground(self, roi_bgr: np.ndarray) -> np.ndarray:
        assert self._bg_bgr is not None, "请先调用 reset() 完成空框背景校准。"
        blurred = cv2.GaussianBlur(roi_bgr, (5, 5), 0).astype(np.float32)
        diff = np.max(np.abs(blurred - self._bg_bgr), axis=2)
        mask = (diff > self.diff_thresh).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel, iterations=2)
        return mask

    @staticmethod
    def _triangle_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """Angle at vertex `b` formed by `a - b` and `c - b`."""
        v1 = a.astype(np.float64) - b.astype(np.float64)
        v2 = c.astype(np.float64) - b.astype(np.float64)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            return 180.0
        cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return math.degrees(math.acos(cos_val))

    def step(self, roi_bgr: np.ndarray, rel_t: float) -> FrameDecision:
        if self._bg_bgr is None:
            # Fallback for ad-hoc calls without prior reset
            self.reset([roi_bgr], [rel_t])

        h, w = roi_bgr.shape[:2]
        roi_area = float(h * w)
        mask = self._segment_foreground(roi_bgr)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return FrameDecision(
                gesture=None,
                confirmed=False,
                has_hand=False,
                reason="空框（未检测到前景轮廓）",
                metrics={"fg_ratio": 0.0, "area_px": 0.0},
                debug_mask=mask,
            )

        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        fg_ratio = area / roi_area

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1.0, float(bh))
        extent = area / max(1.0, float(bw * bh))

        hull_pts = cv2.convexHull(cnt, returnPoints=True)
        hull_area = float(cv2.contourArea(hull_pts))
        solidity = area / max(1.0, hull_area)

        # Estimate palm width via distance transform inscribed circle diameter (diagnostic telemetry)
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, thickness=-1)
        dist_map = cv2.distanceTransform(cnt_mask, cv2.DIST_L2, 5)
        _, max_radius, _, max_loc = cv2.minMaxLoc(dist_map)
        palm_width_px = float(2.0 * max_radius)

        metrics: dict[str, Any] = {
            "fg_ratio": round(fg_ratio, 4),
            "area_px": round(area, 1),
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "aspect": round(aspect, 3),
            "extent": round(extent, 3),
            "solidity": round(solidity, 3),
            "palm_width_px": round(palm_width_px, 1),
            "defect_count": 0,
            "defect_depths_px": [],
        }
        overlay: dict[str, Any] = {
            "contour": cnt,
            "hull": hull_pts,
            "bbox": (int(x), int(y), int(bw), int(bh)),
            "center": (int(max_loc[0]), int(max_loc[1])),
            "defects": [],
        }

        # Stage 1: Hand-presence validation (do not treat empty/noise/flood as rock)
        if fg_ratio < self.min_fg_ratio:
            return FrameDecision(
                gesture=None,
                confirmed=False,
                has_hand=False,
                reason=f"空框或前景过小（占比 {fg_ratio:.1%}）",
                metrics=metrics,
                debug_mask=mask,
                debug_overlay=overlay,
            )
        if fg_ratio > self.max_fg_ratio:
            return FrameDecision(
                gesture=None,
                confirmed=False,
                has_hand=False,
                reason=f"前景过大（占比 {fg_ratio:.1%}，疑似光线突变）",
                metrics=metrics,
                debug_mask=mask,
                debug_overlay=overlay,
            )
        if aspect < 0.35 or aspect > 2.6 or extent < 0.22 or solidity < 0.38:
            return FrameDecision(
                gesture=None,
                confirmed=False,
                has_hand=False,
                reason="前景轮廓比例或实心度异常，没看清",
                metrics=metrics,
                debug_mask=mask,
                debug_overlay=overlay,
            )

        # Stage 2: Convexity defect extraction
        valid_defects: list[dict[str, Any]] = []
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) >= 3:
            try:
                defects = cv2.convexityDefects(cnt, hull_idx)
            except cv2.error:
                defects = None
            if defects is not None:
                for s_i, e_i, f_i, d_fixed in defects.reshape(-1, 4):
                    start = cnt[int(s_i)][0]
                    end = cnt[int(e_i)][0]
                    far = cnt[int(f_i)][0]
                    depth_px = float(d_fixed) / 256.0
                    if depth_px < self.defect_depth_px:
                        continue
                    if int(far[1]) >= h - 10:
                        continue
                    leg1 = float(np.linalg.norm(start.astype(np.float64) - far.astype(np.float64)))
                    leg2 = float(np.linalg.norm(end.astype(np.float64) - far.astype(np.float64)))
                    if leg1 < self.defect_min_leg_px or leg2 < self.defect_min_leg_px:
                        continue
                    angle_deg = self._triangle_angle_deg(start, far, end)
                    if angle_deg > self.defect_max_angle_deg:
                        continue
                    valid_defects.append(
                        {
                            "start": (int(start[0]), int(start[1])),
                            "end": (int(end[0]), int(end[1])),
                            "far": (int(far[0]), int(far[1])),
                            "depth_px": round(depth_px, 1),
                            "angle_deg": round(angle_deg, 1),
                        }
                    )

        metrics["defect_count"] = len(valid_defects)
        metrics["defect_depths_px"] = [d["depth_px"] for d in valid_defects]
        overlay["defects"] = valid_defects

        n_def = len(valid_defects)
        if n_def >= 3:
            gesture = "paper"
            reason = f"检测到 {n_def} 个明显指缝，判断为布"
        elif 1 <= n_def <= 2:
            if solidity <= 0.88:
                gesture = "scissors"
                reason = f"看到了明显的 V 形指缝（{n_def} 个深指缝）"
            else:
                gesture = None
                reason = f"仅有浅凹陷且轮廓偏实心（实心度 {solidity:.2f}），没看清"
        else:
            if (
                solidity >= self.rock_min_solidity
                and 0.55 <= aspect <= 1.55
                and fg_ratio <= self.rock_max_fg_ratio
            ):
                gesture = "rock"
                reason = f"轮廓紧凑实心（实心度 {solidity:.2f}）且无指缝，判断为石头"
            else:
                gesture = None
                reason = f"无明显指缝但形态不够紧凑（实心度 {solidity:.2f}），没看清"

        return FrameDecision(
            gesture=gesture,
            confirmed=(gesture is not None),
            has_hand=True,
            raw_gesture=gesture,
            reason=reason,
            metrics=metrics,
            debug_mask=mask,
            debug_overlay=overlay,
        )
