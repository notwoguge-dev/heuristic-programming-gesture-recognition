"""开发集候选。作者 杨林。"""
import cv2
import numpy as np

from .version_a import VersionARecognizer


class VersionB1Recognizer(VersionARecognizer):
    version = "B1"
    description = "背景差分加暖色门限，小尺度去噪保留指缝"

    def _segment_foreground(self, roi_bgr: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
        diff = cv2.absdiff(blurred, self._bg_bgr.astype(np.uint8))
        cr = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)[:, :, 1]
        mask = ((diff.max(axis=2) > self.diff_thresh) & (cr >= 136)).astype(np.uint8) * 255
        small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._open_kernel)


class VersionB2Recognizer(VersionB1Recognizer):
    version = "B2"
    description = "按手形高度扫描上部轮廓，区分指缝和拳侧凹陷"

    def step(self, roi_bgr, rel_t):
        d = super().step(roi_bgr, rel_t)
        if not d.has_hand:
            return d
        m = d.metrics
        x, y, w, h = m["bbox"]
        silhouette = np.zeros_like(d.debug_mask)
        cv2.drawContours(silhouette, [d.debug_overlay["contour"]], -1, 1, -1)
        # Count substantial foreground intervals on horizontal cross sections.
        counts = []
        for row in np.linspace(y + .10*h, y + .45*h, 8).astype(int):
            bounds = np.flatnonzero(np.diff(np.pad(silhouette[row], 1)))
            widths = bounds[1::2] - bounds[::2]
            counts.append(int(np.sum(widths >= max(3, .045*w))))
        m["sections"] = counts
        m["peak_depth_ratio"] = max(m["defect_depths_px"], default=0) / h
        g = None
        if w <= 1.1*h:
            if sum(n >= 3 for n in counts) >= 3 and m["defect_count"] >= 2:
                g = "paper"
            elif counts.count(2) >= 5 and m["peak_depth_ratio"] >= .26:
                g = "scissors"
            elif counts.count(1) >= 6 and m["solidity"] >= .80 and w >= .55*h:
                g = "rock"
        d.gesture = d.raw_gesture = g
        d.confirmed = g is not None
        d.reason = {"paper":"多排可见张开的手指", "scissors":"双指分离且有深指缝",
                    "rock":"拳面连续紧凑", None:"手形特征不足" }[g]
        return d


class VersionBRecognizer(VersionB2Recognizer):
    version = "B"
    description = "B2 手形扫描加持续稳定确认"
    stable_s = 0.35
    max_gap_s = 0.20

    def reset(self, calib_frames, calib_timestamps):
        super().reset(calib_frames, calib_timestamps)
        self._candidate = None
        self._since = self._last_t = None

    def step(self, roi_bgr, rel_t):
        d = super().step(roi_bgr, rel_t)
        if (self._last_t is None or not 0 <= rel_t - self._last_t <= self.max_gap_s
                or d.gesture != self._candidate or d.gesture is None):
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
