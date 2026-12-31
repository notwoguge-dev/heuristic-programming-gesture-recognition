"""OpenCV + Pillow helpers for crisp Chinese HUD text and geometric debug overlays."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .types import FrameDecision, GESTURE_ZH


FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
)


@lru_cache(maxsize=32)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_cn_texts(
    bgr: np.ndarray,
    items: Sequence[tuple[str, tuple[int, int], int, tuple[int, int, int]]],
) -> np.ndarray:
    """Draw multiple Chinese text strings onto a BGR image in a single PIL pass.

    Each item is `(text, (x, y), font_size, (B, G, R))`.
    """
    if not items:
        return bgr
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    for text, (x, y), size, bgr_color in items:
        font = _load_font(size)
        rgb_color = (bgr_color[2], bgr_color[1], bgr_color[0])
        draw.text((x, y), text, font=font, fill=rgb_color)
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def draw_cn_text(
    bgr: np.ndarray,
    text: str,
    pos: tuple[int, int],
    size: int = 22,
    color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Draw a single Chinese string onto a BGR image."""
    return draw_cn_texts(bgr, [(text, pos, size, color)])


def render_decision_overlay(
    roi_bgr: np.ndarray,
    decision: FrameDecision,
    title: Optional[str] = None,
    show_mask_pip: bool = True,
) -> np.ndarray:
    """Render contour, hull, convexity defect valleys, and textual reason on a copy of ROI."""
    canvas = roi_bgr.copy()
    h, w = canvas.shape[:2]

    overlay = decision.debug_overlay or {}
    contour = overlay.get("contour")
    hull = overlay.get("hull")
    defects = overlay.get("defects", [])
    bbox = overlay.get("bbox")
    center = overlay.get("center")

    if contour is not None:
        cv2.drawContours(canvas, [contour], -1, (0, 230, 118), 2)
    if hull is not None:
        cv2.drawContours(canvas, [hull], -1, (255, 196, 0), 1)
    if bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (180, 180, 180), 1)
    if center is not None:
        cv2.circle(canvas, (int(center[0]), int(center[1])), 4, (255, 255, 0), -1)

    for d in defects:
        start = d.get("start")
        end = d.get("end")
        far = d.get("far")
        if start and far and end:
            cv2.line(canvas, start, far, (0, 165, 255), 2)
            cv2.line(canvas, far, end, (0, 165, 255), 2)
            cv2.circle(canvas, far, 5, (0, 0, 255), -1)
            cv2.circle(canvas, start, 4, (255, 80, 255), -1)
            cv2.circle(canvas, end, 4, (255, 80, 255), -1)

    if show_mask_pip and decision.debug_mask is not None:
        pip_size = max(64, min(96, w // 3))
        mask_small = cv2.resize(decision.debug_mask, (pip_size, pip_size), interpolation=cv2.INTER_NEAREST)
        mask_bgr = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(mask_bgr, (0, 0), (pip_size - 1, pip_size - 1), (200, 200, 200), 1)
        canvas[6 : 6 + pip_size, w - pip_size - 6 : w - 6] = mask_bgr

    # Top banner
    bar_h = 54 if title else 34
    overlay_bar = canvas.copy()
    cv2.rectangle(overlay_bar, (0, 0), (w, bar_h), (20, 20, 24), -1)
    canvas = cv2.addWeighted(overlay_bar, 0.72, canvas, 0.28, 0)

    # Bottom reason bar
    bot_h = 34
    overlay_bot = canvas.copy()
    cv2.rectangle(overlay_bot, (0, h - bot_h), (w, h), (20, 20, 24), -1)
    canvas = cv2.addWeighted(overlay_bot, 0.76, canvas, 0.24, 0)

    g_zh = GESTURE_ZH.get(decision.gesture, str(decision.gesture))
    if decision.confirmed and decision.gesture is not None:
        badge_color = (80, 235, 130)
        status_txt = f"判定：{g_zh}（已确认）"
    elif decision.gesture is not None:
        badge_color = (80, 210, 255)
        status_txt = f"候选：{g_zh}（未确认）"
    else:
        badge_color = (180, 185, 195)
        status_txt = "判定：没看清"

    texts: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]] = []
    if title:
        texts.append((title, (8, 4), 16, (220, 230, 255)))
        texts.append((status_txt, (8, 26), 18, badge_color))
    else:
        texts.append((status_txt, (8, 6), 18, badge_color))

    reason_text = decision.reason[:26] if len(decision.reason) > 26 else decision.reason
    texts.append((reason_text, (8, h - bot_h + 7), 15, (235, 235, 235)))
    return draw_cn_texts(canvas, texts)


def draw_progress_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    fg_color: tuple[int, int, int],
    bg_color: tuple[int, int, int] = (55, 55, 62),
) -> None:
    ratio = max(0.0, min(1.0, float(ratio)))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(round(w * ratio))
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), fg_color, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (160, 160, 170), 1)
