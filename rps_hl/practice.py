"""Live mirrored practice mode showing hand contour, mask, and Chinese reasoning."""

from __future__ import annotations

import argparse
import sys
import time
import cv2

from .recognizers import get_recognizer, list_recognizers
from .ui import draw_cn_texts, render_decision_overlay
from .video_io import (
    CameraReadTimeoutError,
    CameraReader,
    DEFAULT_CAM_INDEX,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    DEFAULT_READ_TIMEOUT_S,
    DEFAULT_ROI,
    DEFAULT_WIDTH,
    crop_roi,
    open_camera,
)


def run_practice(
    version: str = "A",
    cam_index: int = DEFAULT_CAM_INDEX,
    roi: tuple[int, int, int, int] = DEFAULT_ROI,
    calib_seconds: float = 2.0,
    read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
    max_read_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
) -> None:
    versions = list_recognizers()
    cur_v_idx = versions.index(version) if version in versions else 0
    recognizer = get_recognizer(versions[cur_v_idx])

    cap, backend = open_camera(cam_index, DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FPS)
    reader = CameraReader(
        cap,
        timeout_s=read_timeout_s,
        max_consecutive_failures=max_read_failures,
    )
    win = "RPS Practice Mode"

    rx, ry, rw, rh = roi
    print(f"练习模式已启动 ({backend})，当前版本：{recognizer.version}")
    print("快捷键：C 重新空框校准 | V 切换版本 | WASD 移动取景框 | Q/ESC 退出")

    try:
        with reader:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 880, 640)

            def calibrate_now() -> float:
                calib_frames = []
                calib_ts = []
                t0 = time.perf_counter()
                while True:
                    frame = reader.read()
                    frame = cv2.flip(frame, 1)
                    t = time.perf_counter() - t0
                    calib_frames.append(crop_roi(frame, (rx, ry, rw, rh)))
                    calib_ts.append(t)

                    disp = frame.copy()
                    cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), (255, 200, 60), 3)
                    disp = draw_cn_texts(
                        disp,
                        [(f"空框校准中，请移开手部... ({max(0.0, calib_seconds - t):.1f}s)", (14, 14), 22, (255, 220, 90))],
                    )
                    cv2.imshow(win, disp)
                    cv2.waitKey(1)
                    if t >= calib_seconds:
                        break
                recognizer.reset(calib_frames, calib_ts)
                return time.perf_counter()

            t_start = calibrate_now()
            while True:
                frame = reader.read()
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                rx = max(0, min(rx, fw - rw))
                ry = max(0, min(ry, fh - rh))

                roi_bgr = crop_roi(frame, (rx, ry, rw, rh))
                rel_t = time.perf_counter() - t_start
                dec = recognizer.step(roi_bgr, rel_t)

                vis_roi = render_decision_overlay(roi_bgr, dec, title=f"练习模式 · 版本 {recognizer.version}")
                disp = frame.copy()
                disp[ry : ry + rh, rx : rx + rw] = vis_roi
                cv2.rectangle(
                    disp,
                    (rx, ry),
                    (rx + rw, ry + rh),
                    (80, 235, 130) if dec.confirmed else (210, 210, 220),
                    2,
                )
                disp = draw_cn_texts(
                    disp,
                    [("C:重新校准  V:切换版本  WASD:移框  Q:退出", (12, fh - 32), 16, (235, 235, 235))],
                )
                cv2.imshow(win, disp)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    t_start = calibrate_now()
                elif key == ord("v") and len(versions) > 1:
                    cur_v_idx = (cur_v_idx + 1) % len(versions)
                    recognizer = get_recognizer(versions[cur_v_idx])
                    t_start = calibrate_now()
                elif key == ord("a"):
                    rx -= 15
                elif key == ord("d"):
                    rx += 15
                elif key == ord("w"):
                    ry -= 15
                elif key == ord("s"):
                    ry += 15
    finally:
        reader.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="镜像手势练习模式（带轮廓和判断理由）")
    parser.add_argument("--version", "-v", default="A", help="识别器版本（默认 A）")
    parser.add_argument("--cam", type=int, default=DEFAULT_CAM_INDEX)
    parser.add_argument("--roi", type=int, nargs=4, default=list(DEFAULT_ROI), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--read-timeout", type=float, default=DEFAULT_READ_TIMEOUT_S, help="摄像头连续读帧失败超时（秒）")
    args = parser.parse_args()
    try:
        run_practice(args.version, args.cam, tuple(args.roi), read_timeout_s=args.read_timeout)
    except CameraReadTimeoutError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
