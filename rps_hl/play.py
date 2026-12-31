"""Interactive Rock-Paper-Scissors game mode (computer commits before countdown!).

Rules per 研究方案.md:
- Computer chooses & locks its throw BEFORE the 3-2-1 countdown starts (shown as a hidden commitment).
- Player throws during the lock window; once recognized, both throws reveal simultaneously.
- If recognizer says "没看清", round replays cleanly without penalty.
- Next round unlocks only after the player retracts their hand (empty box detected).
"""

from __future__ import annotations

import argparse
import hashlib
import random
import secrets
import sys
import time
import cv2

from .recognizers import get_recognizer
from .types import GESTURE_ZH, TARGET_LABELS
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


def judge_rps(player: str, cpu: str) -> str:
    if player == cpu:
        return "draw"
    wins = {("rock", "scissors"), ("scissors", "paper"), ("paper", "rock")}
    return "win" if (player, cpu) in wins else "lose"


def run_game(
    version: str = "A",
    cam_index: int = DEFAULT_CAM_INDEX,
    roi: tuple[int, int, int, int] = DEFAULT_ROI,
    read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
    max_read_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
) -> None:
    recognizer = get_recognizer(version)
    cap, _ = open_camera(cam_index, DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FPS)
    reader = CameraReader(
        cap,
        timeout_s=read_timeout_s,
        max_consecutive_failures=max_read_failures,
    )
    win = f"Rock-Paper-Scissors ({version})"

    rx, ry, rw, rh = roi
    score = {"win": 0, "lose": 0, "draw": 0}

    try:
        with reader:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 900, 640)

            def calibrate() -> float:
                calib_frames, calib_ts = [], []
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
                        [(f"猜拳模式：空框校准中 ({max(0.0, 2.5 - t):.1f}s)", (14, 14), 22, (255, 220, 90))],
                    )
                    cv2.imshow(win, disp)
                    cv2.waitKey(1)
                    if t >= 2.5:
                        break
                recognizer.reset(calib_frames, calib_ts)
                return time.perf_counter()

            t_start = calibrate()
            state = "wait_empty"  # wait_empty -> countdown -> capture_throw -> reveal
            state_t0 = time.perf_counter()
            cpu_choice = ""
            commit_hash = ""
            round_msg = "请先收手清空取景框，按空格开始新一局"
            empty_streak = 0

            while True:
                frame = reader.read()
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                roi_bgr = crop_roi(frame, (rx, ry, rw, rh))
                dec = recognizer.step(roi_bgr, now - t_start)

                if not dec.has_hand:
                    empty_streak += 1
                else:
                    empty_streak = 0

                if state == "wait_empty":
                    if empty_streak >= 8:
                        round_msg = "取景框已清空！按 空格 开始倒数（电脑会先暗选出拳）"
                    else:
                        round_msg = "请先收手清空取景框，再开启下一局"
                elif state == "countdown":
                    rem = 2.4 - (now - state_t0)
                    if rem <= 0:
                        state = "capture_throw"
                        state_t0 = now
                    else:
                        cnt_num = int(rem / 0.8) + 1
                        round_msg = f"电脑已暗选锁定（指纹 {commit_hash[:8]}）... 倒数 {cnt_num}！"
                elif state == "capture_throw":
                    elapsed = now - state_t0
                    round_msg = f"请出拳并保持！（剩余 {max(0.0, 2.5 - elapsed):.1f}s）"
                    if dec.confirmed and dec.gesture is not None:
                        player_choice = dec.gesture
                        res = judge_rps(player_choice, cpu_choice)
                        score[res] += 1
                        res_zh = {"win": "你赢了！", "lose": "电脑赢了！", "draw": "平局！"}[res]
                        round_msg = f"你出【{GESTURE_ZH[player_choice]}】 vs 电脑【{GESTURE_ZH[cpu_choice]}】 -> {res_zh}"
                        state = "reveal"
                        state_t0 = now
                    elif elapsed >= 2.5:
                        round_msg = "没看清你的手势，本局重来！收手后按 空格 再试"
                        state = "reveal"
                        state_t0 = now
                elif state == "reveal":
                    if now - state_t0 >= 2.2 and empty_streak >= 6:
                        state = "wait_empty"

                vis_roi = render_decision_overlay(roi_bgr, dec, title=f"版本 {recognizer.version}")
                disp = frame.copy()
                disp[ry : ry + rh, rx : rx + rw] = vis_roi
                cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), (80, 235, 130), 2)
                disp = draw_cn_texts(
                    disp,
                    [
                        (round_msg, (14, 14), 20, (255, 240, 140)),
                        (
                            f"娱乐比分：胜 {score['win']}  平 {score['draw']}  负 {score['lose']}  | 空格:开局  C:重校准  Q:退出",
                            (14, disp.shape[0] - 32),
                            16,
                            (235, 235, 235),
                        ),
                    ],
                )
                cv2.imshow(win, disp)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    t_start = calibrate()
                    state = "wait_empty"
                elif key == ord(" ") and state in ("wait_empty", "reveal") and empty_streak >= 6:
                    cpu_choice = random.choice(TARGET_LABELS)
                    nonce = secrets.token_hex(4)
                    commit_hash = hashlib.sha256(f"{cpu_choice}:{nonce}".encode()).hexdigest()
                    state = "countdown"
                    state_t0 = time.perf_counter()
    finally:
        reader.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="人机猜拳娱乐模式（电脑倒数前先锁定暗拳）")
    parser.add_argument("--version", "-v", default="A")
    parser.add_argument("--cam", type=int, default=DEFAULT_CAM_INDEX)
    parser.add_argument("--roi", type=int, nargs=4, default=list(DEFAULT_ROI), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--read-timeout", type=float, default=DEFAULT_READ_TIMEOUT_S, help="摄像头连续读帧失败超时（秒）")
    args = parser.parse_args()
    try:
        run_game(args.version, args.cam, tuple(args.roi), read_timeout_s=args.read_timeout)
    except CameraReadTimeoutError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
