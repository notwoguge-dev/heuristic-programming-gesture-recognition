"""Side-by-side comparison replay viewer for two recognizer versions (e.g. A vs B).

Uses the exact same half-open frame-index intervals [start, end) and session integrity
validation as evaluate.py.

Controls:
  SPACE   : Pause / Resume
  A / D   : Step previous / next frame (when paused)
  P / N   : Jump to previous / next trial
  J       : Jump directly to next disagreement trial (where A and B differ!)
  Q / ESC : Quit
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Collection
import cv2
import numpy as np

from .evaluate import run_recognizer_on_session, score_session
from .recognizers import get_recognizer
from .types import LABEL_ZH
from .ui import draw_cn_texts, render_decision_overlay
from .video_io import LoadedSession, load_session, locate_frame_phase, validate_session_integrity


PHASE_ZH = {
    "prepare": "准备",
    "hold": "保持",
    "retract": "收手",
}


def build_side_by_side_frame(
    roi_bgr: np.ndarray,
    dec_a,
    dec_b,
    ver_a: str,
    ver_b: str,
    header_line_1: str,
    header_line_2: str,
    panel_size: int = 340,
) -> np.ndarray:
    orig_panel = cv2.resize(roi_bgr, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    orig_panel = draw_cn_texts(orig_panel, [("原始取景框", (8, 6), 18, (255, 255, 255))])

    panel_a = render_decision_overlay(roi_bgr, dec_a, title=f"版本 {ver_a}", show_mask_pip=True)
    panel_a = cv2.resize(panel_a, (panel_size, panel_size), interpolation=cv2.INTER_AREA)

    panel_b = render_decision_overlay(roi_bgr, dec_b, title=f"版本 {ver_b}", show_mask_pip=True)
    panel_b = cv2.resize(panel_b, (panel_size, panel_size), interpolation=cv2.INTER_AREA)

    sep = np.full((panel_size, 6, 3), 40, dtype=np.uint8)
    row = np.hstack([orig_panel, sep, panel_a, sep, panel_b])

    header_h = 68
    header = np.full((header_h, row.shape[1], 3), (24, 24, 30), dtype=np.uint8)
    header = draw_cn_texts(
        header,
        [
            (header_line_1, (12, 8), 20, (255, 255, 255)),
            (header_line_2, (12, 38), 15, (185, 215, 255)),
        ],
    )
    return np.vstack([header, row])


def describe_frame_phase(
    session: LoadedSession,
    frame_idx: int,
    disagree_trial_indices: Collection[int] = (),
) -> tuple[str, str]:
    """Build replay header lines for `frame_idx` using unified half-open frame intervals."""
    n_frames = session.num_frames
    t = float(session.timestamps[frame_idx])
    phase, tr = locate_frame_phase(session, frame_idx)

    if phase == "calib":
        return (
            f"{session.meta['purpose']}·{session.meta['scene']} | 空框校准阶段 | 帧 {frame_idx}/{n_frames - 1} ({t:.2f}s)",
            "快捷键：空格暂停  A/D逐帧  P/N切片段  J跳到分歧片段  Q退出",
        )
    if tr is not None and phase in PHASE_ZH:
        lbl = tr.get("label_zh", LABEL_ZH.get(tr["label"], tr["label"]))
        invalid_tag = " [已作废]" if not tr.get("valid", True) else ""
        disagree_tag = " [A/B 分歧片段]" if tr["trial_idx"] in disagree_trial_indices else ""
        return (
            f"{session.meta['purpose']}·{session.meta['scene']} | 片段 #{tr['trial_idx']:02d} {lbl} ({PHASE_ZH[phase]}){invalid_tag} | 帧 {frame_idx} ({t:.2f}s){disagree_tag}",
            f"共 {len(disagree_trial_indices)} 个分歧片段 | 空格暂停  A/D逐帧  P/N切片段  J跳到分歧片段  Q退出",
        )
    return (
        f"{session.meta['purpose']}·{session.meta['scene']} | 帧 {frame_idx}/{n_frames - 1} ({t:.2f}s)",
        "快捷键：空格暂停  A/D逐帧  P/N切片段  J跳到分歧片段  Q退出",
    )


def run_replay(
    session_dir: Path,
    ver_a: str = "A",
    ver_b: str = "A",
    export_path: Path | None = None,
) -> None:
    session = load_session(session_dir)
    frames = session.read_all_frames()
    validate_session_integrity(session, num_decoded_frames=len(frames))

    rec_a = get_recognizer(ver_a)
    rec_b = get_recognizer(ver_b)
    decs_a, rt_a = run_recognizer_on_session(session, rec_a)
    decs_b, rt_b = run_recognizer_on_session(session, rec_b)
    sum_a = score_session(session, rec_a, decs_a, rt_a)
    sum_b = score_session(session, rec_b, decs_b, rt_b)

    trials = [t for t in session.meta["trials"] if t.get("valid", True)]
    trial_by_idx = {t["trial_idx"]: t for t in trials}

    disagree_trial_indices: list[int] = []
    for ta, tb in zip(sum_a["trials"], sum_b["trials"]):
        if ta["first_hold_gesture"] != tb["first_hold_gesture"] or ta["passed"] != tb["passed"]:
            disagree_trial_indices.append(ta["trial_idx"])

    if export_path is not None:
        sample = build_side_by_side_frame(frames[0], decs_a[0], decs_b[0], ver_a, ver_b, "init", "init")
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        export_path.parent.mkdir(parents=True, exist_ok=True)
        fps = float(session.meta["camera"].get("fps_measured", 30.0))
        writer = cv2.VideoWriter(str(export_path), fourcc, fps, (w, h))
        try:
            for i in range(len(frames)):
                h1, h2 = describe_frame_phase(session, i, disagree_trial_indices)
                canvas = build_side_by_side_frame(frames[i], decs_a[i], decs_b[i], ver_a, ver_b, h1, h2)
                writer.write(canvas)
        finally:
            writer.release()
        print(f"已导出并排对比视频：{export_path}")
        return

    win = f"Side-by-Side Replay: {ver_a} vs {ver_b}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    idx = min(session.get_calibration_slice()[1], len(frames) - 1)
    paused = False
    disagree_cursor = -1

    try:
        while True:
            idx = max(0, min(idx, len(frames) - 1))
            h1, h2 = describe_frame_phase(session, idx, disagree_trial_indices)
            canvas = build_side_by_side_frame(frames[idx], decs_a[idx], decs_b[idx], ver_a, ver_b, h1, h2)
            cv2.imshow(win, canvas)

            wait_ms = 30 if not paused else 0
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("a"):
                paused = True
                idx = max(0, idx - 1)
            elif key == ord("d"):
                paused = True
                idx = min(len(frames) - 1, idx + 1)
            elif key == ord("n") and trials:
                next_t = next((t for t in trials if int(t["prepare_start_frame"]) > idx), trials[0])
                idx = int(next_t["prepare_start_frame"])
            elif key == ord("p") and trials:
                prev_t = next((t for t in reversed(trials) if int(t["prepare_start_frame"]) < idx), trials[-1])
                idx = int(prev_t["prepare_start_frame"])
            elif key == ord("j") and disagree_trial_indices:
                disagree_cursor = (disagree_cursor + 1) % len(disagree_trial_indices)
                t_id = disagree_trial_indices[disagree_cursor]
                idx = int(trial_by_idx[t_id]["hold_start_frame"])
                paused = False
            elif not paused:
                idx = (idx + 1) % len(frames)
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="初版与改进版并排对比回放工具")
    parser.add_argument("session", type=Path, help="已采集的场次目录")
    parser.add_argument("--a", default="A", help="左侧版本（默认 A）")
    parser.add_argument("--b", default="A", help="右侧版本（默认 A，开发 B 后可改为 B）")
    parser.add_argument("--export", type=Path, default=None, help="可选：直接导出并排 MP4 视频而不弹窗")
    args = parser.parse_args()
    run_replay(args.session, args.a, args.b, args.export)


if __name__ == "__main__":
    main()
