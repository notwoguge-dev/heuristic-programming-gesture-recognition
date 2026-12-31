"""Manifest-driven blind webcam capture tool for RPS Heuristic Learning experiments.

Design guarantees (per 研究方案.md):
- Reads prompts & timings from 猜拳采集清单.json.
- Never runs any recognizer or displays predictions during recording.
- Saves ONLY cropped ROI frames (no audio, no full-room frame) + timestamps + metadata.
- Includes a fixed empty-box calibration segment at the start of every session.
- Supports pressing 'R' during/right after a trial to mark it invalid and queue a retake.
- Protects against continuous camera read failures via timeout exit and guaranteed cleanup.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

from .types import LABEL_ZH
from .ui import draw_cn_texts, draw_progress_bar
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
    create_lossless_writer,
    crop_roi,
    open_camera,
)


DEFAULT_MANIFEST = Path("猜拳采集清单.json")
DEFAULT_RECORDINGS_ROOT = Path("recordings")

PHASE_COLORS = {
    "calib": (255, 200, 60),    # Cyan-ish yellow
    "prepare": (60, 210, 255),  # Amber
    "hold": (80, 235, 110),     # Green
    "retract": (110, 140, 255), # Coral
}


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_session_interactive(manifest: dict) -> tuple[int, dict]:
    sessions = manifest["场次"]
    print("\n可采集场次列表：")
    for i, s in enumerate(sessions, 1):
        print(f"  [{i}] {s['用途']} · {s['场景']}（共 {len(s['提示顺序'])} 次提示）")
    while True:
        raw = input("请输入要采集的场次编号 (1-4，按 q 退出): ").strip().lower()
        if raw == "q":
            raise SystemExit(0)
        if raw.isdigit() and 1 <= int(raw) <= len(sessions):
            idx = int(raw) - 1
            return idx, sessions[idx]
        print("输入无效，请重新输入 1-4。")


def run_capture(
    manifest_path: Path,
    session_number: int | None,
    output_root: Path,
    cam_index: int = DEFAULT_CAM_INDEX,
    calib_seconds: float = 3.0,
    roi: tuple[int, int, int, int] = DEFAULT_ROI,
    mirror: bool = True,
    read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
    max_read_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
) -> Path | None:
    manifest = load_manifest(manifest_path)
    if session_number is None:
        s_idx, session_spec = choose_session_interactive(manifest)
    else:
        s_idx = session_number - 1
        session_spec = manifest["场次"][s_idx]

    timings = manifest["提示秒数"]
    prep_s = float(session_spec.get("准备秒数", timings["准备"]))
    hold_s = float(timings["保持"])
    retract_s = float(timings["收手"])
    labels_zh = manifest.get("标签", LABEL_ZH)

    purpose = session_spec["用途"]
    scene = session_spec["场景"]
    prompt_queue: list[tuple[str, bool]] = [(lbl, False) for lbl in session_spec["提示顺序"]]

    cap, backend = open_camera(cam_index, DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FPS)
    reader = CameraReader(
        cap,
        timeout_s=read_timeout_s,
        max_consecutive_failures=max_read_failures,
    )
    writer: cv2.VideoWriter | None = None
    win_name = "RPS Capture (Blind - No Predictions)"

    rx, ry, rw, rh = roi
    print(f"\n已打开摄像头 ({backend})，准备采集：[{s_idx + 1}] {purpose} · {scene}")
    print("操作说明：")
    print("  W A S D          : 调整取景框位置（录制前）")
    print("  SPACE            : 清空取景框后开始录制（先 3 秒空框校准）")
    print("  R                : 录制中如做错动作或手出框，按 R 作废当前条目并自动在末尾补拍")
    print("  Q / ESC          : 取消退出")

    try:
        with reader:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 880, 640)

            # 1. Framing preview before recording
            while True:
                frame = reader.read()
                if mirror:
                    frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                rx = max(0, min(rx, fw - rw))
                ry = max(0, min(ry, fh - rh))

                disp = frame.copy()
                cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), (255, 200, 60), 2)
                banner = disp.copy()
                cv2.rectangle(banner, (0, 0), (fw, 88), (20, 20, 26), -1)
                disp = cv2.addWeighted(banner, 0.78, disp, 0.22, 0)
                disp = draw_cn_texts(
                    disp,
                    [
                        (f"场次：{purpose} · {scene}（共 {len(prompt_queue)} 次）", (12, 8), 20, (255, 255, 255)),
                        ("请调整坐姿与取景框位置（WASD 移动框），确保框内清空后按 空格 开始", (12, 38), 16, (180, 235, 255)),
                        ("录制全程不显示预测，无录音，仅保存取景框画面与时间戳", (12, 62), 14, (190, 195, 205)),
                    ],
                )
                cv2.imshow(win_name, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("已取消采集。")
                    return None
                elif key == ord(" "):
                    break
                elif key == ord("a"):
                    rx -= 15
                elif key == ord("d"):
                    rx += 15
                elif key == ord("w"):
                    ry -= 15
                elif key == ord("s"):
                    ry += 15

            # Prepare session output directory
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_tag = f"s{s_idx + 1}_{purpose}_{scene}_{stamp}"
            session_dir = output_root / safe_tag
            video_path = session_dir / "roi.avi"
            writer, codec = create_lossless_writer(video_path, (rw, rh), DEFAULT_FPS)

            timestamps: list[float] = []
            trials_meta: list[dict] = []

            t_zero = time.perf_counter()
            frame_idx = 0

            def record_frame(frame_bgr: np.ndarray) -> float:
                nonlocal frame_idx
                rel_t = time.perf_counter() - t_zero
                roi_img = crop_roi(frame_bgr, (rx, ry, rw, rh))
                writer.write(roi_img)
                timestamps.append(rel_t)
                frame_idx += 1
                return rel_t

            # 2. Empty-box calibration segment [calib_start_frame, calib_end_frame)
            calib_start_frame = frame_idx
            while True:
                frame = reader.read()
                if mirror:
                    frame = cv2.flip(frame, 1)
                rel_t = record_frame(frame)

                remain = max(0.0, calib_seconds - rel_t)
                disp = frame.copy()
                cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), PHASE_COLORS["calib"], 3)
                banner = disp.copy()
                cv2.rectangle(banner, (0, 0), (disp.shape[1], 92), (20, 20, 26), -1)
                disp = cv2.addWeighted(banner, 0.80, disp, 0.20, 0)
                draw_progress_bar(disp, 12, 72, disp.shape[1] - 24, 12, rel_t / calib_seconds, PHASE_COLORS["calib"])
                disp = draw_cn_texts(
                    disp,
                    [
                        (f"空框校准中... 请保持框内完全为空（剩余 {remain:.1f}s）", (12, 12), 22, PHASE_COLORS["calib"]),
                        ("A/B 两个版本将严格共用这段空框帧进行背景校准", (12, 44), 15, (210, 215, 225)),
                    ],
                )
                cv2.imshow(win_name, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("校准阶段取消采集。")
                    return None
                if rel_t >= calib_seconds:
                    break

            calib_end_frame = frame_idx
            calib_start_t = timestamps[calib_start_frame]
            calib_end_t = timestamps[calib_end_frame - 1]

            # 3. Trial loop (supports dynamic retakes appended when pressing 'R')
            q_pos = 0
            aborted = False
            while q_pos < len(prompt_queue):
                label, is_retake = prompt_queue[q_pos]
                label_zh = labels_zh.get(label, LABEL_ZH.get(label, label))
                trial_start_frame = frame_idx
                trial_start_t = time.perf_counter() - t_zero

                hold_start_frame: int | None = None
                retract_start_frame: int | None = None

                trial_valid = True
                invalid_reason = ""
                total_trial_s = prep_s + hold_s + retract_s

                while True:
                    frame = reader.read()
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    rel_t = record_frame(frame)
                    elapsed = rel_t - trial_start_t

                    if elapsed < prep_s:
                        phase = "prepare"
                        phase_zh = f"准备：{label_zh}  {prep_s - elapsed:.1f}s"
                        sub_zh = "请将手摆成目标动作，准备进入保持阶段（按 R 可作废并补拍）"
                        phase_ratio = elapsed / prep_s
                    elif elapsed < prep_s + hold_s:
                        if hold_start_frame is None:
                            hold_start_frame = frame_idx - 1
                        phase = "hold"
                        phase_zh = f"保持：{label_zh}"
                        sub_zh = "保持手势稳定在取景框内"
                        phase_ratio = (elapsed - prep_s) / hold_s
                    else:
                        if hold_start_frame is None:
                            hold_start_frame = frame_idx - 1
                        if retract_start_frame is None:
                            retract_start_frame = frame_idx - 1
                        phase = "retract"
                        phase_zh = "收手：请移出取景框"
                        sub_zh = "如有出框/做错动作，现在按 R 作废本条并补拍"
                        phase_ratio = (elapsed - prep_s - hold_s) / max(0.01, retract_s)

                    color = PHASE_COLORS[phase]
                    disp = frame.copy()
                    cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), color, 3)
                    banner = disp.copy()
                    cv2.rectangle(banner, (0, 0), (disp.shape[1], 102), (18, 18, 24), -1)
                    disp = cv2.addWeighted(banner, 0.82, disp, 0.18, 0)
                    draw_progress_bar(disp, 12, 82, disp.shape[1] - 24, 12, phase_ratio, color)

                    retake_tag = " [补拍]" if is_retake else ""
                    invalid_tag = " [已标记作废，将补拍]" if not trial_valid else ""
                    disp = draw_cn_texts(
                        disp,
                        [
                            (
                                f"[{q_pos + 1}/{len(prompt_queue)}] {phase_zh}{retake_tag}{invalid_tag}",
                                (12, 8),
                                26,
                                color if trial_valid else (90, 90, 255),
                            ),
                            (sub_zh, (12, 48), 15, (220, 225, 235)),
                        ],
                    )
                    cv2.imshow(win_name, disp)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        aborted = True
                        break
                    elif key == ord("r") and trial_valid:
                        trial_valid = False
                        invalid_reason = "user_marked_retake_during_capture"
                        prompt_queue.append((label, True))
                        print(f"  [!] 第 {q_pos + 1} 条 ({label_zh}) 已标记作废，已追加到队列末尾补拍。")

                    if elapsed >= total_trial_s:
                        break

                if aborted:
                    break

                end_frame = frame_idx
                if hold_start_frame is None:
                    hold_start_frame = end_frame
                if retract_start_frame is None:
                    retract_start_frame = end_frame

                prep_t_raw = timestamps[trial_start_frame]
                hold_t_raw = timestamps[hold_start_frame] if hold_start_frame < end_frame else timestamps[end_frame - 1]
                retract_t_raw = (
                    timestamps[retract_start_frame] if retract_start_frame < end_frame else timestamps[end_frame - 1]
                )
                end_t_raw = timestamps[end_frame - 1]

                trials_meta.append(
                    {
                        "trial_idx": q_pos,
                        "label": label,
                        "label_zh": label_zh,
                        "is_retake": is_retake,
                        "valid": trial_valid,
                        "invalid_reason": invalid_reason,
                        "prepare_start_t": float(prep_t_raw),
                        "hold_start_t": float(hold_t_raw),
                        "retract_start_t": float(retract_t_raw),
                        "end_t": float(end_t_raw),
                        "prepare_start_frame": int(trial_start_frame),
                        "hold_start_frame": int(hold_start_frame),
                        "retract_start_frame": int(retract_start_frame),
                        "end_frame": int(end_frame),
                    }
                )
                q_pos += 1

            if aborted:
                print("采集已提前中止（未写入 session_meta.json）。")
                return None

            writer.release()
            writer = None

            ts_arr = np.asarray(timestamps, dtype=np.float64)
            np.save(session_dir / "timestamps.npy", ts_arr)
            total_dur = float(ts_arr[-1] - ts_arr[0]) if len(ts_arr) > 1 else 0.0
            measured_fps = (len(ts_arr) - 1) / total_dur if total_dur > 0 else DEFAULT_FPS

            meta = {
                "session_id": safe_tag,
                "manifest_session_index": s_idx,
                "purpose": purpose,
                "scene": scene,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "camera": {
                    "index": cam_index,
                    "backend": backend,
                    "codec": codec,
                    "width": int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps_measured": round(measured_fps, 2),
                    "roi": [int(rx), int(ry), int(rw), int(rh)],
                    "mirror": bool(mirror),
                },
                "timings": {"calib": calib_seconds, "prepare": prep_s, "hold": hold_s, "retract": retract_s},
                "calibration": {
                    "start_frame": int(calib_start_frame),
                    "end_frame": int(calib_end_frame),
                    "start_t": float(calib_start_t),
                    "end_t": float(calib_end_t),
                },
                "trials": trials_meta,
            }
            (session_dir / "session_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            valid_count = sum(1 for t in trials_meta if t["valid"])
            print(
                f"\n采集完成！保存目录：{session_dir}\n"
                f"  总帧数：{len(ts_arr)}，实测帧率：{measured_fps:.1f} FPS，编码：{codec}\n"
                f"  有效片段：{valid_count} / {len(trials_meta)}"
            )
            return session_dir
    finally:
        if writer is not None:
            writer.release()
        reader.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="盲测猜拳手势采集程序（录制时不显示预测）")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="采集清单 JSON 路径")
    parser.add_argument("--session", type=int, choices=[1, 2, 3, 4], default=None, help="直接指定场次编号 1-4")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RECORDINGS_ROOT, help="本地录像保存根目录")
    parser.add_argument("--cam", type=int, default=DEFAULT_CAM_INDEX, help="摄像头索引，默认 0")
    parser.add_argument("--calib-seconds", type=float, default=3.0, help="开头空框校准时长（秒）")
    parser.add_argument("--roi", type=int, nargs=4, default=list(DEFAULT_ROI), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--no-mirror", action="store_true", help="关闭镜像显示")
    parser.add_argument("--read-timeout", type=float, default=DEFAULT_READ_TIMEOUT_S, help="摄像头连续读帧失败超时（秒）")
    args = parser.parse_args()

    try:
        run_capture(
            manifest_path=args.manifest,
            session_number=args.session,
            output_root=args.output_root,
            cam_index=args.cam,
            calib_seconds=args.calib_seconds,
            roi=tuple(args.roi),
            mirror=not args.no_mirror,
            read_timeout_s=args.read_timeout,
        )
    except CameraReadTimeoutError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
