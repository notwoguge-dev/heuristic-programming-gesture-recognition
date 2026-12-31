"""Independent blind offline evaluator implementing the exact scoring rules in 研究方案.md.

Phase slicing strictly uses half-open frame-index intervals [start, end) shared with replay.py.
Latency is computed from raw unrounded timestamps in timestamps.npy.
Anomalous sessions raise SessionIntegrityError and never produce valid scores or output files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any

from .recognizers import get_recognizer
from .types import FrameDecision, LABEL_ZH, Recognizer, TARGET_LABELS
from .video_io import (
    LoadedSession,
    get_trial_frame_bounds,
    load_session,
    validate_session_integrity,
)


DEFAULT_EVAL_ROOT = Path("eval_outputs")


def run_recognizer_on_session(
    session: LoadedSession,
    recognizer: Recognizer,
) -> tuple[list[FrameDecision], float]:
    """Run a recognizer strictly blind across the full session in chronological order.

    Validates video/timestamp/interval integrity first; never silently truncates.
    Returns `(decisions_for_all_frames, total_step_runtime_seconds)`.
    """
    frames = session.read_all_frames()
    validate_session_integrity(session, num_decoded_frames=len(frames))
    timestamps = session.timestamps

    cal_start, cal_end = session.get_calibration_slice()
    calib_frames = frames[cal_start:cal_end]
    calib_ts = [float(t) for t in timestamps[cal_start:cal_end]]
    recognizer.reset(calib_frames, calib_ts)

    decisions: list[FrameDecision] = []
    for _ in range(cal_end):
        decisions.append(
            FrameDecision(
                gesture=None,
                confirmed=False,
                has_hand=False,
                reason="空框校准帧",
            )
        )

    t0 = time.perf_counter()
    for idx in range(cal_end, len(frames)):
        dec = recognizer.step(frames[idx], float(timestamps[idx]))
        decisions.append(dec)
    elapsed_s = time.perf_counter() - t0
    return decisions, elapsed_s


def score_session(
    session: LoadedSession,
    recognizer: Recognizer,
    decisions: list[FrameDecision],
    step_runtime_s: float,
) -> dict[str, Any]:
    """Score per-trial accuracy, false triggers, transition false triggers, and latency.

    Uses half-open frame-index intervals [start, end) and raw timestamps from timestamps.npy.
    """
    validate_session_integrity(session, num_decoded_frames=len(decisions))
    timestamps = session.timestamps
    n_frames = len(decisions)
    trial_reports: list[dict[str, Any]] = []

    target_total = 0
    target_correct = 0
    target_wrong = 0
    target_missed = 0
    negative_total = 0
    negative_false_triggers = 0
    prep_false_triggers = 0
    retract_false_triggers = 0
    correct_latencies: list[float] = []

    for tr in session.meta["trials"]:
        if not tr.get("valid", True):
            continue

        label = tr["label"]
        is_target = label in TARGET_LABELS
        p_f, h_f, r_f, e_f = get_trial_frame_bounds(tr)

        prep_triggers: list[tuple[int, float, str]] = []
        hold_triggers: list[tuple[int, float, str]] = []
        retract_triggers: list[tuple[int, float, str]] = []

        for idx in range(p_f, h_f):
            dec = decisions[idx]
            if dec.confirmed and dec.gesture is not None:
                prep_triggers.append((idx, float(timestamps[idx]), dec.gesture))

        for idx in range(h_f, r_f):
            dec = decisions[idx]
            if dec.confirmed and dec.gesture is not None:
                hold_triggers.append((idx, float(timestamps[idx]), dec.gesture))

        for idx in range(r_f, e_f):
            dec = decisions[idx]
            if dec.confirmed and dec.gesture is not None:
                retract_triggers.append((idx, float(timestamps[idx]), dec.gesture))

        prep_ft = len(prep_triggers) > 0
        retract_ft = len(retract_triggers) > 0
        if prep_ft:
            prep_false_triggers += 1
        if retract_ft:
            retract_false_triggers += 1

        hold_origin_t = float(timestamps[h_f])
        first_hold_frame = hold_triggers[0][0] if hold_triggers else None
        first_hold_t = hold_triggers[0][1] if hold_triggers else None
        first_hold_g = hold_triggers[0][2] if hold_triggers else None
        latency_s = float(first_hold_t - hold_origin_t) if first_hold_t is not None else None

        if is_target:
            target_total += 1
            if first_hold_g is None:
                outcome = "missed"
                target_missed += 1
            elif first_hold_g == label:
                outcome = "correct"
                target_correct += 1
                if latency_s is not None:
                    correct_latencies.append(latency_s)
            else:
                outcome = "wrong"
                target_wrong += 1
            is_pass = outcome == "correct"
        else:
            negative_total += 1
            if first_hold_g is None:
                outcome = "rejected"
                is_pass = True
            else:
                outcome = "false_trigger"
                negative_false_triggers += 1
                is_pass = False

        trial_reports.append(
            {
                "trial_idx": int(tr["trial_idx"]),
                "label": label,
                "label_zh": tr.get("label_zh", LABEL_ZH.get(label, label)),
                "is_target": is_target,
                "outcome": outcome,
                "passed": is_pass,
                "first_hold_frame": first_hold_frame,
                "first_hold_gesture": first_hold_g,
                "first_hold_t": first_hold_t,
                "latency_s": latency_s,
                "prep_false_trigger": prep_ft,
                "prep_first_gesture": prep_triggers[0][2] if prep_triggers else None,
                "retract_false_trigger": retract_ft,
                "retract_first_gesture": retract_triggers[0][2] if retract_triggers else None,
                "prepare_start_frame": p_f,
                "hold_start_frame": h_f,
                "retract_start_frame": r_f,
                "end_frame": e_f,
                "hold_start_t": hold_origin_t,
                "retract_start_t": float(timestamps[r_f]) if r_f < n_frames else float(timestamps[-1]),
            }
        )

    _, cal_end = session.get_calibration_slice()
    eval_frames = max(1, n_frames - cal_end)
    fps_proc = eval_frames / step_runtime_s if step_runtime_s > 0 else 0.0

    return {
        "session_id": session.meta["session_id"],
        "purpose": session.meta["purpose"],
        "scene": session.meta["scene"],
        "recognizer_version": recognizer.version,
        "recognizer_description": recognizer.description,
        "metrics": {
            "target_correct": target_correct,
            "target_total": target_total,
            "target_wrong": target_wrong,
            "target_missed": target_missed,
            "negative_false_triggers": negative_false_triggers,
            "negative_total": negative_total,
            "prep_false_triggers": prep_false_triggers,
            "retract_false_triggers": retract_false_triggers,
            "median_correct_latency_s": (
                float(statistics.median(correct_latencies)) if correct_latencies else None
            ),
            "processing_fps": round(fps_proc, 1),
            "evaluated_frames": eval_frames,
        },
        "trials": trial_reports,
    }


def evaluate_and_save(
    session_dir: Path,
    version: str,
    eval_root: Path = DEFAULT_EVAL_ROOT,
) -> dict[str, Any]:
    session = load_session(session_dir)
    recognizer = get_recognizer(version)
    decisions, elapsed_s = run_recognizer_on_session(session, recognizer)
    summary = score_session(session, recognizer, decisions, elapsed_s)

    out_dir = eval_root / session.meta["session_id"] / recognizer.version
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (out_dir / "frames.jsonl").open("w", encoding="utf-8") as f:
        for idx, dec in enumerate(decisions):
            ts = float(session.timestamps[idx])
            f.write(json.dumps(dec.to_log_dict(idx, ts), ensure_ascii=False) + "\n")

    return summary


def format_summary_text(summary: dict[str, Any]) -> str:
    m = summary["metrics"]
    lat = f"{m['median_correct_latency_s']:.3f}s" if m["median_correct_latency_s"] is not None else "N/A"
    lines = [
        f"=== 评测结果 | {summary['purpose']}·{summary['scene']} ({summary['session_id']}) | 版本 {summary['recognizer_version']} ===",
        f"  目标手势首次认对：{m['target_correct']} / {m['target_total']}（错判 {m['target_wrong']}，漏判 {m['target_missed']}）",
        f"  非目标片段误触发：{m['negative_false_triggers']} / {m['negative_total']}",
        f"  切换阶段误触发  ：准备期 {m['prep_false_triggers']} 段，收手期 {m['retract_false_triggers']} 段",
        f"  正确确认中位延迟：{lat} | 离线处理速度：{m['processing_fps']} FPS",
        "  逐段明细：",
    ]
    for tr in summary["trials"]:
        mark = "✓" if tr["passed"] else "✗"
        pred = tr["first_hold_gesture"] or "无输出"
        extra = []
        if tr["prep_false_trigger"]:
            extra.append(f"准备误触发:{tr['prep_first_gesture']}")
        if tr["retract_false_trigger"]:
            extra.append(f"收手误触发:{tr['retract_first_gesture']}")
        extra_str = f" [{' / '.join(extra)}]" if extra else ""
        lat_s = f" ({tr['latency_s']:.2f}s)" if tr["latency_s"] is not None else ""
        lines.append(
            f"    {mark} #{tr['trial_idx']:02d} {tr['label_zh']:<3s}({tr['label']:<8s}) -> {pred:<8s} [{tr['outcome']}]{lat_s}{extra_str}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="独立盲测离线评测器")
    parser.add_argument("sessions", nargs="+", type=Path, help="一个或多个已采集场次目录")
    parser.add_argument("--version", "-v", default="A", help="识别器版本名（默认 A）")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT, help="评测日志输出根目录")
    args = parser.parse_args()

    for sdir in args.sessions:
        summary = evaluate_and_save(sdir, args.version, args.eval_root)
        print(format_summary_text(summary))
        print()


if __name__ == "__main__":
    main()
