"""全新挑战盲测入口：支持冻结校验、分场中断续录、完整校验与五方案自动评测。作者 杨林。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np

import fusion_blind
from rps_hl.capture import load_manifest, run_capture
from rps_hl.evaluate import score_session
from rps_hl.recognizers import get_recognizer
from rps_hl.recognizers.fusion_hl import register_fusion_hl
from rps_hl.types import ALL_LABELS, FrameDecision, LABEL_ZH
from rps_hl.ui import draw_cn_texts
from rps_hl.video_io import LoadedSession, load_session, validate_session_integrity


MANIFEST = Path("挑战盲测清单.json")
LOCK = Path("挑战盲测冻结.json")
REC_ROOT = Path("recordings/challenge")
OUT_ROOT = Path("eval_outputs/challenge")

VERSIONS = ("FUSION_HL", "MP_S", "FUSION", "B", "CNN")
PRIMARY_PAIR = ("FUSION_HL", "MP_S")

LOCKED_FILES = (
    "challenge_blind.py",
    "挑战盲测清单.json",
    "rps_hl/recognizers/fusion_hl.py",
    "rps_hl/recognizers/fusion.py",
    "rps_hl/recognizers/version_a.py",
    "rps_hl/recognizers/version_b.py",
    "rps_hl/recognizers/tiny_cnn.py",
    "rps_hl/recognizers/mediapipe_nn.py",
    "rps_hl/evaluate.py",
    "rps_hl/capture.py",
    "rps_hl/video_io.py",
    "rps_hl/types.py",
    "models/tiny_rps.pt",
    "models/gesture_recognizer.task",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_dependency_versions() -> dict[str, str]:
    deps: dict[str, str] = {"python": platform.python_version(), "cv2": cv2.__version__, "numpy": np.__version__}
    for mod_name in ("torch", "mediapipe", "PIL"):
        try:
            mod = __import__(mod_name)
            deps[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            deps[mod_name] = "missing"
    return deps


def validate_manifest_spec(manifest: dict[str, Any]) -> None:
    specs = manifest.get("场次", [])
    if len(specs) != 4:
        raise ValueError(f"挑战盲测清单必须包含 4 个场次，当前为 {len(specs)}。")
    expected_scenes = ["日常对照", "逆光", "旋转", "远距离"]
    actual_scenes = [s["场景"] for s in specs]
    if actual_scenes != expected_scenes:
        raise ValueError(f"场次顺序不符：期望 {expected_scenes}，实际 {actual_scenes}")
    expected_counts = Counter({lbl: 2 for lbl in ALL_LABELS})
    for s in specs:
        seq = s["提示顺序"]
        if Counter(seq) != expected_counts:
            raise ValueError(f"场次 {s['场景']} 标签分布不均衡：{Counter(seq)}")
        for prev, curr in zip(seq, seq[1:]):
            if prev == curr:
                raise ValueError(f"场次 {s['场景']} 出现连续同类：{prev}")


def write_challenge_lock(lock_path: Path = LOCK) -> dict[str, Any]:
    """Generate and freeze the challenge lock manifest (call once before capture)."""
    fusion_blind.check_lock()
    manifest = load_manifest(MANIFEST)
    validate_manifest_spec(manifest)
    hashes = {name: sha256_file(Path(name)) for name in LOCKED_FILES}
    spec = {
        "author": "杨林",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(MANIFEST.as_posix()),
        "primary_pair": list(PRIMARY_PAIR),
        "versions": list(VERSIONS),
        "candidate": "FUSION_HL",
        "confirmation": {"stable_s": 0.35, "max_gap_s": 0.20},
        "scoring_rules": (
            "保持期左闭右开帧区间首次确认定生死，首次错后改对仍算错，无输出记漏判；"
            "负例保持期触发即该段失败；准备与收手另列；综合通过数=正例首次正确+负例正确拒识；"
            "FUSION_HL 综合通过数严格大于 MP_S 才算超过，同分记平局，速度不破平。"
        ),
        "dependencies": collect_dependency_versions(),
        "sha256": hashes,
    }
    lock_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec


def check_lock(lock_path: Path = LOCK) -> None:
    """Verify both legacy fusion_blind lock and new challenge lock."""
    fusion_blind.check_lock()
    if not lock_path.exists():
        raise FileNotFoundError(f"未找到挑战冻结清单：{lock_path}")
    spec = json.loads(lock_path.read_text(encoding="utf-8"))
    for name, expected in spec["sha256"].items():
        p = Path(name)
        if not p.exists():
            raise FileNotFoundError(f"冻结文件缺失：{name}")
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError(f"挑战冻结后文件发生变化：{name}")


def validate_challenge_session(folder: Path, spec: dict[str, Any]) -> LoadedSession:
    session = load_session(folder)
    m = session.meta
    if (m.get("purpose"), m.get("scene")) != ("挑战盲测", spec["场景"]):
        raise ValueError(f"场次不匹配：期望 (挑战盲测, {spec['场景']})，实际 ({m.get('purpose')}, {m.get('scene')})")
    valid_labels = [t["label"] for t in m["trials"] if t.get("valid", True)]
    if Counter(valid_labels) != Counter(spec["提示顺序"]):
        raise ValueError(
            f"有效片段标签不完整（{spec['场景']}）：期望 {Counter(spec['提示顺序'])}，实际 {Counter(valid_labels)}"
        )
    frames = session.read_all_frames()
    validate_session_integrity(session, num_decoded_frames=len(frames))
    return session


def _run_version_with_timing(
    sessions: list[LoadedSession],
    version: str,
    out_dir: Path,
) -> dict[str, Any]:
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    register_fusion_hl()
    model = get_recognizer(version)
    per_session_summaries: list[dict[str, Any]] = []
    step_times: list[float] = []

    for session in sessions:
        frames = session.read_all_frames()
        validate_session_integrity(session, num_decoded_frames=len(frames))
        cal_start, cal_end = session.get_calibration_slice()
        timestamps = session.timestamps

        model.reset(frames[cal_start:cal_end], [float(t) for t in timestamps[cal_start:cal_end]])
        decisions: list[FrameDecision] = [
            FrameDecision(None, False, False, "空框校准帧") for _ in range(cal_end)
        ]

        sess_t_start = len(step_times)
        for idx in range(cal_end, len(frames)):
            t = float(timestamps[idx])
            t0 = time.perf_counter()
            dec = model.step(frames[idx], t)
            step_times.append(time.perf_counter() - t0)
            dec.debug_mask = None
            dec.debug_overlay = {}
            decisions.append(dec)

        sess_runtime = sum(step_times[sess_t_start:])
        summary = score_session(session, model, decisions, sess_runtime)
        per_session_summaries.append(summary)

        v_dir = out_dir / session.meta["session_id"] / version
        v_dir.mkdir(parents=True, exist_ok=True)
        (v_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        with (v_dir / "frames.jsonl").open("w", encoding="utf-8") as f:
            for j, dec in enumerate(decisions):
                f.write(json.dumps(dec.to_log_dict(j, float(timestamps[j])), ensure_ascii=False) + "\n")

    total_time = sum(step_times)
    median_ms = round(float(np.median(step_times)) * 1000.0, 3) if step_times else 0.0
    p95_ms = round(float(np.percentile(step_times, 95)) * 1000.0, 3) if step_times else 0.0
    fps = round(len(step_times) / total_time, 1) if total_time > 0 else 0.0

    return {
        "version": version,
        "frames": len(step_times),
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "fps": fps,
        "sessions": per_session_summaries,
    }


def _paired_diff(run_base: dict[str, Any], run_cand: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for sb, sc in zip(run_base["sessions"], run_cand["sessions"]):
        wins, losses = [], []
        for tb, tc in zip(sb["trials"], sc["trials"]):
            tag = f"#{tc['trial_idx']}({tc['label_zh']}: {tb['first_hold_gesture'] or '-'}→{tc['first_hold_gesture'] or '-'})"
            if (not tb["passed"]) and tc["passed"]:
                wins.append(tag)
            elif tb["passed"] and (not tc["passed"]):
                losses.append(tag)
        rows.append({"scene": sc["scene"], "wins": wins, "losses": losses})
    return rows


def score_batch(
    session_dirs: list[Path],
    batch_id: str,
    out_root: Path = OUT_ROOT,
    lock_path: Path = LOCK,
) -> Path:
    """Validate all 4 sessions, check locks before & after scoring, and write full Chinese report."""
    check_lock(lock_path)
    manifest = load_manifest(MANIFEST)
    specs = manifest["场次"]
    if len(session_dirs) != len(specs):
        raise ValueError(f"必须凑齐全部 {len(specs)} 场盲测录像才能统一评分，当前仅有 {len(session_dirs)} 场。")

    sessions = [validate_challenge_session(p, spec) for p, spec in zip(session_dirs, specs)]
    out_dir = out_root / batch_id
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs: dict[str, dict[str, Any]] = {}
    for ver in VERSIONS:
        print(f"正在统一回放与评分：{ver} ...", flush=True)
        all_runs[ver] = _run_version_with_timing(sessions, ver, out_dir)

    # Post-scoring lock verification
    check_lock(lock_path)

    # Aggregate statistics & paired metrics
    totals: dict[str, dict[str, int]] = {}
    for ver, run in all_runs.items():
        pos_ok = pos_n = neg_ft = neg_n = prep_ft = ret_ft = 0
        for s in run["sessions"]:
            m = s["metrics"]
            pos_ok += m["target_correct"]
            pos_n += m["target_total"]
            neg_ft += m["negative_false_triggers"]
            neg_n += m["negative_total"]
            prep_ft += m["prep_false_triggers"]
            ret_ft += m["retract_false_triggers"]
        totals[ver] = {
            "pos_ok": pos_ok,
            "pos_n": pos_n,
            "neg_ft": neg_ft,
            "neg_n": neg_n,
            "passed": pos_ok + (neg_n - neg_ft),
            "total": pos_n + neg_n,
            "prep_ft": prep_ft,
            "ret_ft": ret_ft,
        }

    # Shared-correct hold latency between FUSION_HL and MP_S
    lat_hl, lat_mp = [], []
    for sh, sm in zip(all_runs["FUSION_HL"]["sessions"], all_runs["MP_S"]["sessions"]):
        for th, tm in zip(sh["trials"], sm["trials"]):
            if th["is_target"] and th["passed"] and tm["passed"]:
                if th["latency_s"] is not None and tm["latency_s"] is not None:
                    lat_hl.append(th["latency_s"])
                    lat_mp.append(tm["latency_s"])

    p_hl = totals["FUSION_HL"]["passed"]
    p_mp = totals["MP_S"]["passed"]
    p_old = totals["FUSION"]["passed"]
    if p_hl > p_mp:
        main_verdict = f"**FUSION_HL 超过 MP_S**（综合通过 {p_hl}/{totals['FUSION_HL']['total']} vs {p_mp}/{totals['MP_S']['total']}，领先 +{p_hl - p_mp} 段）。"
    elif p_hl == p_mp:
        main_verdict = f"**FUSION_HL 与 MP_S 打平**（综合通过均为 {p_hl}/{totals['FUSION_HL']['total']}；按约定同分记平局，速度不破平）。"
    else:
        main_verdict = f"**FUSION_HL 未超过 MP_S**（综合通过 {p_hl}/{totals['FUSION_HL']['total']} vs {p_mp}/{totals['MP_S']['total']}，落后 {p_hl - p_mp} 段）。"

    delta_old = p_hl - p_old
    old_verdict = (
        f"相对旧融合 FUSION（{p_old}/{totals['FUSION']['total']}），FUSION_HL 变化 **{delta_old:+d} 段**。"
    )

    lines = [
        f"# 融合决策启发式学习全新挑战盲测报告（批次 `{batch_id}`）",
        "",
        f"杨林 ｜ {datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 本地 CPU 全自动同口径盲测",
        "",
        f"> {main_verdict}",
        f"> {old_verdict}",
        "",
        "## 1. 五方案总览（全部 4 场合计 48 段：24 正例 + 24 负例）",
        "",
        "| 版本 | 正例首次认对 | 负例误触发 | 综合通过 | 准备 / 收手触发 | 中位耗时 (ms) | P95 耗时 (ms) | 离线吞吐 (FPS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ver in VERSIONS:
        t = totals[ver]
        r = all_runs[ver]
        lines.append(
            f"| {ver} | {t['pos_ok']}/{t['pos_n']} | {t['neg_ft']}/{t['neg_n']} | "
            f"{t['passed']}/{t['total']} ({t['passed']/t['total']:.1%}) | "
            f"{t['prep_ft']} / {t['ret_ft']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['fps']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. 分场次明细（每场 6 正例 + 6 负例）",
            "",
            "| 场次 | FUSION_HL (正/负误/通) | MP_S (正/负误/通) | FUSION (正/负误/通) | B (正/负误/通) | CNN (正/负误/通) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, spec in enumerate(specs):
        cols = [spec["场景"]]
        for ver in VERSIONS:
            m = all_runs[ver]["sessions"][idx]["metrics"]
            p = m["target_correct"] + (m["negative_total"] - m["negative_false_triggers"])
            cols.append(f"{m['target_correct']}/6 · {m['negative_false_triggers']}/6 · **{p}/12**")
        lines.append("| " + " | ".join(cols) + " |")

    lines.extend(["", "## 3. 配对胜负明细：FUSION_HL vs MP_S", ""])
    for row in _paired_diff(all_runs["MP_S"], all_runs["FUSION_HL"]):
        w_s = ", ".join(row["wins"]) or "无"
        l_s = ", ".join(row["losses"]) or "无"
        lines.append(f"- **{row['scene']}**：FUSION_HL 胜出（{len(row['wins'])}）：{w_s} ｜ MP_S 胜出（{len(row['losses'])}）：{l_s}")

    lines.extend(["", "## 4. 相对旧融合的新增与丢失：FUSION_HL vs FUSION", ""])
    for row in _paired_diff(all_runs["FUSION"], all_runs["FUSION_HL"]):
        w_s = ", ".join(row["wins"]) or "无"
        l_s = ", ".join(row["losses"]) or "无"
        lines.append(f"- **{row['scene']}**：新增通过（{len(row['wins'])}）：{w_s} ｜ 丢失通过（{len(row['losses'])}）：{l_s}")

    med_hl = f"{statistics.median(lat_hl):.3f}s" if lat_hl else "N/A"
    med_mp = f"{statistics.median(lat_mp):.3f}s" if lat_mp else "N/A"
    lines.extend(
        [
            "",
            "## 5. 共同正确片段等待时间与局限说明",
            "",
            f"- 双方共同首次认对的目标手势共 **{len(lat_hl)}** 段：保持起点到确认的中位等待时间 `FUSION_HL = {med_hl}`，`MP_S = {med_mp}`（注意：准备期 4 秒连续运行，识别器可在准备期提前累积 0.35s 稳定时间，因此 0.000s 不能等同于端到端零延迟）。",
            "- 本次盲测为单人、单手、固定取景框、4 场共 48 段的小样本实测，结论仅适用于本批次条件，不外推至跨人或开放场景。",
            f"- 可复查产物：`eval_outputs/challenge/{batch_id}/`（含各版本逐帧日志 `frames.jsonl`、逐段汇总 `summary.json` 及本报告）。",
        ]
    )

    report_path = out_dir / "挑战盲测报告.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary_all.json").write_text(
        json.dumps({"batch_id": batch_id, "totals": totals, "runs": all_runs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + "\n".join(lines))
    print(f"\n报告已保存至：{report_path.resolve()}")
    return report_path


def _find_or_create_batch(batch_id: str | None) -> tuple[str, Path, dict[str, Any]]:
    REC_ROOT.mkdir(parents=True, exist_ok=True)
    if batch_id is None:
        # Look for most recent incomplete batch to support seamless resume
        candidates = sorted(
            [p for p in REC_ROOT.iterdir() if p.is_dir() and (p / "batch_state.json").exists()],
            reverse=True,
        )
        for cand in candidates:
            st = json.loads((cand / "batch_state.json").read_text(encoding="utf-8"))
            if not st.get("scored", False) and len(st.get("sessions", {})) < 4:
                return cand.name, cand, st
        batch_id = datetime.now().strftime("batch_%Y%m%d_%H%M%S")

    bdir = REC_ROOT / batch_id
    bdir.mkdir(parents=True, exist_ok=True)
    state_path = bdir / "batch_state.json"
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        st = {"author": "杨林", "batch_id": batch_id, "created_at": datetime.now().isoformat(timespec="seconds"), "sessions": {}, "scored": False}
        state_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    return batch_id, bdir, st


def _wait_session_ready_gui(
    idx: int,
    total: int,
    spec: dict[str, Any],
    done_count: int,
    batch_id: str,
) -> bool:
    """Pure OpenCV between-session ready card (no terminal stdin needed)."""
    win = "Challenge Blind Test - Session Launcher"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 920, 420)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    canvas = np.full((420, 920, 3), (24, 26, 34), dtype=np.uint8)
    cv2.rectangle(canvas, (18, 18), (902, 402), (90, 170, 255), 2)
    scene = spec["场景"]
    ctrl = spec["控制变量"]
    # Wrap long control text cleanly
    ctrl_l1 = ctrl[:38]
    ctrl_l2 = ctrl[38:]
    texts = [
        (f"融合决策全新挑战盲测（批次：{batch_id}）", (36, 36), 22, (200, 225, 255)),
        (f"准备录制 第 {idx + 1}/{total} 场：【{scene}】（已完成 {done_count}/{total} 场）", (36, 84), 28, (80, 235, 130)),
        (f"场景要求：{ctrl_l1}", (36, 142), 19, (245, 245, 245)),
    ]
    if ctrl_l2:
        texts.append((f"　　　　　{ctrl_l2}", (36, 172), 19, (245, 245, 245)))
    texts.extend(
        [
            ("手势说明：布张开五指｜剪刀伸食指中指｜随手自然半握｜拿杯时杯子入框", (36, 222), 17, (210, 220, 235)),
            ("流程提示：准备 4s / 保持 2s / 收手 1s，全程不显示预测；做错或出框按 R 补拍", (36, 256), 17, (210, 220, 235)),
            ("按 空格 或 回车 -> 开启本场摄像头预览", (36, 316), 22, (60, 220, 255)),
            ("按 Q / ESC -> 暂停并保存当前进度（下次运行自动续录）", (36, 356), 18, (160, 170, 190)),
        ]
    )
    canvas = draw_cn_texts(canvas, texts)

    try:
        while True:
            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord(" "), 13, 10):
                return True
            if key in (ord("q"), 27):
                return False
            # Handle window X button close
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return False
    finally:
        cv2.destroyWindow(win)


def run_interactive(batch_id: str | None = None, cam_index: int = 0, use_gui: bool = False) -> None:
    os.chdir(Path(__file__).resolve().parent)
    check_lock()
    manifest = load_manifest(MANIFEST)
    validate_manifest_spec(manifest)
    specs = manifest["场次"]

    bid, bdir, state = _find_or_create_batch(batch_id)
    state_path = bdir / "batch_state.json"
    done_map: dict[str, str] = state.get("sessions", {})

    print(f"\n=== 融合决策全新挑战盲测（批次：{bid}）===", flush=True)
    print("规则：4 场共 48 次（准备 4s / 保持 2s / 收手 1s），全程不显示预测，无录音。", flush=True)
    print("姿势：布张开五指，剪刀伸食指与中指，随手自然半握，拿杯时杯子入框。", flush=True)
    print("操作：框内清空后按 空格 开始；做错或出框按 R 作废并末尾补拍；场间可按 Q 暂停退出，下次运行自动续录。\n", flush=True)

    for i, spec in enumerate(specs):
        key = str(i)
        scene = spec["场景"]
        if key in done_map:
            rec_path = Path(done_map[key])
            if rec_path.exists():
                validate_challenge_session(rec_path, spec)
                print(f"  [已完成] 第 {i + 1}/4 场 · {scene} -> {rec_path}", flush=True)
                continue
            else:
                del done_map[key]

        print(f"\n>>> 准备录制 第 {i + 1}/4 场：【{scene}】", flush=True)
        print(f"    控制变量：{spec['控制变量']}", flush=True)
        if use_gui:
            proceed = _wait_session_ready_gui(i, len(specs), spec, len(done_map), bid)
            if not proceed:
                print(f"已保存当前进度（已完成 {len(done_map)}/4 场）。下次运行 challenge_blind.py 将自动续录。", flush=True)
                return
        else:
            ans = input("    准备好后按 回车 开启预览（输入 q 暂停并保存进度）> ").strip().lower()
            if ans == "q":
                print(f"已保存当前进度（已完成 {len(done_map)}/4 场）。下次运行 challenge_blind.py 将自动续录。", flush=True)
                return

        folder = run_capture(MANIFEST, i + 1, bdir, cam_index=cam_index)
        if folder is None:
            print(f"第 {i + 1} 场未完成，已保留前 {len(done_map)} 场进度。下次运行可继续。", flush=True)
            return

        print(f"正在校验第 {i + 1} 场数据完整性：{folder}", flush=True)
        validate_challenge_session(folder, spec)
        done_map[key] = str(folder.as_posix())
        state["sessions"] = done_map
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"第 {i + 1}/4 场【{scene}】校验通过并已存档！", flush=True)

    print("\n全部 4 场盲测录像均已采集并校验通过，开始统一离线评分...", flush=True)
    ordered_dirs = [Path(done_map[str(i)]) for i in range(len(specs))]
    score_batch(ordered_dirs, bid)
    state["scored"] = True
    state["scored_at"] = datetime.now().isoformat(timespec="seconds")
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="融合决策全新挑战盲测（支持冻结、中断续录与自动评分）")
    parser.add_argument("--freeze", action="store_true", help="生成并写入挑战盲测冻结清单")
    parser.add_argument("--check-lock", action="store_true", help="校验旧冻结清单与挑战冻结清单")
    parser.add_argument("--batch", type=str, default=None, help="指定或恢复批次 ID")
    parser.add_argument("--score-only", type=Path, nargs=4, default=None, metavar=("S1", "S2", "S3", "S4"), help="仅对已完成的 4 场录像执行统一评分")
    parser.add_argument("--cam", type=int, default=0, help="摄像头索引（默认 0）")
    parser.add_argument("--gui", action="store_true", help="纯图形窗口模式（场间无需终端输入，全程在 OpenCV 窗口操作）")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    if args.freeze:
        spec = write_challenge_lock()
        print(f"已生成挑战冻结清单：{LOCK}（共锁定 {len(spec['sha256'])} 项文件）")
        return
    if args.check_lock:
        check_lock()
        print("旧冻结清单与挑战冻结清单均校验通过！")
        return
    if args.score_only is not None:
        bid = args.batch or args.score_only[0].parent.name
        score_batch(list(args.score_only), bid)
        return

    run_interactive(batch_id=args.batch, cam_index=args.cam, use_gui=args.gui)


if __name__ == "__main__":
    main()
