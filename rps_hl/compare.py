"""Compare two recognizer versions (A vs B) across one or more sessions.

Computes:
- Aggregated target correct count & negative false triggers
- Median confirmation latency strictly over trials where BOTH A and B are correct
- Per-session fixed / regressed / persistent-failure trial breakdown
- Exact Pareto acceptance verdict from 研究方案.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from .evaluate import DEFAULT_EVAL_ROOT, evaluate_and_save


def compare_summaries(
    summaries_a: list[dict[str, Any]],
    summaries_b: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(summaries_a) != len(summaries_b):
        raise ValueError("版本 A 与版本 B 的场次数量不一致。")

    ver_a = summaries_a[0]["recognizer_version"]
    ver_b = summaries_b[0]["recognizer_version"]

    agg_a = {"target_correct": 0, "target_total": 0, "neg_ft": 0, "neg_total": 0, "prep_ft": 0, "retract_ft": 0}
    agg_b = {"target_correct": 0, "target_total": 0, "neg_ft": 0, "neg_total": 0, "prep_ft": 0, "retract_ft": 0}

    shared_lat_a: list[float] = []
    shared_lat_b: list[float] = []
    per_session: list[dict[str, Any]] = []

    for sa, sb in zip(summaries_a, summaries_b):
        if sa["session_id"] != sb["session_id"]:
            raise ValueError(f"场次不匹配：{sa['session_id']} vs {sb['session_id']}")

        ma, mb = sa["metrics"], sb["metrics"]
        agg_a["target_correct"] += ma["target_correct"]
        agg_a["target_total"] += ma["target_total"]
        agg_a["neg_ft"] += ma["negative_false_triggers"]
        agg_a["neg_total"] += ma["negative_total"]
        agg_a["prep_ft"] += ma["prep_false_triggers"]
        agg_a["retract_ft"] += ma["retract_false_triggers"]

        agg_b["target_correct"] += mb["target_correct"]
        agg_b["target_total"] += mb["target_total"]
        agg_b["neg_ft"] += mb["negative_false_triggers"]
        agg_b["neg_total"] += mb["negative_total"]
        agg_b["prep_ft"] += mb["prep_false_triggers"]
        agg_b["retract_ft"] += mb["retract_false_triggers"]

        fixed: list[dict[str, Any]] = []
        regressed: list[dict[str, Any]] = []
        both_failed: list[dict[str, Any]] = []
        disagreements: list[dict[str, Any]] = []

        for ta, tb in zip(sa["trials"], sb["trials"]):
            assert ta["trial_idx"] == tb["trial_idx"]
            if ta["is_target"] and ta["passed"] and tb["passed"]:
                if ta["latency_s"] is not None and tb["latency_s"] is not None:
                    shared_lat_a.append(ta["latency_s"])
                    shared_lat_b.append(tb["latency_s"])

            item = {
                "trial_idx": ta["trial_idx"],
                "label": ta["label"],
                "label_zh": ta["label_zh"],
                "a_outcome": ta["outcome"],
                "a_pred": ta["first_hold_gesture"],
                "b_outcome": tb["outcome"],
                "b_pred": tb["first_hold_gesture"],
            }
            if (not ta["passed"]) and tb["passed"]:
                fixed.append(item)
            elif ta["passed"] and (not tb["passed"]):
                regressed.append(item)
            elif (not ta["passed"]) and (not tb["passed"]):
                both_failed.append(item)

            if ta["first_hold_gesture"] != tb["first_hold_gesture"] or ta["passed"] != tb["passed"]:
                disagreements.append(item)

        per_session.append(
            {
                "session_id": sa["session_id"],
                "purpose": sa["purpose"],
                "scene": sa["scene"],
                "fixed": fixed,
                "regressed": regressed,
                "both_failed": both_failed,
                "disagreements": disagreements,
            }
        )

    # Pareto acceptance rule per 研究方案.md:
    # "正例正确次数增加且负例误触发不增加，或误触发减少且正确次数不降，才替换当前版本。持平优先保留简单版。"
    dc = agg_b["target_correct"] - agg_a["target_correct"]
    df = agg_b["neg_ft"] - agg_a["neg_ft"]
    if (dc > 0 and df <= 0) or (df < 0 and dc >= 0):
        verdict = f"REPLACE_WITH_{ver_b}"
        verdict_zh = f"采纳 {ver_b}（严格改进：正例 {dc:+d}，负例误触发 {df:+d}）"
    elif dc == 0 and df == 0:
        verdict = f"KEEP_{ver_a}_TIE"
        verdict_zh = f"持平，优先保留更简单版本 {ver_a}"
    else:
        verdict = f"KEEP_{ver_a}_TRADEOFF_OR_WORSE"
        verdict_zh = f"不替换（保留 {ver_a}；存在权衡或退化：正例 {dc:+d}，负例误触发 {df:+d}）"

    return {
        "version_a": ver_a,
        "version_b": ver_b,
        "aggregate_a": agg_a,
        "aggregate_b": agg_b,
        "shared_correct_count": len(shared_lat_a),
        "shared_median_latency_a_s": round(statistics.median(shared_lat_a), 4) if shared_lat_a else None,
        "shared_median_latency_b_s": round(statistics.median(shared_lat_b), 4) if shared_lat_b else None,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "per_session": per_session,
    }


def format_comparison_markdown(report: dict[str, Any]) -> str:
    va, vb = report["version_a"], report["version_b"]
    aa, ab = report["aggregate_a"], report["aggregate_b"]
    la = f"{report['shared_median_latency_a_s']:.3f}s" if report["shared_median_latency_a_s"] is not None else "N/A"
    lb = f"{report['shared_median_latency_b_s']:.3f}s" if report["shared_median_latency_b_s"] is not None else "N/A"

    lines = [
        f"## 对比计分表：{va} vs {vb}",
        "",
        f"| 看什么 | 版本 {va} | 版本 {vb} |",
        "|---|---|---|",
        f"| 目标手势首次认对次数（满分 {aa['target_total']} 次） | {aa['target_correct']} | {ab['target_correct']} |",
        f"| 非目标片段误触发次数（共 {aa['neg_total']} 段） | {aa['neg_ft']} | {ab['neg_ft']} |",
        f"| 保持到正确确认中位延迟（双方均对共 {report['shared_correct_count']} 段） | {la} | {lb} |",
        f"| 准备/收手切换期误触发（单列） | 准备 {aa['prep_ft']} / 收手 {aa['retract_ft']} | 准备 {ab['prep_ft']} / 收手 {ab['retract_ft']} |",
        "",
        f"**判定结论**：{report['verdict_zh']}",
        "",
    ]
    for s in report["per_session"]:
        fix_s = ", ".join(f"#{x['trial_idx']}({x['label_zh']})" for x in s["fixed"]) or "无"
        reg_s = ", ".join(f"#{x['trial_idx']}({x['label_zh']})" for x in s["regressed"]) or "无"
        fail_s = ", ".join(f"#{x['trial_idx']}({x['label_zh']})" for x in s["both_failed"]) or "无"
        lines.extend(
            [
                f"### {s['purpose']} · {s['scene']} (`{s['session_id']}`)",
                f"- **修好**（{len(s['fixed'])}）：{fix_s}",
                f"- **退化**（{len(s['regressed'])}）：{reg_s}",
                f"- **持续失败**（{len(s['both_failed'])}）：{fail_s}",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="对比两个识别器版本在指定场次上的表现")
    parser.add_argument("sessions", nargs="+", type=Path, help="场次目录列表")
    parser.add_argument("--a", default="A", help="基准版本（默认 A）")
    parser.add_argument("--b", default="B", help="候选版本（默认 B）")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--json-out", type=Path, default=None, help="可选：保存 JSON 对比报告")
    args = parser.parse_args()

    sums_a = [evaluate_and_save(s, args.a, args.eval_root) for s in args.sessions]
    sums_b = [evaluate_and_save(s, args.b, args.eval_root) for s in args.sessions]
    report = compare_summaries(sums_a, sums_b)
    print(format_comparison_markdown(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
