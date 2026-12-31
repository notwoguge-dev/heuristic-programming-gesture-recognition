"""融合决策启发式学习离线迭代脚本（最多 3 轮对照与跨场次检验）。作者 杨林。"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

from fusion_hl_offline import CACHE_DIR, HISTORICAL_SESSIONS
from rps_hl.evaluate import score_session
from rps_hl.recognizers.fusion import combine as old_combine
from rps_hl.types import FrameDecision
from rps_hl.video_io import load_session


STABLE_S = 0.35
MAX_GAP_S = 0.20


def combine_r0(hl_raw: str | None, hm: dict[str, Any], cnn: dict[str, Any], bg: dict[str, Any]) -> str | None:
    """R0: 旧版 FUSION (complement) 基线。"""
    return old_combine(hl_raw, hm, cnn["label"], cnn["score"], policy="complement")


def combine_r1(hl_raw: str | None, hm: dict[str, Any], cnn: dict[str, Any], bg: dict[str, Any]) -> str | None:
    """R1: 改进 rock 补判——用 P(rock)-P(cup) 裕度 + 连续单段拳面横截面替代单一 0.70 硬阈值。"""
    label = cnn["label"]
    score = cnn["score"]
    probs = cnn["probs"]

    if label in ("cup", "empty"):
        return None

    if label == "rock":
        p_rock = probs["rock"]
        p_cup = probs["cup"]
        rock_cup_margin = p_rock - p_cup
        if hl_raw == "rock":
            if p_rock >= 0.45 and rock_cup_margin >= 0.25:
                return "rock"
            return None
        if hl_raw is None:
            s1 = hm.get("sections", []).count(1)
            sol = hm.get("solidity", 0.0)
            asp = hm.get("aspect", 0.0)
            defs = hm.get("defect_count", 0)
            # 原高置信度补判（保留）
            if p_rock >= 0.70 and s1 >= 6 and sol >= 0.70 and 0.55 <= asp <= 1.20:
                return "rock"
            # 光照退化下 HL 实心度略低于 0.80：要求连续 7/8 排单段拳面 + 明确压过拿杯
            if (
                p_rock >= 0.45
                and rock_cup_margin >= 0.25
                and s1 >= 7
                and sol >= 0.68
                and 0.55 <= asp <= 1.20
                and defs <= 2
            ):
                return "rock"
        return None

    if hl_raw == label:
        return hl_raw

    if (
        hl_raw == "paper"
        and label == "relaxed"
        and score < 0.75
        and hm.get("defect_count", 0) >= 3
    ):
        return "paper"
    return None


def combine_r2(hl_raw: str | None, hm: dict[str, Any], cnn: dict[str, Any], bg: dict[str, Any]) -> str | None:
    """R2: 在 R1 基础上新增剪刀互补路径——HL 清晰深 V 指缝 + CNN 次优支持剪刀且无冲突。"""
    base = combine_r1(hl_raw, hm, cnn, bg)
    if base is not None:
        return base

    label = cnn["label"]
    probs = cnn["probs"]
    if hl_raw == "scissors" and label == "relaxed":
        s2 = hm.get("sections", []).count(2)
        pdr = hm.get("peak_depth_ratio", 0.0)
        defs = hm.get("defect_count", 0)
        p_scis = probs["scissors"]
        p_rel = probs["relaxed"]
        other_max = max(probs["rock"], probs["paper"], probs["cup"])
        if (
            s2 >= 5
            and pdr >= 0.30
            and defs <= 2
            and p_scis >= 0.14
            and p_scis > other_max
            and p_rel < 0.80
            and probs["rock"] < 0.15
            and probs["cup"] < 0.15
        ):
            return "scissors"
    return None


def combine_r3(hl_raw: str | None, hm: dict[str, Any], cnn: dict[str, Any], bg: dict[str, Any]) -> str | None:
    """R3: 在 R2 基础上增强张掌（布）几何互补——4+ 指缝与 5+ 多指横截面 + CNN 保留非零张掌概率且未压倒性判放松。"""
    base = combine_r2(hl_raw, hm, cnn, bg)
    if base is not None:
        return base

    label = cnn["label"]
    probs = cnn["probs"]
    if hl_raw == "paper" and label == "relaxed":
        sections = hm.get("sections", [])
        s3 = sum(1 for n in sections if n >= 3)
        defs = hm.get("defect_count", 0)
        pdr = hm.get("peak_depth_ratio", 0.0)
        if (
            defs >= 4
            and s3 >= 5
            and pdr >= 0.28
            and probs["paper"] >= 0.08
            and probs["relaxed"] < 0.90
            and probs["cup"] < 0.10
            and probs["rock"] < 0.10
        ):
            return "paper"
    return None


def combine_r3_drift(hl_raw: str | None, hm: dict[str, Any], cnn: dict[str, Any], bg: dict[str, Any]) -> str | None:
    """R3 消融对照：额外要求当前帧相对校准背景存在光照/色度漂移（border_diff >= 20 或 fg_cr_retention < 0.85）。"""
    base = combine_r2(hl_raw, hm, cnn, bg)
    if base is not None:
        return base
    drift = (bg.get("border_diff", 0.0) >= 20.0) or (bg.get("fg_cr_retention", 1.0) < 0.85)
    if not drift:
        return None
    return combine_r3(hl_raw, hm, cnn, bg)


class _CacheDummyRec:
    def __init__(self, version: str, description: str) -> None:
        self.version = version
        self.description = description


def replay_cache_policy(
    version: str,
    description: str,
    combine_fn: Callable[[str | None, dict[str, Any], dict[str, Any], dict[str, Any]], str | None],
) -> dict[str, Any]:
    """Evaluate a fusion policy across all 6 cached sessions using exact unified 0.35s confirmation."""
    t0 = time.perf_counter()
    per_session: list[dict[str, Any]] = []
    by_group: dict[str, dict[str, int]] = {}

    for group, key, sdir in HISTORICAL_SESSIONS:
        session = load_session(sdir)
        cdata = json.loads((CACHE_DIR / f"{key}.json").read_text(encoding="utf-8"))
        decisions: list[FrameDecision] = []

        last_t: float | None = None
        since_t: float | None = None
        candidate: str | None = None

        for rec in cdata["frames"]:
            if rec.get("is_calib"):
                decisions.append(FrameDecision(None, False, False, "空框校准帧"))
                continue
            rel_t = float(rec["rel_t"])
            hl = rec["hl"]
            cnn = rec["cnn"]
            bg = rec["bg_stats"]
            g = combine_fn(hl["raw"], hl, cnn, bg)
            if (
                last_t is None
                or not (0.0 <= rel_t - last_t <= MAX_GAP_S)
                or g is None
                or g != candidate
            ):
                since_t, candidate = rel_t, g
            last_t = rel_t
            dur = rel_t - since_t
            confirmed = g is not None and dur >= STABLE_S
            decisions.append(
                FrameDecision(
                    gesture=g if confirmed else None,
                    confirmed=confirmed,
                    has_hand=bool(hl["has_hand"]),
                    raw_gesture=g,
                    reason=f"HL {hl['raw'] or '-'} / CNN {cnn['label']} {cnn['score']:.2f}",
                    metrics={"hl": hl["raw"], "cnn": cnn["label"], "score": cnn["score"], "stable_s": round(dur, 4)},
                )
            )

        summary = score_session(session, _CacheDummyRec(version, description), decisions, 0.001)
        summary["group"] = group
        summary["key"] = key
        per_session.append(summary)

        gstat = by_group.setdefault(group, {"pos_ok": 0, "pos_n": 0, "neg_ft": 0, "neg_n": 0, "prep": 0, "ret": 0})
        m = summary["metrics"]
        gstat["pos_ok"] += m["target_correct"]
        gstat["pos_n"] += m["target_total"]
        gstat["neg_ft"] += m["negative_false_triggers"]
        gstat["neg_n"] += m["negative_total"]
        gstat["prep"] += m["prep_false_triggers"]
        gstat["ret"] += m["retract_false_triggers"]

    elapsed = time.perf_counter() - t0
    tot_pos_ok = sum(v["pos_ok"] for v in by_group.values())
    tot_pos_n = sum(v["pos_n"] for v in by_group.values())
    tot_neg_ft = sum(v["neg_ft"] for v in by_group.values())
    tot_neg_n = sum(v["neg_n"] for v in by_group.values())
    tot_prep = sum(v["prep"] for v in by_group.values())
    tot_ret = sum(v["ret"] for v in by_group.values())
    tot_pass = tot_pos_ok + (tot_neg_n - tot_neg_ft)
    tot_all = tot_pos_n + tot_neg_n

    return {
        "version": version,
        "description": description,
        "cache_eval_s": round(elapsed, 4),
        "totals": {
            "pos_ok": tot_pos_ok,
            "pos_n": tot_pos_n,
            "neg_ft": tot_neg_ft,
            "neg_n": tot_neg_n,
            "passed": tot_pass,
            "total": tot_all,
            "prep_ft": tot_prep,
            "retract_ft": tot_ret,
        },
        "by_group": by_group,
        "sessions": per_session,
    }


def diff_runs(prev: dict[str, Any], curr: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    fixed, regressed, still_bad = [], [], []
    for sp, sc in zip(prev["sessions"], curr["sessions"]):
        key = sc["key"]
        for tp, tc in zip(sp["trials"], sc["trials"]):
            tag = f"{key}#{tc['trial_idx']}({tc['label_zh']})"
            if not tp["passed"] and tc["passed"]:
                fixed.append(tag)
            elif tp["passed"] and not tc["passed"]:
                regressed.append(tag)
            elif not tp["passed"] and not tc["passed"]:
                still_bad.append(tag)
    return fixed, regressed, still_bad


def main() -> None:
    candidates = [
        ("R0_FUSION", "旧版 FUSION 基线", combine_r0),
        ("R1_ROCK", "第 1 轮：rock 拳杯概率差裕度 + 连续单段拳面补判", combine_r1),
        ("R2_SCISSORS", "第 2 轮：新增 scissors 清晰深 V 指缝 + CNN 次优一致性互补", combine_r2),
        ("R3_PAPER", "第 3 轮：新增 paper 强多指展开（4+ 指缝、5+ 多指排）+ CNN 非零张掌支持", combine_r3),
        ("R3_DRIFT_ABL", "第 3 轮消融：额外要求相对校准背景出现光照/色度漂移", combine_r3_drift),
    ]

    runs = [replay_cache_policy(v, d, fn) for v, d, fn in candidates]
    base = runs[0]

    print("=== 融合决策离线迭代对比（全部 6 场共 72 段：36 正例 + 36 负例）===")
    for i, r in enumerate(runs):
        t = r["totals"]
        g = r["by_group"]
        fixed, reg, bad = diff_runs(runs[i - 1] if i > 0 else base, r)
        print(
            f"\n[{r['version']}] {r['description']}\n"
            f"  合计: 正例 {t['pos_ok']}/{t['pos_n']} | 负例误触 {t['neg_ft']}/{t['neg_n']} | "
            f"综合通过 {t['passed']}/{t['total']} ({t['passed']/t['total']:.1%}) | "
            f"准备/收手 {t['prep_ft']}/{t['retract_ft']} | 耗时 {r['cache_eval_s']}s\n"
            f"  分组: dev={g['dev']['pos_ok']}/{g['dev']['pos_n']}(ft {g['dev']['neg_ft']})  "
            f"reveal={g['reveal']['pos_ok']}/{g['reveal']['pos_n']}(ft {g['reveal']['neg_ft']})  "
            f"fusion_blind={g['fusion_blind']['pos_ok']}/{g['fusion_blind']['pos_n']}(ft {g['fusion_blind']['neg_ft']})"
        )
        if i > 0:
            print(f"  相对上一轮: 修好={fixed or '无'} | 退化={reg or '无'} | 仍失败={bad or '无'}")

    # Leave-one-session-out verification table (R0 vs R3 per held-out session)
    print("\n=== 按场次留出对照（每个单场独立检视 R0 -> R3 变化）===")
    r0, r3 = runs[0], runs[3]
    for s0, s3 in zip(r0["sessions"], r3["sessions"]):
        m0, m3 = s0["metrics"], s3["metrics"]
        p0 = m0["target_correct"] + (m0["negative_total"] - m0["negative_false_triggers"])
        p3 = m3["target_correct"] + (m3["negative_total"] - m3["negative_false_triggers"])
        print(
            f"  {s3['key']:<16s} | R0: pos {m0['target_correct']}/6 ft {m0['negative_false_triggers']}/6 ({p0}/12) -> "
            f"R3: pos {m3['target_correct']}/6 ft {m3['negative_false_triggers']}/6 ({p3}/12) | delta={p3-p0:+d}"
        )

    # Margin / near-miss safety check on ALL 36 negative trials for R3 (how many frames even fired raw_gesture != None?)
    print("\n=== R3 在全部 36 个负例上的安全余量检查（保持期单帧触发统计）===")
    for group, key, sdir in HISTORICAL_SESSIONS:
        s = load_session(sdir)
        cdata = json.loads((CACHE_DIR / f"{key}.json").read_text(encoding="utf-8"))
        for tr in s.meta["trials"]:
            if not tr.get("valid", True) or tr["label"] in ("rock", "scissors", "paper"):
                continue
            h_f, r_f = tr["hold_start_frame"], tr["retract_start_frame"]
            sub = cdata["frames"][h_f:r_f]
            hits = [combine_r3(x["hl"]["raw"], x["hl"], x["cnn"], x["bg_stats"]) for x in sub]
            fired = [h for h in hits if h is not None]
            if fired:
                print(f"  [NEAR-MISS] {key} #{tr['trial_idx']:02d} {tr['label']}: {len(fired)}/{len(sub)} frames raw-fired -> {set(fired)}")

    out_path = Path("eval_outputs/challenge/hl_iterations.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n迭代记录已保存到 {out_path}")


if __name__ == "__main__":
    main()
