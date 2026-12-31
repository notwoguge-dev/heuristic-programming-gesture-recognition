"""离线盘点、双分支特征缓存构建与失败分歧诊断工具。作者 杨林。"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch

from rps_hl.evaluate import evaluate_and_save
from rps_hl.recognizers.tiny_cnn import TinyCNN, features as cnn_features
from rps_hl.recognizers.version_b import VersionB2Recognizer
from rps_hl.types import ALL_LABELS, LABEL_ZH, TARGET_LABELS
from rps_hl.video_io import (
    get_trial_frame_bounds,
    load_session,
    validate_session_integrity,
)

CACHE_DIR = Path("eval_outputs/challenge/cache")
BASELINE_DIR = Path("eval_outputs/challenge/offline_baseline")

HISTORICAL_SESSIONS: list[tuple[str, str, Path]] = [
    ("dev", "dev_s1_日常", Path("recordings/s1_开发_日常_20261231_170053")),
    ("dev", "dev_s2_换距离", Path("recordings/s2_开发_换距离_20261231_170220")),
    ("reveal", "rev_s3_日常重拍", Path("recordings/s3_揭晓_日常重拍_20261231_171101")),
    ("reveal", "rev_s4_换光线", Path("recordings/s4_揭晓_换光线_20261231_171251")),
    ("fusion_blind", "fb_s1_日常重拍", Path("recordings/fusion_blind/s1_融合盲测_日常重拍_20261231_173537")),
    ("fusion_blind", "fb_s2_换光线", Path("recordings/fusion_blind/s2_融合盲测_换光线_20261231_173737")),
]


def compute_bg_quality_stats(
    roi_bgr: np.ndarray,
    bg_bgr_f32: np.ndarray,
    diff_thresh: float = 28.0,
) -> dict[str, float]:
    """Compute online-observable lighting & segmentation quality signals vs calibration bg."""
    blurred = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
    bg_u8 = bg_bgr_f32.astype(np.uint8)
    diff_max = cv2.absdiff(blurred, bg_u8).max(axis=2)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    bg_ycrcb = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]

    # Border ring (10px) detects ambient lighting drift independent of centered hand
    h, w = diff_max.shape
    ring = np.zeros((h, w), dtype=bool)
    ring[:10, :] = True
    ring[-10:, :] = True
    ring[:, :10] = True
    ring[:, -10:] = True

    diff_mask = diff_max > diff_thresh
    cr_mask = diff_mask & (cr >= 136)
    diff_ratio = float(diff_mask.mean())
    cr_ratio = float(cr_mask.mean())
    fg_cr_retention = float(cr_ratio / diff_ratio) if diff_ratio > 1e-4 else 0.0

    # Mean Cr on changed pixels (diagnoses cool/dim light pushing skin Cr below 136)
    fg_cr_mean = float(cr[diff_mask].mean()) if diff_mask.any() else 0.0
    luma_shift = float(ycrcb[:, :, 0].mean() - bg_ycrcb[:, :, 0].mean())
    border_diff = float(diff_max[ring].mean())

    return {
        "diff_only_ratio": round(diff_ratio, 4),
        "cr_fg_ratio": round(cr_ratio, 4),
        "fg_cr_retention": round(fg_cr_retention, 4),
        "fg_cr_mean": round(fg_cr_mean, 2),
        "luma_shift": round(luma_shift, 2),
        "border_diff": round(border_diff, 2),
    }


def build_session_cache(group: str, key: str, session_dir: Path, force: bool = False) -> Path:
    """Build label-free per-frame feature cache for HL + frozen CNN and verify exact match."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{key}.json"
    if cache_path.exists() and not force:
        return cache_path

    session = load_session(session_dir)
    frames = session.read_all_frames()
    validate_session_integrity(session, num_decoded_frames=len(frames))
    timestamps = session.timestamps
    cal_start, cal_end = session.get_calibration_slice()

    hl = VersionB2Recognizer()
    cnn = TinyCNN()
    calib_frames = frames[cal_start:cal_end]
    calib_ts = [float(t) for t in timestamps[cal_start:cal_end]]
    hl.reset(calib_frames, calib_ts)
    cnn.reset(calib_frames, calib_ts)

    records: list[dict[str, Any]] = []
    max_prob_diff = 0.0

    for idx in range(len(frames)):
        t = float(timestamps[idx])
        if idx < cal_end:
            records.append({"frame_idx": idx, "rel_t": t, "is_calib": True})
            continue

        frame = frames[idx]
        hand = hl.step(frame, t)
        pred = cnn.step(frame, t)

        # Full 6-class probability forward pass using the exact frozen CNN weights
        with torch.inference_mode():
            x = torch.from_numpy(cnn_features(frame, cnn.bg)).unsqueeze(0)
            logits = cnn.model(x)[0]
            probs_t = logits.softmax(0)
        probs_arr = probs_t.numpy().astype(np.float64)
        logits_arr = logits.numpy().astype(np.float64)

        top_idx = int(np.argmax(probs_arr))
        top_label = ALL_LABELS[top_idx]
        top_score = float(probs_arr[top_idx])
        if top_label != pred.metrics["class"]:
            raise AssertionError(
                f"CNN 缓存类别不一致：{key} frame {idx}: {top_label} vs {pred.metrics['class']}"
            )
        max_prob_diff = max(max_prob_diff, abs(top_score - float(pred.metrics["score"])))

        order = np.argsort(probs_arr)[::-1]
        second_idx = int(order[1])
        probs_dict = {ALL_LABELS[i]: round(float(probs_arr[i]), 6) for i in range(len(ALL_LABELS))}
        logits_dict = {ALL_LABELS[i]: round(float(logits_arr[i]), 6) for i in range(len(ALL_LABELS))}

        bg_stats = compute_bg_quality_stats(frame, hl._bg_bgr, hl.diff_thresh)
        hm = hand.metrics
        records.append(
            {
                "frame_idx": idx,
                "rel_t": t,
                "is_calib": False,
                "hl": {
                    "raw": hand.raw_gesture,
                    "has_hand": bool(hand.has_hand),
                    "fg_ratio": float(hm.get("fg_ratio", 0.0)),
                    "area_px": float(hm.get("area_px", 0.0)),
                    "bbox": hm.get("bbox", [0, 0, 0, 0]),
                    "aspect": float(hm.get("aspect", 0.0)),
                    "extent": float(hm.get("extent", 0.0)),
                    "solidity": float(hm.get("solidity", 0.0)),
                    "palm_width_px": float(hm.get("palm_width_px", 0.0)),
                    "defect_count": int(hm.get("defect_count", 0)),
                    "defect_depths_px": hm.get("defect_depths_px", []),
                    "peak_depth_ratio": float(hm.get("peak_depth_ratio", 0.0)),
                    "sections": hm.get("sections", []),
                },
                "cnn": {
                    "label": top_label,
                    "score": round(top_score, 6),
                    "second_label": ALL_LABELS[second_idx],
                    "second_score": round(float(probs_arr[second_idx]), 6),
                    "margin": round(float(top_score - probs_arr[second_idx]), 6),
                    "probs": probs_dict,
                    "logits": logits_dict,
                },
                "bg_stats": bg_stats,
            }
        )

    if max_prob_diff > 1e-5:
        raise AssertionError(f"CNN 概率核对偏差过大：{key} max_prob_diff={max_prob_diff}")

    payload = {
        "author": "杨林",
        "group": group,
        "key": key,
        "session_dir": str(session_dir.as_posix()),
        "session_id": session.meta["session_id"],
        "cal_start": cal_start,
        "cal_end": cal_end,
        "num_frames": len(frames),
        "cnn_max_prob_diff": max_prob_diff,
        "frames": records,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return cache_path


def verify_all_and_diagnose(force_cache: bool = False) -> None:
    print("=== 1. 盘点与完整性校验 + 重跑旧 FUSION 核对 ===")
    fb_pos = fb_neg = fb_total = 0
    for group, key, sdir in HISTORICAL_SESSIONS:
        s = load_session(sdir)
        frames = s.read_all_frames()
        validate_session_integrity(s, num_decoded_frames=len(frames))
        retakes = sum(1 for t in s.meta["trials"] if t.get("is_retake"))
        invalids = sum(1 for t in s.meta["trials"] if not t.get("valid", True))
        cal = s.get_calibration_slice()
        res_f = evaluate_and_save(sdir, "FUSION", eval_root=BASELINE_DIR)
        res_b = evaluate_and_save(sdir, "B", eval_root=BASELINE_DIR)
        res_c = evaluate_and_save(sdir, "CNN", eval_root=BASELINE_DIR)
        mf, mb, mc = res_f["metrics"], res_b["metrics"], res_c["metrics"]
        print(
            f"  [{group:<12s}] {key:<16s} | frames={len(frames):4d} cal={cal} retakes={retakes} invalid={invalids} | "
            f"FUSION {mf['target_correct']}/{mf['target_total']} ft={mf['negative_false_triggers']}/{mf['negative_total']} | "
            f"B {mb['target_correct']}/{mb['target_total']} ft={mb['negative_false_triggers']}/{mb['negative_total']} | "
            f"CNN {mc['target_correct']}/{mc['target_total']} ft={mc['negative_false_triggers']}/{mc['negative_total']}"
        )
        if group == "fusion_blind":
            fb_pos += mf["target_correct"]
            fb_neg += mf["negative_false_triggers"]
            fb_total += mf["target_correct"] + (mf["negative_total"] - mf["negative_false_triggers"])

        cpath = build_session_cache(group, key, sdir, force=force_cache)
        cdata = json.loads(cpath.read_text(encoding="utf-8"))
        assert cdata["cnn_max_prob_diff"] < 1e-5

    print(f"\n上轮 fusion_blind 旧 FUSION 复核：正例 {fb_pos}/12，负例误触发 {fb_neg}/12，综合通过 {fb_total}/24")
    assert (fb_pos, fb_neg, fb_total) == (8, 0, 20), "与上轮结果.md 不一致！"

    print("\n=== 2. 全量 6 场失败与分歧样本统计（含相近反例对比）===")
    for group, key, sdir in HISTORICAL_SESSIONS:
        s = load_session(sdir)
        cdata = json.loads((CACHE_DIR / f"{key}.json").read_text(encoding="utf-8"))
        f_eval = json.loads((BASELINE_DIR / s.meta["session_id"] / "FUSION" / "summary.json").read_text(encoding="utf-8"))
        frames_c = cdata["frames"]
        print(f"\n--- [{group}] {key} ({s.meta['purpose']}·{s.meta['scene']}) ---")
        for tr, ev in zip([t for t in s.meta["trials"] if t.get("valid", True)], f_eval["trials"]):
            p_f, h_f, r_f, e_f = get_trial_frame_bounds(tr)
            sub = frames_c[h_f:r_f]
            hl_cnt = Counter(x["hl"]["raw"] or "-" for x in sub)
            cnn_cnt = Counter(x["cnn"]["label"] for x in sub)
            avg_sol = np.mean([x["hl"]["solidity"] for x in sub])
            avg_asp = np.mean([x["hl"]["aspect"] for x in sub])
            avg_def = np.mean([x["hl"]["defect_count"] for x in sub])
            avg_pdr = np.mean([x["hl"]["peak_depth_ratio"] for x in sub])
            avg_sec1 = np.mean([x["hl"]["sections"].count(1) for x in sub])
            avg_sec2 = np.mean([x["hl"]["sections"].count(2) for x in sub])
            avg_sec3 = np.mean([sum(n >= 3 for n in x["hl"]["sections"]) for x in sub])
            avg_p_rock = np.mean([x["cnn"]["probs"]["rock"] for x in sub])
            avg_p_scis = np.mean([x["cnn"]["probs"]["scissors"] for x in sub])
            avg_p_pap = np.mean([x["cnn"]["probs"]["paper"] for x in sub])
            avg_p_rel = np.mean([x["cnn"]["probs"]["relaxed"] for x in sub])
            avg_p_cup = np.mean([x["cnn"]["probs"]["cup"] for x in sub])
            avg_cr_ret = np.mean([x["bg_stats"]["fg_cr_retention"] for x in sub])
            avg_fg = np.mean([x["hl"]["fg_ratio"] for x in sub])
            mark = "OK" if ev["passed"] else "XX"
            # Print all failures, plus key counter-examples (relaxed, cup, and target classes)
            if not ev["passed"] or tr["label"] in ("relaxed", "cup") or group == "fusion_blind":
                print(
                    f"  {mark} #{tr['trial_idx']:02d} {LABEL_ZH[tr['label']]:<2s}({tr['label']:<8s}) "
                    f"F={str(ev['first_hold_gesture'] or '-'):<8s} | "
                    f"HL={dict(hl_cnt.most_common(2))} CNN={dict(cnn_cnt.most_common(2))} | "
                    f"sol={avg_sol:.2f} asp={avg_asp:.2f} def={avg_def:.1f} pdr={avg_pdr:.2f} "
                    f"s1/2/3={avg_sec1:.1f}/{avg_sec2:.1f}/{avg_sec3:.1f} fg={avg_fg:.2f} crR={avg_cr_ret:.2f} | "
                    f"P(r/s/p/rel/cup)={avg_p_rock:.2f}/{avg_p_scis:.2f}/{avg_p_pap:.2f}/{avg_p_rel:.2f}/{avg_p_cup:.2f}"
                )


if __name__ == "__main__":
    verify_all_and_diagnose(force_cache=False)
