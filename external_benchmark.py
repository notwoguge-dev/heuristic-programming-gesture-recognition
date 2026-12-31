"""公开外部素材对照评测脚本（TFDS RPS 372 张 + Google MediaPipe RPS 500 张 + 挑战录像事后探索）。作者 杨林。"""

from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
import math
from pathlib import Path
import time
import zipfile
import cv2
import numpy as np
from PIL import Image
import torch

from rps_hl.evaluate import score_session
from rps_hl.recognizers.fusion import combine as old_combine
from rps_hl.recognizers.fusion_hl import combine_hl
from rps_hl.recognizers.mediapipe_nn import DEFAULT_MODEL_PATH, MP_TO_RPS, MediaPipeGestureRecognizer
from rps_hl.recognizers.tiny_cnn import TinyCNN, features as cnn_features
from rps_hl.recognizers.version_a import VersionARecognizer
from rps_hl.recognizers.version_b import VersionB2Recognizer
from rps_hl.types import ALL_LABELS, FrameDecision
from rps_hl.video_io import load_session, validate_session_integrity


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_v))


def classify_landmarks_hl(landmarks) -> tuple[str | None, str]:
    """Zero-tuning rotation/scale-invariant anatomical finger rule over MediaPipe 21 landmarks."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    wrist = pts[0]
    fingers = [
        (5, 6, 7, 8),    # index
        (9, 10, 11, 12), # middle
        (13, 14, 15, 16),# ring
        (17, 18, 19, 20),# pinky
    ]
    states = []
    for mcp_i, pip_i, dip_i, tip_i in fingers:
        mcp, pip, dip, tip = pts[mcp_i], pts[pip_i], pts[dip_i], pts[tip_i]
        d_tip = float(np.linalg.norm(tip[:2] - wrist[:2]))
        d_pip = float(np.linalg.norm(pip[:2] - wrist[:2]))
        ang_pip = _angle_deg(mcp[:2], pip[:2], tip[:2])
        ang_dip = _angle_deg(pip[:2], dip[:2], tip[:2])
        if d_tip > 1.16 * d_pip and ang_pip >= 140.0 and ang_dip >= 135.0:
            states.append("ext")
        elif d_tip < 1.08 * d_pip or ang_pip <= 115.0:
            states.append("curl")
        else:
            states.append("mid")

    idx_s, mid_s, ring_s, pnk_s = states
    if all(s == "curl" for s in states):
        return "rock", "四指明显卷曲握拳"

    if all(s == "ext" for s in states):
        # Check thumb somewhat away from index MCP to avoid tight vertical palm/relaxed
        palm_scale = max(1e-6, float(np.linalg.norm(pts[9][:2] - wrist[:2])))
        thumb_span = float(np.linalg.norm(pts[4][:2] - pts[5][:2])) / palm_scale
        if thumb_span >= 0.28:
            return "paper", f"四指伸直且拇指展开({thumb_span:.2f})"
        return None, "四指伸直但拇指收拢"

    if idx_s == "ext" and mid_s == "ext" and ring_s == "curl" and pnk_s == "curl":
        idx_len = max(1e-6, float(np.linalg.norm(pts[8][:2] - pts[5][:2])))
        v_gap = float(np.linalg.norm(pts[8][:2] - pts[12][:2])) / idx_len
        if v_gap >= 0.22:
            return "scissors", f"食指中指伸直分叉({v_gap:.2f})且无名小指卷曲"
        return None, "食中指并拢未分叉"

    return None, f"非目标姿态({','.join(states)})"


def eval_tfds_rps(zip_path: Path) -> dict:
    """Evaluate all methods on TFDS RPS test set (372 images, uniform white background)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    white_bg = np.full((280, 280, 3), 255, dtype=np.uint8)
    rec_a = VersionARecognizer()
    rec_b2 = VersionB2Recognizer()
    rec_cnn = TinyCNN()
    for r in (rec_a, rec_b2, rec_cnn):
        r.reset([white_bg] * 5, [0.0, 0.1, 0.2, 0.3, 0.4])

    mp_opts = mp_vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_MODEL_PATH)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
    )
    mp_rec = mp_vision.GestureRecognizer.create_from_options(mp_opts)

    stats = {k: {"correct": 0, "wrong": 0, "missed": 0, "per_cls": defaultdict(Counter)} for k in ("A", "B2", "CNN", "FUSION", "FUSION_HL", "MP", "MP_LM_HL")}
    total = 0

    try:
        with zipfile.ZipFile(zip_path) as z:
            entries = [e for e in z.infolist() if not e.is_dir() and e.filename.lower().endswith((".png", ".jpg", ".jpeg"))]
            for i, entry in enumerate(entries):
                true_lbl = Path(entry.filename).parent.name
                if true_lbl not in ("rock", "paper", "scissors"):
                    continue
                total += 1
                rgb = np.asarray(Image.open(io.BytesIO(z.read(entry))).convert("RGB"))
                bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (280, 280), interpolation=cv2.INTER_AREA)

                # Local bg-diff models (unsmoothed single-frame)
                da = rec_a.step(bgr, i * 0.1)
                db = rec_b2.step(bgr, i * 0.1)
                with torch.inference_mode():
                    x = torch.from_numpy(cnn_features(bgr, rec_cnn.bg)).unsqueeze(0)
                    p_arr = rec_cnn.model(x).softmax(1)[0].numpy()
                probs = {ALL_LABELS[k]: float(p_arr[k]) for k in range(len(ALL_LABELS))}
                cnn_lbl = max(ALL_LABELS, key=lambda k: probs[k])
                cnn_score = probs[cnn_lbl]
                cnn_g = cnn_lbl if cnn_lbl in ("rock", "paper", "scissors") else None
                f_old = old_combine(db.raw_gesture, db.metrics, cnn_lbl, cnn_score, policy="complement")
                f_hl, _ = combine_hl(db.raw_gesture, db.metrics, probs)

                # MediaPipe official + MediaPipe 21-landmark HL rule
                rgb_280 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_res = mp_rec.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_280))
                mp_cat = mp_res.gestures[0][0].category_name if (mp_res.gestures and mp_res.gestures[0]) else None
                mp_g = MP_TO_RPS.get(mp_cat) if mp_cat else None
                if mp_res.hand_landmarks:
                    lm_g, _ = classify_landmarks_hl(mp_res.hand_landmarks[0])
                else:
                    lm_g = None

                preds = {
                    "A": da.raw_gesture,
                    "B2": db.raw_gesture,
                    "CNN": cnn_g,
                    "FUSION": f_old,
                    "FUSION_HL": f_hl,
                    "MP": mp_g,
                    "MP_LM_HL": lm_g,
                }
                for m, g in preds.items():
                    stats[m]["per_cls"][true_lbl][g or "none"] += 1
                    if g is None:
                        stats[m]["missed"] += 1
                    elif g == true_lbl:
                        stats[m]["correct"] += 1
                    else:
                        stats[m]["wrong"] += 1
    finally:
        mp_rec.close()

    print(f"\n=== 外部素材 1：TFDS 官方 RPS 测试集（{total} 张，纯白背景，多肤色/多手型，单帧模式）===")
    print(f"{'方法':<12s} | {'认对':>9s} | {'准确率':>7s} | {'错判':>5s} | {'漏判/拒识':>8s}")
    print("-" * 55)
    for m in ("A", "B2", "CNN", "FUSION", "FUSION_HL", "MP", "MP_LM_HL"):
        s = stats[m]
        print(f"{m:<12s} | {s['correct']:>4d}/{total:<4d} | {s['correct']/total:>6.1%} | {s['wrong']:>5d} | {s['missed']:>8d}")
    return {"total": total, "stats": {k: {kk: (dict(vv) if isinstance(vv, defaultdict) else vv) for kk, vv in v.items()} for k, v in stats.items()}}


def eval_mediapipe_rps_sample(zip_path: Path) -> dict:
    """Evaluate MP vs MP_LM_HL on Google's 500 real multi-person cluttered-background photos."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    mp_opts = mp_vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_MODEL_PATH)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
    )
    mp_rec = mp_vision.GestureRecognizer.create_from_options(mp_opts)
    stats = {k: {"pos_ok": 0, "pos_n": 0, "neg_ok": 0, "neg_n": 0, "wrong_pos": 0, "miss_pos": 0, "conf": defaultdict(Counter)} for k in ("MP", "MP_LM_HL")}

    try:
        with zipfile.ZipFile(zip_path) as z:
            entries = [e for e in z.infolist() if not e.is_dir()]
            for entry in entries:
                true_lbl = Path(entry.filename).parent.name
                rgb = np.asarray(Image.open(io.BytesIO(z.read(entry))).convert("RGB"))
                mp_res = mp_rec.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                mp_cat = mp_res.gestures[0][0].category_name if (mp_res.gestures and mp_res.gestures[0]) else None
                mp_g = MP_TO_RPS.get(mp_cat) if mp_cat else None
                lm_g = classify_landmarks_hl(mp_res.hand_landmarks[0])[0] if mp_res.hand_landmarks else None

                for name, g in (("MP", mp_g), ("MP_LM_HL", lm_g)):
                    st = stats[name]
                    pred_lbl = g or "none"
                    st["conf"][true_lbl][pred_lbl] += 1
                    if true_lbl == "none":
                        st["neg_n"] += 1
                        if pred_lbl == "none":
                            st["neg_ok"] += 1
                    else:
                        st["pos_n"] += 1
                        if pred_lbl == true_lbl:
                            st["pos_ok"] += 1
                        elif pred_lbl == "none":
                            st["miss_pos"] += 1
                        else:
                            st["wrong_pos"] += 1
    finally:
        mp_rec.close()

    print("\n=== 外部素材 2：Google MediaPipe_RPS样例.zip（500 张真人自然杂乱背景，多人多角度）===")
    print("（注：无空框背景校准，仅对比无需背景减除的 MP 原版分类头 vs MP 21 关键点 + 几何启发式规则）")
    for name in ("MP", "MP_LM_HL"):
        st = stats[name]
        tot_ok = st["pos_ok"] + st["neg_ok"]
        tot_n = st["pos_n"] + st["neg_n"]
        neg_ft = st["neg_n"] - st["neg_ok"]
        print(
            f"  {name:<10s} | 正例认对 {st['pos_ok']:>3d}/{st['pos_n']} (错{st['wrong_pos']:>2d} 漏{st['miss_pos']:>3d}) | "
            f"负例误触 {neg_ft:>2d}/{st['neg_n']} | 总通过 {tot_ok:>3d}/{tot_n} ({tot_ok/tot_n:.1%})"
        )
        for k in ("rock", "scissors", "paper", "none"):
            print(f"      {k:<8s}: {dict(st['conf'][k])}")
    return stats


def eval_mp_lm_hl_on_challenge_batch(batch_dir: Path) -> None:
    """Post-hoc exploratory run of MP 21 landmarks + HL geometric rule (with 0.35s stability) on challenge batch."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    print("\n=== 事后探索（非盲测）：MP 21 关键点 + 零调参解剖学启发式规则（MP_LM_HL_S）在本次 4 场挑战录像上的表现 ===")
    session_dirs = sorted(p for p in batch_dir.iterdir() if p.is_dir() and (p / "session_meta.json").exists())
    tot_pos = tot_pos_n = tot_ft = tot_neg_n = tot_prep = tot_ret = 0

    class _Stub:
        version = "MP_LM_HL_S"
        description = "MP 21 关键点 + 解剖学启发式规则 + 0.35s 稳定确认（事后探索）"

    for sdir in session_dirs:
        session = load_session(sdir)
        frames = session.read_all_frames()
        validate_session_integrity(session, len(frames))
        cal_start, cal_end = session.get_calibration_slice()
        ts = session.timestamps

        mp_opts = mp_vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_MODEL_PATH)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
        )
        rec = mp_vision.GestureRecognizer.create_from_options(mp_opts)
        decs = [FrameDecision(None, False, False, "校准") for _ in range(cal_end)]
        last_ts_ms = -1
        last_t = since_t = candidate = None
        t0 = time.perf_counter()
        try:
            for idx in range(cal_end, len(frames)):
                rel_t = float(ts[idx])
                ts_ms = max(last_ts_ms + 1, int(round(rel_t * 1000.0)))
                last_ts_ms = ts_ms
                rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
                res = rec.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
                has_hand = bool(res.hand_landmarks)
                g, reason = classify_landmarks_hl(res.hand_landmarks[0]) if has_hand else (None, "未检测到手")
                if last_t is None or not (0.0 <= rel_t - last_t <= 0.20) or g is None or g != candidate:
                    since_t, candidate = rel_t, g
                last_t = rel_t
                dur = rel_t - since_t
                ok = g is not None and dur >= 0.35
                decs.append(FrameDecision(g if ok else None, ok, has_hand, reason, raw_gesture=g))
        finally:
            rec.close()
        rt = time.perf_counter() - t0
        summary = score_session(session, _Stub(), decs, rt)
        m = summary["metrics"]
        p = m["target_correct"] + (m["negative_total"] - m["negative_false_triggers"])
        tot_pos += m["target_correct"]
        tot_pos_n += m["target_total"]
        tot_ft += m["negative_false_triggers"]
        tot_neg_n += m["negative_total"]
        tot_prep += m["prep_false_triggers"]
        tot_ret += m["retract_false_triggers"]
        print(
            f"  {session.meta['scene']:<6s} | 正例 {m['target_correct']}/{m['target_total']} | "
            f"负误触 {m['negative_false_triggers']}/{m['negative_total']} | 通过 {p}/12 | "
            f"准备/收手 {m['prep_false_triggers']}/{m['retract_false_triggers']} | {m['processing_fps']} FPS"
        )
    tot_p = tot_pos + (tot_neg_n - tot_ft)
    print(f"  合计   | 正例 {tot_pos}/{tot_pos_n} | 负误触 {tot_ft}/{tot_neg_n} | 通过 {tot_p}/{tot_pos_n + tot_neg_n} ({tot_p/(tot_pos_n+tot_neg_n):.1%}) | 准备/收手 {tot_prep}/{tot_ret}")


if __name__ == "__main__":
    eval_tfds_rps(Path("data/local/external/tfds_rps_test.zip"))
    eval_mediapipe_rps_sample(Path("资料库/03_数据与工具/MediaPipe_RPS样例.zip"))
    batch = Path("recordings/challenge/batch_20261231_181017")
    if batch.exists():
        eval_mp_lm_hl_on_challenge_batch(batch)
