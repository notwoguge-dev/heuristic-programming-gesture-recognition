"""Automated tests verifying Version A, lossless IO, blind evaluation, and A/B comparison."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

from rps_hl.compare import compare_summaries, format_comparison_markdown
from rps_hl.evaluate import evaluate_and_save, score_session
from rps_hl.recognizers import get_recognizer
from rps_hl.replay import build_side_by_side_frame
from rps_hl.types import FrameDecision
from rps_hl.video_io import create_lossless_writer, load_session


def _make_bg(size: int = 280) -> np.ndarray:
    """Create a calm non-uniform synthetic background."""
    yy, xx = np.mgrid[0:size, 0:size]
    bg = np.zeros((size, size, 3), dtype=np.uint8)
    bg[:, :, 0] = (50 + xx * 0.08).astype(np.uint8)
    bg[:, :, 1] = (55 + yy * 0.08).astype(np.uint8)
    bg[:, :, 2] = 60
    return bg


def _draw_synthetic_hand(bg: np.ndarray, kind: str) -> np.ndarray:
    """Draw clean synthetic hand silhouettes for deterministic smoke testing."""
    img = bg.copy()
    skin = (155, 185, 225)  # Bright skin-like BGR contrasting with dark bg
    if kind == "empty":
        return img
    elif kind == "rock":
        cv2.ellipse(img, (140, 165), (46, 52), 0, 0, 360, skin, -1)
    elif kind == "scissors":
        # Palm + 2 spread fingers forming a clear V valley
        cv2.ellipse(img, (140, 195), (44, 42), 0, 0, 360, skin, -1)
        cv2.line(img, (124, 175), (92, 65), skin, 22)
        cv2.line(img, (156, 175), (188, 65), skin, 22)
    elif kind == "paper":
        # Palm + 5 spread fingers forming 4 clear valleys
        cv2.ellipse(img, (140, 200), (48, 44), 0, 0, 360, skin, -1)
        tips = [(60, 145), (86, 68), (132, 48), (178, 66), (218, 118)]
        bases = [(108, 192), (114, 172), (138, 165), (160, 172), (176, 188)]
        for b, t in zip(bases, tips):
            cv2.line(img, b, t, skin, 18)
    return img


class PipelineTests(unittest.TestCase):
    def test_manifest_integrity(self) -> None:
        manifest = json.loads(Path("猜拳采集清单.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["场次"]), 4)
        for sess in manifest["场次"]:
            seq = sess["提示顺序"]
            self.assertEqual(len(seq), 12)
            for lbl in ("rock", "scissors", "paper", "empty", "relaxed", "cup"):
                self.assertEqual(seq.count(lbl), 2, f"{sess['场景']} missing balanced {lbl}")

    def test_version_a_synthetic_shapes(self) -> None:
        bg = _make_bg()
        rec = get_recognizer("A")
        rec.reset([bg.copy() for _ in range(10)], [i * 0.1 for i in range(10)])

        d_empty = rec.step(_draw_synthetic_hand(bg, "empty"), 1.0)
        self.assertFalse(d_empty.has_hand)
        self.assertIsNone(d_empty.gesture)
        self.assertFalse(d_empty.confirmed)

        d_rock = rec.step(_draw_synthetic_hand(bg, "rock"), 1.1)
        self.assertTrue(d_rock.has_hand)
        self.assertEqual(d_rock.gesture, "rock")
        self.assertTrue(d_rock.confirmed)

        d_scis = rec.step(_draw_synthetic_hand(bg, "scissors"), 1.2)
        self.assertTrue(d_scis.has_hand)
        self.assertEqual(d_scis.gesture, "scissors")
        self.assertTrue(d_scis.confirmed)

        d_paper = rec.step(_draw_synthetic_hand(bg, "paper"), 1.3)
        self.assertTrue(d_paper.has_hand)
        self.assertEqual(d_paper.gesture, "paper")
        self.assertTrue(d_paper.confirmed)

        # Verify Chinese side-by-side rendering works cleanly
        vis = build_side_by_side_frame(
            _draw_synthetic_hand(bg, "scissors"),
            d_scis,
            d_scis,
            "A",
            "B",
            "测试标题 · 剪刀",
            "快捷键提示",
        )
        self.assertEqual(vis.ndim, 3)
        self.assertGreater(vis.shape[1], 900)

    def test_end_to_end_lossless_session_and_evaluator(self) -> None:
        bg = _make_bg()
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "s_test"
            eval_root = Path(tmpdir) / "evals"
            writer, codec = create_lossless_writer(sdir / "roi.avi", (280, 280), 10.0)
            frames = []
            ts = []
            t = 0.0
            dt = 0.1

            # 10 calibration frames (0.0..0.9)
            for _ in range(10):
                frames.append(bg.copy())
                ts.append(t)
                t += dt

            # 4 trials: rock, scissors, paper, empty (each: 0.5s prep + 1.0s hold + 0.5s retract)
            trials_spec = ["rock", "scissors", "paper", "empty"]
            trials_meta = []
            for i, lbl in enumerate(trials_spec):
                p_f, p_t = len(frames), t
                for _ in range(5):
                    frames.append(bg.copy())
                    ts.append(t)
                    t += dt
                h_f, h_t = len(frames), t
                for _ in range(10):
                    frames.append(_draw_synthetic_hand(bg, lbl))
                    ts.append(t)
                    t += dt
                r_f, r_t = len(frames), t
                for _ in range(5):
                    frames.append(bg.copy())
                    ts.append(t)
                    t += dt
                trials_meta.append(
                    {
                        "trial_idx": i,
                        "label": lbl,
                        "valid": True,
                        "is_retake": False,
                        "prepare_start_t": round(p_t, 4),
                        "hold_start_t": round(h_t, 4),
                        "retract_start_t": round(r_t, 4),
                        "end_t": round(t, 4),
                        "prepare_start_frame": p_f,
                        "hold_start_frame": h_f,
                        "retract_start_frame": r_f,
                        "end_frame": len(frames),
                    }
                )

            for f in frames:
                writer.write(f)
            writer.release()

            np.save(sdir / "timestamps.npy", np.asarray(ts, dtype=np.float64))
            meta = {
                "session_id": "s_test",
                "purpose": "开发",
                "scene": "合成测试",
                "camera": {"codec": codec, "fps_measured": 10.0, "roi": [0, 0, 280, 280]},
                "calibration": {"start_frame": 0, "end_frame": 10, "start_t": 0.0, "end_t": 0.9},
                "trials": trials_meta,
            }
            (sdir / "session_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

            summary = evaluate_and_save(sdir, "A", eval_root=eval_root)
            m = summary["metrics"]
            self.assertEqual(m["target_correct"], 3)
            self.assertEqual(m["target_total"], 3)
            self.assertEqual(m["negative_false_triggers"], 0)
            self.assertEqual(m["negative_total"], 1)
            self.assertTrue((eval_root / "s_test" / "A" / "frames.jsonl").exists())

    def test_first_confirm_wrong_then_right_is_still_wrong(self) -> None:
        """Per 研究方案.md: 错判后改对仍算错; 准备/收手误触发单列."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "s_rule"
            writer, _ = create_lossless_writer(sdir / "roi.avi", (64, 64), 10.0)
            bg = np.zeros((64, 64, 3), dtype=np.uint8)
            ts = [i * 0.1 for i in range(25)]
            for _ in ts:
                writer.write(bg)
            writer.release()
            np.save(sdir / "timestamps.npy", np.asarray(ts, dtype=np.float64))
            meta = {
                "session_id": "s_rule",
                "purpose": "开发",
                "scene": "规则测试",
                "calibration": {"start_frame": 0, "end_frame": 5, "start_t": 0.0, "end_t": 0.4},
                "trials": [
                    {
                        "trial_idx": 0,
                        "label": "scissors",
                        "valid": True,
                        "prepare_start_t": 0.5,
                        "hold_start_t": 1.0,
                        "retract_start_t": 2.0,
                        "end_t": 2.5,
                    }
                ],
            }
            (sdir / "session_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            session = load_session(sdir)

            decs = [FrameDecision(None, False, False, "") for _ in ts]
            # Prep false trigger at t=0.7
            decs[7] = FrameDecision("rock", True, True, "prep_ft")
            # Hold phase: FIRST confirm is wrong ("rock" at t=1.1), LATER confirms right ("scissors" at t=1.3)
            decs[11] = FrameDecision("rock", True, True, "wrong_first")
            decs[13] = FrameDecision("scissors", True, True, "right_later")
            # Retract false trigger at t=2.1
            decs[21] = FrameDecision("paper", True, True, "retract_ft")

            class _DummyRec:
                version = "DUMMY"
                description = "dummy"

            summary = score_session(session, _DummyRec(), decs, 0.01)
            tr = summary["trials"][0]
            self.assertEqual(tr["outcome"], "wrong")
            self.assertEqual(tr["first_hold_gesture"], "rock")
            self.assertTrue(tr["prep_false_trigger"])
            self.assertTrue(tr["retract_false_trigger"])

    def test_compare_pareto_verdicts(self) -> None:
        def _fake_summary(ver: str, correct: int, neg_ft: int, lat_a: float) -> dict:
            return {
                "session_id": "s1",
                "purpose": "开发",
                "scene": "日常",
                "recognizer_version": ver,
                "metrics": {
                    "target_correct": correct,
                    "target_total": 6,
                    "negative_false_triggers": neg_ft,
                    "negative_total": 6,
                    "prep_false_triggers": 0,
                    "retract_false_triggers": 0,
                },
                "trials": [
                    {
                        "trial_idx": 0,
                        "label": "rock",
                        "label_zh": "石头",
                        "is_target": True,
                        "outcome": "correct" if correct >= 1 else "missed",
                        "passed": correct >= 1,
                        "first_hold_gesture": "rock" if correct >= 1 else None,
                        "latency_s": lat_a if correct >= 1 else None,
                    }
                ],
            }

        rep_win = compare_summaries([_fake_summary("A", 4, 2, 0.2)], [_fake_summary("B", 5, 2, 0.3)])
        self.assertEqual(rep_win["verdict"], "REPLACE_WITH_B")
        self.assertAlmostEqual(rep_win["shared_median_latency_a_s"], 0.2)
        self.assertAlmostEqual(rep_win["shared_median_latency_b_s"], 0.3)

        rep_tie = compare_summaries([_fake_summary("A", 4, 2, 0.2)], [_fake_summary("B", 4, 2, 0.2)])
        self.assertEqual(rep_tie["verdict"], "KEEP_A_TIE")

        rep_tradeoff = compare_summaries([_fake_summary("A", 4, 1, 0.2)], [_fake_summary("B", 5, 2, 0.2)])
        self.assertEqual(rep_tradeoff["verdict"], "KEEP_A_TRADEOFF_OR_WORSE")

        md = format_comparison_markdown(rep_win)
        self.assertIn("采纳 B", md)


if __name__ == "__main__":
    unittest.main()
