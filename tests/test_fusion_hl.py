"""FUSION_HL 回归测试与挑战盲测口径验证。作者 杨林。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

from challenge_blind import validate_manifest_spec
from rps_hl.capture import load_manifest
from rps_hl.evaluate import score_session
from rps_hl.recognizers import get_recognizer
from rps_hl.recognizers.fusion_hl import FusionHL, combine_hl, register_fusion_hl
from rps_hl.types import ALL_LABELS, FrameDecision
from rps_hl.video_io import SessionIntegrityError, create_lossless_writer, load_session


def _probs(**kwargs: float) -> dict[str, float]:
    out = {k: 0.0 for k in ALL_LABELS}
    out.update(kwargs)
    return out


class FusionHLTests(unittest.TestCase):
    def test_branch_conflict_and_occlusion_empty(self) -> None:
        fist_m = {"sections": [1] * 8, "solidity": 0.74, "aspect": 0.76, "defect_count": 1}
        v_m = {"sections": [2] * 6 + [1, 1], "peak_depth_ratio": 0.36, "defect_count": 1}
        palm_m = {"sections": [3] * 6 + [2, 2], "peak_depth_ratio": 0.40, "defect_count": 4}

        # Empty / cup veto
        self.assertIsNone(combine_hl("rock", fist_m, _probs(cup=0.92, rock=0.06))[0])
        self.assertIsNone(combine_hl("paper", palm_m, _probs(empty=0.85, paper=0.10))[0])
        self.assertIsNone(combine_hl(None, {}, {})[0])

        # Cup vs Rock margin guard: cup with close P(rock) & P(cup) must be rejected
        self.assertIsNone(combine_hl("rock", fist_m, _probs(rock=0.48, cup=0.33, relaxed=0.19))[0])
        # Lighting-degraded real rock: clear margin over cup + 8/8 fist cross-sections rescues
        self.assertEqual(combine_hl(None, fist_m, _probs(rock=0.52, cup=0.19, relaxed=0.28))[0], "rock")
        # Wide cup silhouette with CNN rock must be rejected
        wide_cup = {"sections": [1, 1, 1, 1, 2, 2, 2, 2], "solidity": 0.71, "aspect": 1.55, "defect_count": 1}
        self.assertIsNone(combine_hl(None, wide_cup, _probs(rock=0.72, cup=0.26))[0])
        # Branch conflict: HL scissors vs CNN rock must be rejected
        self.assertIsNone(combine_hl("scissors", v_m, _probs(rock=0.75, relaxed=0.08, paper=0.17))[0])

        # Scissors complement: clean V + relaxed fallback with scissors runner-up
        self.assertEqual(
            combine_hl("scissors", v_m, _probs(relaxed=0.69, scissors=0.21, paper=0.06, cup=0.03))[0],
            "scissors",
        )
        # Relaxed counter-example with tiny scissors prob rejected
        self.assertIsNone(
            combine_hl("scissors", v_m, _probs(relaxed=0.75, scissors=0.05, rock=0.10, paper=0.10))[0]
        )

        # Paper strong spread rescues lighting-shifted paper, rejects overconfident relaxed
        self.assertEqual(
            combine_hl("paper", palm_m, _probs(relaxed=0.85, paper=0.11, cup=0.02))[0],
            "paper",
        )
        self.assertIsNone(
            combine_hl("paper", palm_m, _probs(relaxed=0.93, paper=0.06))[0]
        )

    def test_single_confirmation_gap_and_cross_session_reset(self) -> None:
        rec = FusionHL.__new__(FusionHL)
        rec.hl, rec.cnn = Mock(), Mock()
        rec.last = rec.candidate = rec.since = None
        rec.hl.step.return_value = FrameDecision(
            "paper", True, True, "", raw_gesture="paper", metrics={"defect_count": 4, "sections": [3] * 6, "peak_depth_ratio": 0.38}
        )
        rec._cnn_probs = Mock(return_value=_probs(paper=0.80, relaxed=0.15))

        rec.reset([], [])
        # Continuous confirmation reaches 0.35s
        for t in (0.0, 0.1, 0.2, 0.3):
            self.assertFalse(rec.step(None, t).confirmed)
        d_ok = rec.step(None, 0.36)
        self.assertTrue(d_ok.confirmed)
        self.assertEqual(d_ok.gesture, "paper")

        # Frame gap > 0.20s resets confirmation timer
        d_gap = rec.step(None, 0.65)
        self.assertFalse(d_gap.confirmed)
        self.assertIsNone(d_gap.gesture)

        # Cross-session reset clears accumulated state completely
        rec.reset([], [])
        self.assertIsNone(rec.candidate)
        self.assertIsNone(rec.since)
        self.assertIsNone(rec.last)
        self.assertFalse(rec.step(None, 0.10).confirmed)

    def test_first_wrong_retake_and_corrupted_session_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "s_check"
            ts = np.asarray([i * 0.1 for i in range(40)], dtype=np.float64)
            writer, _ = create_lossless_writer(sdir / "roi.avi", (64, 64), 10.0)
            blank = np.zeros((64, 64, 3), dtype=np.uint8)
            for _ in ts:
                writer.write(blank)
            writer.release()
            np.save(sdir / "timestamps.npy", ts)

            # Trial 0: invalid (marked retake); Trial 1: valid retake (first wrong then right -> wrong!)
            meta = {
                "session_id": "s_check",
                "purpose": "挑战盲测",
                "scene": "日常对照",
                "calibration": {"start_frame": 0, "end_frame": 5},
                "trials": [
                    {
                        "trial_idx": 0,
                        "label": "scissors",
                        "valid": False,
                        "is_retake": False,
                        "invalid_reason": "hand_out_of_box",
                        "prepare_start_frame": 5,
                        "hold_start_frame": 10,
                        "retract_start_frame": 18,
                        "end_frame": 20,
                    },
                    {
                        "trial_idx": 1,
                        "label": "scissors",
                        "valid": True,
                        "is_retake": True,
                        "prepare_start_frame": 20,
                        "hold_start_frame": 25,
                        "retract_start_frame": 35,
                        "end_frame": 40,
                    },
                ],
            }
            (sdir / "session_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            session = load_session(sdir)

            decs = [FrameDecision(None, False, False, "") for _ in ts]
            # Even though invalid trial 0 has correct confirm, it must be skipped
            decs[12] = FrameDecision("scissors", True, True, "")
            # Valid retake trial 1 has first confirm wrong ("rock"), then later right ("scissors") -> still wrong
            decs[26] = FrameDecision("rock", True, True, "")
            decs[28] = FrameDecision("scissors", True, True, "")

            class _Stub:
                version = "FUSION_HL"
                description = "stub"

            summary = score_session(session, _Stub(), decs, 0.01)
            self.assertEqual(len(summary["trials"]), 1)
            self.assertEqual(summary["trials"][0]["trial_idx"], 1)
            self.assertEqual(summary["trials"][0]["outcome"], "wrong")
            self.assertEqual(summary["trials"][0]["first_hold_gesture"], "rock")

            # Corrupted session (truncated decisions) must raise SessionIntegrityError
            with self.assertRaises(SessionIntegrityError):
                score_session(session, _Stub(), decs[:-2], 0.01)

    def test_dynamic_registration_and_challenge_manifest(self) -> None:
        register_fusion_hl()
        rec = get_recognizer("FUSION_HL")
        self.assertEqual(rec.version, "FUSION_HL")
        manifest = load_manifest(Path("挑战盲测清单.json"))
        validate_manifest_spec(manifest)


if __name__ == "__main__":
    unittest.main()
