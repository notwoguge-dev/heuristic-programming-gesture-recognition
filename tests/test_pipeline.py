"""Automated unit and regression tests for the RPS Heuristic Learning pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import cv2
import numpy as np

from rps_hl.capture import run_capture
from rps_hl.compare import compare_summaries, format_comparison_markdown
from rps_hl.evaluate import evaluate_and_save, score_session
from rps_hl.play import run_game
from rps_hl.practice import run_practice
from rps_hl.recognizers import get_recognizer
from rps_hl.replay import build_side_by_side_frame, describe_frame_phase, run_replay
from rps_hl.types import FrameDecision
from rps_hl.video_io import (
    CameraReadTimeoutError,
    CameraReader,
    SessionIntegrityError,
    create_lossless_writer,
    load_session,
    locate_frame_phase,
    validate_session_integrity,
)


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


def _write_minimal_session(
    sdir: Path,
    num_video_frames: int,
    timestamps: np.ndarray,
    meta: dict,
    frame_size: tuple[int, int] = (64, 64),
) -> Path:
    writer, _ = create_lossless_writer(sdir / "roi.avi", frame_size, 10.0)
    blank = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    for _ in range(num_video_frames):
        writer.write(blank)
    writer.release()
    np.save(sdir / "timestamps.npy", timestamps)
    (sdir / "session_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return sdir


class _DummyRec:
    version = "DUMMY"
    description = "dummy"


class _FakeCapture:
    """Controllable mock VideoCapture for timeout & resource-release tests."""

    def __init__(self, script: list[tuple[bool, np.ndarray | None]]) -> None:
        self._script = list(script)
        self._idx = 0
        self.release_calls = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx < len(self._script):
            item = self._script[self._idx]
            self._idx += 1
            return item
        return False, None

    def get(self, _prop_id: int) -> float:
        return 640.0

    def release(self) -> None:
        self.release_calls += 1


class _FakeWriter:
    def __init__(self) -> None:
        self.frames = 0
        self.release_calls = 0

    def write(self, _frame: np.ndarray) -> None:
        self.frames += 1

    def release(self) -> None:
        self.release_calls += 1


class PipelineTests(unittest.TestCase):
    # --- Existing tests (preserved) ---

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
            ts = np.asarray([i * 0.1 for i in range(25)], dtype=np.float64)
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
                        "prepare_start_frame": 5,
                        "hold_start_frame": 10,
                        "retract_start_frame": 20,
                        "end_frame": 25,
                    }
                ],
            }
            _write_minimal_session(sdir, len(ts), ts, meta)
            session = load_session(sdir)

            decs = [FrameDecision(None, False, False, "") for _ in ts]
            # Prep false trigger at frame 7
            decs[7] = FrameDecision("rock", True, True, "prep_ft")
            # Hold phase: FIRST confirm is wrong ("rock" at frame 11), LATER confirms right ("scissors" at frame 13)
            decs[11] = FrameDecision("rock", True, True, "wrong_first")
            decs[13] = FrameDecision("scissors", True, True, "right_later")
            # Retract false trigger at frame 21
            decs[21] = FrameDecision("paper", True, True, "retract_ft")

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

    # --- Regression tests for code-review fixes ---

    def test_regression_half_open_frame_index_and_raw_timestamp_latency(self) -> None:
        """Issue 1: Rounded meta timestamps must never misclassify boundary frames or distort latency."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "s_rounding"
            # Raw float64 timestamps with sub-millisecond parts
            ts = np.asarray([i * 0.1 + 0.00004 for i in range(40)], dtype=np.float64)
            # Trial 0: [5, 10) prep, [10, 18) hold, [18, 22) retract
            # Trial 1: [22, 26) prep, [26, 34) hold, [34, 38) retract
            # Deliberately put rounded meta timestamps that would break timestamp-based slicing:
            #   meta hold_start_t = 1.0001 > raw ts[10] = 1.00004  (would falsely push frame 10 into prep!)
            #   meta retract_start_t = 1.8000 < raw ts[18] = 1.80004 (would shift boundary!)
            meta = {
                "session_id": "s_rounding",
                "purpose": "开发",
                "scene": "边界回归",
                "calibration": {"start_frame": 0, "end_frame": 5, "start_t": 0.0, "end_t": 0.4},
                "trials": [
                    {
                        "trial_idx": 0,
                        "label": "scissors",
                        "label_zh": "剪刀",
                        "valid": True,
                        "prepare_start_t": 0.5001,
                        "hold_start_t": 1.0001,
                        "retract_start_t": 1.8000,
                        "end_t": 2.2000,
                        "prepare_start_frame": 5,
                        "hold_start_frame": 10,
                        "retract_start_frame": 18,
                        "end_frame": 22,
                    },
                    {
                        "trial_idx": 1,
                        "label": "paper",
                        "label_zh": "布",
                        "valid": True,
                        "prepare_start_t": 2.2001,
                        "hold_start_t": 2.6001,
                        "retract_start_t": 3.4000,
                        "end_t": 3.8000,
                        "prepare_start_frame": 22,
                        "hold_start_frame": 26,
                        "retract_start_frame": 34,
                        "end_frame": 38,
                    },
                ],
            }
            # Put a non-uniform raw delta inside trial 1 to verify raw latency precision
            ts[26] = 2.600041
            ts[29] = 2.912345
            _write_minimal_session(sdir, len(ts), ts, meta)
            session = load_session(sdir)

            # Verify unified replay/evaluator phase classification on every boundary frame
            self.assertEqual(locate_frame_phase(session, 4)[0], "calib")
            self.assertEqual(locate_frame_phase(session, 5)[0], "prepare")
            self.assertEqual(locate_frame_phase(session, 9)[0], "prepare")
            self.assertEqual(locate_frame_phase(session, 10)[0], "hold")
            self.assertEqual(locate_frame_phase(session, 17)[0], "hold")
            self.assertEqual(locate_frame_phase(session, 18)[0], "retract")
            self.assertEqual(locate_frame_phase(session, 21)[0], "retract")
            self.assertEqual(locate_frame_phase(session, 22)[0], "prepare")
            self.assertEqual(locate_frame_phase(session, 38)[0], "other")

            # Verify replay header agrees with evaluator phase boundaries
            h1_hold, _ = describe_frame_phase(session, 10)
            h1_retract, _ = describe_frame_phase(session, 18)
            self.assertIn("(保持)", h1_hold)
            self.assertIn("(收手)", h1_retract)

            decs = [FrameDecision(None, False, False, "") for _ in range(len(ts))]
            # Trial 0: wrong confirm right on frame 10 (hold_start_frame), right confirm on frame 12.
            # If rounded hold_start_t were used, frame 10 would have leaked into prep and Trial 0 would falsely pass!
            decs[10] = FrameDecision("rock", True, True, "boundary_wrong")
            decs[12] = FrameDecision("scissors", True, True, "later_right")
            # Trial 1: confirm at frame 29 (raw latency = 2.912345 - 2.600041 = 0.312304)
            # Also confirm right on frame 34 (retract_start_frame) to verify retract half-open start
            decs[29] = FrameDecision("paper", True, True, "hold_right")
            decs[34] = FrameDecision("rock", True, True, "retract_boundary")

            summary = score_session(session, _DummyRec(), decs, 0.01)
            tr0, tr1 = summary["trials"]
            self.assertEqual(tr0["outcome"], "wrong")
            self.assertEqual(tr0["first_hold_frame"], 10)
            self.assertEqual(tr0["first_hold_gesture"], "rock")
            self.assertFalse(tr0["prep_false_trigger"])
            self.assertAlmostEqual(tr0["latency_s"], 0.0, places=9)

            self.assertEqual(tr1["outcome"], "correct")
            self.assertEqual(tr1["first_hold_frame"], 29)
            self.assertAlmostEqual(tr1["latency_s"], 2.912345 - 2.600041, places=9)
            self.assertTrue(tr1["retract_false_trigger"])

    def test_regression_integrity_forbids_silent_truncation_and_bad_scores(self) -> None:
        """Issue 2: Frame/timestamp mismatch must raise SessionIntegrityError and emit no output files."""
        for vid_n, ts_n in [(18, 20), (22, 20)]:
            with self.subTest(vid_n=vid_n, ts_n=ts_n), tempfile.TemporaryDirectory() as tmpdir:
                sdir = Path(tmpdir) / "s_mismatch"
                eval_root = Path(tmpdir) / "evals"
                ts = np.asarray([i * 0.1 for i in range(ts_n)], dtype=np.float64)
                meta = {
                    "session_id": "s_mismatch",
                    "purpose": "开发",
                    "scene": "错配",
                    "calibration": {"start_frame": 0, "end_frame": 5},
                    "trials": [
                        {
                            "trial_idx": 0,
                            "label": "rock",
                            "valid": True,
                            "prepare_start_frame": 5,
                            "hold_start_frame": 10,
                            "retract_start_frame": 15,
                            "end_frame": 20,
                        }
                    ],
                }
                _write_minimal_session(sdir, vid_n, ts, meta)

                with self.assertRaises(SessionIntegrityError):
                    evaluate_and_save(sdir, "A", eval_root=eval_root)
                self.assertFalse((eval_root / "s_mismatch" / "A" / "summary.json").exists())
                self.assertFalse((eval_root / "s_mismatch" / "A" / "frames.jsonl").exists())

                with self.assertRaises(SessionIntegrityError):
                    run_replay(sdir, "A", "A", export_path=Path(tmpdir) / "out.mp4")

    def test_regression_integrity_rejects_bad_calibration_and_trial_intervals(self) -> None:
        """Issue 2: Invalid calibration, non-monotonic ts, overlapping/empty/out-of-bounds trials fail."""
        base_ts = np.asarray([i * 0.1 for i in range(25)], dtype=np.float64)

        def _base_meta() -> dict:
            return {
                "session_id": "s_bad",
                "purpose": "开发",
                "scene": "异常",
                "calibration": {"start_frame": 0, "end_frame": 5},
                "trials": [
                    {
                        "trial_idx": 0,
                        "label": "rock",
                        "valid": True,
                        "prepare_start_frame": 5,
                        "hold_start_frame": 10,
                        "retract_start_frame": 18,
                        "end_frame": 22,
                    }
                ],
            }

        bad_cases: list[tuple[str, np.ndarray, dict]] = []

        # 1. Non-monotonic timestamps
        ts_nonmono = base_ts.copy()
        ts_nonmono[6] = ts_nonmono[5] - 0.05
        bad_cases.append(("non_monotonic_ts", ts_nonmono, _base_meta()))

        # 2. Empty calibration
        m2 = _base_meta()
        m2["calibration"] = {"start_frame": 5, "end_frame": 5}
        bad_cases.append(("empty_calib", base_ts, m2))

        # 3. Calibration out of bounds
        m3 = _base_meta()
        m3["calibration"] = {"start_frame": 0, "end_frame": 30}
        bad_cases.append(("oob_calib", base_ts, m3))

        # 4. Trial overlaps calibration
        m4 = _base_meta()
        m4["trials"][0]["prepare_start_frame"] = 4
        bad_cases.append(("trial_overlaps_calib", base_ts, m4))

        # 5. Missing frame index field
        m5 = _base_meta()
        del m5["trials"][0]["hold_start_frame"]
        bad_cases.append(("missing_hold_start_frame", base_ts, m5))

        # 6. Empty hold interval on valid trial
        m6 = _base_meta()
        m6["trials"][0]["retract_start_frame"] = 10
        bad_cases.append(("empty_hold_valid_trial", base_ts, m6))

        # 7. Trial exceeds decoded frame count
        m7 = _base_meta()
        m7["trials"][0]["end_frame"] = 26
        bad_cases.append(("trial_oob", base_ts, m7))

        # 8. Overlapping consecutive trials
        m8 = _base_meta()
        m8["trials"].append(
            {
                "trial_idx": 1,
                "label": "paper",
                "valid": True,
                "prepare_start_frame": 20,  # overlaps trial 0 end_frame=22
                "hold_start_frame": 22,
                "retract_start_frame": 24,
                "end_frame": 25,
            }
        )
        bad_cases.append(("overlapping_trials", base_ts, m8))

        # 9. Empty trials list
        m9 = _base_meta()
        m9["trials"] = []
        bad_cases.append(("empty_trials", base_ts, m9))

        for name, ts_arr, meta in bad_cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmpdir:
                sdir = _write_minimal_session(Path(tmpdir) / name, len(ts_arr), ts_arr, meta)
                session = load_session(sdir)
                with self.assertRaises(SessionIntegrityError):
                    validate_session_integrity(session, num_decoded_frames=len(ts_arr))
                # Direct score_session must also reject
                decs = [FrameDecision(None, False, False, "") for _ in range(len(ts_arr))]
                with self.assertRaises(SessionIntegrityError):
                    score_session(session, _DummyRec(), decs, 0.01)

    def test_regression_camera_reader_timeout_recovery_and_release(self) -> None:
        """Issue 3: CameraReader recovers from transient drops and exits cleanly on persistent failures."""
        good = np.zeros((32, 32, 3), dtype=np.uint8)

        # Transient failure recovery
        cap_recover = _FakeCapture([(False, None), (False, None), (True, good)])
        with CameraReader(cap_recover, timeout_s=5.0, max_consecutive_failures=5, retry_sleep_s=0.0) as reader:
            frame = reader.read()
            self.assertEqual(frame.shape, (32, 32, 3))
        self.assertEqual(cap_recover.release_calls, 1)

        # Failure-count limit exit + release
        cap_fail = _FakeCapture([(False, None)] * 10)
        with self.assertRaises(CameraReadTimeoutError):
            with CameraReader(cap_fail, timeout_s=10.0, max_consecutive_failures=4, retry_sleep_s=0.0) as reader:
                reader.read()
        self.assertEqual(cap_fail.release_calls, 1)

        # Elapsed-time timeout exit + release
        now = [0.0]

        def fake_clock() -> float:
            now[0] += 0.6
            return now[0]

        cap_timeout = _FakeCapture([(False, None)] * 100)
        with self.assertRaises(CameraReadTimeoutError):
            with CameraReader(
                cap_timeout,
                timeout_s=1.0,
                max_consecutive_failures=100,
                retry_sleep_s=0.0,
                clock=fake_clock,
            ) as reader:
                reader.read()
        self.assertEqual(cap_timeout.release_calls, 1)

    def test_regression_live_entrypoints_release_resources_on_camera_timeout(self) -> None:
        """Issue 3: capture/practice/play exit cleanly and release cap, writer, and windows on read failure."""
        # 1. practice.py
        cap_p = _FakeCapture([(False, None)] * 5)
        with (
            mock.patch("rps_hl.practice.open_camera", return_value=(cap_p, "MOCK")),
            mock.patch("cv2.namedWindow"),
            mock.patch("cv2.resizeWindow"),
            mock.patch("cv2.destroyAllWindows") as m_destroy_p,
        ):
            with self.assertRaises(CameraReadTimeoutError):
                run_practice(version="A", read_timeout_s=0.5, max_read_failures=3)
        self.assertEqual(cap_p.release_calls, 1)
        m_destroy_p.assert_called_once()

        # 2. play.py
        cap_g = _FakeCapture([(False, None)] * 5)
        with (
            mock.patch("rps_hl.play.open_camera", return_value=(cap_g, "MOCK")),
            mock.patch("cv2.namedWindow"),
            mock.patch("cv2.resizeWindow"),
            mock.patch("cv2.destroyAllWindows") as m_destroy_g,
        ):
            with self.assertRaises(CameraReadTimeoutError):
                run_game(version="A", read_timeout_s=0.5, max_read_failures=3)
        self.assertEqual(cap_g.release_calls, 1)
        m_destroy_g.assert_called_once()

        # 3. capture.py failing mid-calibration AFTER VideoWriter opened: must release BOTH cap and writer
        frame_ok = np.zeros((480, 640, 3), dtype=np.uint8)
        cap_c = _FakeCapture([(True, frame_ok), (False, None), (False, None), (False, None)])
        fake_writer = _FakeWriter()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "rec"
            with (
                mock.patch("rps_hl.capture.open_camera", return_value=(cap_c, "MOCK")),
                mock.patch("rps_hl.capture.create_lossless_writer", return_value=(fake_writer, "FFV1")),
                mock.patch("cv2.namedWindow"),
                mock.patch("cv2.resizeWindow"),
                mock.patch("cv2.imshow"),
                mock.patch("cv2.waitKey", return_value=ord(" ")),  # immediately exit preview into calibration
                mock.patch("cv2.destroyAllWindows") as m_destroy_c,
            ):
                with self.assertRaises(CameraReadTimeoutError):
                    run_capture(
                        manifest_path=Path("猜拳采集清单.json"),
                        session_number=1,
                        output_root=out_root,
                        read_timeout_s=0.5,
                        max_read_failures=3,
                    )
            self.assertEqual(cap_c.release_calls, 1)
            self.assertEqual(fake_writer.release_calls, 1)
            m_destroy_c.assert_called_once()
            # Must not write session_meta.json on failure
            self.assertEqual(list(out_root.rglob("session_meta.json")), [])


if __name__ == "__main__":
    unittest.main()
