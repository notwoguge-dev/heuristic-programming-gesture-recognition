"""候选 B 的独立回归测试。作者 杨林。"""
import unittest

import cv2
import numpy as np

from rps_hl.recognizers import get_recognizer


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.zeros((280, 280, 3), np.uint8)
        self.fist = self.bg.copy()
        cv2.circle(self.fist, (140, 140), 65, (90, 130, 200), -1)
        self.rec = get_recognizer("B")
        self.rec.reset([self.bg], [0.0])

    def test_stable_then_release_and_recalibrate(self):
        for t in (0.1, 0.2, 0.3, 0.4):
            result = self.rec.step(self.fist, t)
            self.assertEqual(result.raw_gesture, "rock")
            self.assertIsNone(result.gesture)
            self.assertFalse(result.confirmed)
        self.assertEqual(self.rec.step(self.fist, 0.5).gesture, "rock")
        self.assertFalse(self.rec.step(self.bg, 0.6).confirmed)
        self.assertFalse(self.rec.step(self.fist, 0.7).confirmed)
        for t in (0.8, 0.9, 1.0, 1.1):
            result = self.rec.step(self.fist, t)
        self.assertTrue(result.confirmed)
        self.rec.reset([self.bg], [0.0])
        self.assertFalse(self.rec.step(self.fist, 1.2).confirmed)

    def test_gap_breaks_confirmation(self):
        for t in (0.1, 0.2, 0.3, 0.6):
            self.assertFalse(self.rec.step(self.fist, t).confirmed)

    def test_neutral_foreground(self):
        neutral = self.fist.copy()
        neutral[self.fist[:, :, 2] > 0] = 180
        self.assertIsNone(self.rec.step(neutral, 0.1).raw_gesture)
