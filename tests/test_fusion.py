"""融合与盲测口径测试。作者 杨林。"""
import unittest
from unittest.mock import Mock
from rps_hl.recognizers.fusion import combine, Fusion
from rps_hl.types import FrameDecision


class FusionTests(unittest.TestCase):
    def test_conflict(self):
        m = dict(sections=[1]*8, solidity=.76, aspect=.9, defect_count=4)
        self.assertIsNone(combine("rock",m,"cup",.95))
        self.assertIsNone(combine("rock",m,"rock",.51))
        self.assertIsNone(combine("paper",m,"relaxed",.93))
        self.assertEqual(combine("paper",m,"relaxed",.52),"paper")
        self.assertEqual(combine(None,m,"rock",.88),"rock")
        self.assertIsNone(combine(None,m,"rock",.88,"agree"))
        self.assertIsNone(combine(None,{},"rock",.99))

    def test_single_confirmation_window(self):
        rec = Fusion.__new__(Fusion)
        rec.policy = "complement"
        rec.hl,rec.cnn = Mock(),Mock()
        rec.hl.step.return_value = FrameDecision("paper",True,True,"",raw_gesture="paper")
        rec.cnn.step.return_value = FrameDecision(None,False,True,"",metrics={"class":"paper","score":.9})
        rec.reset([],[])
        for t in (0.,.1,.2,.3):
            self.assertFalse(rec.step(None,t).confirmed)
        self.assertEqual(rec.step(None,.4).gesture,"paper")
        self.assertFalse(rec.step(None,.8).confirmed)
        rec.reset([],[])
        self.assertFalse(rec.step(None,.9).confirmed)
