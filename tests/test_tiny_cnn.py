"""轻量 CNN 回归测试。作者 杨林。"""
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rps_hl.recognizers.tiny_cnn import TinyCNN, network
from rps_hl.types import ALL_LABELS


@unittest.skipUnless(find_spec("torch"), "需要安装 requirements-cnn.txt")
class TestCNN(unittest.TestCase):
    def test_training_and_shapes(self):
        import torch
        torch.set_num_threads(1)
        model = network()
        logits = model(torch.randn(2,3,64,64))
        self.assertEqual(tuple(logits.shape), (2,len(ALL_LABELS)))
        logits.sum().backward()
        self.assertTrue(model[0].weight.grad.abs().sum().item()>0)

    def test_smoothing_and_reset(self):
        import torch
        model = network()
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].bias.zero_()
            model[-1].bias[ALL_LABELS.index("paper")] = 8
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"mock.pt"
            torch.save(dict(state=model.state_dict(),labels=ALL_LABELS),path)
            rec = TinyCNN(path)
        frame = np.zeros((280,280,3),np.uint8)
        rec.reset([frame],[0.])
        for t in (.1,.2,.3,.4):
            self.assertIsNone(rec.step(frame,t).gesture)
        self.assertEqual(rec.step(frame,.5).gesture,"paper")
        self.assertFalse(rec.step(frame,.9).confirmed)
        rec.reset([frame],[0.])
        self.assertFalse(rec.step(frame,1.).confirmed)
