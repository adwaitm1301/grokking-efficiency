import unittest

import numpy as np
import torch

from grokking.metrics import efficiency, grok_epoch, marginal_efficiency
from grokking.model import make_mlp
from grokking.orthograd import orthogonalize_


class TestOrthograd(unittest.TestCase):
    def test_orthogonal_and_same_norm(self):
        torch.manual_seed(0)
        for dtype in (torch.float32, torch.float64):
            w = torch.nn.Parameter(torch.randn(20, 30, dtype=dtype))
            w.grad = torch.randn(20, 30, dtype=dtype)
            norm = w.grad.norm()
            orthogonalize_([w])
            self.assertAlmostEqual(float((w.grad * w.detach()).sum()), 0.0, places=3)
            self.assertAlmostEqual(float(w.grad.norm() / norm), 1.0, places=5)


class TestLossConstant(unittest.TestCase):
    def test_adding_a_constant_leaves_gradients_unchanged(self):
        torch.manual_seed(0)
        model = make_mlp(p=11, width=16)
        x, y = torch.rand(8, 22), torch.randint(0, 11, (8,))
        grads = []
        for constant in (0.0, 1e30):
            model.zero_grad()
            (torch.nn.functional.cross_entropy(model(x), y) + constant).backward()
            grads.append([p.grad.clone() for p in model.parameters()])
        for a, b in zip(*grads):
            self.assertTrue(torch.equal(a, b))


class TestMetrics(unittest.TestCase):
    def test_efficiency(self):
        self.assertTrue(np.allclose(efficiency([0.5, 1], [0.1, 0.2], [2, 2]), [0.15, 0.15]))

    def test_marginal_efficiency(self):
        out = marginal_efficiency([0, 0.2, 0.4], [0, 0.2, 0.4], [1, 2, 2], window=1)
        self.assertTrue(np.isnan(out[0]))
        self.assertTrue(np.allclose(out[1:], [0.1, 0.1]))

    def test_grok_epoch(self):
        train = [0.2, 1, 1, 1, 1]
        self.assertEqual(grok_epoch(train, [0.1, 0.1, 0.2, 0.95, 1]), 3)
        self.assertIsNone(grok_epoch(train, [0.1, 0.1, 0.2, 0.3, 0.4]))
        # train and test rising together is not grokking
        self.assertIsNone(grok_epoch([0.5, 0.96, 1], [0.5, 0.95, 1]))


if __name__ == "__main__":
    unittest.main()
