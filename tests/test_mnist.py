import tempfile
import unittest
from pathlib import Path

import numpy as np

from grokking import mnist
from grokking.train import train


class MnistTest(unittest.TestCase):
    """Uses a tiny fake copy of the CSV files, not real MNIST."""

    def test_load_and_train(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            for name in mnist.FILES:
                rows = np.column_stack([rng.integers(0, 10, 32), rng.integers(0, 256, (32, 784))])
                np.savetxt(Path(tmp) / name, rows, fmt="%d", delimiter=",")
            (x, y, w), _ = mnist.load(tmp)
            self.assertEqual(tuple(x.shape), (32, 1, 28, 28))
            self.assertLessEqual(float(x.max()), 1.0)
            self.assertAlmostEqual(float(w.sum()), 1.0, places=5)
            rows = train(3, task="mnist", data_dir=tmp, ortho_start=2, print_every=0)
            self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()
