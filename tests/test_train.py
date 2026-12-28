import tempfile
import unittest
from pathlib import Path

import numpy as np

from grokking.energy import get_meter
from grokking.train import train


class TestTrain(unittest.TestCase):
    def test_short_run_learns_and_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.csv"
            rows = train(60, out=out, ortho_start=30, print_every=0)
            self.assertEqual(len(out.read_text().splitlines()), 61)
        self.assertLess(rows[-1, 1], rows[0, 1])
        self.assertEqual(int(rows[:, 5].sum()), 31)

    def test_energy_counter_increases(self):
        meter = get_meter("cpu")
        if meter.name == "none":
            self.skipTest("no energy counter on this machine")
        start = meter.read()
        sum(i * i for i in range(2_000_000))
        self.assertGreater(meter.read(), start)


if __name__ == "__main__":
    unittest.main()
