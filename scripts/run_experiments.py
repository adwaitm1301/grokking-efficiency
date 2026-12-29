"""Runs every experiment, one process at a time so energy readings don't mix.
Finished runs are skipped, so it can be stopped and restarted.

    python scripts/run_experiments.py short long leak          # CPU, float32/64
    python scripts/run_experiments.py short long --bits 16 --device cuda
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
ROOT = Path(__file__).resolve().parent.parent


def switch_epoch(seed, bits):
    """The paper picks a random epoch in [5000, 20000] per model and precision."""
    return int(np.random.default_rng([seed, bits]).integers(5000, 20001))


def plan(group, bits_list):
    for bits in bits_list:
        for seed in SEEDS:
            tag = "f%d_s%d" % (bits, seed)
            common = ["--seed", str(seed), "--bits", str(bits)]
            if group == "short":
                base = common + ["--epochs", "500"]
                yield "short_base_" + tag, base
                yield "short_ortho50_" + tag, base + ["--ortho_start", "50"]
                yield "short_const_" + tag, base + ["--loss_constants", "50:1e2,100:1e3,150:1e4"]
            elif group == "long":
                base = common + ["--epochs", "20000"]
                yield "long_base_" + tag, base
                yield "long_ortho_" + tag, base + ["--ortho_start", str(switch_epoch(seed, bits))]
            elif group == "mnist":  # a tenth of the paper's long schedule
                base = common + ["--task", "mnist", "--epochs", "2000"]
                yield "mnist_base_" + tag, base
                yield "mnist_ortho_" + tag, base + ["--ortho_start", str(switch_epoch(seed, bits) // 10)]
            elif group == "leak" and bits == 32:
                yield "leak_base_" + tag, common + ["--epochs", "2000", "--sampled", "100000"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("groups", nargs="+", choices=["short", "long", "leak", "mnist"])
    ap.add_argument("--bits", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--outdir", default="results/runs")
    a = ap.parse_args()
    # one precision at a time, so the cheap float32 runs finish first
    for bits in a.bits:
        for group in a.groups:
            for name, args in plan(group, [bits]):
                out = ROOT / a.outdir / (name + ".csv")
                if out.exists():
                    continue
                print("==", name, flush=True)
                subprocess.run([sys.executable, "-u", "-m", "grokking.train", "--device", a.device,
                                "--out", str(out)] + args, cwd=ROOT, check=True)
