"""Turns the per-epoch CSVs into summary tables, plots and the demo's data file.

    python scripts/analyze.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from grokking.metrics import efficiency, grok_epoch, marginal_efficiency  # noqa: E402

RES = ROOT / "results"
NAME = re.compile(r"(short|long|leak|mnist)_(base|ortho50|ortho|const)_f(\d+)_s(\d+)$")
WINDOW = 200  # epochs used for marginal efficiency


def load():
    runs = []
    for path in sorted(list(RES.glob("runs/*.csv")) + list(RES.glob("colab/*.csv"))):
        match = NAME.match(path.stem)
        if not match:
            continue
        group, kind, bits, seed = match.groups()
        d = np.genfromtxt(path, delimiter=",", names=True)
        on = np.flatnonzero(d["orthograd"] == 1)
        runs.append(dict(group=group, kind=kind, bits=int(bits), seed=int(seed), d=d,
                         switch=int(on[0]) if len(on) else None,
                         eff=efficiency(d["train_acc"], d["test_acc"], d["energy_j"]),
                         meff=marginal_efficiency(d["train_acc"], d["test_acc"], d["energy_j"], WINDOW)))
    return runs


def smooth(values, window=401):
    """Running median. It removes the short loss spikes, whose recoveries look like gains."""
    padded = np.pad(values, window // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def rise_after(eff, start):
    """Largest relative climb of the smoothed efficiency curve from a low point, after `start`."""
    tail = smooth(eff)[start:]
    return float((tail / np.minimum.accumulate(tail)).max() - 1)


def summarise(run, switch_for_control):
    d, start = run["d"], run["switch"]
    # baselines are measured from the same epoch as the matching Orthograd run
    ref = start if start is not None else switch_for_control
    grok = grok_epoch(d["train_acc"], d["test_acc"], ref or 0)
    row = dict(group=run["group"], kind=run["kind"], bits=run["bits"], seed=run["seed"],
               orthograd_epoch="" if start is None else start + 1,
               grok_epoch="" if grok is None else grok + 1,
               final_train=round(float(d["train_acc"][-1]), 4),
               final_test=round(float(d["test_acc"][-1]), 4),
               energy_kj=round(float(d["energy_j"].sum()) / 1000, 3),
               efficiency_rise_pct="", test_gain_after="", eff_end_over_switch="")
    if run["group"] in ("long", "mnist") and ref is not None and ref >= 500:
        row["efficiency_rise_pct"] = round(100 * rise_after(run["eff"], ref), 2)
        row["test_gain_after"] = round(float(smooth(d["test_acc"])[-1] - smooth(d["test_acc"])[ref]), 4)
        row["eff_end_over_switch"] = round(float(smooth(run["eff"])[-1] / smooth(run["eff"])[ref]), 3)
    return row


def plot(runs, group, bits):
    chosen = [r for r in runs if r["group"] == group and r["bits"] == bits]
    if not chosen:
        return
    kinds = sorted({r["kind"] for r in chosen})
    seeds = sorted({r["seed"] for r in chosen})
    colors = dict(base="#0072B2", ortho="#D55E00", ortho50="#D55E00", const="#009E73")
    panels = [("test accuracy", lambda r: r["d"]["test_acc"]), ("efficiency (1/J)", lambda r: r["eff"]),
              ("marginal efficiency (1/J)", lambda r: r["meff"])]
    # one column per seed, because each seed switches Orthograd on at a different epoch
    fig, axes = plt.subplots(3, len(seeds), figsize=(4.2 * len(seeds), 8), squeeze=False, sharex=True)
    for col, seed in enumerate(seeds):
        for r in [r for r in chosen if r["seed"] == seed]:
            x = np.arange(1, len(r["eff"]) + 1)
            for row, (_, get) in enumerate(panels):
                axes[row][col].plot(x, get(r), color=colors[r["kind"]], lw=1,
                                    ls="--" if r["kind"] == "const" else "-", label=r["kind"])
                if r["switch"] is not None:
                    axes[row][col].axvline(r["switch"] + 1, color="grey", lw=0.8, ls=":")
        axes[0][col].set_title("seed %d" % seed)
        axes[1][col].set_yscale("log")
        axes[2][col].set_yscale("symlog", linthresh=1e-5)
        axes[2][col].set_xlabel("epoch")
    for row, (label, _) in enumerate(panels):
        axes[row][0].set_ylabel(label)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("%s runs, float%d (kinds: %s; dotted line: Orthograd on)" % (group, bits, ", ".join(kinds)))
    fig.tight_layout()
    fig.savefig(RES / "plots" / ("%s_f%d.png" % (group, bits)), dpi=110)
    plt.close(fig)


def demo_data(runs, step=20):
    out = []
    for r in runs:
        if r["group"] != "long":
            continue
        d, n = r["d"], len(r["eff"])
        idx = np.unique(np.append(np.arange(step - 1, n, step), n - 1))

        def pick(values):
            return [None if np.isnan(v) else float("%.5g" % v) for v in np.asarray(values)[idx]]

        out.append(dict(kind=r["kind"], bits=r["bits"], seed=r["seed"],
                        switch=None if r["switch"] is None else r["switch"] + 1,
                        epoch=(idx + 1).tolist(), train=pick(d["train_acc"]), test=pick(d["test_acc"]),
                        energy=pick(np.cumsum(d["energy_j"])), eff=pick(r["eff"]), meff=pick(r["meff"])))
    (ROOT / "demo" / "data.js").write_text("const RUNS = %s;\n" % json.dumps(out, separators=(",", ":")))


def main():
    runs = load()
    if not runs:
        sys.exit("no runs found")
    switches = {(r["group"], r["bits"], r["seed"]): r["switch"] for r in runs if r["kind"] == "ortho"}
    rows = [summarise(r, switches.get((r["group"], r["bits"], r["seed"]))) for r in runs]
    with open(RES / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    table = []
    for key in sorted({(r["group"], r["kind"], r["bits"]) for r in rows}):
        same = [r for r in rows if (r["group"], r["kind"], r["bits"]) == key]
        line = dict(group=key[0], kind=key[1], bits=key[2], seeds=len(same),
                    grokked=sum(r["grok_epoch"] != "" for r in same))
        for field in ("final_test", "energy_kj", "efficiency_rise_pct", "test_gain_after", "eff_end_over_switch"):
            values = [float(r[field]) for r in same if r[field] != ""]
            line[field + "_mean"] = round(float(np.mean(values)), 4) if values else ""
            line[field + "_std"] = round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else ""
        table.append(line)
    with open(RES / "aggregate.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    (RES / "plots").mkdir(exist_ok=True)
    for group in ("short", "long", "mnist"):
        for bits in (16, 32, 64):
            plot(runs, group, bits)
    demo_data(runs)
    for line in table:
        print(line)


if __name__ == "__main__":
    main()
