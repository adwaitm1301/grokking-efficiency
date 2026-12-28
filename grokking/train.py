"""Full-batch training loop with per-epoch logging."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .data import make_split
from .model import make_mlp

FIELDS = ["epoch", "train_loss", "train_acc", "test_acc"]


def accuracy(logits, y, w):
    return float(((logits.argmax(1) == y).float() * w).sum())


def train(epochs, seed=0, lr=1e-3, sampled=None, out=None, print_every=100):
    torch.manual_seed(seed)
    (xtr, ytr, wtr), (xte, yte, wte) = make_split(seed, sampled=sampled)
    model = make_mlp()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-25, weight_decay=0.0)
    rows = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        logits = model(xtr)
        loss = (torch.nn.functional.cross_entropy(logits, ytr, reduction="none") * wtr).sum()
        with torch.no_grad():
            test_acc = accuracy(model(xte), yte, wte)
        rows.append([epoch, loss.item(), accuracy(logits, ytr, wtr), test_acc])
        loss.backward()
        opt.step()
        if print_every and epoch % print_every == 0:
            print("epoch %d loss %.4g train %.4f test %.4f" % tuple(rows[-1]), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(rows)
    return np.array(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sampled", type=int, default=None, help="draw N pairs with replacement (paper: 100000)")
    ap.add_argument("--out", default="results/baseline.csv")
    a = ap.parse_args()
    train(a.epochs, a.seed, a.lr, a.sampled, a.out)
