"""Full-batch training loop with per-epoch logging of accuracy and energy."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import mnist
from .data import make_split
from .energy import get_meter
from .model import make_lenet, make_mlp
from .orthograd import orthogonalize_

FIELDS = ["epoch", "train_loss", "train_acc", "test_acc", "energy_j", "orthograd"]
DTYPES = {16: torch.float16, 32: torch.float32, 64: torch.float64}


def accuracy(logits, y, w):
    return float(((logits.argmax(1) == y).float() * w).sum())


def train(epochs, seed=0, lr=1e-3, sampled=None, out=None, ortho_start=None, bits=32,
          device="cpu", loss_constants=(), print_every=500, task="modadd", data_dir=None):
    """ortho_start: first epoch that uses Orthograd (None: never).
    loss_constants: [(epoch, value)] added to the loss from that epoch on, which is
    how the paper's text describes its intervention."""
    torch.manual_seed(seed)
    # tiny gradients become denormal floats late in training and are very slow on CPU;
    # 2 threads was the fastest setting for this small model on the machine used
    torch.set_flush_denormal(True)
    if device == "cpu":
        torch.set_num_threads(2)
    dtype = DTYPES[bits]
    if task == "mnist":
        (xtr, ytr, wtr), (xte, yte, wte) = mnist.load(data_dir, dtype=dtype, device=device)
        model = make_lenet().to(device=device, dtype=dtype)
    else:
        (xtr, ytr, wtr), (xte, yte, wte) = make_split(seed, sampled=sampled, dtype=dtype, device=device)
        wtr = wtr.to(dtype)
        model = make_mlp().to(device=device, dtype=dtype)
    params = list(model.parameters())
    # float16: AdamW's squared gradients underflow to zero and the run blows up, so the
    # optimizer keeps a float32 master copy (the usual mixed-precision arrangement)
    master = [p.detach().float().clone() for p in params] if bits == 16 else params
    opt = torch.optim.AdamW(master, lr=lr, betas=(0.9, 0.99), eps=1e-25, weight_decay=0.0)
    meter = get_meter(device)

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    rows = []
    for epoch in range(1, epochs + 1):
        use_ortho = ortho_start is not None and epoch >= ortho_start
        sync()
        before = meter.read()
        logits = model(xtr)
        if task == "mnist":  # 1/20000 is too small to hold accurately as a float16 weight
            loss = torch.nn.functional.cross_entropy(logits, ytr)
        else:
            loss = (torch.nn.functional.cross_entropy(logits, ytr, reduction="none") * wtr).sum()
        constant = sum(value for start, value in loss_constants if epoch >= start)
        model.zero_grad()
        (loss + constant).backward()
        if master is not params:
            for m, p in zip(master, params):
                m.grad = p.grad.float()
        if use_ortho:
            orthogonalize_(master)
        sync()
        spent = meter.read() - before
        # evaluate with the same weights as `logits`; its energy is not counted
        with torch.no_grad():
            test_acc = accuracy(model(xte), yte, wte)
        sync()
        before = meter.read()
        opt.step()
        if master is not params:
            with torch.no_grad():
                for m, p in zip(master, params):
                    p.copy_(m)
        sync()
        spent += meter.read() - before
        rows.append([epoch, loss.item(), accuracy(logits, ytr, wtr), test_acc, spent, int(use_ortho)])
        if print_every and epoch % print_every == 0:
            print("epoch %d loss %.4g train %.4f test %.4f energy %.3g J" % tuple(rows[-1][:5]), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows([[r[0]] + ["%.6g" % v for v in r[1:5]] + [r[5]] for r in rows])
        Path(out).with_suffix(".meter").write_text(meter.name + "\n")
    return np.array(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sampled", type=int, default=None, help="draw N pairs with replacement (paper: 100000)")
    ap.add_argument("--ortho_start", type=int, default=None)
    ap.add_argument("--bits", type=int, choices=sorted(DTYPES), default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--loss_constants", default="", help="epoch:value pairs, e.g. 50:1e2,100:1e4")
    ap.add_argument("--out", default="results/run.csv")
    ap.add_argument("--task", choices=["modadd", "mnist"], default="modadd")
    ap.add_argument("--data_dir", default="/content/sample_data", help="folder with the MNIST CSVs")
    a = ap.parse_args()
    constants = [(int(e), float(v)) for e, v in (item.split(":") for item in a.loss_constants.split(",") if item)]
    train(a.epochs, a.seed, a.lr, a.sampled, a.out, a.ortho_start, a.bits, a.device, constants,
          task=a.task, data_dir=a.data_dir)
