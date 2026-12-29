"""MNIST from the CSV files that ship with Colab (/content/sample_data), so nothing is
downloaded. Each row is label, then 784 pixel values from 0 to 255."""
from pathlib import Path

import numpy as np
import torch

FILES = ("mnist_train_small.csv", "mnist_test.csv")


def load(data_dir, dtype=torch.float32, device="cpu"):
    """Returns ((x, y, w), (x, y, w)) for train and test; the weights sum to 1."""
    splits = []
    for name in FILES:
        d = np.loadtxt(Path(data_dir) / name, delimiter=",", dtype=np.float32)
        x = torch.from_numpy(d[:, 1:] / 255.0).view(-1, 1, 28, 28).to(device=device, dtype=dtype)
        y = torch.from_numpy(d[:, 0]).long().to(device)
        splits.append((x, y, torch.full((len(y),), 1.0 / len(y), device=device)))
    return tuple(splits)
