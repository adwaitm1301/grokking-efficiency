"""Modular addition: (a, b) -> (a + b) mod p, inputs as two concatenated one-hot vectors."""
import numpy as np
import torch

P = 113


def all_pairs(p=P):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1)


def encode(pairs, p=P, dtype=torch.float32):
    x = torch.zeros(len(pairs), 2 * p, dtype=dtype)
    rows = torch.arange(len(pairs))
    x[rows, torch.as_tensor(pairs[:, 0])] = 1
    x[rows, p + torch.as_tensor(pairs[:, 1])] = 1
    return x


def split_indices(seed, train_frac=0.6, p=P, sampled=None):
    """Indices into all_pairs(p) plus how often each one occurs, for train and test.

    sampled=None: the p*p distinct pairs, split so train and test never overlap.
    sampled=N: draw N pairs with replacement and then split them (the paper's
    literal 100,000-pair description); the same pair can land on both sides.
    """
    rng = np.random.default_rng(seed)
    n = p * p
    items = rng.permutation(n) if sampled is None else rng.integers(0, n, sampled)
    cut = int(round(train_frac * len(items)))
    out = []
    for part in (items[:cut], items[cut:]):
        idx, count = np.unique(part, return_counts=True)
        out.append((idx, count))
    return out[0], out[1]


def make_split(seed, train_frac=0.6, p=P, sampled=None, dtype=torch.float32, device="cpu"):
    """Returns (x, y, weight) for train and for test.

    Weights are multiplicities scaled to sum to 1, so a weighted mean over
    distinct pairs equals the plain mean over the sampled data.
    """
    pairs = all_pairs(p)
    out = []
    for idx, count in split_indices(seed, train_frac, p, sampled):
        chosen = pairs[idx]
        x = encode(chosen, p, dtype).to(device)
        y = torch.as_tensor(chosen.sum(axis=1) % p).to(device)
        w = torch.as_tensor(count / count.sum(), dtype=torch.float32).to(device)
        out.append((x, y, w))
    return out[0], out[1]
