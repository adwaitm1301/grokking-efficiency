"""Two-hidden-layer MLP, same shape as the one in Prieto et al. (width 200, no bias)."""
from torch import nn


def make_mlp(p=113, width=200):
    return nn.Sequential(
        nn.Linear(2 * p, width, bias=False), nn.ReLU(),
        nn.Linear(width, width, bias=False), nn.ReLU(),
        nn.Linear(width, p, bias=False),
    )
