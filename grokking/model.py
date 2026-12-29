"""Two-hidden-layer MLP, same shape as the one in Prieto et al. (width 200, no bias)."""
from torch import nn


def make_mlp(p=113, width=200):
    return nn.Sequential(
        nn.Linear(2 * p, width, bias=False), nn.ReLU(),
        nn.Linear(width, width, bias=False), nn.ReLU(),
        nn.Linear(width, p, bias=False),
    )


def make_lenet():
    """LeNet-5 shape with ReLU and max pooling, for 28x28 images."""
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(400, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),
    )
