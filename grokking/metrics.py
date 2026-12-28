"""Efficiency (the paper's Eq. 1), marginal efficiency and grokking detection."""
import numpy as np


def mean_accuracy(train_acc, test_acc):
    return (np.asarray(train_acc) + np.asarray(test_acc)) / 2


def efficiency(train_acc, test_acc, energy_j):
    """Mean of train and test accuracy divided by all energy used so far."""
    return mean_accuracy(train_acc, test_acc) / np.cumsum(energy_j)


def marginal_efficiency(train_acc, test_acc, energy_j, window=100):
    """Accuracy gained per joule over the last `window` epochs (NaN before that)."""
    acc = mean_accuracy(train_acc, test_acc)
    cum = np.cumsum(energy_j)
    out = np.full(len(acc), np.nan)
    out[window:] = (acc[window:] - acc[:-window]) / (cum[window:] - cum[:-window])
    return out


def grok_epoch(train_acc, test_acc, start=0, high=0.9, gap=0.3):
    """First epoch index after `start` with test accuracy >= high, provided the model
    had earlier memorised the training set (train >= 0.95) with a train-test gap."""
    train_acc, test_acc = np.asarray(train_acc), np.asarray(test_acc)
    overfit = np.flatnonzero((train_acc >= 0.95) & (train_acc - test_acc >= gap))
    if len(overfit) == 0:
        return None
    later = np.flatnonzero(test_acc >= high)
    later = later[later >= max(start, overfit[0])]
    return int(later[0]) if len(later) else None
