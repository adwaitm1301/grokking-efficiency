# Paper vs. my choices

Paper: Cueto-Mendoza and Kelleher, "Deep Neural Networks Training Efficiency: Does
Grokking Modify its Dynamics?", [arXiv:2611.18396v1](https://arxiv.org/abs/2611.18396).
No code was released. Reference code: Prieto et al.,
[arXiv:2501.04697](https://arxiv.org/abs/2501.04697) (ICLR 2025),
[repository](https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability)
(MIT, read at commit 720d244). The paper says its experiments are based on that code base.

## Things the paper does not give

| Detail | My value | Why |
|---|---|---|
| MLP shape | 226 → 200 → 200 → 113, ReLU, no bias | Prieto et al.'s modular-arithmetic MLP |
| Input encoding | two concatenated one-hot vectors | Prieto et al. |
| Optimizer | AdamW | Prieto et al.'s default |
| Learning rate | 0.001 | Between the 0.0005 and 0.005 used in Prieto et al.'s MLP scripts |
| Betas / eps | (0.9, 0.99) / 1e-25 | Prieto et al.'s defaults |
| Weight decay | 0 | Prieto et al.'s default; decay could cause grokking by itself |
| Batch size | full batch | Prieto et al. only support full batch |
| Seeds | 0, 1, 2 | the paper averages 3 runs in its long experiments |

## Where the description does not work as written

**100,000 pairs.** With p = 113 there are only 113² = 12,769 different pairs, so
100,000 pairs must repeat. Splitting them 60/40 afterwards puts about 99% of the test
samples in the training set too (measured: 98.99%, 99.16%, 99.09% for seeds 0-2), so
"test accuracy" would not measure generalisation. My main experiments split the 12,769
distinct pairs 60/40 (7,661 / 5,108). The literal version is kept as
`--sampled 100000`; repeated pairs are stored once with a weight, which gives the same
mean loss and accuracy.

**Split fraction.** The paper says 60/40. Prieto et al.'s main results use 40% for
training. I follow the paper.

## Orthograd

The paper describes "injecting (adding) big constant values into the loss function" and
also says the algorithm projects the gradient. These are different things. Adding a
constant to the loss does not change any gradient (`tests/test_method.py` checks this),
so on its own it cannot change training. Prieto et al.'s Orthograd is the projection: for
each weight tensor, remove the gradient component along the weights, then rescale to the
old norm (their code). I use that, switched on at a chosen epoch. The literal version is
run too (`short_const_*`: 100, 1000 and 10000 added from epochs 50, 100 and 150; the paper
gives no magnitudes).

| Detail | My value | Why |
|---|---|---|
| Short runs | 500 epochs: baseline, Orthograd from 50, literal constants | paper's 50/100/150 schedule |
| Long runs | 20,000 epochs: baseline, Orthograd from a random epoch in [5000, 20000] | paper; drawn per seed and precision |
| float16 | GPU only (`notebooks/colab.ipynb`); network in float16, AdamW state in a float32 master copy (pure float16 AdamW diverges: squared gradients underflow) | about 2 s per epoch on my CPU |
| CPU settings | 2 threads, denormals flushed to zero | fastest on my laptop |

## Energy

| Where | Source | Covers | Misses |
|---|---|---|---|
| My laptop (i7-1255U, Windows 11) | Windows "Energy Meter" counter (Intel RAPL) | CPU package, plus DRAM counter (reads 0 here) | RAM, disk, screen, power-supply loss |
| Colab GPU | NVML total-energy counter | GPU board | CPU, RAM, cooling |

Only the training step is counted (forward, backward, projection, update), not test
evaluation. The counters include whatever else the machine is doing, so energy is noisy
and not comparable between machines. The paper does not name its tool or hardware.

## Analysis choices

| Detail | My value | Why |
|---|---|---|
| Marginal efficiency window | 200 epochs | long enough to average over per-epoch energy noise |
| Smoothing for after-switch numbers | running median, 401 epochs | AdamW runs have short loss spikes; without smoothing, each recovery counts as a large "rise" in efficiency |
