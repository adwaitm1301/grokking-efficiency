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
