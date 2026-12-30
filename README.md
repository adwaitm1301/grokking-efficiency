# grokking-efficiency

A scaled-down re-implementation of Cueto-Mendoza and Kelleher,
["Deep Neural Networks Training Efficiency: Does Grokking Modify its Dynamics?"](https://arxiv.org/abs/2611.18396).
The authors released no code. A small MLP learns `(a + b) mod 113`, with per-epoch
accuracy, CPU energy and efficiency logged, plus a browser demo: **Stop or keep training?**

**Short version:** on my setup Orthograd raised test accuracy but did not produce full
grokking within 20,000 epochs, so I could not test the paper's claim about efficiency
*during* grokking.

## How it works

A small network trains on 60% of all pairs and is tested on the other 40%. The energy
used by each training step is recorded.

## Results (float32, 3 seeds, mean ± sample standard deviation)

500 epochs:

| Run | Final test accuracy |
|---|---|
| Baseline | 0.0176 ± 0.0042 |
| Literal "add a big constant to the loss" | 0.0176 ± 0.0042 (same as baseline) |
| Orthograd from epoch 50 | 0.4225 ± 0.0758 |

20,000 epochs, Orthograd switched on at epoch 11,925 / 14,414 / 13,403:

| | Baseline | Orthograd |
|---|---|---|
| Final test accuracy | 0.1879 ± 0.0139 | 0.2690 ± 0.0192 |
| Test accuracy gained after the switch epoch | 0.0116 ± 0.0176 | 0.0927 ± 0.0103 |
| Efficiency at the end ÷ efficiency at the switch | 0.655 ± 0.085 | 0.699 ± 0.109 |

Train accuracy ends at 1.0 in every run. The last two rows use a 401-epoch running median.

![long runs](results/plots/long_f32.png)

Full numbers: [summary.csv](results/summary.csv), [aggregate.csv](results/aggregate.csv).

## float64 (partial)

500 epochs, 3 seeds: baseline 0.0172 ± 0.0039 test accuracy, Orthograd from epoch 50
0.4559 ± 0.1992.

20,000 epochs, **one seed only** (Orthograd on at epoch 11,463):

| | Baseline | Orthograd |
|---|---|---|
| Final test accuracy | 0.3812 | 0.4143 |
| Test accuracy gained after the switch epoch | 0.028 | 0.0621 |

That float64 baseline ends about twice as high as the float32 baselines (0.1879). This
fits the idea that numerical precision holds back generalisation here (Prieto et al.),
but it is a single seed.

![long float64 run](results/plots/long_f64.png)

## Compared with the paper

| Paper | Here |
|---|---|
| Grokking appears a few dozen epochs after Orthograd starts (their Table 2) | No sudden jump in the 5,586 to 8,075 epochs after the switch |
| Efficiency stays monotonic through grokking | After smoothing, efficiency keeps falling after the switch (largest climb: 2.8%). This is not a test of their claim, since grokking did not happen |
| 100,000 pairs, 60/40 split | p = 113 has only 12,769 distinct pairs. Run literally, test accuracy reaches 0.9999 to 1.0 by 2,000 epochs because about 99% of test samples are also in training |
| Adding a big constant to the loss | Cannot change gradients. I use Prieto et al.'s Orthograd gradient projection |

I have not tested why grokking did not appear. Optimizer settings, layer sizes and the
train fraction are not given in the paper, and any of them could matter. Details:
[docs/paper_vs_my_choices.md](docs/paper_vs_my_choices.md).

## Marginal efficiency (my addition)

Marginal efficiency is extra mean accuracy per extra joule over the last 200 epochs.
Here it is dominated by short training spikes and their recoveries, in both baseline and
Orthograd runs, so on its own it was not a useful "stop now" signal. There was no grokking
event for it to detect.

I make no claim that the idea is new. Stopping on accuracy gain per unit of energy already
exists, for example in this unreviewed project:
[energy-aware-early-stopping](https://github.com/abhave33/energy-aware-early-stopping).
I did not find a paper using it to study grokking, but my search was limited (Google
Scholar blocked it).

## Demo

**[Try it in your browser](https://adwaitm1301.github.io/grokking-efficiency/demo/)**
(source: [demo/index.html](demo/index.html)). It shows the float32 and float64 long runs. Pick a
run and a stopping epoch to see accuracy, energy, efficiency, marginal efficiency and a
scaled-up cost, carbon and battery figure. The scaling is plain multiplication with
example prices.

## Run it

```
pip install -r requirements.txt
python -m unittest
python scripts/run_experiments.py short long leak --bits 32
python scripts/analyze.py
```

The 20,000-epoch runs took roughly 45 minutes to over an hour each on my laptop
(i7-1255U). float16 is meant for a GPU:
[Colab notebook](https://colab.research.google.com/github/adwaitm1301/grokking-efficiency/blob/main/notebooks/colab.ipynb).

## Limitations

- **Grokking was not reproduced**, so the main question of the paper is still open here.
- **Energy is noisy.** It is the CPU package counter, which includes every program on the
  machine. Identical workloads differed by several times, and the 20,000-epoch totals
  range from 11.6 to 37.8 kJ. Do not compare energy or efficiency between runs.
- RAM, screen, disk and power-supply losses are not measured.
- 3 seeds, one model, one task, one machine.
- float16 results are missing (no free Colab GPU so far), and the float64 long runs have
  only one finished seed.
- MNIST / LeNet is implemented (`--task mnist`, run by the Colab notebook) but has not
  been run, so there are no results for it.

## References

- Cueto-Mendoza and Kelleher, [arXiv:2611.18396](https://arxiv.org/abs/2611.18396)
- Cueto-Mendoza and Kelleher, efficiency framework, [arXiv:2409.07925](https://arxiv.org/abs/2409.07925)
- Prieto et al., "Grokking at the Edge of Numerical Stability", ICLR 2025,
  [arXiv:2501.04697](https://arxiv.org/abs/2501.04697),
  [code](https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability)
- Power et al., the original grokking paper, [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
