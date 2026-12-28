# grokking-efficiency

A scaled-down re-implementation of Cueto-Mendoza and Kelleher,
["Deep Neural Networks Training Efficiency: Does Grokking Modify its Dynamics?"](https://arxiv.org/abs/2611.18396)
(the authors released no code). Work in progress.

```
pip install -r requirements.txt
python -m unittest
python -m grokking.train --epochs 500
```

## How it works

A small network learns `(a + b) mod 113`. It trains on 60% of all pairs and is
tested on the other 40%, and the energy used by each training step is recorded.

## Results

First run (float32, seed 0, 500 epochs), from
[results/baseline_seed0.csv](results/baseline_seed0.csv):

| Train accuracy | Test accuracy | Guessing |
|---|---|---|
| 99.99% | 1.17% | 0.88% (1 in 113) |

The network has memorised the training pairs and has not generalised. A rerun on
another setup gave 1.47% test accuracy, so expect small differences.

**TODO: no grokking or energy results yet.** To produce them:

```
python scripts/run_experiments.py short long
python scripts/analyze.py
```

## Limitations

- One seed and one short run so far.
- A smaller setup than a full study, with several values the paper does not give.
- Energy counters include whatever else the machine is doing.

Choices the paper leaves open, and one problem in its data description, are in
[docs/paper_vs_my_choices.md](docs/paper_vs_my_choices.md).
