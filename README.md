# grokking-efficiency

A scaled-down re-implementation of Cueto-Mendoza and Kelleher,
["Deep Neural Networks Training Efficiency: Does Grokking Modify its Dynamics?"](https://arxiv.org/abs/2611.18396)
(the authors released no code). Work in progress.

```
pip install -r requirements.txt
python -m unittest
python -m grokking.train --epochs 500
```

Choices the paper leaves open, and one problem in its data description, are in
[docs/paper_vs_my_choices.md](docs/paper_vs_my_choices.md).
