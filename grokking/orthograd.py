"""Orthograd (Prieto et al., arXiv:2501.04697, section 5.1).

Removes from each weight tensor's gradient the part that points along the weights,
then rescales to the original gradient norm, as their MIT-licensed code does.
"""
import torch


@torch.no_grad()
def orthogonalize_(params):
    for p in params:
        if p.grad is None:
            continue
        # float32 here: the dot products overflow or underflow in float16
        dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        w, g = p.flatten().to(dtype), p.grad.flatten().to(dtype)
        orth = g - (w @ g) / (w @ w + 1e-30) * w
        orth *= g.norm() / (orth.norm() + 1e-30)
        p.grad.copy_(orth.view_as(p.grad))
