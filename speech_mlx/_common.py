"""Helpers shared by the MLX modules: torch weights -> numpy (weight norm folded in)."""
import numpy as np


def to_np(t):
    return np.asarray(t.detach().float().cpu().numpy())


def weight(m):
    """The weight of a torch module, with torch.nn.utils.weight_norm folded in when the module still has it."""
    if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
        import torch

        return torch._weight_norm(m.weight_v, m.weight_g, 0)
    return m.weight
