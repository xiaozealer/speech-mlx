"""MLX pieces shared by the wav2vec2-family models (emotion2vec+ large, UTMOS22's wav2vec2 base): torch weights -> MLX,
1-D convolutions in MLX's channels-last layout, layer norm, exact GELU, and multi-head attention with an additive bias."""
import math

import mlx.core as mx
import numpy as np

from speech_mlx._common import to_np


def a(t):
    return mx.array(to_np(t))


def conv_weight(m):
    """A torch Conv1d's weight [O, I/g, K] as MLX's [O, K, I/g], with weight norm (any dim) folded in."""
    w = m.weight
    if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
        import torch

        dim = next((h.dim for h in m._forward_pre_hooks.values() if getattr(h, "name", None) == "weight"), 0)
        w = torch._weight_norm(m.weight_v, m.weight_g, dim)
    return mx.array(np.ascontiguousarray(to_np(w).transpose(0, 2, 1)))


def conv(m):
    if m.dilation[0] != 1:
        raise ValueError("dilated conv not supported")
    return {"w": conv_weight(m), "b": a(m.bias) if m.bias is not None else None, "stride": m.stride[0],
            "pad": m.padding[0], "groups": m.groups}


def run_conv(p, x):
    """x [B, T, C] -> [B, T', O]."""
    y = mx.conv1d(x, p["w"], stride=p["stride"], padding=p["pad"], groups=p["groups"])
    return y + p["b"] if p["b"] is not None else y


def lin(m):
    return (a(m.weight).T, a(m.bias) if m.bias is not None else None)


def apply(p, x):
    y = x @ p[0]
    return y + p[1] if p[1] is not None else y


def ln(m):
    w = a(m.weight) if getattr(m, "weight", None) is not None else None
    b = a(m.bias) if getattr(m, "bias", None) is not None else None
    return (w, b, float(m.eps))


def norm(p, x):
    return mx.fast.layer_norm(x, p[0], p[1], p[2])


def gelu(x):
    """Exact (erf) GELU, as torch.nn.GELU()."""
    return 0.5 * x * (1 + mx.erf(x / math.sqrt(2)))


def attention(x, qkv, out, heads, scale, bias=None):
    """Self-attention: x [B, N, C], fused or separate q/k/v projections, additive bias [B or 1, H, N, N] or None."""
    B, N, C = x.shape
    if isinstance(qkv, tuple) and len(qkv) == 3 and isinstance(qkv[0], tuple):
        q, k, v = (apply(p, x) for p in qkv)
    else:
        q, k, v = mx.split(apply(qkv, x), 3, axis=-1)
    q, k, v = (t.reshape(B, N, heads, C // heads).transpose(0, 2, 1, 3) for t in (q, k, v))
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=bias)
    return apply(out, o.transpose(0, 2, 1, 3).reshape(B, N, C))
