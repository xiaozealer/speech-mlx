"""Convert a PyTorch module built from standard layers into an equivalent MLX module (inference).

  mlx_model = convert(torch_model)      # mlx.nn.Module, weights copied, eval mode

What converts: Linear, Conv1d/2d (any stride, padding, dilation, groups), ConvTranspose1d/2d,
Embedding, LayerNorm (last dimension), RMSNorm, GroupNorm, BatchNorm1d/2d (running statistics), Dropout and Identity,
the usual activations (ReLU, GELU exact or tanh, SiLU, Tanh, Sigmoid, LeakyReLU, ELU, Softplus, Hardswish, Mish), and
Sequential / ModuleList / ModuleDict of those. The MLX model is channels-last: where the PyTorch model takes
[N, C, L] (or [N, C, H, W]) the MLX one takes [N, L, C] ([N, H, W, C]).

A module with its own forward() cannot be converted automatically, because its forward is code. convert() then
raises UnsupportedModule naming it. Either write its MLX counterpart (a mlx.nn.Module with the same attribute names)
and fill it with weights.load_torch_weights(), or register a converter: @register("MyBlock") def f(m, convert): ...
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from speech_mlx.port.weights import conv_weight, effective_weight, kind, to_np

CONVERTERS = {}


class UnsupportedModule(TypeError):
    pass


def register(*torch_type_names):
    """Decorator: fn(torch_module, convert) -> mlx.nn.Module, used for modules of these PyTorch class names."""
    def deco(fn):
        for n in torch_type_names:
            CONVERTERS[n] = fn
        return fn
    return deco


def _a(t):
    return mx.array(to_np(t))


def _int(v, what):
    if isinstance(v, str):
        raise UnsupportedModule(f"{what}: padding={v!r} is not converted (use integer padding)")
    return v


def _same(v):
    """PyTorch's (x, x) tuples -> x for MLX layers that take a single int; a real 2-D tuple is kept."""
    if isinstance(v, (tuple, list)):
        return v[0] if all(x == v[0] for x in v) else tuple(v)
    return v


@register("Linear")
def _linear(m, convert):
    out = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
    out.weight = _a(effective_weight(m))
    if m.bias is not None:
        out.bias = _a(m.bias)
    return out


@register("Conv1d", "Conv2d")
def _conv(m, convert):
    cls = nn.Conv1d if kind(m) == "Conv1d" else nn.Conv2d
    if m.padding_mode != "zeros":
        raise UnsupportedModule(f"{kind(m)}: padding_mode={m.padding_mode!r} is not converted")
    out = cls(m.in_channels, m.out_channels, _same(m.kernel_size), stride=_same(m.stride), padding=_same(_int(m.padding, kind(m))),
              dilation=_same(m.dilation), groups=m.groups, bias=m.bias is not None)
    out.weight = mx.array(conv_weight(m))
    if m.bias is not None:
        out.bias = _a(m.bias)
    return out


@register("ConvTranspose1d", "ConvTranspose2d")
def _conv_t(m, convert):
    cls = nn.ConvTranspose1d if kind(m) == "ConvTranspose1d" else nn.ConvTranspose2d
    op = m.output_padding
    if any(op if isinstance(op, (tuple, list)) else [op]):
        raise UnsupportedModule(f"{kind(m)}: output_padding is not converted")
    out = cls(m.in_channels, m.out_channels, _same(m.kernel_size), stride=_same(m.stride), padding=_same(m.padding),
              dilation=_same(m.dilation), bias=m.bias is not None)
    out.weight = mx.array(conv_weight(m))
    if m.bias is not None:
        out.bias = _a(m.bias)
    return out


@register("Embedding")
def _embedding(m, convert):
    out = nn.Embedding(m.num_embeddings, m.embedding_dim)
    out.weight = _a(m.weight)
    return out


@register("LayerNorm")
def _layernorm(m, convert):
    if len(m.normalized_shape) != 1:
        raise UnsupportedModule(f"LayerNorm over {tuple(m.normalized_shape)}: only the last dimension is converted")
    bias = m.bias is not None if m.elementwise_affine else False
    out = nn.LayerNorm(m.normalized_shape[0], eps=m.eps, affine=m.elementwise_affine, bias=bias)
    if m.elementwise_affine:
        out.weight = _a(m.weight)
        if bias:
            out.bias = _a(m.bias)
    return out


@register("RMSNorm")
def _rmsnorm(m, convert):
    eps = m.eps if m.eps is not None else float(np.finfo(np.float32).eps)
    out = nn.RMSNorm(m.normalized_shape[-1], eps=eps)
    if m.weight is not None:
        out.weight = _a(m.weight)
    return out


@register("GroupNorm")
def _groupnorm(m, convert):
    out = nn.GroupNorm(m.num_groups, m.num_channels, eps=m.eps, affine=m.affine, pytorch_compatible=True)
    if m.affine:
        out.weight, out.bias = _a(m.weight), _a(m.bias)
    return out


@register("BatchNorm1d", "BatchNorm2d")
def _batchnorm(m, convert):
    if not m.track_running_stats:
        raise UnsupportedModule("BatchNorm without running statistics is not converted (inference needs them)")
    out = nn.BatchNorm(m.num_features, eps=m.eps, affine=m.affine)
    if m.affine:
        out.weight, out.bias = _a(m.weight), _a(m.bias)
    out.running_mean, out.running_var = _a(m.running_mean), _a(m.running_var)
    out.eval()
    return out


@register("Dropout", "Dropout1d", "Dropout2d", "Identity", "AlphaDropout")
def _identity(m, convert):
    return nn.Identity()


@register("ReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "LeakyReLU", "ELU", "Softplus", "Hardswish", "Mish", "ReLU6")
def _act(m, convert):
    k = kind(m)
    if k == "GELU":
        return nn.GELU(approx="none" if m.approximate == "none" else "precise")
    if k == "LeakyReLU":
        return nn.LeakyReLU(m.negative_slope)
    if k == "ELU":
        return nn.ELU(m.alpha)
    if k == "Softplus":
        if m.beta != 1:
            raise UnsupportedModule("Softplus with beta != 1 is not converted")
        return nn.Softplus()
    return {"ReLU": nn.ReLU, "SiLU": nn.SiLU, "Tanh": nn.Tanh, "Sigmoid": nn.Sigmoid, "Hardswish": nn.Hardswish, "Mish": nn.Mish, "ReLU6": nn.ReLU6}[k]()


@register("Sequential")
def _sequential(m, convert):
    return nn.Sequential(*[convert(c, f"{k}") for k, c in m.named_children()])


def convert(module, _path=""):
    """An MLX module equivalent to `module` (inference; see the module text for what converts)."""
    k = kind(module)
    if k == "ModuleList":
        return [convert(c, f"{_path}.{i}") for i, c in enumerate(module)]
    if k == "ModuleDict":
        return {k: convert(c, f"{_path}.{k}") for k, c in module.items()}
    fn = CONVERTERS.get(k)
    if fn is None:
        raise UnsupportedModule(f"{_path or '<root>'}: {type(module).__module__}.{type(module).__name__} has its own forward(); write its MLX version "
                                "and fill it with speech_mlx.port.weights.load_torch_weights(), or register() a converter for it")
    out = fn(module, lambda c, p="": convert(c, f"{_path}.{p}" if _path else p))
    if isinstance(out, nn.Module):
        out.eval()
        mx.eval(out.parameters())
    return out
