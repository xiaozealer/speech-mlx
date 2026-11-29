"""PyTorch weights in MLX's layouts.

MLX convolutions are channels-last: Conv1d weights are [out, kernel, in / groups] (PyTorch: [out, in / groups, kernel]),
Conv2d [out, kh, kw, in / groups], ConvTranspose1d [out, kernel, in] (PyTorch: [in, out / groups, kernel]). Linear,
Embedding and norm weights keep PyTorch's shapes. Weight norm is folded into a plain weight (both the old
torch.nn.utils.weight_norm and the parametrizations form).
"""
import re

import mlx.core as mx
import numpy as np


def kind(m):
    """The PyTorch class name of a module, seen through torch.nn.utils.parametrize (ParametrizedConv1d -> Conv1d)."""
    name = type(m).__name__
    return name[len("Parametrized"):] if name.startswith("Parametrized") else name


def to_np(t):
    """A tensor (any device, any float dtype) -> float32 numpy (integer tensors keep their type)."""
    t = t.detach().cpu()
    if t.is_floating_point():
        t = t.float()
    return np.asarray(t.numpy())


def effective_weight(m, name="weight"):
    """The weight a module computes with: weight norm folded in when the module has it (either form)."""
    import torch

    par = getattr(m, "parametrizations", None)
    if par is not None and name in par:
        return getattr(m, name)  # parametrize computes it
    g, v = getattr(m, f"{name}_g", None), getattr(m, f"{name}_v", None)
    if g is not None and v is not None:
        dim = next((h.dim for h in m._forward_pre_hooks.values() if getattr(h, "name", None) == name), 0)
        return torch._weight_norm(v, g, dim)
    return getattr(m, name)


def conv_weight(m):
    """A PyTorch Conv1d / Conv2d / Conv3d / ConvTranspose1d / ConvTranspose2d weight in MLX's layout (numpy)."""
    w = to_np(effective_weight(m))
    k = kind(m)
    if k in ("Conv1d", "Conv2d", "Conv3d"):
        return np.ascontiguousarray(np.moveaxis(w, 1, -1))  # [out, in/g, *k] -> [out, *k, in/g]
    if k.startswith("ConvTranspose"):
        if m.groups != 1:
            raise NotImplementedError("grouped transposed convolutions are not converted")
        return np.ascontiguousarray(np.moveaxis(np.swapaxes(w, 0, 1), 1, -1))  # [in, out, *k] -> [out, *k, in]
    raise TypeError(f"not a convolution: {k}")


def module_arrays(m):
    """{parameter name: numpy array in MLX layout} for one PyTorch leaf module (its own parameters and buffers)."""
    out = {}
    if kind(m).startswith(("Conv1d", "Conv2d", "Conv3d", "ConvTranspose")):
        out["weight"] = conv_weight(m)
    elif getattr(m, "weight", None) is not None or hasattr(m, "weight_g") or getattr(m, "parametrizations", None) is not None:
        w = effective_weight(m)
        if w is not None:
            out["weight"] = to_np(w)
    for name, p in m.named_parameters(recurse=False):
        if name not in ("weight", "weight_g", "weight_v") and p is not None and not name.startswith("parametrizations"):
            out[name] = to_np(p)
    for name, b in m.named_buffers(recurse=False):
        if b is not None and name != "num_batches_tracked":
            out[name] = to_np(b)
    return out


def torch_arrays(model):
    """{dotted name: numpy array in MLX layout} for every leaf of a PyTorch module (parametrization internals skipped)."""
    out = {}
    for path, m in model.named_modules():
        if ".parametrizations" in f".{path}" or path.endswith("parametrizations"):
            continue
        for k, v in module_arrays(m).items():
            out[f"{path}.{k}" if path else k] = v
    return out


def _candidates(name):
    """The name as PyTorch writes it, and as mlx.nn.Sequential writes it (children under `layers`)."""
    yield name
    yield re.sub(r"(^|\.)(\d+)(?=\.)", r"\1layers.\2", name)


def load_torch_weights(mlx_module, torch_module, strict=True, rename=None):
    """Copy a PyTorch module's weights into an MLX module whose parameters have the same names (mlx.nn.Sequential's
    `layers.N` is matched to PyTorch's `N`; `rename(name) -> name` handles anything else). Shapes must match after the
    layout conversion. Returns the list of PyTorch names that were not used (empty when everything matched)."""
    from mlx.utils import tree_flatten

    targets = dict(tree_flatten(mlx_module.parameters()))
    arrays, unused = {}, []
    for name, value in torch_arrays(torch_module).items():
        name2 = rename(name) if rename else name
        hit = next((c for c in _candidates(name2) if c in targets), None)
        if hit is None:
            unused.append(name)
            continue
        if tuple(targets[hit].shape) != value.shape:
            raise ValueError(f"{name} -> {hit}: PyTorch {value.shape} vs MLX {tuple(targets[hit].shape)}")
        arrays[hit] = mx.array(value.astype(np.float32) if value.dtype == np.float64 else value)
    missing = sorted(set(targets) - set(arrays))
    if strict and (missing or unused):
        raise ValueError(f"weights did not line up. MLX parameters without a PyTorch weight: {missing[:10]}{' ...' if len(missing) > 10 else ''}; "
                         f"PyTorch weights without an MLX parameter: {unused[:10]}{' ...' if len(unused) > 10 else ''}")
    mlx_module.load_weights(list(arrays.items()), strict=False)
    mx.eval(mlx_module.parameters())
    return unused
