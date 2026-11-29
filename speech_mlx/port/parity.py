"""Checking a port: compare outputs, find the first layer that parts ways, prove a process runs without PyTorch.

  compare(a, b)                         max/mean difference, relative difference, dB below the signal, cosine
  layerwise(torch_model, mlx_model, x)  per-layer outputs of a PyTorch model and an MLX model with the same layer
                                        names (as auto.convert makes, or a hand port named alike); returns the rows
                                        in call order and the first layer beyond `rel_tol`
  devices(torch_model, x)               the same between PyTorch on the CPU and on the Apple GPU (MPS); finds
                                        operations that are wrong on MPS (one was: layer_norm on low-variance input)
  no_torch(code)                        runs `code` in a fresh interpreter and says whether it imported PyTorch

Inputs are numpy arrays in PyTorch's layout; channels-first outputs are moved channels-last before comparing when
the MLX side is channels-last.
"""
import copy
import subprocess
import sys

import numpy as np


def _np(x):
    try:
        import mlx.core as mx

        if isinstance(x, mx.array):
            return np.array(x.astype(mx.float32) if x.dtype in (mx.bfloat16, mx.float16) else x)
    except ImportError:
        pass
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        return x.float().numpy() if x.is_floating_point() else x.numpy()
    return np.asarray(x)


def align(ref, out):
    """`ref` (PyTorch, channels-first) brought to `out`'s shape when the two differ only by layout."""
    ref, out = _np(ref), _np(out)
    if ref.shape == out.shape:
        return ref
    if ref.ndim >= 3 and np.moveaxis(ref, 1, -1).shape == out.shape:
        return np.moveaxis(ref, 1, -1)
    raise ValueError(f"shapes differ: {ref.shape} vs {out.shape}")


def compare(ref, out):
    """Differences of `out` from `ref` (arrays of any framework): max_abs, mean_abs, rel (max_abs / max |ref|),
    db (dB below the signal: 10 log10(sum ref^2 / sum (out - ref)^2)) and cosine."""
    r = align(ref, out).astype(np.float64)
    o = _np(out).astype(np.float64)
    d = o - r
    err = float(np.sum(d * d))
    sig = float(np.sum(r * r))
    return {"max_abs": float(np.abs(d).max()) if d.size else 0.0, "mean_abs": float(np.abs(d).mean()) if d.size else 0.0,
            "rel": float(np.abs(d).max() / (np.abs(r).max() + 1e-12)) if d.size else 0.0,
            "db": float("inf") if err == 0 else 10 * np.log10(sig / err) if sig > 0 else float("-inf"),
            "cosine": float(r.ravel() @ o.ravel() / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-30))}


def _norm_name(name):
    """Layer names compared across frameworks: mlx.nn.Sequential's `layers.N` is PyTorch's `N`."""
    parts = name.split(".")
    return ".".join(p for i, p in enumerate(parts) if not (p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit()))


def torch_outputs(model, inputs, device="cpu"):
    """{module name: output} for every submodule of a PyTorch model, in call order, on `device`."""
    import torch

    outs, hooks = {}, []
    for name, m in model.named_modules():
        if name:
            hooks.append(m.register_forward_hook(lambda mod, i, o, name=name: outs.setdefault(name, o[0] if isinstance(o, (tuple, list)) else o)))
    try:
        with torch.no_grad():
            args = [torch.from_numpy(np.asarray(x)).to(device) for x in inputs]
            final = model.to(device)(*args)
    finally:
        for h in hooks:
            h.remove()
    return {k: v for k, v in outs.items() if hasattr(v, "detach")}, final


def mlx_outputs(model, inputs):
    """{module name: output} for every submodule of an MLX model (each submodule's class is wrapped for the call)."""
    import mlx.core as mx
    import mlx.nn as nn

    outs = {}
    patched = []
    for name, m in model.named_modules():
        if not name or not isinstance(m, nn.Module):
            continue
        cls = type(m)

        def call(self, *a, _cls=cls, _name=name, **k):
            y = _cls.__call__(self, *a, **k)
            outs.setdefault(_name, y)
            return y
        m.__class__ = type(cls.__name__, (cls,), {"__call__": call})
        patched.append((m, cls))
    try:
        final = model(*[mx.array(np.asarray(x)) for x in inputs])
        mx.eval(final, *[v for v in outs.values() if isinstance(v, mx.array)])
    finally:
        for m, cls in patched:
            m.__class__ = cls
    return {k: v for k, v in outs.items() if isinstance(v, mx.array)}, final


def _rows(ref, out, order, rel_tol):
    rows, first = [], None
    for name in order:
        if name not in out:
            continue
        try:
            c = compare(ref[name], out[name])
        except ValueError as e:
            rows.append({"layer": name, "error": str(e)})
            continue
        rows.append({"layer": name, **c})
        if first is None and c["rel"] > rel_tol:
            first = name
    return rows, first


def layerwise(torch_model, mlx_model, inputs, mlx_inputs=None, rel_tol=1e-3):
    """Per-layer comparison of a PyTorch model and an MLX model whose layers have the same names. `inputs`: a list of
    numpy arrays in PyTorch's layout; `mlx_inputs`: the same for MLX when its layout differs (default: the same).
    Returns {"rows": [...], "first_divergence": name or None, "final": compare(...)}."""
    ref, ref_final = torch_outputs(torch_model.eval(), inputs)
    out, out_final = mlx_outputs(mlx_model, mlx_inputs if mlx_inputs is not None else inputs)
    out = {_norm_name(k): v for k, v in out.items()}
    rows, first = _rows(ref, out, list(ref), rel_tol)
    return {"rows": rows, "first_divergence": first, "final": compare(ref_final, out_final)}


def devices(torch_model, inputs, device="mps", rel_tol=1e-3):
    """Per-layer comparison of one PyTorch model on the CPU and on `device`; the first layer beyond rel_tol is where
    the device computes something different (an operation bug, or precision)."""
    model = torch_model.eval()
    cpu, cpu_final = torch_outputs(copy.deepcopy(model), inputs, "cpu")
    dev, dev_final = torch_outputs(copy.deepcopy(model), inputs, device)
    rows, first = _rows(cpu, dev, list(cpu), rel_tol)
    return {"rows": rows, "first_divergence": first, "final": compare(cpu_final, dev_final)}


def no_torch(code, python=None):
    """Run `code` in a fresh interpreter; returns (imported_torch: bool, stdout). Raises on a non-zero exit."""
    res = subprocess.run([python or sys.executable, "-c", code + "\nimport sys as _s; print('__TORCH__', 'torch' in _s.modules)"],
                         capture_output=True, text=True, check=False)
    if res.returncode:
        raise RuntimeError(res.stderr[-4000:])
    return "__TORCH__ True" in res.stdout, res.stdout
