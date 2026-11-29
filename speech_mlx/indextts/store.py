"""Save the MLX networks to disk and load them back, so the speech worker needs no PyTorch.

The networks of this package (decoder.DiTMLX, vocoder.BigVGANMLX, ...) are plain objects whose attributes are MLX arrays,
numbers, strings, lists, tuples, dicts and smaller objects of the same kind. convert.py builds them once from the official
PyTorch model; save() writes such a tree as <name>.safetensors (the arrays) and <name>.json (the shape of the tree),
load() rebuilds it without running any constructor. An object that keeps derived things which cannot be stored (compiled
functions) recreates them in its `_ready()` method, which load() calls.
"""
import importlib
import json
import os

import mlx.core as mx
import numpy as np

MODULES = ("decoder", "vocoder", "length_regulator", "codec", "conditioning", "campplus", "w2vbert")
PACKAGE = __name__.rsplit(".", 1)[0]


def _classes():
    """{'decoder.DiTMLX': class, ...}: every class defined in the network modules of this package."""
    out = {}
    for name in MODULES:
        module = importlib.import_module(f"{PACKAGE}.{name}")
        for attr, value in vars(module).items():
            if isinstance(value, type) and value.__module__ == module.__name__:
                out[f"{name}.{attr}"] = value
    return out


def _pack(value, path, arrays, names):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, mx.array):
        arrays[path] = value
        return {"array": path}
    if isinstance(value, np.ndarray):
        arrays[path] = mx.array(value)
        return {"numpy": path}
    if isinstance(value, (list, tuple)):
        return {"list" if isinstance(value, list) else "tuple": [_pack(v, f"{path}.{i}", arrays, names) for i, v in enumerate(value)]}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError(f"{path}: only dicts with string keys can be stored")
        return {"dict": {k: _pack(v, f"{path}.{k}", arrays, names) for k, v in value.items()}}
    if type(value) in names:
        fields = {k: _pack(v, f"{path}.{k}", arrays, names) for k, v in vars(value).items() if type(v) in names or not callable(v)}
        return {"object": names[type(value)], "fields": fields}
    raise TypeError(f"{path}: cannot store a {type(value).__name__}")


def _unpack(node, arrays, classes):
    if not isinstance(node, dict):
        return node
    if "array" in node:
        return arrays[node["array"]]
    if "numpy" in node:
        return np.array(arrays[node["numpy"]])
    if "list" in node:
        return [_unpack(v, arrays, classes) for v in node["list"]]
    if "tuple" in node:
        return tuple(_unpack(v, arrays, classes) for v in node["tuple"])
    if "dict" in node:
        return {k: _unpack(v, arrays, classes) for k, v in node["dict"].items()}
    cls = classes[node["object"]]
    obj = cls.__new__(cls)
    for k, v in node["fields"].items():
        setattr(obj, k, _unpack(v, arrays, classes))
    if hasattr(obj, "_ready"):
        obj._ready()
    return obj


def save(tree, folder, name):
    """Write `tree` (see the module text) as <folder>/<name>.safetensors and <folder>/<name>.json."""
    classes = _classes()
    arrays = {}
    shape = _pack(tree, name, arrays, {cls: key for key, cls in classes.items()})
    mx.save_safetensors(os.path.join(folder, f"{name}.safetensors"), arrays)
    with open(os.path.join(folder, f"{name}.json"), "w") as f:
        json.dump(shape, f)


def load(folder, name):
    """Read back what save() wrote."""
    with open(os.path.join(folder, f"{name}.json")) as f:
        shape = json.load(f)
    arrays = mx.load(os.path.join(folder, f"{name}.safetensors"))
    mx.eval(list(arrays.values()))  # read everything now: the load time is paid here, not by the first line
    return _unpack(shape, arrays, _classes())
