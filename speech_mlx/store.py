"""Save MLX networks to disk and load them back without the code that built them (no PyTorch at load time).

A network here is a plain object whose attributes are MLX arrays, numbers, strings, lists, tuples, dicts and smaller
objects of the same kind. save() writes such a tree as <name>.safetensors (the arrays) and <name>.json (the shape of the
tree, with each object's class as its module path inside speech_mlx, e.g. "funasr.paraformer.SANMEncoderMLX"); load()
rebuilds it without running any constructor. An object that keeps things which cannot be stored (compiled functions,
caches) recreates them in its `_ready()` method, which load() calls. (speech_mlx.indextts keeps its own copy of this
module so that its converted files, written before this one existed, keep their class names.)
"""
import importlib
import json
import os

import mlx.core as mx
import numpy as np


def _key(cls):
    mod = cls.__module__
    if not mod.startswith("speech_mlx."):
        raise TypeError(f"only classes of speech_mlx can be stored, not {mod}.{cls.__name__}")
    return f"{mod[len('speech_mlx.'):]}.{cls.__name__}"


def _cls(key):
    mod, _, name = key.rpartition(".")
    return getattr(importlib.import_module(f"speech_mlx.{mod}"), name)


class _Names(dict):
    """{class: key} for every speech_mlx class met while packing."""

    def __contains__(self, cls):
        return isinstance(cls, type) and cls.__module__.startswith("speech_mlx.") and not issubclass(cls, (mx.array, np.ndarray))

    def __getitem__(self, cls):
        return _key(cls)


class _Classes(dict):
    def __missing__(self, key):
        self[key] = _cls(key)
        return self[key]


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
    os.makedirs(folder, exist_ok=True)
    arrays = {}
    shape = _pack(tree, name, arrays, _Names())
    mx.save_safetensors(os.path.join(folder, f"{name}.safetensors"), arrays)
    with open(os.path.join(folder, f"{name}.json"), "w") as f:
        json.dump(shape, f)


def load(folder, name):
    """Read back what save() wrote."""
    with open(os.path.join(folder, f"{name}.json")) as f:
        shape = json.load(f)
    arrays = mx.load(os.path.join(folder, f"{name}.safetensors"))
    mx.eval(list(arrays.values()))
    return _unpack(shape, arrays, _Classes())
