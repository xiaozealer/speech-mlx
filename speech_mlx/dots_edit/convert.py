"""Convert the released dots.tts.edit checkpoint to the MLX layout (a one-off; needs PyTorch and safetensors).

    python -m speech_mlx.dots_edit.convert [--src <snapshot dir>] --out dots.tts.edit-mlx

The layout is the one the MLX port of dots.tts (sb1992/dots-tts-mlx, Apache-2.0) loads, so its loaders read it as is:
  core.safetensors     the LM, patch encoder, DiT and projections, kept bf16 exactly as released (the training-only
                       input_mask_embedding is left out, as the makers' own runtime drops it)
  vocoder.safetensors  the AudioVAE, float32, with PyTorch's weight_norm folded (w = g * v / |v|, norm over all but dim 0)
  speaker.safetensors  the CAM++ speaker encoder, float32 as released (batch-norm buffers included)
  latent_stats.npz     the latent mean/var (from latent_stats.pt), float32
  config.json, llm_config.json, tokenizer/   copied
plus source.json naming the snapshot. No fine-tuned adapter is applied: these are the released values.
This is the only module of the MLX editor that uses PyTorch.
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import torch
from safetensors.numpy import save_file as save_numpy
from safetensors.torch import load_file, save_file

REPO = "dots-studio/dots.tts.edit"
REVISION = "bef1e97b4d942c62843b92c30a68961d1902b6ec"
DROP = {"input_mask_embedding"}
TOKENIZER = ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
             "chat_template.jinja")


def snapshot():
    root = os.path.expanduser(os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub"))
    path = os.path.join(root, "models--" + REPO.replace("/", "--"), "snapshots", REVISION)
    if not os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(root, "models--" + REPO.replace("/", "--"), "snapshots", "*")))
        raise FileNotFoundError(f"{REPO}@{REVISION[:7]} is not in the Hugging Face cache ({root}); found {found}")
    return path


def fold_weight_norm(state):
    out, folded = {}, 0
    for key, v in state.items():
        if key.endswith(".weight_v"):
            prefix = key[: -len(".weight_v")]
            g = state[prefix + ".weight_g"].float()
            v = v.float()
            norm = v.reshape(v.shape[0], -1).norm(dim=1).reshape([v.shape[0]] + [1] * (v.ndim - 1))
            out[prefix + ".weight"] = (g * v / norm).contiguous().numpy()
            folded += 1
        elif not key.endswith(".weight_g"):
            out[key] = v.float().contiguous().numpy()
    return out, folded


def convert(src, out):
    os.makedirs(out, exist_ok=True)
    core = load_file(os.path.join(src, "model.safetensors"))
    dtypes = {str(v.dtype) for v in core.values()}
    core = {k: v.contiguous() for k, v in core.items() if k.split(".")[0] not in DROP}
    save_file(core, os.path.join(out, "core.safetensors"))
    n_core = len(core)
    del core
    voc, folded = fold_weight_norm(load_file(os.path.join(src, "vocoder.safetensors")))
    save_numpy(voc, os.path.join(out, "vocoder.safetensors"))
    del voc
    spk = load_file(os.path.join(src, "speaker_encoder.safetensors"))
    save_numpy({k: v.contiguous().numpy() for k, v in spk.items()}, os.path.join(out, "speaker.safetensors"))
    stats = torch.load(os.path.join(src, "latent_stats.pt"), weights_only=True, map_location="cpu")
    np.savez(os.path.join(out, "latent_stats.npz"), mean=np.asarray(stats["mean"], dtype=np.float32), var=np.asarray(stats["var"], dtype=np.float32))
    for name in ("config.json", "llm_config.json"):
        shutil.copy2(os.path.join(src, name), os.path.join(out, name))
    os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
    for name in TOKENIZER:
        if os.path.exists(os.path.join(src, name)):
            shutil.copy2(os.path.join(src, name), os.path.join(out, "tokenizer", name))
    info = {"repo": REPO, "revision": REVISION, "core_tensors": n_core, "core_dtypes": sorted(dtypes), "dropped": sorted(DROP),
            "weight_norm_folded": folded, "speaker_tensors": len(spk)}
    with open(os.path.join(out, "source.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "..", "..", "work", "speech_mlx", "dots_edit"))
    a = ap.parse_args()
    print(json.dumps(convert(a.src or snapshot(), os.path.abspath(a.out)), indent=1))
