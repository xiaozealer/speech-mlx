"""Parity of speech_mlx.funasr against FunASR (PyTorch) on one sample per model. Needs funasr + torch installed.
Usage: python tests/parity/check_funasr.py <weights dir> <16 kHz clip> [text without punctuation]"""
import json
import subprocess
import sys

import numpy as np

W, clip = sys.argv[1], sys.argv[2]
text = sys.argv[3] if len(sys.argv) > 3 else None

# 1. the MLX side alone, in a process that must never import PyTorch
code = f"""
import json, sys
from speech_mlx.funasr.asr import Paraformer, CTPunc
from speech_mlx.funasr.campplus import CAMPPlus
from speech_mlx.funasr.emotion2vec import Emotion2vec
out = {{"asr": Paraformer.from_pretrained("{W}/paraformer").transcribe("{clip}")}}
out["punc"] = CTPunc.from_pretrained("{W}/ct-punc").punctuate({json.dumps(text)}) if {text is not None} else None
out["spk"] = CAMPPlus.from_pretrained("{W}/campplus").embedding("{clip}").tolist()
out["emo"] = Emotion2vec.from_pretrained("{W}/emotion2vec").scores("{clip}")
out["torch_imported"] = "torch" in sys.modules
print("JSON" + json.dumps(out, ensure_ascii=False))
"""
res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
line = [ln for ln in res.stdout.splitlines() if ln.startswith("JSON")]
if not line:
    sys.exit(res.stderr[-3000:])
mlx = json.loads(line[0][4:])

# 2. FunASR on the same inputs (fbank dither off, so both sides see the same features)
from funasr import AutoModel  # noqa: E402


def load(name):
    m = AutoModel(model=name, device="cpu", hub="hf", disable_update=True, disable_pbar=True)
    fe = m.kwargs.get("frontend")
    if fe is not None and hasattr(fe, "dither"):
        fe.dither = 0.0
    return m

ref = {"asr": load("paraformer-zh").generate(input=clip)[0]["text"]}
ref["punc"] = load("ct-punc").generate(input=text)[0]["text"] if text else None
ref["spk"] = load("cam++").generate(input=clip)[0]["spk_embedding"].cpu().numpy()[0].tolist()
e = load("emotion2vec_plus_large").generate(clip, granularity="utterance", extract_embedding=False)[0]
ref["emo"] = dict(zip(e["labels"], e["scores"]))

a, b = np.array(mlx["spk"]), np.array(ref["spk"])
rep = {"torch_imported_by_mlx_side": mlx["torch_imported"],
       "paraformer_same_text": mlx["asr"].replace(" ", "") == ref["asr"].replace(" ", ""), "paraformer_mlx": mlx["asr"], "paraformer_funasr": ref["asr"],
       "ct_punc_same_text": mlx["punc"] == ref["punc"] if text else None,
       "campplus_cosine": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), "campplus_max_diff": float(np.abs(a - b).max()),
       "emotion2vec_max_score_diff": max(abs(mlx["emo"][k] - v) for k, v in ref["emo"].items()),
       "emotion2vec_same_top": max(mlx["emo"], key=mlx["emo"].get) == max(ref["emo"], key=ref["emo"].get)}
if text and not rep["ct_punc_same_text"]:
    rep["ct_punc_mlx"], rep["ct_punc_funasr"] = mlx["punc"], ref["punc"]
print(json.dumps(rep, ensure_ascii=False, indent=1))
