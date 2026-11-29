"""Convert FunASR's released models to the MLX folders speech_mlx.funasr loads (a one-off; needs funasr and PyTorch).

  python -m speech_mlx.funasr.convert paraformer --out paraformer-zh-mlx
  python -m speech_mlx.funasr.convert ct-punc --out ct-punc-mlx
  python -m speech_mlx.funasr.convert campplus --out campplus-mlx
  python -m speech_mlx.funasr.convert emotion2vec --out emotion2vec_plus_large-mlx

Each loads the model with funasr.AutoModel from Hugging Face (funasr/paraformer-zh, funasr/ct-punc, funasr/campplus,
emotion2vec/emotion2vec_plus_large), builds the MLX networks from the loaded weights (float32, as released), writes
them with speech_mlx.store, and copies the files the MLX side reads (am.mvn, tokens.json) plus a config.json that names
the source repo and revision.
"""
import argparse
import json
import os
import shutil

REPOS = {"paraformer": "funasr/paraformer-zh", "ct-punc": "funasr/ct-punc", "campplus": "funasr/campplus",
         "emotion2vec": "emotion2vec/emotion2vec_plus_large"}
FUNASR_NAMES = {"paraformer": "paraformer-zh", "ct-punc": "ct-punc", "campplus": "cam++", "emotion2vec": "emotion2vec_plus_large"}


def _source(kind):
    from huggingface_hub import snapshot_download

    path = snapshot_download(REPOS[kind])
    return path, {"repo": REPOS[kind], "revision": os.path.basename(path.rstrip("/"))}


def _auto(kind):
    from funasr import AutoModel

    return AutoModel(model=FUNASR_NAMES[kind], device="cpu", hub="hf", disable_update=True, disable_pbar=True)


def convert(kind, out):
    from speech_mlx import store

    os.makedirs(out, exist_ok=True)
    src, source = _source(kind)
    auto = _auto(kind)
    M = auto.model.eval()
    cfg = {"source": source, "format": 1}
    if kind == "paraformer":
        from speech_mlx.funasr.paraformer import CIFPredictorMLX, ParaformerMLX

        fe = auto.kwargs["frontend_conf"]
        cfg["frontend"] = {k: fe[k] for k in ("fs", "window", "n_mels", "frame_length", "frame_shift", "lfr_m", "lfr_n")}
        cfg.update(sos=int(M.sos), eos=int(M.eos), blank=int(M.blank_id))
        store.save({"net": ParaformerMLX(M), "predictor": CIFPredictorMLX(M.predictor)}, out, "paraformer")
        for name in ("am.mvn", "tokens.json"):
            shutil.copy(os.path.join(src, name), os.path.join(out, name))
    elif kind == "ct-punc":
        import mlx.core as mx

        from speech_mlx._common import to_np
        from speech_mlx.funasr.paraformer import SANMEncoderMLX

        tok = auto.kwargs["tokenizer"]
        cfg.update(punc_list=list(M.punc_list), sentence_end_id=int(M.sentence_end_id), unk=tok.unk_symbol)
        store.save({"embed": mx.array(to_np(M.embed.weight)), "encoder": SANMEncoderMLX(M.encoder),
                    "out": (mx.array(to_np(M.decoder.weight)).T, mx.array(to_np(M.decoder.bias)))}, out, "ct_punc")
        shutil.copy(os.path.join(src, "tokens.json"), os.path.join(out, "tokens.json"))
    elif kind == "campplus":
        from speech_mlx.indextts.campplus import CAMPPlusMLX

        store.save(CAMPPlusMLX(M), out, "campplus")
    elif kind == "emotion2vec":
        from speech_mlx.funasr.emotion2vec import Emotion2vecMLX

        cfg["labels"] = list(auto.kwargs["tokenizer"].token_list)
        store.save(Emotion2vecMLX(M), out, "emotion2vec")
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m speech_mlx.funasr.convert", description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=sorted(REPOS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    print(convert(args.kind, args.out), flush=True)


if __name__ == "__main__":
    main()
