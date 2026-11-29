"""Convert IndexTTS's PyTorch checkpoints (2.5 or 2.0) to the MLX files model.py loads.

The only module of the IndexTTS port that needs PyTorch and the official code: it builds the official model once (on
the CPU), turns every network into its MLX counterpart in this package and writes them with store.py, with the few
tables the model uses directly (text embeddings, tokenizer data) and a manifest. Run it in an environment that has
the official index-tts checkout installed (PyTorch, transformers, ...) plus mlx:

  python -m speech_mlx.indextts.convert --indextts-dir ~/index-tts --version 2.5 --out IndexTTS-2.5-mlx

Checkpoints are read from <indextts-dir>/checkpoints (2.5) or <indextts-dir>/checkpoints_v2 (2.0) unless --checkpoints
says otherwise. Output: about 5 GB, float32, as released.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

FORMAT = 2  # raise when the stored layout changes (2: the emotion tables)
DEFAULT_FOLDER = {"2.5": "checkpoints", "2.0": "checkpoints_v2"}


def _sources(version, folder):
    """The checkpoint files a conversion reads, relative to the index-tts checkout."""
    names = ["config.yaml", "gpt.pth", "s2mel.pth", "wav2vec2bert_stats.pt", "feat1.pt", "feat2.pt", "hf_cache/w2v-bert-2.0/model.safetensors",
             "hf_cache/campplus_cn_common.bin", "hf_cache/bigvgan/bigvgan_generator.pt"]
    names += ["bpe.model"] if version == "2.0" else ["codec.pth", "multilingual_zh_ja_yue_char_del.tiktoken"]
    return [f"{folder}/{n}" for n in names]


def fingerprint(version, indextts_dir, folder):
    """{file: [size, modification time]} of the checkpoints."""
    out = {}
    for rel in _sources(version, folder):
        p = Path(indextts_dir) / rel
        out[rel] = [p.stat().st_size, int(p.stat().st_mtime)] if p.exists() else None
    return out


def convert(version, indextts_dir, out, folder=None, log=print):
    """Convert one IndexTTS version into the folder `out`. Needs PyTorch and the official code."""
    indextts_dir = Path(indextts_dir).expanduser().resolve()
    folder = folder or DEFAULT_FOLDER[version]
    sources = fingerprint(version, indextts_dir, folder)
    missing = [rel for rel, stat in sources.items() if stat is None]
    if missing:
        raise SystemExit(f"IndexTTS {version}: checkpoint files missing in {indextts_dir}: {', '.join(missing)}")
    t0 = time.time()
    out = Path(out).expanduser().resolve()
    tmp = out.with_name(out.name + ".converting")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    here = os.getcwd()
    os.chdir(indextts_dir)  # the official code resolves its checkpoint paths relative to the checkout
    sys.path.insert(0, os.getcwd())
    try:
        import mlx.core as mx
        import torch  # a clear error here when the environment has no PyTorch

        from speech_mlx._common import to_np
        from speech_mlx.indextts import gpt as gpt_mlx
        from speech_mlx.indextts import store
        from speech_mlx.indextts.campplus import CAMPPlusMLX
        from speech_mlx.indextts.codec import SemanticDecoderMLX, SemanticQuantizerMLX
        from speech_mlx.indextts.conditioning import EmoVecMLX, SpeakerConditioningMLX
        from speech_mlx.indextts.decoder import DiTMLX
        from speech_mlx.indextts.length_regulator import LengthRegulatorMLX
        from speech_mlx.indextts.vocoder import BigVGANMLX
        from speech_mlx.indextts.w2vbert import W2VBertMLX

        log(f"IndexTTS {version}: loading the PyTorch checkpoints")
        if version == "2.0":
            from indextts.infer_v2 import IndexTTS2

            tts = IndexTTS2(cfg_path=f"{folder}/config.yaml", model_dir=folder, use_fp16=False, use_qwen_emo=False, device="cpu")
        else:
            from indextts.infer_v2_5 import IndexTTS2

            tts = IndexTTS2(cfg_path=f"{folder}/config.yaml", model_dir=folder, use_bf16=False, use_qwen_emo=False, device="cpu")
        uv, s2 = tts.gpt, tts.s2mel.models
        arr = lambda t: mx.array(to_np(t))

        log("writing the speech-token GPT")
        gpt = gpt_mlx.from_torch(uv)
        gpt.save_weights(str(tmp / "gpt.safetensors"))
        gpt_cfg = {"dim": uv.model_dim, "heads": uv.heads, "layers": len(uv.gpt.h), "n_codes": uv.mel_head.weight.shape[0],
                   "n_pos": uv.mel_pos_embedding.emb.weight.shape[0], "eps": uv.gpt.h[0].ln_1.eps}
        del gpt

        parts = {"decoder": lambda: DiTMLX(s2["cfm"]), "vocoder": lambda: BigVGANMLX(tts.bigvgan),
                 "length_regulator": lambda: LengthRegulatorMLX(s2["length_regulator"]), "emotion": lambda: EmoVecMLX(uv),
                 "campplus": lambda: CAMPPlusMLX(tts.campplus_model),
                 "w2v": lambda: W2VBertMLX(tts.semantic_model, 17, tts.semantic_mean, tts.semantic_std)}
        tables = {"text_embedding": arr(uv.text_embedding.weight), "text_positions": arr(uv.text_pos_embedding.emb.weight),
                  # emotions by name (happy, angry, ...): per emotion a few example vectors, each with the speaker it came from
                  "emotion_speakers": arr(torch.cat(list(tts.spk_matrix))), "emotion_vectors": arr(torch.cat(list(tts.emo_matrix)))}
        if version == "2.0":
            parts["codec"] = lambda: SemanticQuantizerMLX(tts.semantic_codec)
            parts["speaker"] = lambda: SpeakerConditioningMLX(uv)
            tables["speed_embedding"] = arr(uv.speed_emb.weight)
            tables["gpt_layer"] = [(arr(lin.weight).T, arr(lin.bias)) for lin in s2["gpt_layer"]]
            shutil.copy(os.path.join(folder, "bpe.model"), tmp / "bpe.model")
        else:
            from indextts.utils.tokenizer import LANGUAGE_DICT

            parts["codec"] = lambda: SemanticDecoderMLX(tts.semantic_codec)
            tables["language_embedding"] = arr(uv.lang_embedding.weight)
            tables["speaker_projection"] = (arr(uv.spk_emb_proj.weight).T, arr(uv.spk_emb_proj.bias))
            enc = tts.tokenizer.encoding
            vocab = "multilingual_zh_ja_yue_char_del.tiktoken"
            shutil.copy(os.path.join(folder, vocab), tmp / vocab)
            with open(tmp / "tokenizer.json", "w", encoding="utf-8") as f:
                json.dump({"vocab": vocab, "pattern": enc._pat_str, "specials": dict(enc._special_tokens), "languages": dict(LANGUAGE_DICT)}, f, ensure_ascii=False)
        for name, build in parts.items():
            log(f"writing {name}")
            store.save(build(), str(tmp), name)
            mx.clear_cache()
        store.save(tables, str(tmp), "tables")

        spect = tts.cfg.s2mel["preprocess_params"]["spect_params"]
        info = {"format": FORMAT, "version": version, "sources": sources, "gpt": gpt_cfg, "parts": sorted(parts),
                "emotion_counts": [int(n) for n in tts.emo_num],
                "start_mel_token": int(uv.start_mel_token), "stop_mel_token": int(uv.stop_mel_token),
                "start_text_token": int(uv.start_text_token), "stop_text_token": int(uv.stop_text_token),
                "mel": {"sr": int(tts.cfg.s2mel["preprocess_params"]["sr"]), "n_fft": int(spect["n_fft"]), "win": int(spect["win_length"]),
                        "hop": int(spect["hop_length"]), "n_mels": int(spect["n_mels"]), "fmin": float(spect.get("fmin", 0)),
                        "fmax": None if spect.get("fmax", "None") == "None" else 8000.0}}
        with open(tmp / "manifest.json", "w") as f:
            json.dump(info, f, indent=1)
        if os.path.exists(os.path.join(folder, "glossary.yaml")):  # the official code loads it from the checkpoint folder
            shutil.copy(os.path.join(folder, "glossary.yaml"), tmp / "glossary.yaml")
        for lic in ("LICENSE", "LICENSE.txt", "LICENSE_ZH.txt"):
            if os.path.exists(os.path.join(folder, lic)):
                shutil.copy(os.path.join(folder, lic), tmp / lic)
    finally:
        os.chdir(here)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    size = sum(p.stat().st_size for p in out.iterdir()) / 2**30
    log(f"IndexTTS {version}: converted in {time.time() - t0:.0f} s -> {out} ({size:.1f} GB)")
    return out


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m speech_mlx.indextts.convert", description=__doc__.split("\n")[0])
    ap.add_argument("--indextts-dir", required=True, help="the official index-tts checkout")
    ap.add_argument("--version", required=True, choices=sorted(DEFAULT_FOLDER), help="IndexTTS version")
    ap.add_argument("--checkpoints", default=None, help="checkpoint folder inside the checkout (default: checkpoints for 2.5, checkpoints_v2 for 2.0)")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args(argv)
    convert(args.version, args.indextts_dir, args.out, args.checkpoints, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
