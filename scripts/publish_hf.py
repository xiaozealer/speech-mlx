"""Upload converted weights to Hugging Face, one model repo each, with a model card and the source model's licence.

  python scripts/publish_hf.py --weights ~/speech-mlx-weights --licenses ~/speech-mlx-weights/_licenses \
      [--folder indextts-2.5=/path/to/IndexTTS-2.5-mlx ...] [--only campplus,utmos] [--public] [--owner zealerx]

A model's folder defaults to <weights>/<key>. Repos are created private unless --public. Licence files are copied in
from --licenses (APACHE-2.0, FUNASR_MODEL_LICENSE, SPEECHMOS_MIT) or from the paths given in MODELS.
"""
import argparse
import os
import shutil
import tempfile

GITHUB = "https://github.com/xiaozealer/speech-mlx"
INDEXTTS_NOTICE = ("Any modifications made to the original model in this Derivative Work are not endorsed, warranted, or guaranteed by the "
                   "original right-holder of the original model, and the original right-holder disclaims all liability related to this "
                   "Derivative Work.")

MODELS = {
    "indextts-2.5": {
        "repo": "IndexTTS-2.5-mlx", "title": "IndexTTS 2.5 for MLX", "base": "IndexTeam/IndexTTS-2.5",
        "license": {"license": "other", "license_name": "bilibili-model-license", "license_link": "LICENSE"},
        "tags": ["text-to-speech", "zero-shot", "voice-cloning"], "pipeline": "text-to-speech",
        "what": "Zero-shot text-to-speech (Chinese, English): IndexTTS 2.5 by bilibili, every network converted to MLX (float32, as released).",
        "use": 'from speech_mlx.indextts import IndexTTS\ntts = IndexTTS.from_pretrained("zealerx/IndexTTS-2.5-mlx")\ntts.speak("你好，欢迎收听。", "speaker.wav", "out.wav", emo="delivery.wav", seed=0)',
        "parity": "GPT logits within 2.5e-5 of the official PyTorch model and greedy tokens identical; with the same decoder noise the waveform is 78-87 dB below the signal. About 2x faster than PyTorch on the Apple GPU (2.39x vs 1.18x real time over 20 lines, M3 Max).",
        "licenses": [("/LICENSE_FROM_CHECKPOINT", "LICENSE")], "notice": INDEXTTS_NOTICE,
    },
    "indextts-2.0": {
        "repo": "IndexTTS-2-mlx", "title": "IndexTTS 2 for MLX", "base": "IndexTeam/IndexTTS-2",
        "license": {"license": "other", "license_name": "bilibili-model-license", "license_link": "LICENSE"},
        "tags": ["text-to-speech", "zero-shot", "voice-cloning"], "pipeline": "text-to-speech",
        "what": "Zero-shot text-to-speech with emotion control: IndexTTS 2 by bilibili, every network converted to MLX (float32, as released).",
        "use": 'from speech_mlx.indextts import IndexTTS\ntts = IndexTTS.from_pretrained("zealerx/IndexTTS-2-mlx")\ntts.speak("你好，欢迎收听。", "speaker.wav", "out.wav", emo_vector=[0, 0, 0, 0, 0, 0, 0.6, 0], seed=0)',
        "parity": "Speech codes identical to the official PyTorch model on the same clips; with the same decoder noise the waveform is 78-87 dB below the signal. 1.41x vs 0.70x real time on 17 directed lines (M3 Max).",
        "licenses": [("/LICENSE_FROM_CHECKPOINT", "LICENSE.txt"), ("/LICENSE_ZH_FROM_CHECKPOINT", "LICENSE_ZH.txt")], "notice": INDEXTTS_NOTICE,
    },
    "dots-edit": {
        "repo": "dots.tts.edit-mlx", "title": "dots.tts.edit for MLX", "base": "dots-studio/dots.tts.edit",
        "license": {"license": "apache-2.0"}, "tags": ["speech-editing", "text-to-speech"], "pipeline": "text-to-speech",
        "what": "Speech editing (substitute, insert or delete words; change emotion, pitch, rate, pauses) with dots.tts.edit by studio-dots-ai, in MLX on top of sb1992/dots-tts-mlx. Layout of sb1992/dots-tts-mlx: the LM, patch encoder and DiT kept bf16 as released; the AudioVAE (weight norm folded) and CAM++ in float32.",
        "use": 'import mlx.core as mx\nfrom speech_mlx.dots_edit.model import EditModel\ned = EditModel.from_pretrained("zealerx/dots.tts.edit-mlx", dtype=mx.float32)\ninputs = ed.prepare("source.wav", "edited transcript", "source transcript")\nwave, _ = ed.edit(inputs)  # 48 kHz',
        "parity": "In float32 an edit with the same noise matches the PyTorch release.",
        "licenses": [("APACHE-2.0", "LICENSE")],
    },
    "paraformer": {
        "repo": "paraformer-zh-mlx", "title": "Paraformer-zh for MLX", "base": "funasr/paraformer-zh",
        "license": {"license": "apache-2.0"}, "tags": ["automatic-speech-recognition", "mandarin"], "pipeline": "automatic-speech-recognition",
        "what": "Mandarin speech recognition: FunASR's Paraformer-zh (Alibaba DAMO Academy) with the SAN-M encoder, CIF predictor and decoder in MLX and the filterbank front end in numpy. No PyTorch, no FunASR.",
        "use": 'from speech_mlx.funasr.asr import Paraformer\nprint(Paraformer.from_pretrained("zealerx/paraformer-zh-mlx").transcribe("utterance_16k.wav"))',
        "parity": "Identical text to FunASR on the same audio (fbank dither off); encoder within 8e-6, decoder logits within 3.2e-5, argmax identical on 954/954 tokens. One utterance at a time: cut long recordings first.",
        "licenses": [("APACHE-2.0", "LICENSE")],
    },
    "ct-punc": {
        "repo": "ct-punc-mlx", "title": "CT-Punc for MLX", "base": "funasr/ct-punc",
        "license": {"license": "apache-2.0"}, "tags": ["punctuation", "chinese"], "pipeline": "token-classification",
        "what": "Chinese punctuation restoration: FunASR's CT-Transformer punctuation model (Alibaba DAMO Academy), SAN-M encoder in MLX, FunASR's own text handling in Python.",
        "use": 'from speech_mlx.funasr.asr import CTPunc\nprint(CTPunc.from_pretrained("zealerx/ct-punc-mlx").punctuate("今天天气不错我们去公园吧"))',
        "parity": "Identical punctuated text to FunASR on 40 sentences of transcript; encoder within 5.3e-6.",
        "licenses": [("APACHE-2.0", "LICENSE")],
    },
    "campplus": {
        "repo": "campplus-mlx", "title": "CAM++ (FunASR) for MLX", "base": "funasr/campplus",
        "license": {"license": "apache-2.0"}, "tags": ["speaker-embedding", "speaker-verification"], "pipeline": "audio-classification",
        "what": "Speaker embeddings (192-dim): FunASR's CAM++ (3D-Speaker, trained on CN-Celeb) in MLX, Kaldi filterbanks in numpy.",
        "use": 'from speech_mlx.funasr.campplus import CAMPPlus\nemb = CAMPPlus.from_pretrained("zealerx/campplus-mlx").embedding("clip_16k.wav")',
        "parity": "Cosine 0.99999999999 with FunASR's embedding on the same 16 kHz audio (max difference 1.2e-5).",
        "licenses": [("APACHE-2.0", "LICENSE")],
    },
    "emotion2vec": {
        "repo": "emotion2vec_plus_large-mlx", "title": "emotion2vec+ large for MLX", "base": "emotion2vec/emotion2vec_plus_large",
        "license": {"license": "other", "license_name": "funasr-model-license", "license_link": "LICENSE"},
        "tags": ["speech-emotion-recognition"], "pipeline": "audio-classification",
        "what": "Speech emotion recognition (9 classes): emotion2vec+ large (emotion2vec, data2vec 2.0) in MLX. Model name, source and authors retained as the FunASR model licence requires.",
        "use": 'from speech_mlx.funasr.emotion2vec import Emotion2vec\nprint(Emotion2vec.from_pretrained("zealerx/emotion2vec_plus_large-mlx").scores("clip_16k.wav"))',
        "parity": "Scores within 5.5e-7 of FunASR's on the same 16 kHz audio, same top label.",
        "licenses": [("FUNASR_MODEL_LICENSE", "LICENSE")],
    },
    "bs_roformer": {
        "repo": "BS-RoFormer-ep317-mlx", "title": "BS-RoFormer ep317 (vocals) for MLX", "base": None,
        "license": {"license": "other", "license_name": "not-stated", "license_link": "README.md"},
        "tags": ["source-separation", "vocals"], "pipeline": "audio-to-audio",
        "what": "Vocal separation: the BS-RoFormer checkpoint model_bs_roformer_ep_317_sdr_12.9755 (by viperx, distributed with python-audio-separator) in MLX, with the STFT and audio-separator's chunked overlap-add in numpy.",
        "use": 'from speech_mlx.bs_roformer import BSRoformer\nvocals = BSRoformer.from_pretrained("zealerx/BS-RoFormer-ep317-mlx").separate(stereo_44k)  # [2, n]',
        "parity": "Vocals 98.8 dB below the signal against audio-separator's (PyTorch) on 20 s of audio; 3.86x vs 2.82x real time (M3 Max).",
        "licenses": [], "extra": "The original checkpoint's author has not stated a licence. Check with the author before redistributing.",
    },
    "utmos": {
        "repo": "UTMOS22-strong-mlx", "title": "UTMOS22 strong for MLX", "base": None,
        "license": {"license": "mit"}, "tags": ["mos-prediction", "speech-quality"], "pipeline": "audio-classification",
        "what": "Predicted MOS (speech quality, 1-5): the UTMOS22 strong learner as packaged by SpeechMOS v1.2.0 (tarepan), in MLX.",
        "use": 'from speech_mlx.utmos import UTMOS\nprint(UTMOS.from_pretrained("zealerx/UTMOS22-strong-mlx").score("clip_16k.wav"))',
        "parity": "Within 8.1e-6 of the PyTorch model's MOS.",
        "licenses": [("SPEECHMOS_MIT", "LICENSE")],
    },
}


def card(key, m, owner):
    meta = {**m["license"], "library_name": "mlx", "pipeline_tag": m["pipeline"], "tags": ["mlx", "apple-silicon"] + m["tags"]}
    if m["base"]:
        meta["base_model"] = m["base"]
    lines = ["---"]
    for k, v in meta.items():
        lines.append(f"{k}:" + ("".join(f"\n- {x}" for x in v) if isinstance(v, list) else f" {v}"))
    lines += ["---", "", f"# {m['title']}", "", m["what"], ""]
    if m["base"]:
        lines += [f"Converted from [{m['base']}](https://huggingface.co/{m['base']}) with [speech-mlx]({GITHUB}). Runs without PyTorch.", ""]
    else:
        lines += [f"Converted with [speech-mlx]({GITHUB}). Runs without PyTorch.", ""]
    lines += ["## Use", "", "```bash", f'pip install "speech-mlx[indextts,dots] @ git+{GITHUB}"', "```", "", "```python", m["use"].replace("zealerx/", f"{owner}/"), "```", "",
              "## Parity with the original", "", m["parity"], "", f"Details: [docs/PARITY.md]({GITHUB}/blob/main/docs/PARITY.md).", "", "## Licence", ""]
    if m.get("notice"):
        lines += ["This is a Derivative Work of IndexTTS under the bilibili Model Use License Agreement, included here as the licence file. "
                  "Use of these weights is subject to that agreement, including its use restrictions.", "", m["notice"], ""]
    elif m["licenses"]:
        lines += ["The licence of the original model applies (licence file in this repo)."
                  + (" Source: emotion2vec by Ziyang Ma et al., via FunASR (Alibaba)." if key == "emotion2vec" else ""), ""]
    if m.get("extra"):
        lines += [m["extra"], ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--licenses", required=True)
    ap.add_argument("--folder", action="append", default=[], help="KEY=PATH for a model folder not under --weights")
    ap.add_argument("--indextts-license", action="append", default=[], help="KEY=LICENSE_PATH[,LICENSE_ZH_PATH] for the IndexTTS versions")
    ap.add_argument("--only", default="")
    ap.add_argument("--owner", default="zealerx")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the cards to stdout, upload nothing")
    args = ap.parse_args(argv)
    folders = dict(kv.split("=", 1) for kv in args.folder)
    idx_lic = {k: v.split(",") for k, v in (kv.split("=", 1) for kv in args.indextts_license)}
    keys = [k for k in MODELS if not args.only or k in args.only.split(",")]
    from huggingface_hub import HfApi

    api = HfApi()
    for key in keys:
        m = MODELS[key]
        folder = os.path.expanduser(folders.get(key, os.path.join(args.weights, key)))
        if not os.path.isdir(folder):
            raise SystemExit(f"{key}: no folder {folder}")
        repo = f"{args.owner}/{m['repo']}"
        text = card(key, m, args.owner)
        if args.dry_run:
            print(f"===== {repo} ({folder})\n{text}\n")
            continue
        with tempfile.TemporaryDirectory() as extra:
            with open(os.path.join(extra, "README.md"), "w", encoding="utf-8") as f:
                f.write(text)
            for i, (src, dst) in enumerate(m["licenses"]):
                if src.startswith("/"):
                    src = idx_lic[key][i]
                else:
                    src = os.path.join(args.licenses, src)
                shutil.copy(os.path.expanduser(src), os.path.join(extra, dst))
            api.create_repo(repo, repo_type="model", private=not args.public, exist_ok=True)
            api.upload_folder(repo_id=repo, folder_path=folder, commit_message="Converted weights", ignore_patterns=["*.converting*", ".DS_Store"])
            api.upload_folder(repo_id=repo, folder_path=extra, commit_message="Model card and licence")
        print(f"{repo}: uploaded from {folder}", flush=True)


if __name__ == "__main__":
    main()
