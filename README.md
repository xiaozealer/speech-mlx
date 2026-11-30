# speech-mlx

MLX ports of speech models for Apple silicon, each checked against its PyTorch original ([docs/PARITY.md](docs/PARITY.md)).
No PyTorch at run time: the networks run in MLX, the audio and text front ends in numpy.

| Model | What it does | Package | Weights on Hugging Face | Size |
|---|---|---|---|---|
| IndexTTS 2.5 | zero-shot TTS (Chinese, English), delivery from a clip or by named emotion | `speech_mlx.indextts` | [zealerx/IndexTTS-2.5-mlx](https://huggingface.co/zealerx/IndexTTS-2.5-mlx) | 5.2 GB |
| IndexTTS 2 | zero-shot TTS with emotion control | `speech_mlx.indextts` | [zealerx/IndexTTS-2-mlx](https://huggingface.co/zealerx/IndexTTS-2-mlx) | 5.6 GB |
| dots.tts.edit | speech editing (substitute, insert, delete words; emotion, pitch, rate, pauses) | `speech_mlx.dots_edit` | [zealerx/dots.tts.edit-mlx](https://huggingface.co/zealerx/dots.tts.edit-mlx) | 4.8 GB |
| Paraformer-zh | Mandarin speech recognition | `speech_mlx.funasr` | [zealerx/paraformer-zh-mlx](https://huggingface.co/zealerx/paraformer-zh-mlx) | 0.8 GB |
| CT-Punc | Chinese punctuation restoration | `speech_mlx.funasr` | [zealerx/ct-punc-mlx](https://huggingface.co/zealerx/ct-punc-mlx) | 1.1 GB |
| CAM++ | speaker embeddings (FunASR's, CN-Celeb) | `speech_mlx.funasr` | [zealerx/campplus-mlx](https://huggingface.co/zealerx/campplus-mlx) | 26 MB |
| emotion2vec+ large | speech emotion (9 classes) | `speech_mlx.funasr` | [zealerx/emotion2vec_plus_large-mlx](https://huggingface.co/zealerx/emotion2vec_plus_large-mlx) | 0.6 GB |
| BS-RoFormer ep317 | vocal / accompaniment separation (no licence stated by the checkpoint's author) | `speech_mlx.bs_roformer` | [zealerx/BS-RoFormer-ep317-mlx](https://huggingface.co/zealerx/BS-RoFormer-ep317-mlx) | 0.6 GB |
| UTMOS22 strong | predicted MOS (speech quality) | `speech_mlx.utmos` | [zealerx/UTMOS22-strong-mlx](https://huggingface.co/zealerx/UTMOS22-strong-mlx) | 0.4 GB |

All weights are float32, as released (dots.tts.edit's LM keeps its released bf16).

### Other MLX weights we publish

Converted for a model whose MLX port lives elsewhere; checked in [VoiceStudio](https://github.com/xiaozealer/voicestudio)
rather than here.

| Model | What it does | Runs with | Weights on Hugging Face | Size |
|---|---|---|---|---|
| Fish Audio Drama 3 | zero-shot TTS in many languages, directed in words (`[style]` prefixes, `[sighs]` tags), up to 16 speakers per request | [mlx-audio](https://github.com/Blaizzy/mlx-audio) `fish_drama3` | [zealerx/drama-3-mlx-4bit](https://huggingface.co/zealerx/drama-3-mlx-4bit) (4-bit experts, 8-bit dense layers and audio tower) | 22.7 GB |

**Built with Fish Audio.** Drama 3 is under the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
(free below US$500,000 annual revenue; no hosted TTS service; no cloning a real person's voice without consent); the
weights repository carries the licence and a NOTICE of the changes. It needs a Mac with 48 GB of memory or more (28.8 GB
at its peak on an M3 Max, about 1.85x real time).
[docs/DRAMA3.md](docs/DRAMA3.md) has what we measured: how well it follows directions in English and Chinese, and
editing a recording by infilling (the technical report's method, which mlx-audio does not expose:
[scripts/drama3_infill.py](scripts/drama3_infill.py)) compared with dots.tts.edit.

## Install

```bash
pip install "speech-mlx[indextts] @ git+https://github.com/xiaozealer/speech-mlx"      # IndexTTS text front end
pip install "speech-mlx[dots] @ git+https://github.com/xiaozealer/speech-mlx"          # dots.tts.edit (pulls sb1992/dots-tts-mlx)
pip install "speech-mlx @ git+https://github.com/xiaozealer/speech-mlx"                # FunASR models, BS-RoFormer, UTMOS: no extras
```

## Use

```python
from speech_mlx.indextts import IndexTTS
tts = IndexTTS.from_pretrained("zealerx/IndexTTS-2.5-mlx")             # or "zealerx/IndexTTS-2-mlx", or a local folder
tts.speak("你好，欢迎收听。", "speaker.wav", "out.wav", emo="delivery.wav", seed=0)

from speech_mlx.funasr.asr import Paraformer, CTPunc
text = Paraformer.from_pretrained("zealerx/paraformer-zh-mlx").transcribe("utterance_16k.wav")
print(CTPunc.from_pretrained("zealerx/ct-punc-mlx").punctuate(text))

from speech_mlx.funasr.campplus import CAMPPlus
from speech_mlx.funasr.emotion2vec import Emotion2vec
CAMPPlus.from_pretrained("zealerx/campplus-mlx").embedding("clip_16k.wav")          # [192]
Emotion2vec.from_pretrained("zealerx/emotion2vec_plus_large-mlx").scores("clip_16k.wav")

from speech_mlx.bs_roformer import BSRoformer
vocals = BSRoformer.from_pretrained("zealerx/BS-RoFormer-ep317-mlx").separate(stereo_44k)   # [2, n] float

from speech_mlx.utmos import UTMOS
UTMOS.from_pretrained("zealerx/UTMOS22-strong-mlx").score("clip_16k.wav")

import mlx.core as mx
from speech_mlx.dots_edit.model import EditModel
ed = EditModel.from_pretrained("zealerx/dots.tts.edit-mlx", dtype=mx.float32)
inputs = ed.prepare("source.wav", "edited transcript", "source transcript")
wave, _ = ed.edit(inputs)                                                            # 48 kHz float32
```

Every model loads with `from_pretrained(repo_or_local_folder)` and runs without PyTorch. Library messages go through
`logging` (nothing is printed). Paraformer handles one utterance at a time (as trained) and warns above 60 s; cut long
recordings first. Give the FunASR models 16 kHz
audio for exact agreement with FunASR (other rates are resampled with soxr).

## Port your own model

`speech_mlx.port` is the toolkit these ports were built with, usable for any PyTorch model:

```python
from speech_mlx.port import auto, parity, weights
mlx_model = auto.convert(torch_model.eval())                  # standard layers: converted automatically
weights.load_torch_weights(my_mlx_module, torch_module)       # custom forward(): your MLX code, weights by name
report = parity.layerwise(torch_model, mlx_model, [x], mlx_inputs=[x_channels_last])
report["first_divergence"]                                     # the first layer that differs, or None
parity.devices(torch_model, [x])                               # PyTorch CPU vs Apple GPU, layer by layer
```

The method, and the traps that cost time in these ports: [docs/PORTING.md](docs/PORTING.md).

## Convert the weights yourself

The `convert` modules need PyTorch and the original code; nothing else does.

```bash
python -m speech_mlx.indextts.convert --indextts-dir ~/index-tts --version 2.5 --out IndexTTS-2.5-mlx
python -m speech_mlx.funasr.convert paraformer --out paraformer-zh-mlx      # also: ct-punc, campplus, emotion2vec
python -c "from speech_mlx.bs_roformer import convert; convert('BS-RoFormer-ep317-mlx', model_dir='sep_models')"
python -c "from speech_mlx.utmos import convert; convert('UTMOS22-strong-mlx')"
python -m speech_mlx.dots_edit.convert --out dots.tts.edit-mlx
```

Parity checks: `tests/parity/` (one sample per model, against the PyTorch originals).

## Licences

Code: MIT, except `speech_mlx/indextts` (a Derivative Work of IndexTTS under the bilibili Model Use License) and the
files copied from FunASR (MIT) and dots.tts (Apache-2.0); see [NOTICE](NOTICE). The converted weights keep the licence of
the model they come from; see each model card.
