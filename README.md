# speech-mlx

MLX ports of speech models for Apple silicon, each checked against its PyTorch original ([docs/PARITY.md](docs/PARITY.md)).
No PyTorch at run time: the networks run in MLX, the audio and text front ends in numpy.

| Model | What it does | Package | Weights (Hugging Face) |
|---|---|---|---|
| IndexTTS 2.5 | zero-shot TTS (Chinese, English), delivery from a clip or by named emotion | `speech_mlx.indextts` | `zealerx/IndexTTS-2.5-mlx` |
| IndexTTS 2.0 | zero-shot TTS | `speech_mlx.indextts` | `zealerx/IndexTTS-2-mlx` |
| dots.tts.edit | speech editing (substitute, insert, delete words; emotion, pitch, rate, pauses) | `speech_mlx.dots_edit` | `zealerx/dots.tts.edit-mlx` |
| Paraformer-zh | Mandarin speech recognition | `speech_mlx.funasr` | `zealerx/paraformer-zh-mlx` |
| CT-Punc | Chinese punctuation restoration | `speech_mlx.funasr` | `zealerx/ct-punc-mlx` |
| CAM++ | speaker embeddings (FunASR's, CN-Celeb) | `speech_mlx.funasr` | `zealerx/campplus-mlx` |
| emotion2vec+ large | speech emotion (9 classes) | `speech_mlx.funasr` | `zealerx/emotion2vec_plus_large-mlx` |
| BS-RoFormer ep317 | vocal / accompaniment separation | `speech_mlx.bs_roformer` | `zealerx/BS-RoFormer-ep317-mlx` |
| UTMOS22 strong | predicted MOS (speech quality) | `speech_mlx.utmos` | `zealerx/UTMOS22-strong-mlx` |

All weights are float32, as released (dots.tts.edit's LM keeps its released bf16).

## Install

```bash
pip install "speech-mlx[indextts] @ git+https://github.com/xiaozealer/speech-mlx"      # IndexTTS text front end
pip install "speech-mlx[dots] @ git+https://github.com/xiaozealer/speech-mlx"          # dots.tts.edit (pulls sb1992/dots-tts-mlx)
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
