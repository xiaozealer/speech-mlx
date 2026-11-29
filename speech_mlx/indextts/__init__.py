"""IndexTTS (2.5 and 2.0) in MLX, on the Apple GPU: IndexTTS.from_pretrained("zealerx/IndexTTS-2.5-mlx").speak(text, clip, out).

  model.py     a line from text and clips to a WAV file: what the official infer_v2_5.py / infer_v2.py do, with the
               networks below, numpy audio features (audio.py) and the text front end (text.py). No PyTorch.
  convert.py   the one-off conversion of the official PyTorch checkpoints to the files model.py loads (store.py); the only
               part that needs PyTorch and the official model code.
  The networks, each rewritten from the official code and checked against it on real lines:
    gpt.py               the speech-token GPT (GPT-2 with a KV cache) and the sampling loop of transformers' generate
    decoder.py           the flow-matching decoder (DiT + WaveNet, Euler steps with classifier-free guidance)
    vocoder.py           BigVGAN v2
    length_regulator.py  semantic features -> mel frames
    codec.py             2.5: speech codes -> semantic features; 2.0: the codec's quantizer and code embeddings
    conditioning.py      the conformer + perceiver encoders: emotion vector, 2.0's speaker latents
    campplus.py          CAM++ speaker embedding (the decoder's style vector; 2.5: also the GPT's speaker condition)
    w2vbert.py           w2v-BERT 2.0, the first 17 layers that IndexTTS reads

Measured against the worker that loaded the official model with PyTorch (three lines per version, same clips, seed 0):
the clip features and the speech codes are identical, and with the same decoder noise the waveform differs by 78-87 dB
below the signal. Speed and memory: docs/PARITY.md.

This package is a Derivative Work of IndexTTS under the bilibili Model Use License (LICENSE_INDEXTTS in this folder).
"""
import sys


def available():
    """'' when MLX can run here, else the reason it cannot."""
    if sys.platform != "darwin":
        return "MLX runs on Apple silicon only"
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return "the package mlx is not installed"
    return ""



def __getattr__(name):
    """`from speech_mlx.indextts import IndexTTS` without importing MLX until it is used."""
    if name == "IndexTTS":
        from speech_mlx.indextts.model import IndexTTS

        return IndexTTS
    raise AttributeError(name)
