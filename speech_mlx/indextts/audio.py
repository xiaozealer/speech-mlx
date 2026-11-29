"""The audio features IndexTTS computes from the speaker and delivery clips, and the writing of the result, in numpy
(no PyTorch, torchaudio, librosa or transformers). Each function reproduces what the official code calls:

  load(path, sr)              librosa.load: mono float32, resampled with soxr (HQ), length ceil(n * sr / native)
  resample_sinc(x, a, b)      torchaudio.transforms.Resample (windowed sinc, Hann, width 6, rolloff 0.99)
  kaldi_fbank(x, ...)         torchaudio.compliance.kaldi.fbank with its defaults (25 ms povey window, 10 ms shift, 512-point
                              FFT, pre-emphasis 0.97, DC removal, 80 mel bands from 20 Hz, log of the power)
  w2v_features(x)             transformers' SeamlessM4TFeatureExtractor: the same fbank on 16-bit scale, normalised per band,
                              padded to an even number of frames (value 1), pairs of frames stacked -> [T/2, 160] and a mask
  mel(x, ...)                 indextts/s2mel/modules/audio.py mel_spectrogram (reflect padding, Hann STFT, slaney mel, log)
  fade_tail, save_wav         indextts/utils/common.py fade_out_tail and save_pcm_wav
Checked against the official functions on real clips (docs/notes/RESEARCH_mlx_ane.md).
"""
import math

import numpy as np
import soundfile as sf

FLOAT32_EPS = 1.1920928955078125e-07


def load(path, sr=22050, max_seconds=None):
    """The clip as mono float32 at `sr`, cut to max_seconds."""
    import soxr

    y, native = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]
    if native != sr:
        n = int(math.ceil(len(y) * sr / native))
        y = soxr.resample(y, native, sr, quality="soxr_hq").astype(np.float32)
        y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    if max_seconds:
        y = y[:int(max_seconds * sr)]
    return np.ascontiguousarray(y, dtype=np.float32)


def _frames(x, length, hop):
    """[n, length] windows of x every `hop` samples (a view), only windows that fit."""
    n = 1 + (len(x) - length) // hop if len(x) >= length else 0
    return np.lib.stride_tricks.as_strided(x, shape=(n, length), strides=(x.strides[0] * hop, x.strides[0]), writeable=False)


def resample_sinc(x, orig, new, width=6, rolloff=0.99):
    """x float32 [n] at `orig` Hz -> float32 at `new` Hz."""
    if orig == new:
        return x
    g = math.gcd(orig, new)
    orig, new = orig // g, new // g
    base = min(orig, new) * rolloff
    w = math.ceil(width * orig / base)
    idx = np.arange(-w, w + orig, dtype=np.float64)[None, :] / orig
    # torchaudio divides the output phases in float32 before the rest is done in float64; the same here, or the
    # samples differ by 3e-6, which is enough to change the features of near-silent frames
    t = ((np.arange(0, -new, -1, dtype=np.float32) / np.float32(new)).astype(np.float64)[:, None] + idx) * base
    t = np.clip(t, -width, width)
    window = np.cos(t * math.pi / width / 2) ** 2
    t = t * math.pi
    kernel = (np.where(t == 0, 1.0, np.sin(t) / np.where(t == 0, 1.0, t)) * window * (base / orig)).astype(np.float32)  # [new, 2w + orig]
    padded = np.pad(x.astype(np.float32), (w, w + orig))
    out = _frames(padded, kernel.shape[1], orig) @ kernel.T  # [frames, new]
    return np.ascontiguousarray(out.reshape(-1)[:int(math.ceil(new * len(x) / orig))], dtype=np.float32)


def _kaldi_mel_bank(n_mels, n_fft, sr, low=20.0):
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lo, hi = mel(low), mel(sr / 2.0)
    delta = (hi - lo) / (n_mels + 1)
    left = lo + np.arange(n_mels)[:, None] * delta
    freqs = mel(sr / n_fft * np.arange(n_fft // 2 + 1))[None, :]
    bank = np.maximum(0.0, np.minimum((freqs - left) / delta, (left + 2 * delta - freqs) / delta))
    bank[:, -1] = 0.0  # Kaldi has no band at the Nyquist frequency
    return bank  # [n_mels, n_fft / 2 + 1]


_BANKS = {}


def kaldi_fbank(x, sr=16000, n_mels=80, scale=1.0, floor=FLOAT32_EPS, single_fft=False):
    """x float [n] -> log mel energies float32 [frames, n_mels]. scale: factor applied to the samples first.
    single_fft: round the spectrum to single precision before taking the power, as transformers' extractor does."""
    length, hop, n_fft = int(sr * 0.025), int(sr * 0.010), 512
    fr = _frames(np.asarray(x, dtype=np.float64) * scale, length, hop).copy()
    fr -= fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    fr *= np.hanning(length) ** 0.85  # povey window
    spec = np.fft.rfft(fr, n=n_fft, axis=1)
    power = np.abs(spec.astype(np.complex64) if single_fft else spec, dtype=np.float64) ** 2
    key = (n_mels, n_fft, sr)
    if key not in _BANKS:
        _BANKS[key] = _kaldi_mel_bank(n_mels, n_fft, sr)
    return np.log(np.maximum(power @ _BANKS[key].T, floor)).astype(np.float32)


def w2v_features(x, sr=16000, stride=2, pad_value=1.0):
    """16 kHz float32 [n] -> (features float32 [1, T, 160], mask int [1, T]) as w2v-BERT 2.0 takes them."""
    f = kaldi_fbank(x, sr, 80, scale=2.0 ** 15, floor=1.192092955078125e-07, single_fft=True)
    f = np.ascontiguousarray(f.T).T  # the extractor normalises a transposed [bands, frames] array; sums over another layout round differently
    f = (f - f.mean(axis=0, keepdims=True)) / np.sqrt(f.var(axis=0, ddof=1, keepdims=True) + 1e-7)
    n = f.shape[0]
    mask = np.ones(n, dtype=np.int32)
    if n % stride:
        extra = stride - n % stride
        f = np.concatenate([f, np.full((extra, f.shape[1]), pad_value, dtype=f.dtype)])
        mask = np.concatenate([mask, np.zeros(extra, dtype=np.int32)])
    return f.reshape(1, f.shape[0] // stride, f.shape[1] * stride).astype(np.float32), mask[stride - 1::stride][None]


def _slaney_mel_bank(sr, n_fft, n_mels, fmin, fmax):
    def to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (math.log(6.4) / 27.0), f / (200.0 / 3))

    def to_hz(m):
        return np.where(m >= 15.0, 1000.0 * np.exp((math.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3))

    edges = to_hz(np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    ramps = edges[:, None] - freqs[None, :]
    widths = np.diff(edges)
    bank = np.maximum(0.0, np.minimum(-ramps[:-2] / widths[:-1, None], ramps[2:] / widths[1:, None]))
    return (bank * (2.0 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


def mel(x, sr=22050, n_fft=1024, hop=256, win=1024, n_mels=80, fmin=0.0, fmax=None):
    """x float32 [n] -> log mel spectrogram float32 [1, n_mels, frames] (the decoder's prompt)."""
    pad = (n_fft - hop) // 2
    padded = np.pad(np.asarray(x, dtype=np.float32), (pad, pad), mode="reflect")
    window = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(win) / win)).astype(np.float32)  # periodic Hann
    spec = np.fft.rfft(_frames(padded, n_fft, hop) * window, axis=1)
    mag = np.sqrt(spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2 + 1e-9)
    key = ("slaney", sr, n_fft, n_mels, fmin, fmax)
    if key not in _BANKS:
        _BANKS[key] = _slaney_mel_bank(sr, n_fft, n_mels, fmin, fmax or sr / 2.0)
    return np.log(np.maximum(_BANKS[key] @ mag.T, 1e-5)).astype(np.float32)[None]


def fade_tail(wav, sr, ms=20.0):
    """Ramp the last `ms` of a waveform [n] to zero (a stop token sampled early would leave a click)."""
    n = min(int(sr * ms / 1000.0), len(wav))
    if n <= 1:
        return wav
    out = wav.astype(np.float32).copy()
    out[-n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n)))).astype(np.float32)
    return out


def save_wav(path, pcm, sr):
    """Write a waveform on the 16-bit scale (values within +-32767) as a 16-bit PCM WAV file."""
    x = np.clip(np.asarray(pcm, dtype=np.float32) / 32767.0, -1.0, 1.0)
    sf.write(path, np.clip(np.rint(x * 32768.0), -32768, 32767).astype(np.int16), sr, subtype="PCM_16")
