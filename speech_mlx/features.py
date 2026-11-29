"""Audio features in numpy, as the PyTorch models compute them: Kaldi filterbanks (torchaudio.compliance.kaldi.fbank,
which FunASR copies as funasr.utils.fbank), FunASR's low-frame-rate stacking (apply_lfr) and its mean/variance
normalisation from a Kaldi am.mvn file (load_cmvn / apply_cmvn). Float32 throughout, like the originals."""
import math

import numpy as np

EPS = np.finfo(np.float32).eps


def _window(kind, n):
    i = np.arange(n, dtype=np.float64)
    if kind == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * math.pi * i / (n - 1))
    elif kind == "hanning":
        w = 0.5 - 0.5 * np.cos(2 * math.pi * i / (n - 1))
    elif kind == "povey":
        w = (0.5 - 0.5 * np.cos(2 * math.pi * i / (n - 1))) ** 0.85
    elif kind == "rectangular":
        w = np.ones(n)
    else:
        raise ValueError(f"unsupported window {kind}")
    return w.astype(np.float32)


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def mel_banks(num_bins, padded, fs, low_freq=20.0, high_freq=0.0):
    """Kaldi's triangular mel filters, [num_bins, padded // 2 + 1] (the last column, Nyquist, is zero as in torchaudio)."""
    nyquist = 0.5 * fs
    if high_freq <= 0.0:
        high_freq += nyquist
    n_fft_bins = padded // 2
    width = fs / padded
    mel_low, mel_high = _mel(low_freq), _mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = np.arange(num_bins, dtype=np.float64)[:, None]
    left, center, right = mel_low + b * delta, mel_low + (b + 1) * delta, mel_low + (b + 2) * delta
    mel = _mel(width * np.arange(n_fft_bins, dtype=np.float64))[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)


def kaldi_fbank(wave, fs=16000, num_mel_bins=80, frame_length=25.0, frame_shift=10.0, window_type="povey", preemphasis=0.97,
                remove_dc_offset=True, low_freq=20.0, high_freq=0.0, snip_edges=True, energy_floor=0.0):
    """torchaudio.compliance.kaldi.fbank with dither 0 and its other defaults: wave float [n] -> log mel energies
    [frames, num_mel_bins] float32. (Dither is left out: it adds random noise, so runs could not be compared.)"""
    x = np.asarray(wave, dtype=np.float32)
    size, shift = int(fs * frame_length * 0.001), int(fs * frame_shift * 0.001)
    padded = 1 << (size - 1).bit_length()
    if snip_edges:
        if len(x) < size:
            return np.zeros((0, num_mel_bins), np.float32)
        n = 1 + (len(x) - size) // shift
        frames = np.lib.stride_tricks.as_strided(x, (n, size), (x.strides[0] * shift, x.strides[0])).copy()
    else:
        n = (len(x) + shift // 2) // shift
        pad = size // 2 - shift // 2
        xp = np.concatenate([x[:pad][::-1], x, x[::-1][: max(0, (n - 1) * shift + size - pad - len(x))]])
        frames = np.lib.stride_tricks.as_strided(xp, (n, size), (xp.strides[0] * shift, xp.strides[0])).copy()
    if remove_dc_offset:
        frames = frames - frames.mean(axis=1, keepdims=True)
    if preemphasis != 0.0:
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = frames - np.float32(preemphasis) * prev
    frames = frames * _window(window_type, size)
    spec = np.fft.rfft(frames, n=padded, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ mel_banks(num_mel_bins, padded, fs, low_freq, high_freq).T
    return np.log(np.maximum(mel, EPS)).astype(np.float32)


def load_cmvn(path):
    """FunASR's am.mvn (Kaldi nnet text: <AddShift> means, <Rescale> inverse stds) -> [2, dim] float32."""
    with open(path, encoding="utf-8") as f:
        lines = [ln.split() for ln in f if ln.split()]
    means = scales = None
    for i, ln in enumerate(lines[:-1]):
        nxt = lines[i + 1]
        if nxt and nxt[0] == "<LearnRateCoef>":
            if ln[0] == "<AddShift>":
                means = nxt[3:-1]
            elif ln[0] == "<Rescale>":
                scales = nxt[3:-1]
    if means is None or scales is None:
        raise ValueError(f"no <AddShift>/<Rescale> statistics in {path}")
    return np.array([means, scales], dtype=np.float32)


def apply_cmvn(feats, cmvn):
    return ((feats + cmvn[0, : feats.shape[1]]) * cmvn[1, : feats.shape[1]]).astype(np.float32)


def apply_lfr(feats, m, n):
    """FunASR's low frame rate: stack m frames every n frames ((m - 1) // 2 copies of the first frame in front, the last
    frame repeated at the end as needed) -> [ceil(T / n), m * dim]."""
    T, dim = feats.shape
    T_lfr = int(math.ceil(T / n))
    x = np.vstack([np.repeat(feats[:1], (m - 1) // 2, axis=0), feats])
    T = T + (m - 1) // 2
    out = np.empty((T_lfr, m * dim), np.float32)
    for i in range(T_lfr):
        if m <= T - i * n:
            out[i] = x[i * n:i * n + m].reshape(-1)
        else:
            rest = x[i * n:].reshape(-1)
            out[i] = np.concatenate([rest, np.tile(x[-1], m - (T - i * n))])
    return out
