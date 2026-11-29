"""BS-RoFormer (lucidrains' design, as in python-audio-separator's uvr_lib_v5/roformer/bs_roformer.py) in MLX, with the
STFT, mask product, inverse STFT and audio-separator's chunked overlap-add in numpy: BSRoformer.from_pretrained(...)
.separate(stereo). Vocals within 98.8 dB of audio-separator's on 20 s of audio (docs/PARITY.md).

Band split (per band: RMSNorm, Linear to dim), then per layer a time transformer (over frames, per band) and a frequency
transformer (over bands, per frame): RMSNorm, attention with interleaved rotary positions on q and k and a sigmoid gate per
head, residual; RMSNorm, Linear, exact GELU, Linear, residual. Final RMSNorm, per band mask MLP (Linear, tanh, Linear, GLU).
RMSNorm here is L2-normalise x sqrt(dim) x gamma. The rotary angles are built from the model's own frequency table.
"""
import os

import mlx.core as mx
import numpy as np
from mlx import nn

from speech_mlx._common import to_np


def _a(t):
    return mx.array(to_np(t))


def _rms(x, p):
    gamma, scale = p
    n = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
    return x / mx.maximum(n, 1e-12) * scale * gamma


def _rmsp(m):
    return (_a(m.gamma), m.scale)


def _lin(m):
    return (_a(m.weight).T, _a(m.bias) if m.bias is not None else None)


def _apply(p, x):
    y = x @ p[0]
    return y + p[1] if p[1] is not None else y


class BSRoformerMLX:
    def __init__(self, model):
        if model.skip_connection or any(len(blk) != 2 for blk in model.layers):
            raise ValueError("unsupported BS-RoFormer variant (skip connection or linear attention)")
        self.dim_inputs = list(model.band_split.dim_inputs)
        self.band = [(_rmsp(net[0]), _lin(net[1])) for net in model.band_split.to_features]
        self.layers = []
        for time_t, freq_t in model.layers:
            self.layers.append([self._transformer(time_t), self._transformer(freq_t)])
        self.final = _rmsp(model.final_norm)
        # compile each transformer (fused norms, gates and activations; one compile per shape; 1.40 -> 1.19 s per 8 s chunk);
        # SPEECH_MLX_COMPILE=0 turns it off
        self.compiled = os.environ.get("SPEECH_MLX_COMPILE", "1") == "1"
        self._ready()
        self.masks = []
        for est in model.mask_estimators:
            bands = []
            for seq in est.to_freqs:
                mlp = seq[0]
                lins = [m for m in mlp if isinstance(m, type(mlp[0]))]
                acts = [type(m).__name__ for m in mlp if not hasattr(m, "weight")]
                if any(a != "Tanh" for a in acts):
                    raise ValueError(f"unexpected mask estimator activation {acts}")
                bands.append([_lin(m) for m in lins])
            self.masks.append(bands)

    @staticmethod
    def _transformer(tr):
        if type(tr.norm).__name__ != "Identity":
            raise ValueError("unexpected transformer output norm")
        out = []
        for attn, ff in tr.layers:
            rot = attn.rotary_embed
            if rot is not None and (rot.freqs_for != "lang" or rot.interpolate_factor != 1.0 or rot.learned_freq):
                raise ValueError("unexpected rotary embedding")
            out.append({"norm": _rmsp(attn.norm), "qkv": _lin(attn.to_qkv), "gates": _lin(attn.to_gates), "out": _lin(attn.to_out[0]),
                        "h": attn.heads, "scale": attn.scale,
                        "freqs": np.asarray(to_np(rot.freqs), dtype=np.float32) if rot is not None else None,
                        "ff_norm": _rmsp(ff.net[0]), "ff1": _lin(ff.net[1]), "ff2": _lin(ff.net[4])})
        return out

    def _ready(self):
        self._fns = {}

    _rope_cache = {}

    @classmethod
    def _rope_tables(cls, freqs, n):
        """cos and signed sin [n, rot_dim]. The angles are as rotary-embedding-torch builds them: position x freq, each repeated
        twice (pairs). The sin of the first element of each pair is negated, which is the sign `_rotate` needs."""
        key = (id(freqs), n)
        if key not in cls._rope_cache:
            ang = np.repeat(np.arange(n, dtype=np.float32)[:, None] * freqs[None, :], 2, axis=-1)
            sign = np.tile(np.array([-1.0, 1.0], dtype=np.float32), ang.shape[-1] // 2)
            cls._rope_cache[key] = (mx.array(np.cos(ang)), mx.array(np.sin(ang) * sign))
        return cls._rope_cache[key]

    @staticmethod
    def _rotate(x, cos, sin):
        """apply_rotary_emb: x * cos + rotate_half(x) * sin, with rotate_half on interleaved pairs (x1, x2) -> (-x2, x1).
        Written as x * cos + swap_pairs(x) * signed sin (`sin` from _rope_tables carries the sign): one reversed slice in place
        of two slices, a negation and a stack. The same values bit for bit; 6.7 -> 3.1 ms per transformer, separation about 6% faster
        (docs/notes/RESEARCH_buildbank_profile.md section 7)."""
        r = cos.shape[-1]
        xr = x[..., :r]
        swapped = xr.reshape(*xr.shape[:-1], r // 2, 2)[..., ::-1].reshape(xr.shape)
        out = xr * cos + swapped * sin
        return out if r == x.shape[-1] else mx.concatenate([out, x[..., r:]], axis=-1)

    @classmethod
    def _run(cls, layers, x):
        """x: [B, n, d] -> [B, n, d]."""
        B, n, d = x.shape
        for L in layers:
            y = _rms(x, L["norm"])
            h = L["h"]
            qkv = _apply(L["qkv"], y).reshape(B, n, 3, h, -1).transpose(2, 0, 3, 1, 4)  # (qkv b h n d)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if L["freqs"] is not None:
                cos, sin = cls._rope_tables(L["freqs"], n)
                q, k = cls._rotate(q, cos, sin), cls._rotate(k, cos, sin)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=L["scale"])
            gates = mx.sigmoid(_apply(L["gates"], y)).transpose(0, 2, 1)[..., None]  # b h n 1
            o = (o * gates).transpose(0, 2, 1, 3).reshape(B, n, -1)
            x = x + _apply(L["out"], o)
            y = _rms(x, L["ff_norm"])
            x = x + _apply(L["ff2"], nn.gelu(_apply(L["ff1"], y)))
        return x

    def _runner(self, i, j, layers):
        if not self.compiled:
            return lambda x: self._run(layers, x)
        if (i, j) not in self._fns:
            self._fns[(i, j)] = mx.compile(lambda x, layers=layers: self._run(layers, x))
        return self._fns[(i, j)]

    def __call__(self, x):
        """x: numpy [b, t, sum(dim_inputs)] (STFT as in the model: (f s) frequencies, real/imag last) -> mask numpy
        [b, n_stems, t, sum(dim_inputs)]."""
        x = mx.array(x)
        b, t, _ = x.shape
        feats, start = [], 0
        for size, (norm, lin) in zip(self.dim_inputs, self.band):
            feats.append(_apply(lin, _rms(x[..., start:start + size], norm)))
            start += size
        x = mx.stack(feats, axis=-2)  # b t f d
        f, d = x.shape[2], x.shape[3]
        for i, (time_t, freq_t) in enumerate(self.layers):
            run_t, run_f = self._runner(i, 0, time_t), self._runner(i, 1, freq_t)
            x = run_t(x.transpose(0, 2, 1, 3).reshape(b * f, t, d)).reshape(b, f, t, d).transpose(0, 2, 1, 3)
            x = run_f(x.reshape(b * t, f, d)).reshape(b, t, f, d)
            mx.eval(x)
        x = _rms(x, self.final)
        outs = []
        for bands in self.masks:
            parts = []
            for i, lins in enumerate(bands):
                y = x[:, :, i]
                for j, p in enumerate(lins):
                    y = _apply(p, y)
                    if j < len(lins) - 1:
                        y = mx.tanh(y)
                half = y.shape[-1] // 2
                parts.append(y[..., :half] * mx.sigmoid(y[..., half:]))  # GLU
            outs.append(mx.concatenate(parts, axis=-1))
        return np.array(mx.stack(outs, axis=1))


# ---------------- without PyTorch: STFT, the model's forward, audio-separator's chunking

def stft(x, n_fft, hop, win):
    """torch.stft(center=True, pad_mode="reflect", window=hann_window(win) (periodic), onesided) in numpy:
    x [C, n] float -> complex64 [C, n_fft // 2 + 1, frames]."""
    w = np.zeros(n_fft, np.float64)
    off = (n_fft - win) // 2
    w[off:off + win] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    xp = np.pad(x, ((0, 0), (n_fft // 2, n_fft // 2)), mode="reflect")
    n_frames = 1 + (xp.shape[1] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = xp[:, idx] * w
    return np.fft.rfft(frames, axis=-1).transpose(0, 2, 1).astype(np.complex64)


def istft(X, n_fft, hop, win, length=None):
    """torch.istft(center=True, window=hann_window(win)) in numpy: complex [C, F, frames] -> float32 [C, n]."""
    w = np.zeros(n_fft, np.float64)
    off = (n_fft - win) // 2
    w[off:off + win] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    frames = np.fft.irfft(X.transpose(0, 2, 1), n=n_fft, axis=-1) * w
    C, T = frames.shape[0], frames.shape[1]
    n = n_fft + hop * (T - 1)
    y = np.zeros((C, n))
    env = np.zeros(n)
    for t in range(T):
        y[:, t * hop:t * hop + n_fft] += frames[:, t]
        env[t * hop:t * hop + n_fft] += w * w
    start = n_fft // 2
    end = n - n_fft // 2 if length is None else start + length
    y, env = y[:, start:end], env[start:end]
    return (y / np.where(env > 1e-11, env, 1.0)).astype(np.float32)


class BSRoformer:
    """BS-RoFormer source separation without PyTorch. separate(): stereo audio at the model's rate -> one stem (Vocals for
    the released viperx model) per call, chunked and blended as audio-separator's MDXC separator does for RoFormers
    (chunks of hop * (dim_t - 1) samples every chunk // overlap, a Hamming window, weighted average)."""

    def __init__(self, folder):
        import json

        from speech_mlx import store

        with open(os.path.join(folder, "config.json")) as f:
            self.cfg = json.load(f)
        self.net = store.load(folder, "bs_roformer")

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/BS-RoFormer-ep317-mlx", revision=None):
        from speech_mlx.hub import local_path

        return cls(local_path(repo_or_path, revision))

    def model(self, part):
        """The network's forward on one chunk: [C, n] -> [stems, C, n'] (n' = n rounded down to whole hops)."""
        c = self.cfg
        C = c["audio_channels"]
        X = stft(part, c["n_fft"], c["hop"], c["win"])  # [C, F, T]
        Fq, T = X.shape[1], X.shape[2]
        spec = np.stack([X.real, X.imag], -1).transpose(1, 0, 2, 3).reshape(Fq * C, T, 2)  # (f s) t c
        x = spec.transpose(1, 0, 2).reshape(1, T, Fq * C * 2)  # b t (f c)
        mask = self.net(x)[0]  # [n, t, (f s) c]
        n = mask.shape[0]
        mask = mask.reshape(n, T, Fq * C, 2).transpose(0, 2, 1, 3)
        m = mask[..., 0] + 1j * mask[..., 1]  # [n, (f s), t]
        S = (spec[..., 0] + 1j * spec[..., 1])[None] * m
        S = S.reshape(n, Fq, C, T).transpose(0, 2, 1, 3).reshape(n * C, Fq, T)  # (n s) f t
        y = istft(S, c["n_fft"], c["hop"], c["win"])
        mx.clear_cache()
        return y.reshape(n, C, -1)

    def separate(self, mix, overlap=4):
        """mix float [C, n] (or [n] mono, repeated to the model's channels) at cfg["sample_rate"] -> [C, n] of the stem."""
        mix = np.asarray(mix, dtype=np.float32)
        if mix.ndim == 1:
            mix = np.repeat(mix[None], self.cfg["audio_channels"], axis=0)
        if mix.ndim != 2 or mix.shape[0] != self.cfg["audio_channels"]:
            raise ValueError(f"mix must be [{self.cfg['audio_channels']}, samples] (or mono [samples]) at {self.cfg['sample_rate']} Hz, got {mix.shape}")
        if overlap < 1:
            raise ValueError("overlap must be at least 1")
        chunk = self.cfg["hop"] * (self.cfg["dim_t"] - 1)
        step = chunk // overlap
        starts = []
        for off in range(0, mix.shape[1], step):
            if off + chunk >= mix.shape[1]:
                tail = max(mix.shape[1] - chunk, 0)
                if not starts or starts[-1] != tail:
                    starts.append(tail)
                break
            starts.append(off)
        window = np.hamming(chunk).astype(np.float32)
        result = np.zeros((self.cfg["num_stems"],) + mix.shape, np.float32)
        counter = np.zeros_like(result)
        for s in starts:
            part = mix[:, s:s + chunk]
            y = self.model(part)
            n = min(part.shape[1], y.shape[-1], chunk)
            result[..., s:s + n] += y[..., :n] * window[:n]
            counter[..., s:s + n] += window[:n]
        out = result / np.maximum(counter, 1e-10)
        return out[0] if self.cfg["num_stems"] == 1 else out


def convert(out, model_file="model_bs_roformer_ep_317_sdr_12.9755.ckpt", model_dir="sep_models"):
    """audio-separator's BS-RoFormer (the released viperx checkpoint) -> an MLX folder. Needs audio-separator and PyTorch."""
    import json

    from audio_separator.separator import Separator

    from speech_mlx import store

    sep = Separator(model_file_dir=model_dir, output_dir=out, output_format="WAV", log_level=40)
    sep.load_model(model_file)
    mi, m = sep.model_instance, sep.model_instance.model_run
    cfg = mi.model_data_cfgdict
    kw = m.stft_kwargs
    if kw.get("normalized"):
        raise ValueError("normalized STFT not supported")
    os.makedirs(out, exist_ok=True)
    store.save(BSRoformerMLX(m), out, "bs_roformer")
    info = {"source": {"repo": "nomadkaraoke/python-audio-separator", "model": model_file}, "format": 1,
            "n_fft": kw["n_fft"], "hop": kw["hop_length"], "win": kw["win_length"], "audio_channels": m.audio_channels,
            "num_stems": m.num_stems, "dim_t": int(cfg.inference.dim_t), "sample_rate": int(cfg.audio.get("sample_rate", 44100)),
            "stem": cfg.training.target_instrument or list(cfg.training.instruments)}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(info, f, indent=1)
    return out
