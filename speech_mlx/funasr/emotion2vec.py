"""emotion2vec+ large (FunASR's Emotion2vec, a data2vec 2.0 audio model) in MLX: Emotion2vec.from_pretrained(...).scores(audio)
gives the utterance emotion scores FunASR gives (within 5.5e-7, docs/PARITY.md).

Waveform layer-normalised as a whole; conv feature extractor (7 convs, each LayerNorm over channels and GELU); LayerNorm
and Linear 512 -> 1024; plus a convolutional relative position encoder (5 grouped convs, kernel 19, LayerNorm without
affine, GELU); 10 learned extra tokens in front; prenet (LayerNorm, 4 post-norm blocks) and 8 post-norm blocks, all with
the same ALiBi attention bias (built by FunASR's own get_alibi_bias, times the learned per-head scale); extra tokens
dropped; mean over frames; Linear to 9 classes; the unused classes masked; softmax.
"""
import os

import mlx.core as mx
import numpy as np

from speech_mlx import ssl


class Emotion2vecMLX:
    def __init__(self, model):
        fe = model.modality_encoders["AUDIO"]
        if model.norm is not None or fe.fixed_positional_encoder is not None or fe.extra_tokens is None:
            raise ValueError("unsupported emotion2vec variant")
        if fe.alibi_scale is not None and fe.alibi_scale.size(0) != 1:
            raise ValueError("per-layer ALiBi scale not supported")
        self.normalize = bool(model.cfg.normalize)
        self.local = []
        for layer in fe.local_encoder.conv_layers:
            norms = [m for m in layer.modules() if "LayerNorm" in type(m).__name__]
            self.local.append((ssl.conv(layer[0]), ssl.ln(norms[0]) if norms else None))
        pf = fe.project_features
        self.proj_ln, self.proj_lin = ssl.ln(pf[1]), ssl.lin(pf[2])
        self.rel = []
        for seq in [m for m in fe.relative_positional_encoder if type(m).__name__ == "Sequential"]:
            c, same = seq[0], seq[1]
            if getattr(same, "remove", 0):
                raise ValueError("even-kernel relative position conv not supported")
            self.rel.append((ssl.conv(c), ssl.ln(seq[3])))
        self.extra = ssl.a(fe.extra_tokens)
        self.ctx_norm = ssl.ln(fe.context_encoder.norm) if fe.context_encoder.norm is not None else None
        if fe.context_encoder.layer_norm_first:
            raise ValueError("unsupported context encoder")
        self.prenet = [self._block(b) for b in fe.context_encoder.blocks]
        self.blocks = [self._block(b) for b in model.blocks]
        self.out = ssl.lin(model.proj) if model.proj is not None else None
        self.n_extra = fe.extra_tokens.size(1)
        self.heads = fe.modality_cfg.num_alibi_heads
        if getattr(fe.modality_cfg, "alibi_dims", 1) != 1:
            raise ValueError("only 1-D ALiBi is supported")
        # the learned per-head scale (clamped at 0, as the model applies it); None when the model has none
        self.alibi_scale = None if fe.alibi_scale is None else fe.alibi_scale.detach().float().cpu().clamp_min(0).reshape(-1).numpy()
        self.compiled = os.environ.get("SPEECH_MLX_COMPILE", "1") == "1"
        self._ready()

    def _ready(self):
        self._bias = {}
        self._fn = mx.compile(self._forward) if self.compiled else self._forward

    @staticmethod
    def _block(b):
        if b.layer_norm_first or b.attn.cosine_attention:
            raise ValueError("unsupported emotion2vec block")
        return {"qkv": ssl.lin(b.attn.qkv), "o": ssl.lin(b.attn.proj), "h": b.attn.num_heads, "scale": float(b.attn.scale),
                "n1": ssl.ln(b.norm1), "n2": ssl.ln(b.norm2), "fc1": ssl.lin(b.mlp.fc1), "fc2": ssl.lin(b.mlp.fc2)}

    @staticmethod
    def _slopes(n):
        """FunASR's get_alibi slopes (the ALiBi paper's geometric sequence, extended for a non power of 2)."""
        import math

        def pow2(k):
            start = 2 ** (-(2 ** -(math.log2(k) - 3)))
            return [start * start ** i for i in range(k)]
        if math.log2(n).is_integer():
            return pow2(n)
        c = 2 ** math.floor(math.log2(n))
        return pow2(c) + Emotion2vecMLX._slopes(2 * c)[0::2][: n - c]

    def alibi(self, T):
        """The ALiBi bias [1, H, n_extra + T, n_extra + T]: per head, slope * -|i - j| (float32, as FunASR's get_alibi)
        times the learned scale, padded with zeros for the extra tokens."""
        if T not in self._bias:
            slopes = np.array(self._slopes(self.heads), dtype=np.float32)
            pos = -np.abs(np.arange(T)[None, :] - np.arange(T)[:, None]).astype(np.float32)
            ab = slopes[:, None, None] * pos[None]
            if self.alibi_scale is not None:
                ab = ab * self.alibi_scale.astype(np.float32)[:, None, None]
            ab = np.pad(ab[None], ((0, 0), (0, 0), (self.n_extra, 0), (self.n_extra, 0)))
            if len(self._bias) > 64:
                self._bias.clear()
            self._bias[T] = mx.array(ab.astype(np.float32))
        return self._bias[T]

    @staticmethod
    def _run_block(L, x, bias):
        x = x + ssl.attention(x, L["qkv"], L["o"], L["h"], L["scale"], bias)
        r = x = ssl.norm(L["n1"], x)
        x = ssl.apply(L["fc2"], ssl.gelu(ssl.apply(L["fc1"], x)))
        return ssl.norm(L["n2"], r + x)

    def _local(self, wav):
        x = wav[:, :, None]
        for c, n in self.local:
            x = ssl.run_conv(c, x)
            if n is not None:
                x = ssl.norm(n, x)
            x = ssl.gelu(x)
        return ssl.apply(self.proj_lin, ssl.norm(self.proj_ln, x))

    def _forward(self, wav, bias):
        x = self._local(wav)
        pos = x
        for c, n in self.rel:
            pos = ssl.gelu(ssl.norm(n, ssl.run_conv(c, pos)))
        x = x + pos
        x = mx.concatenate([mx.broadcast_to(self.extra, (x.shape[0],) + self.extra.shape[1:]), x], axis=1)
        if self.ctx_norm is not None:
            x = ssl.norm(self.ctx_norm, x)
        for L in self.prenet + self.blocks:
            x = self._run_block(L, x, bias)
        return x[:, self.n_extra:]

    def frames(self, wav):
        """wav numpy [n] (16 kHz) -> frame features numpy [T, 1024]."""
        w = np.asarray(wav, dtype=np.float32)
        if self.normalize:
            w = (w - w.mean()) / np.sqrt(w.var() + 1e-5)
        x = mx.array(w[None])
        T = self._frames_len(len(w))
        return self._fn(x, self.alibi(T))[0]

    def _frames_len(self, n):
        for c, _ in self.local:
            k = c["w"].shape[1]
            n = (n + 2 * c["pad"] - k) // c["stride"] + 1
        return n

    def logits(self, wav):
        """Utterance class logits numpy [n_classes] (mean of the frames, then the projection)."""
        return np.array(ssl.apply(self.out, self.frames(wav).mean(axis=0)))


class Emotion2vec:
    """emotion2vec+ large without PyTorch: audio -> utterance emotion scores, as FunASR's
    AutoModel(model="emotion2vec_plus_large").generate(..., granularity="utterance") gives them (the unused classes masked,
    softmax over the rest)."""

    def __init__(self, folder):
        import json

        from speech_mlx import store

        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.net = store.load(folder, "emotion2vec")

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/emotion2vec_plus_large-mlx", revision=None):
        from speech_mlx.hub import local_path

        return cls(local_path(repo_or_path, revision))

    def scores(self, audio):
        """Audio (path or 16 kHz float array) -> {label: score} for the used labels, in the model's order."""
        from speech_mlx.funasr.asr import load_audio

        logits = self.net.logits(load_audio(audio, 16000)).astype(np.float64)
        labels = self.cfg["labels"]
        used = [i for i, lab in enumerate(labels) if not lab.startswith("unuse")]
        z = logits[used] - logits[used].max()
        p = np.exp(z) / np.exp(z).sum()
        return {labels[i]: float(v) for i, v in zip(used, p)}

    def embedding(self, audio):
        """Audio -> the utterance embedding (mean of the frame features, 1024)."""
        from speech_mlx.funasr.asr import load_audio

        return np.array(self.net.frames(load_audio(audio, 16000)).mean(axis=0))
