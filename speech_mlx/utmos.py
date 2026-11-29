"""UTMOS22 strong learner (SpeechMOS v1.2.0, torch.hub tarepan/SpeechMOS) in MLX: predicted MOS (1-5) of 16 kHz speech.
UTMOS.from_pretrained(...).score(audio). Within 8e-6 of the PyTorch model (docs/PARITY.md); per clip about as fast as
PyTorch on the Apple GPU, slower over many clips (its BiLSTM runs as 400 small steps per clip).

wav2vec2 base: conv feature extractor (conv 10/5 + per-channel GroupNorm + GELU, then 6 convs + GELU), LayerNorm, Linear
512 -> 768; plus a weight-normed grouped position conv (kernel 128, last frame dropped, GELU); LayerNorm; padded to an
even length (the pad frame masked as a key); 12 post-norm transformer layers (12 heads, GELU); pad dropped. Then the
domain and judge embeddings appended to every frame (1024), a bidirectional LSTM (512 each way), Linear 1024 -> 2048,
ReLU, Linear -> 1; mean over frames, x 2 + 3.
"""
import mlx.core as mx
import numpy as np

from speech_mlx import ssl


class UTMOS22MLX:
    def __init__(self, model):
        w2v = model.wav2vec2
        convs = w2v.feature_extractor.conv_layers
        self.convs = [ssl.conv(seq[0]) for seq in convs]
        gn = convs[0][2]
        if type(gn).__name__ != "GroupNorm" or gn.num_groups != gn.num_channels:
            raise ValueError("unexpected first conv norm")
        self.gn = (ssl.a(gn.weight), ssl.a(gn.bias), float(gn.eps))
        self.ln0, self.proj = ssl.ln(w2v.layer_norm), ssl.lin(w2v.post_extract_proj)
        enc = w2v.encoder
        self.pos = ssl.conv(enc.pos_conv[0])
        self.enc_ln = ssl.ln(enc.layer_norm)
        self.layers = [{"qkv": (ssl.lin(L.self_attn.q_proj), ssl.lin(L.self_attn.k_proj), ssl.lin(L.self_attn.v_proj)),
                        "o": ssl.lin(L.self_attn.out_proj), "h": L.self_attn.num_heads,
                        "n1": ssl.ln(L.self_attn_layer_norm), "n2": ssl.ln(L.final_layer_norm),
                        "fc1": ssl.lin(L.fc1), "fc2": ssl.lin(L.fc2)} for L in enc.layers]
        self.dim = w2v.post_extract_proj.out_features
        self.extra = mx.concatenate([ssl.a(model.domain_emb), ssl.a(model.judge_emb)], axis=-1)  # [1, 256]
        lstm = model.blstm
        if not lstm.bidirectional or lstm.num_layers != 1 or not lstm.batch_first:
            raise ValueError("unexpected LSTM")
        self.H = lstm.hidden_size
        g = lambda n: ssl.a(getattr(lstm, n))
        # both directions in one batched step: input projections [2, I, 4H], recurrent [2, H, 4H], biases [2, 1, 4H]
        self.w_ih = mx.stack([g("weight_ih_l0").T, g("weight_ih_l0_reverse").T])
        self.w_hh = mx.stack([g("weight_hh_l0").T, g("weight_hh_l0_reverse").T])
        self.b = mx.stack([g("bias_ih_l0") + g("bias_hh_l0"), g("bias_ih_l0_reverse") + g("bias_hh_l0_reverse")])[:, None]
        self.p1, self.p2 = ssl.lin(model.projection[0]), ssl.lin(model.projection[2])
        # not compiled: every clip is a new length, and a compile per length (0.19 s for 8 s of audio) costs far more
        # than it saves (wav2vec2 0.022 s, LSTM 0.016-0.034 s per 8 s clip, uncompiled)
        self._ready()

    def _ready(self):
        self._ssl, self._step = self._wav2vec2, self._lstm_step

    def _wav2vec2(self, wav):
        x = wav[:, :, None]
        for i, c in enumerate(self.convs):
            x = ssl.run_conv(c, x)
            if i == 0:  # GroupNorm with one channel per group: normalise each channel over time
                mu = x.mean(axis=1, keepdims=True)
                var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
                x = (x - mu) * mx.rsqrt(var + self.gn[2]) * self.gn[0] + self.gn[1]
            x = ssl.gelu(x)
        x = ssl.apply(self.proj, ssl.norm(self.ln0, x))
        T = x.shape[1]
        pos = ssl.run_conv(self.pos, x)[:, :T]  # SamePad: the conv gives T + 1 frames, the last one is dropped
        x = ssl.norm(self.enc_ln, x + ssl.gelu(pos))
        bias = None
        if T % 2:  # fairseq pads to a multiple of 2 and masks the pad as a key
            x = mx.pad(x, [(0, 0), (0, 1), (0, 0)])
            bias = mx.array(np.concatenate([np.zeros(T, np.float32), [-np.inf]]).astype(np.float32))[None, None, None, :]
        heads = self.layers[0]["h"]
        scale = (self.dim // heads) ** -0.5
        for L in self.layers:
            x = ssl.norm(L["n1"], x + ssl.attention(x, L["qkv"], L["o"], L["h"], scale, bias))
            x = ssl.norm(L["n2"], x + ssl.apply(L["fc2"], ssl.gelu(ssl.apply(L["fc1"], x))))
        return x[:, :T]

    def _lstm_step(self, xp, h, c):
        """xp [2, 4H] (input projections at this step for both directions), h, c [2, 1, H]."""
        gates = xp[:, None] + h @ self.w_hh  # [2, 1, 4H], torch gate order i, f, g, o
        i, f, g, o = mx.split(gates, 4, axis=-1)
        c = mx.sigmoid(f) * c + mx.sigmoid(i) * mx.tanh(g)
        h = mx.sigmoid(o) * mx.tanh(c)
        return h, c

    def __call__(self, wav):
        """wav numpy [n] at 16 kHz -> predicted MOS (float)."""
        feats = self._ssl(mx.array(np.asarray(wav, dtype=np.float32)[None]))[0]  # [T, 768]
        T = feats.shape[0]
        x = mx.concatenate([feats, mx.broadcast_to(self.extra, (T, self.extra.shape[1]))], axis=-1)  # [T, 1024]
        xp = x[None] @ self.w_ih + self.b  # [2, T, 4H]
        xp = mx.stack([xp[0], xp[1, ::-1]])  # the reverse direction reads the frames back to front
        h = mx.zeros((2, 1, self.H))
        c = mx.zeros((2, 1, self.H))
        outs = []
        for t in range(T):
            h, c = self._step(xp[:, t], h, c)
            outs.append(h)
        hs = mx.concatenate(outs, axis=1)  # [2, T, H]
        y = mx.concatenate([hs[0], hs[1, ::-1]], axis=-1)  # [T, 2H]
        score = ssl.apply(self.p2, mx.maximum(ssl.apply(self.p1, y), 0)).mean() * 2 + 3
        out = float(score)
        mx.clear_cache()
        return out


class UTMOS:
    """UTMOS22 strong without PyTorch: 16 kHz audio -> predicted MOS (1-5), as SpeechMOS's utmos22_strong."""

    def __init__(self, folder):
        from speech_mlx import store

        self.net = store.load(folder, "utmos")

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/UTMOS22-strong-mlx", revision=None):
        from speech_mlx.hub import local_path

        return cls(local_path(repo_or_path, revision))

    def score(self, audio):
        """Audio (path or 16 kHz float array) -> MOS."""
        from speech_mlx.funasr.asr import load_audio

        return self.net(load_audio(audio, 16000))


def convert(out):
    """SpeechMOS v1.2.0 utmos22_strong (torch.hub tarepan/SpeechMOS) -> an MLX folder. Needs PyTorch."""
    import json
    import os

    import torch

    from speech_mlx import store

    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    os.makedirs(out, exist_ok=True)
    store.save(UTMOS22MLX(model), out, "utmos")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({"source": {"repo": "tarepan/SpeechMOS", "revision": "v1.2.0", "entry": "utmos22_strong"}, "format": 1}, f, indent=1)
    return out
