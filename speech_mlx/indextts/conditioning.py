"""IndexTTS conditioning encoders in MLX: the WeNet-style Conformer (indextts/gpt/conformer_encoder.py) and the
PerceiverResampler (indextts/gpt/perceiver.py), and with them UnifiedVoice.get_emovec (the emotion vector of a clip's
w2v-BERT features, used twice per line by merge_emovec).

Conformer: Conv2dSubsampling2 (conv 3x3 stride 2 + ReLU over time x features, Linear), x * sqrt(d) and sinusoidal
relative position embeddings; per block (pre-norm): relative-position self-attention (pos_bias_u / pos_bias_v, no shift,
as WeNet's RelPositionMultiHeadedAttention.forward), convolution module (pointwise conv, GLU, depthwise conv, LayerNorm,
SiLU, pointwise conv), feed-forward with SiLU, final LayerNorm; LayerNorm after the last block.
Perceiver: context projection, latents attend to [latents; context], GEGLU feed-forward, RMSNorm (L2-normalise x sqrt(d)).
"""
import math

import mlx.core as mx
import numpy as np
from mlx import nn

from speech_mlx._common import to_np


def _a(t):
    return mx.array(to_np(t))


def _ln(x, p):
    w, b, eps = p
    mu = mx.mean(x, axis=-1, keepdims=True)
    var = mx.var(x, axis=-1, keepdims=True)
    return (x - mu) * mx.rsqrt(var + eps) * w + b


def _lnp(m):
    return (_a(m.weight), _a(m.bias), m.eps)


class _Lin:
    def __init__(self, m):
        self.w = _a(m.weight).T
        self.b = _a(m.bias) if m.bias is not None else None

    def __call__(self, x):
        y = x @ self.w
        return y + self.b if self.b is not None else y


class ConformerMLX:
    def __init__(self, enc):
        emb = enc.embed
        if type(emb).__name__ != "Conv2dSubsampling2" or type(emb.pos_enc).__name__ != "RelPositionalEncoding" or not enc.normalize_before:
            raise ValueError("unexpected conformer configuration")
        conv = emb.conv[0]
        self.sub_w = mx.array(np.transpose(to_np(conv.weight), (0, 2, 3, 1)))  # [out, kh, kw, in]
        self.sub_b = _a(conv.bias)
        self.sub_out = _Lin(emb.out[0])
        self.xscale = emb.pos_enc.xscale
        self.pe = _a(emb.pos_enc.pe)[0] if emb.pos_enc.pe.dim() == 3 else _a(emb.pos_enc.pe)
        self.layers = []
        for lay in enc.encoders:
            at, cm, ff = lay.self_attn, lay.conv_module, lay.feed_forward
            if lay.feed_forward_macaron is not None or lay.concat_after or cm is None or type(at).__name__ != "RelPositionMultiHeadedAttention":
                raise ValueError("unexpected conformer layer")
            self.layers.append({
                "h": at.h, "dk": at.d_k, "q": _Lin(at.linear_q), "k": _Lin(at.linear_k), "v": _Lin(at.linear_v), "o": _Lin(at.linear_out),
                "pos": _Lin(at.linear_pos), "bu": _a(at.pos_bias_u), "bv": _a(at.pos_bias_v),
                "pw1": (mx.array(np.transpose(to_np(cm.pointwise_conv1.weight), (0, 2, 1))), _a(cm.pointwise_conv1.bias)),
                "dw": (mx.array(np.transpose(to_np(cm.depthwise_conv.weight), (0, 2, 1))), _a(cm.depthwise_conv.bias), cm.depthwise_conv.padding[0], cm.depthwise_conv.groups),
                "cn": _lnp(cm.norm),
                "pw2": (mx.array(np.transpose(to_np(cm.pointwise_conv2.weight), (0, 2, 1))), _a(cm.pointwise_conv2.bias)),
                "w1": _Lin(ff.w_1), "w2": _Lin(ff.w_2),
                "n_mha": _lnp(lay.norm_mha), "n_conv": _lnp(lay.norm_conv), "n_ff": _lnp(lay.norm_ff), "n_final": _lnp(lay.norm_final)})
        self.after = _lnp(enc.after_norm)

    def __call__(self, x, length):
        """x: [1, T, D_in], length: valid input frames -> (out [1, T', D], valid [T'] bool)."""
        T = x.shape[1]
        valid = np.arange(T) < min(int(length), T)
        x = mx.maximum(mx.conv2d(x[..., None], self.sub_w, stride=2) + self.sub_b, 0.0)  # [1, T', F', C]
        b, t, f, c = x.shape
        x = self.sub_out(x.transpose(0, 1, 3, 2).reshape(b, t, c * f))
        valid = valid[2::2][:t]
        x = x * self.xscale
        pos = self.pe[:t][None]
        keep = mx.array(valid)
        mask = mx.where(keep, 0.0, -mx.inf)[None, None, None, :]  # key mask
        vmask = keep[None, :, None].astype(x.dtype)
        for L in self.layers:
            h, dk = L["h"], L["dk"]
            y = _ln(x, L["n_mha"])
            q = L["q"](y).reshape(1, t, h, dk)
            k = L["k"](y).reshape(1, t, h, dk).transpose(0, 2, 1, 3)
            v = L["v"](y).reshape(1, t, h, dk).transpose(0, 2, 1, 3)
            p = L["pos"](pos).reshape(1, t, h, dk).transpose(0, 2, 1, 3)
            ac = (q + L["bu"]).transpose(0, 2, 1, 3) @ k.transpose(0, 1, 3, 2)
            bd = (q + L["bv"]).transpose(0, 2, 1, 3) @ p.transpose(0, 1, 3, 2)
            att = mx.softmax((ac + bd) / math.sqrt(dk) + mask, axis=-1)
            x = x + L["o"]((att @ v).transpose(0, 2, 1, 3).reshape(1, t, h * dk))
            y = _ln(x, L["n_conv"]) * vmask
            y = mx.conv1d(y, L["pw1"][0]) + L["pw1"][1]
            y = y[..., :y.shape[-1] // 2] * mx.sigmoid(y[..., y.shape[-1] // 2:])  # GLU over channels
            w, bias, pad, groups = L["dw"]
            y = mx.conv1d(y, w, padding=pad, groups=groups) + bias
            y = nn.silu(_ln(y, L["cn"]))
            y = (mx.conv1d(y, L["pw2"][0]) + L["pw2"][1]) * vmask
            x = x + y
            x = x + L["w2"](nn.silu(L["w1"](_ln(x, L["n_ff"]))))
            x = _ln(x, L["n_final"])
        return _ln(x, self.after), valid


class PerceiverMLX:
    def __init__(self, pr):
        self.proj = _Lin(pr.proj_context) if pr.proj_context is not None and hasattr(pr.proj_context, "weight") else None
        self.latents = _a(pr.latents)
        self.layers = []
        for attn, ff in pr.layers:
            if not attn.cross_attn_include_queries or attn.attend.causal:
                raise ValueError("unexpected perceiver attention")
            self.layers.append({"h": attn.heads, "q": _Lin(attn.to_q), "kv": _Lin(attn.to_kv), "o": _Lin(attn.to_out),
                                "f1": _Lin(ff[0]), "f2": _Lin(ff[-1])})
        self.norm_gamma = _a(pr.norm.gamma) if pr.norm.gamma is not None else 1.0
        self.norm_scale = pr.norm.scale

    def __call__(self, x, valid=None):
        """x: [1, T, D_ctx]; valid: [T] bool (context frames) -> [1, n_latents, D]."""
        if self.proj is not None:
            x = self.proj(x)
        lat = self.latents[None]
        n = lat.shape[1]
        kmask = None
        if valid is not None and not np.all(valid):
            kmask = mx.where(mx.array(np.concatenate([np.ones(n, bool), valid])), 0.0, -mx.inf)[None, None, None, :]
        for L in self.layers:
            h = L["h"]
            ctx = mx.concatenate([lat, x], axis=1)
            q = L["q"](lat)
            k, v = mx.split(L["kv"](ctx), 2, axis=-1)
            dh = q.shape[-1] // h
            q, k, v = (a.reshape(1, a.shape[1], h, dh).transpose(0, 2, 1, 3) for a in (q, k, v))
            sim = (q @ k.transpose(0, 1, 3, 2)) * dh ** -0.5
            if kmask is not None:
                sim = sim + kmask
            out = (mx.softmax(sim, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(1, n, h * dh)
            lat = L["o"](out) + lat
            y = L["f1"](lat)
            a, gate = mx.split(y, 2, axis=-1)
            lat = L["f2"](nn.gelu(gate) * a) + lat
        nrm = mx.sqrt(mx.sum(lat * lat, axis=-1, keepdims=True))
        return lat / mx.maximum(nrm, 1e-12) * self.norm_scale * self.norm_gamma


class EmoVecMLX:
    """UnifiedVoice.get_emovec: emotion conformer -> perceiver (1 latent) -> emovec_layer -> emo_layer."""

    def __init__(self, uv):
        self.enc = ConformerMLX(uv.emo_conditioning_encoder)
        self.per = PerceiverMLX(uv.emo_perceiver_encoder)
        self.l1, self.l2 = _Lin(uv.emovec_layer), _Lin(uv.emo_layer)

    def __call__(self, latent, length):
        """latent: numpy [1, T, 1024] (w2v-BERT features); length: as IndexTTS passes it -> numpy [1, model_dim]."""
        xs, valid = self.enc(mx.array(latent), length)
        v = self.per(xs, valid)[:, 0]
        return np.array(self.l2(self.l1(v)))


class SpeakerConditioningMLX:
    """UnifiedVoice.get_conditioning for condition_type conformer_perceiver (IndexTTS 2.0): conformer -> perceiver (32
    latents); the mask of the latents is all true, the context mask follows the conformer's output frames."""

    def __init__(self, uv):
        if uv.condition_type != "conformer_perceiver":
            raise ValueError(f"unsupported condition_type {uv.condition_type}")
        self.enc = ConformerMLX(uv.conditioning_encoder)
        self.per = PerceiverMLX(uv.perceiver_encoder)

    def __call__(self, x, length):
        """x: numpy [1, 1024, T] (as get_conditioning receives it); length: as IndexTTS passes it -> numpy [1, 32, dim]."""
        xs, valid = self.enc(mx.array(x).transpose(0, 2, 1), length)
        return np.array(self.per(xs, valid))
