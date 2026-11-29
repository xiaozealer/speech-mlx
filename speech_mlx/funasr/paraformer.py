"""FunASR Paraformer (paraformer-zh: SAN-M encoder, CIF predictor, SAN-M decoder) with the encoder and the decoder in MLX.

The feature frontend (fbank, LFR, CMVN), the CIF predictor (a small conv and the firing loop, which sets how many tokens
there are and where), the greedy pick and the timestamps stay in FunASR, so only the two transformer stacks change.

Encoder (funasr/models/sanm/encoder.py): x * sqrt(512), plus sinusoidal positions (1-based, sin then cos, over the 560
input dims); encoders0 (one layer 560 -> 512, no residual around the attention) and 49 layers 512 -> 512; LayerNorm
before each sublayer; SAN-M attention = multi-head attention (padded keys masked) + an FSMN memory: depthwise conv
(kernel 11) over the masked values, plus the values, masked again; ReLU feed-forward; final LayerNorm.
Decoder (funasr/models/paraformer/decoder.py): 16 layers of LayerNorm, feed-forward (Linear, ReLU, LayerNorm, Linear
without bias), LayerNorm, FSMN memory (no attention), residual, then cross-attention to the encoder output; one last
layer with the feed-forward only and no residual; LayerNorm; output Linear to the 8404 tokens.
"""
import os

import mlx.core as mx
import numpy as np

from speech_mlx._common import to_np


def _a(t):
    return mx.array(to_np(t))


def _lin(m):
    return (_a(m.weight).T, _a(m.bias) if m.bias is not None else None)


def _apply(p, x):
    y = x @ p[0]
    return y + p[1] if p[1] is not None else y


def _ln(m):
    return (_a(m.weight), _a(m.bias), float(m.eps))


def _norm(p, x):
    return mx.fast.layer_norm(x, p[0], p[1], p[2])


def _fsmn(m):
    """Depthwise conv weight [C, 1, K] -> [K, C] taps, and the (left, right) zero padding."""
    w = to_np(m.fsmn_block.weight)[:, 0, :].T
    return mx.array(np.ascontiguousarray(w)), tuple(m.pad_fn.padding)


def _memory(p, v, mask):
    """FSMN memory: depthwise conv over the masked values (shifted sums), plus the values, masked. v [B, T, C], mask [B, T, 1]."""
    w, (left, right) = p
    v = v * mask
    T = v.shape[1]
    xp = mx.pad(v, [(0, 0), (left, right), (0, 0)])
    y = v
    for k in range(w.shape[0]):
        y = y + xp[:, k:k + T] * w[k]
    return y * mask


def _heads(x, h):
    B, T, D = x.shape
    return x.reshape(B, T, h, D // h).transpose(0, 2, 1, 3)


def _attend(q, k, v, h, bias):
    """Scaled dot-product attention with an additive key mask bias [B, 1, 1, Tk]; returns [B, Tq, D]."""
    B, Tq, D = q.shape
    o = mx.fast.scaled_dot_product_attention(_heads(q, h), _heads(k, h), _heads(v, h), scale=(D // h) ** -0.5, mask=bias)
    return o.transpose(0, 2, 1, 3).reshape(B, Tq, D)


class SANMEncoderMLX:
    """FunASR's SANMEncoder (Paraformer's encoder and CT-Punc's) in MLX. Call with numpy [B, T, in_dim] and lengths [B]."""

    def __init__(self, enc):
        if type(enc.embed).__name__ != "SinusoidalPositionEncoder" or not enc.normalize_before or len(enc.interctc_layer_idx):
            raise ValueError("unsupported SAN-M encoder")
        self.d = enc.output_size()
        self.layers = [self._layer(l) for l in list(enc.encoders0) + list(enc.encoders)]
        self.norm = _ln(enc.after_norm)
        # not compiled by default: nearly every input is a new length, and a compile per length costs more than it saves
        # (bank's per-clip recognition: 0.087 s per clip compiled, 0.080 not; PyTorch 0.102). SPEECH_MLX_COMPILE=1 turns it on
        self.compiled = os.environ.get("SPEECH_MLX_COMPILE", "0") == "1"
        self._ready()

    def _ready(self):
        self._fn = mx.compile(self._encode) if self.compiled else self._encode

    @staticmethod
    def _layer(l):
        if l.concat_after or type(l.self_attn).__name__ != "MultiHeadedAttentionSANM":
            raise ValueError("unsupported SAN-M encoder layer")
        a = l.self_attn
        ff = l.feed_forward
        if type(ff.activation).__name__ != "ReLU":
            raise ValueError("unexpected encoder activation")
        return {"res": l.in_size == l.size, "n1": _ln(l.norm1), "n2": _ln(l.norm2), "qkv": _lin(a.linear_q_k_v),
                "o": _lin(a.linear_out), "h": a.h, "fsmn": _fsmn(a), "w1": _lin(ff.w_1), "w2": _lin(ff.w_2)}

    @staticmethod
    def _positions(T, depth):
        inc = np.log(np.float32(10000)) / np.float32(depth / 2 - 1)
        inv = np.exp(np.arange(depth // 2, dtype=np.float32) * -inc).astype(np.float32)
        t = np.arange(1, T + 1, dtype=np.float32)[:, None] * inv[None, :]
        return mx.array(np.concatenate([np.sin(t), np.cos(t)], axis=1).astype(np.float32))

    def _encode(self, x, pos, mask, bias):
        x = x * (self.d ** 0.5) + pos
        for L in self.layers:
            y = _norm(L["n1"], x)
            q, k, v = mx.split(_apply(L["qkv"], y), 3, axis=-1)
            att = _apply(L["o"], _attend(q, k, v, L["h"], bias)) + _memory(L["fsmn"], v, mask)
            x = x + att if L["res"] else att
            y = _norm(L["n2"], x)
            x = x + _apply(L["w2"], mx.maximum(_apply(L["w1"], y), 0))
        return _norm(self.norm, x)

    def __call__(self, feats, lens):
        B, T, D = feats.shape
        mask, bias = _mask(lens, T)
        return np.array(self._fn(mx.array(feats), self._positions(T, D), mask, bias))


def _mask(lens, T):
    """Length mask [B, T, 1] (1 = real frame) and the matching additive attention bias [B, 1, 1, T] (-inf = padding)."""
    m = (np.arange(T)[None, :] < np.asarray(lens)[:, None]).astype(np.float32)
    bias = np.where(m > 0, 0.0, -np.inf).astype(np.float32)[:, None, None, :]
    return mx.array(m[:, :, None]), mx.array(bias)


class CIFPredictorMLX:
    """Paraformer's CIF predictor network (CifPredictorV2): zero padding, conv (kernel l + r + 1), ReLU, Linear -> 1,
    sigmoid, ReLU(alphas * smooth_factor - noise_threshold). The firing itself (cif) is numpy, in funasr.asr."""

    def __init__(self, p):
        self.left, self.right = (int(v) for v in p.pad.padding)
        self.conv_w = mx.array(np.ascontiguousarray(to_np(p.cif_conv1d.weight).transpose(0, 2, 1)))
        self.conv_b = _a(p.cif_conv1d.bias)
        self.out = _lin(p.cif_output)
        self.threshold, self.smooth, self.noise = float(p.threshold), float(p.smooth_factor), float(p.noise_threshold)
        self.tail, self.tail_mask = float(p.tail_threshold), bool(p.tail_mask)

    def alphas(self, hidden):
        """hidden numpy [T, d] -> alphas numpy [T]."""
        x = mx.pad(mx.array(hidden)[None], [(0, 0), (self.left, self.right), (0, 0)])
        y = mx.maximum(mx.conv1d(x, self.conv_w) + self.conv_b, 0)
        a = mx.sigmoid(_apply(self.out, y))[0, :, 0]
        return np.array(mx.maximum(a * self.smooth - self.noise, 0))


class ParaformerMLX:
    def __init__(self, model):
        dec = model.decoder
        if dec.decoders2 is not None:
            raise ValueError("unsupported Paraformer decoder (decoders2)")
        self.encoder = SANMEncoderMLX(model.encoder)
        self.dec = [self._dec_layer(l) for l in list(dec.decoders) + list(dec.decoders3)]
        self.dec_norm = _ln(dec.after_norm)
        self.out = _lin(dec.output_layer)
        self._ready()

    def _ready(self):
        self._dec_fn = mx.compile(self._decode) if self.encoder.compiled else self._decode

    @staticmethod
    def _dec_layer(l):
        if l.concat_after:
            raise ValueError("unsupported Paraformer decoder layer")
        ff = l.feed_forward
        p = {"n1": _ln(l.norm1), "w1": _lin(ff.w_1), "ffn": _ln(ff.norm), "w2": _lin(ff.w_2), "fsmn": None, "src": None}
        if l.self_attn is not None:
            p["n2"], p["fsmn"] = _ln(l.norm2), _fsmn(l.self_attn)
        if l.src_attn is not None:
            s = l.src_attn
            p["n3"], p["q"], p["kv"], p["o"], p["h"] = _ln(l.norm3), _lin(s.linear_q), _lin(s.linear_k_v), _lin(s.linear_out), s.h
            p["src"] = True
        return p

    def _decode(self, tgt, memory, tmask, bias):
        x = tgt
        for L in self.dec:
            residual = x
            y = _norm(L["n1"], x)
            y = _apply(L["w2"], _norm(L["ffn"], mx.maximum(_apply(L["w1"], y), 0)))
            if L["fsmn"] is not None:
                x = residual + _memory(L["fsmn"], _norm(L["n2"], y), tmask)
            else:
                x = y  # the last layer: feed-forward only, no residual
            if L["src"]:
                k, v = mx.split(_apply(L["kv"], memory), 2, axis=-1)
                x = x + _apply(L["o"], _attend(_apply(L["q"], _norm(L["n3"], x)), k, v, L["h"], bias))
        return _apply(self.out, _norm(self.dec_norm, x))

    def encode(self, feats, lens):
        """feats numpy [B, T, 560] (after LFR and CMVN), lens [B] -> encoder output numpy [B, T, 512]."""
        return self.encoder(feats, lens)

    def decode(self, memory, memory_lens, embeds, embed_lens):
        """memory [B, T, 512], embeds (CIF acoustic embeddings) [B, L, 512] -> token logits numpy [B, L, vocab]."""
        _, bias = _mask(memory_lens, memory.shape[1])
        tmask, _ = _mask(embed_lens, embeds.shape[1])
        return np.array(self._dec_fn(mx.array(embeds), mx.array(memory), tmask, bias))


