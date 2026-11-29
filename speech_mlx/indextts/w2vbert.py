"""w2v-BERT 2.0 feature encoder (transformers' Wav2Vec2BertModel) in MLX, as IndexTTS uses it: IndexTTS2.get_emb returns
hidden_states[17] (the input to layer 17, i.e. the output of the first 17 layers), normalised with its stored mean/std.

Feature projection (LayerNorm over the 160 fbank-stack features, Linear to 1024), then per conformer layer: half-step
feed-forward (LayerNorm, Linear, swish, Linear) x 0.5, self-attention with relative-key positions (distance clamped to
[-left, +right], one learned embedding per distance, added to the scores as q . e / sqrt(d)), convolution module
(LayerNorm, pointwise conv, GLU, causal depthwise conv k31, LayerNorm, swish, pointwise conv), second half-step
feed-forward, final LayerNorm. The relative-key term is computed against the 73 distance embeddings and gathered, which
equals transformers' einsum over the full [T, T, d] table.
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


def _lin(m):
    return (_a(m.weight).T, _a(m.bias) if m.bias is not None else None)


def _apply(p, x):
    y = x @ p[0]
    return y + p[1] if p[1] is not None else y


class W2VBertMLX:
    def __init__(self, model, n_layers=17, mean=None, std=None):
        cfg = model.config
        if cfg.position_embeddings_type != "relative_key" or cfg.hidden_act not in ("swish", "silu") or cfg.add_adapter or cfg.use_intermediate_ffn_before_adapter:
            raise ValueError("unexpected w2v-BERT configuration")
        fp = model.feature_projection
        self.fp_ln, self.fp = _lnp(fp.layer_norm), _lin(fp.projection)
        self.layers = []
        for lay in list(model.encoder.layers)[:n_layers]:
            at, cm = lay.self_attn, lay.conv_module
            self.layers.append({
                "ffn1_ln": _lnp(lay.ffn1_layer_norm), "ffn1": (_lin(lay.ffn1.intermediate_dense), _lin(lay.ffn1.output_dense)),
                "att_ln": _lnp(lay.self_attn_layer_norm), "q": _lin(at.linear_q), "k": _lin(at.linear_k), "v": _lin(at.linear_v), "o": _lin(at.linear_out),
                "h": at.num_heads, "d": at.head_size, "left": at.left_max_position_embeddings, "right": at.right_max_position_embeddings,
                "dist": _a(at.distance_embedding.weight),
                "conv_ln": _lnp(cm.layer_norm), "pw1": mx.array(np.transpose(to_np(cm.pointwise_conv1.weight), (0, 2, 1))),
                "dw": mx.array(np.transpose(to_np(cm.depthwise_conv.weight), (0, 2, 1))), "dw_k": cm.depthwise_conv.kernel_size[0],
                "dw_ln": _lnp(cm.depthwise_layer_norm), "pw2": mx.array(np.transpose(to_np(cm.pointwise_conv2.weight), (0, 2, 1))),
                "ffn2_ln": _lnp(lay.ffn2_layer_norm), "ffn2": (_lin(lay.ffn2.intermediate_dense), _lin(lay.ffn2.output_dense)),
                "final_ln": _lnp(lay.final_layer_norm)})
        self.mean = _a(mean) if mean is not None else None
        self.std = _a(std) if std is not None else None

    @staticmethod
    def _ffn(p, x):
        return _apply(p[1], nn.silu(_apply(p[0], x)))

    def __call__(self, features, mask=None):
        """features: numpy [1, T, 160] (the feature extractor's input_features); mask: [T] (1 = real) or None.
        Returns numpy [1, T, 1024]: the input to layer 17, normalised like IndexTTS2.get_emb."""
        x = _apply(self.fp, _ln(mx.array(features), self.fp_ln))
        T = x.shape[1]
        keep = np.ones(T, bool) if mask is None else np.asarray(mask).astype(bool).reshape(-1)
        km = mx.array(keep)
        x = x * km[None, :, None].astype(x.dtype)  # padded frames output 0 (transformers' encoder does the same)
        amask = None if keep.all() else mx.where(km, 0.0, -mx.inf)[None, None, None, :]
        dist_idx = None
        for L in self.layers:
            x = x + 0.5 * self._ffn(L["ffn1"], _ln(x, L["ffn1_ln"]))
            h, d = L["h"], L["d"]
            y = _ln(x, L["att_ln"])
            q = _apply(L["q"], y).reshape(1, T, h, d).transpose(0, 2, 1, 3)
            k = _apply(L["k"], y).reshape(1, T, h, d).transpose(0, 2, 1, 3)
            v = _apply(L["v"], y).reshape(1, T, h, d).transpose(0, 2, 1, 3)
            if dist_idx is None:
                r = np.arange(T)
                dist_idx = mx.array((np.clip(r[None, :] - r[:, None], -L["left"], L["right"]) + L["left"]).astype(np.int32))
            scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d)
            qe = q @ L["dist"].T  # [1, h, T, n_distances]
            rel = mx.take_along_axis(qe, mx.broadcast_to(dist_idx[None, None], (1, h, T, T)), axis=-1)
            scores = scores + rel / math.sqrt(d)
            if amask is not None:
                scores = scores + amask
            att = mx.softmax(scores, axis=-1) @ v
            x = x + _apply(L["o"], att.transpose(0, 2, 1, 3).reshape(1, T, h * d))
            y = _ln(x, L["conv_ln"])
            if amask is not None:
                y = y * km[None, :, None].astype(y.dtype)
            y = mx.conv1d(y, L["pw1"])
            y = y[..., :y.shape[-1] // 2] * mx.sigmoid(y[..., y.shape[-1] // 2:])  # GLU over channels
            y = mx.pad(y, [(0, 0), (L["dw_k"] - 1, 0), (0, 0)])  # causal
            y = mx.conv1d(y, L["dw"], groups=y.shape[-1])
            y = nn.silu(_ln(y, L["dw_ln"]))
            x = x + mx.conv1d(y, L["pw2"])
            x = x + 0.5 * self._ffn(L["ffn2"], _ln(x, L["ffn2_ln"]))
            x = _ln(x, L["final_ln"])
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return np.array(x)
