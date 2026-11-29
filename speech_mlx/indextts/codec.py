"""IndexTTS-2.5 semantic codec decoder (EnhancedCodec.decode) in MLX: the GPT's speech codes -> semantic features.

codes -> codebook lookup (ResidualVQ of FactorizedVectorQuantize, 1x1 out projection with weight norm) -> VocosBackbone
(conv k7, LayerNorm, 12 ConvNeXt blocks: depthwise conv k7, LayerNorm, Linear, exact GELU, Linear, layer scale; final
LayerNorm) -> Linear -> nearest 2x upsampling -> conv k3. Channels-last throughout.
"""
import mlx.core as mx
import numpy as np
from mlx import nn

from speech_mlx._common import to_np, weight


def _ln(x, w, b, eps):
    mu = mx.mean(x, axis=-1, keepdims=True)
    var = mx.var(x, axis=-1, keepdims=True)
    return (x - mu) * mx.rsqrt(var + eps) * w + b


class SemanticDecoderMLX:
    def __init__(self, codec):
        if getattr(codec, "downsample_scale", 1) not in (None, 1, 2):
            raise ValueError("unexpected codec downsample scale")
        q = codec.quantizer.quantizers
        self.codebooks = [mx.array(to_np(z.codebook.weight)) for z in q]
        self.out_proj = [(mx.array(np.transpose(to_np(weight(z.out_project)), (0, 2, 1))), mx.array(to_np(z.out_project.bias))) for z in q]
        bb, lin = codec.decoder[0], codec.decoder[1]
        if bb.adanorm:
            raise ValueError("conditional codec backbone not supported")
        self.embed_w = mx.array(np.transpose(to_np(bb.embed.weight), (0, 2, 1)))
        self.embed_b = mx.array(to_np(bb.embed.bias))
        self.norm = (mx.array(to_np(bb.norm.weight)), mx.array(to_np(bb.norm.bias)), bb.norm.eps)
        self.blocks = []
        for blk in bb.convnext:
            self.blocks.append({"dw_w": mx.array(np.transpose(to_np(blk.dwconv.weight), (0, 2, 1))), "dw_b": mx.array(to_np(blk.dwconv.bias)),
                                "groups": blk.dwconv.groups, "pad": blk.dwconv.padding[0],
                                "ln": (mx.array(to_np(blk.norm.weight)), mx.array(to_np(blk.norm.bias)), blk.norm.eps),
                                "w1": mx.array(to_np(blk.pwconv1.weight).T), "b1": mx.array(to_np(blk.pwconv1.bias)),
                                "w2": mx.array(to_np(blk.pwconv2.weight).T), "b2": mx.array(to_np(blk.pwconv2.bias)),
                                "gamma": mx.array(to_np(blk.gamma)) if blk.gamma is not None else None})
        self.final = (mx.array(to_np(bb.final_layer_norm.weight)), mx.array(to_np(bb.final_layer_norm.bias)), bb.final_layer_norm.eps)
        self.lin_w, self.lin_b = mx.array(to_np(lin.weight).T), mx.array(to_np(lin.bias))
        self.up = None
        if getattr(codec, "downsample_scale", 1) == 2:
            self.up = (mx.array(np.transpose(to_np(codec.up.weight), (0, 2, 1))), mx.array(to_np(codec.up.bias)))

    def __call__(self, codes):
        """codes: numpy int [B, T] -> numpy [B, T * 2, hidden] (the output of EnhancedCodec.decode)."""
        c = mx.array(codes.astype(np.int32))
        x = 0
        for cb, (w, b) in zip(self.codebooks, self.out_proj):
            x = x + (mx.conv1d(cb[c], w) + b)  # [B, T, hidden]
        x = mx.conv1d(x, self.embed_w, padding=3) + self.embed_b
        x = _ln(x, *self.norm)
        for k in self.blocks:
            r = x
            y = mx.conv1d(x, k["dw_w"], padding=k["pad"], groups=k["groups"]) + k["dw_b"]
            y = _ln(y, *k["ln"])
            y = nn.gelu(y @ k["w1"] + k["b1"]) @ k["w2"] + k["b2"]
            x = r + (k["gamma"] * y if k["gamma"] is not None else y)
        x = _ln(x, *self.final) @ self.lin_w + self.lin_b
        if self.up is not None:
            x = mx.repeat(x, 2, axis=1)  # nearest 2x
            x = mx.conv1d(x, self.up[0], padding=1) + self.up[1]
        return np.array(x)


class SemanticQuantizerMLX:
    """IndexTTS 2.0's semantic codec (MaskGCT RepCodec, one factorized codebook) in MLX, the two uses IndexTTS makes of it:
    quantize(features) -> the quantized features of the speaker clip (encoder: Vocos backbone + Linear, projection to the
    codebook dimension, nearest code by cosine distance, projection back), and embed(codes) -> the features of the GPT's
    speech codes (codebook lookup, projection back)."""

    def __init__(self, codec):
        if getattr(codec, "downsample_scale", 1) not in (None, 1) or len(codec.quantizer.quantizers) != 1:
            raise ValueError("unexpected 2.0 codec configuration")
        q = codec.quantizer.quantizers[0]
        if not q.use_l2_normlize:
            raise ValueError("unexpected 2.0 codec quantizer")
        bb, lin = codec.encoder[0], codec.encoder[1]
        if bb.adanorm:
            raise ValueError("conditional codec backbone not supported")
        self.embed_w = mx.array(np.transpose(to_np(bb.embed.weight), (0, 2, 1)))
        self.embed_b = mx.array(to_np(bb.embed.bias))
        self.norm = (mx.array(to_np(bb.norm.weight)), mx.array(to_np(bb.norm.bias)), bb.norm.eps)
        self.blocks = []
        for blk in bb.convnext:
            self.blocks.append({"dw_w": mx.array(np.transpose(to_np(blk.dwconv.weight), (0, 2, 1))), "dw_b": mx.array(to_np(blk.dwconv.bias)),
                                "groups": blk.dwconv.groups, "pad": blk.dwconv.padding[0],
                                "ln": (mx.array(to_np(blk.norm.weight)), mx.array(to_np(blk.norm.bias)), blk.norm.eps),
                                "w1": mx.array(to_np(blk.pwconv1.weight).T), "b1": mx.array(to_np(blk.pwconv1.bias)),
                                "w2": mx.array(to_np(blk.pwconv2.weight).T), "b2": mx.array(to_np(blk.pwconv2.bias)),
                                "gamma": mx.array(to_np(blk.gamma)) if blk.gamma is not None else None})
        self.final = (mx.array(to_np(bb.final_layer_norm.weight)), mx.array(to_np(bb.final_layer_norm.bias)), bb.final_layer_norm.eps)
        self.lin_w, self.lin_b = mx.array(to_np(lin.weight).T), mx.array(to_np(lin.bias))
        self.in_w = mx.array(to_np(weight(q.in_project))[:, :, 0].T)  # [hidden, codebook_dim]
        self.in_b = mx.array(to_np(q.in_project.bias))
        self.out_w = mx.array(to_np(weight(q.out_project))[:, :, 0].T)  # [codebook_dim, hidden]
        self.out_b = mx.array(to_np(q.out_project.bias))
        self.codebook = mx.array(to_np(q.codebook.weight))

    def quantize(self, x):
        """x: numpy [1, T, hidden] (w2v-BERT features) -> (codes numpy [1, T], quantized features numpy [1, T, hidden])."""
        x = mx.conv1d(mx.array(x), self.embed_w, padding=3) + self.embed_b
        x = _ln(x, *self.norm)
        for k in self.blocks:
            y = mx.conv1d(x, k["dw_w"], padding=k["pad"], groups=k["groups"]) + k["dw_b"]
            y = _ln(y, *k["ln"])
            y = nn.gelu(y @ k["w1"] + k["b1"]) @ k["w2"] + k["b2"]
            x = x + (k["gamma"] * y if k["gamma"] is not None else y)
        x = _ln(x, *self.final) @ self.lin_w + self.lin_b
        z = x @ self.in_w + self.in_b  # [1, T, codebook_dim]
        unit = lambda a: a / mx.maximum(mx.sqrt(mx.sum(a * a, axis=-1, keepdims=True)), 1e-12)
        e, c = unit(z), unit(self.codebook)
        dist = mx.sum(e * e, axis=-1, keepdims=True) - 2 * (e @ c.T) + mx.sum(c * c, axis=-1)[None, None]
        codes = mx.argmax(-dist, axis=-1)
        zq = self.codebook[codes]
        zq = z + (zq - z)  # the straight-through form IndexTTS computes (equal to zq up to rounding)
        return np.array(codes), np.array(zq @ self.out_w + self.out_b)

    def embed(self, codes):
        """codes: numpy int [1, T] -> numpy [1, T, hidden] (quantizer.vq2emb of IndexTTS, channels last)."""
        return np.array(self.codebook[mx.array(codes.astype(np.int32))] @ self.out_w + self.out_b)
