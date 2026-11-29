"""CAM++ speaker embedding (indextts/s2mel/modules/campplus, 3D-Speaker) in MLX, inference only (batch norm with its
running statistics). Kaldi fbank [1, T, 80] -> style vector [1, 192].

FCM head: 2-D convs over frequency x time (stride 2 on frequency), basic residual blocks; then a TDNN layer (k5, stride 2),
three densely connected CAM blocks (each layer: BN-ReLU, 1x1 conv, BN-ReLU, context-aware masking: a k3 dilated conv
gated by a sigmoid of the clip mean plus the mean of its 100-frame segment), transition layers, BN-ReLU, mean + unbiased
std pooling over time, a 1x1 layer and a final batch norm without affine weights. Channels-last throughout.
"""
import mlx.core as mx
import numpy as np

from speech_mlx._common import to_np


def _a(t):
    return mx.array(to_np(t))


def _bn(m):
    """eval-mode batch norm as (scale, shift) over the last axis."""
    rm, rv = to_np(m.running_mean), to_np(m.running_var)
    w = to_np(m.weight) if m.weight is not None else np.ones_like(rm)
    b = to_np(m.bias) if m.bias is not None else np.zeros_like(rm)
    scale = w / np.sqrt(rv + m.eps)
    return mx.array(scale), mx.array(b - rm * scale)


def _nonlinear(seq):
    """get_nonlinear(...) Sequential -> list of ('bn', scale, shift) / ('relu',)."""
    ops = []
    for mod in seq:
        name = type(mod).__name__
        if name in ("BatchNorm1d", "BatchNorm2d"):
            ops.append(("bn", *_bn(mod)))
        elif name == "ReLU":
            ops.append(("relu",))
        else:
            raise ValueError(f"unexpected CAM++ nonlinearity {name}")
    return ops


def _apply(ops, x):
    for op in ops:
        x = x * op[1] + op[2] if op[0] == "bn" else mx.maximum(x, 0.0)
    return x


def _c2(m):
    return mx.array(np.transpose(to_np(m.weight), (0, 2, 3, 1))), m.stride, m.padding


def _c1(m):
    return mx.array(np.transpose(to_np(m.weight), (0, 2, 1))), (_a(m.bias) if m.bias is not None else None), m.stride[0], m.padding[0], m.dilation[0]


def _conv2d(x, c):
    w, stride, pad = c
    return mx.conv2d(x, w, stride=stride, padding=pad)


def _conv1d(x, c):
    w, b, stride, pad, dil = c
    y = mx.conv1d(x, w, stride=stride, padding=pad, dilation=dil)
    return y + b if b is not None else y


class CAMPPlusMLX:
    def __init__(self, cp):
        h = cp.head
        self.h_conv1, self.h_bn1 = _c2(h.conv1), _bn(h.bn1)
        self.res = []
        for layer in (h.layer1, h.layer2):
            for blk in layer:
                sc = None
                if len(blk.shortcut):
                    sc = (_c2(blk.shortcut[0]), _bn(blk.shortcut[1]))
                self.res.append((_c2(blk.conv1), _bn(blk.bn1), _c2(blk.conv2), _bn(blk.bn2), sc))
        self.h_conv2, self.h_bn2 = _c2(h.conv2), _bn(h.bn2)
        self.ops = []
        for name, mod in cp.xvector.named_children():
            kind = type(mod).__name__
            if kind == "TDNNLayer":
                self.ops.append(("tdnn", _c1(mod.linear), _nonlinear(mod.nonlinear)))
            elif kind == "CAMDenseTDNNBlock":
                layers = []
                for lay in mod:
                    cam = lay.cam_layer
                    layers.append((_nonlinear(lay.nonlinear1), _c1(lay.linear1), _nonlinear(lay.nonlinear2), _c1(cam.linear_local),
                                   _c1(cam.linear1), _c1(cam.linear2)))
                self.ops.append(("dense", layers))
            elif kind == "TransitLayer":
                self.ops.append(("transit", _nonlinear(mod.nonlinear), _c1(mod.linear)))
            elif kind == "Sequential":  # out_nonlinear
                self.ops.append(("nl", _nonlinear(mod)))
            elif kind == "StatsPool":
                self.ops.append(("stats",))
            elif kind == "DenseLayer":
                self.ops.append(("out", _c1(mod.linear), _nonlinear(mod.nonlinear)))
            else:
                raise ValueError(f"unexpected CAM++ module {name}: {kind}")

    @staticmethod
    def _seg_mean(x, seg=100):
        """avg_pool1d(kernel=stride=100, ceil_mode=True) expanded back to every frame; the last segment averages what it has."""
        T = x.shape[1]
        parts = []
        for s in range(0, T, seg):
            m = mx.mean(x[:, s:min(s + seg, T)], axis=1, keepdims=True)
            parts.append(mx.broadcast_to(m, (x.shape[0], min(seg, T - s), x.shape[2])))
        return mx.concatenate(parts, axis=1)

    def __call__(self, fbank):
        """fbank: numpy [1, T, 80] -> numpy [1, 192]."""
        x = mx.array(fbank).transpose(0, 2, 1)[..., None]  # [B, F, T, 1]: frequency x time image
        x = mx.maximum(_conv2d(x, self.h_conv1) * self.h_bn1[0] + self.h_bn1[1], 0.0)
        for c1, b1, c2, b2, sc in self.res:
            out = mx.maximum(_conv2d(x, c1) * b1[0] + b1[1], 0.0)
            out = _conv2d(out, c2) * b2[0] + b2[1]
            short = x if sc is None else _conv2d(x, sc[0]) * sc[1][0] + sc[1][1]
            x = mx.maximum(out + short, 0.0)
        x = mx.maximum(_conv2d(x, self.h_conv2) * self.h_bn2[0] + self.h_bn2[1], 0.0)  # [B, F', T, C]
        b, f, t, c = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(b, t, c * f)  # torch: [B, C*F', T]
        for op in self.ops:
            kind = op[0]
            if kind == "tdnn":
                x = _apply(op[2], _conv1d(x, op[1]))
            elif kind == "dense":
                for nl1, lin1, nl2, local, l1, l2 in op[1]:
                    h = _apply(nl2, _conv1d(_apply(nl1, x), lin1))
                    y = _conv1d(h, local)
                    ctx = mx.mean(h, axis=1, keepdims=True) + self._seg_mean(h)
                    m = mx.sigmoid(_conv1d(mx.maximum(_conv1d(ctx, l1), 0.0), l2))
                    x = mx.concatenate([x, y * m], axis=-1)
            elif kind == "transit":
                x = _conv1d(_apply(op[1], x), op[2])
            elif kind == "nl":
                x = _apply(op[1], x)
            elif kind == "stats":
                n = x.shape[1]
                mean = mx.mean(x, axis=1)
                std = mx.sqrt(mx.sum((x - mean[:, None]) ** 2, axis=1) / (n - 1))
                x = mx.concatenate([mean, std], axis=-1)[:, None]  # [B, 1, 2C]
            elif kind == "out":
                x = _apply(op[2], _conv1d(x, op[1]))
        return np.array(x[:, 0])
