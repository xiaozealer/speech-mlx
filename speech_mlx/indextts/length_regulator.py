"""IndexTTS-2.5 length regulator (s2mel InterpolateRegulator, continuous input, no f0, no vq) in MLX.

forward(x [B, T, 1024], ylens) = content_in_proj -> nearest interpolation to ylens frames -> 4 x (Conv1d k3, GroupNorm(1),
Mish) -> Conv1d k1 -> * mask. Nearest interpolation picks source frame floor(i * (T_in / T_out)) computed in float32,
as PyTorch's nearest kernel does (index clamped to T_in - 1).
"""
import mlx.core as mx
import numpy as np

from speech_mlx._common import to_np as _np


class LengthRegulatorMLX:
    def __init__(self, lr):
        assert not lr.is_discrete and not lr.f0_condition and not hasattr(lr, "vq") and lr.interpolate
        self.w_in = mx.array(_np(lr.content_in_proj.weight).T)
        self.b_in = mx.array(_np(lr.content_in_proj.bias))
        self.blocks = []
        mods = list(lr.model)
        for i in range(0, len(mods) - 1, 3):
            conv, norm = mods[i], mods[i + 1]
            assert conv.kernel_size[0] == 3 and conv.padding[0] == 1 and norm.num_groups == 1
            self.blocks.append((mx.array(np.transpose(_np(conv.weight), (0, 2, 1))), mx.array(_np(conv.bias)),
                                mx.array(_np(norm.weight)), mx.array(_np(norm.bias)), norm.eps))
        last = mods[-1]
        self.w_out = mx.array(np.transpose(_np(last.weight), (0, 2, 1)))
        self.b_out = mx.array(_np(last.bias))
        self._ready()

    def _ready(self):
        self._fn = self._run  # not compiled: every line has a new length

    def _run(self, x, idx):
        x = x @ self.w_in + self.b_in  # [B, T_in, C]
        x = x[:, idx]  # nearest interpolation to T_out
        for w, b, g, beta, eps in self.blocks:
            x = mx.conv1d(x, w, padding=1) + b
            mu = mx.mean(x, axis=(1, 2), keepdims=True)
            var = mx.var(x, axis=(1, 2), keepdims=True)
            x = (x - mu) * mx.rsqrt(var + eps) * g + beta
            x = x * mx.tanh(mx.logaddexp(x, 0.0))  # Mish
        return mx.conv1d(x, self.w_out) + self.b_out

    def __call__(self, x, ylen, idx=None):
        """x: numpy [1, T_in, 1024]; ylen: output frames -> numpy [1, ylen, C]. idx: which input feature each output frame
        takes (default: evenly spread); an uneven map holds some features longer (model.condition's `weights`)."""
        t_in = x.shape[1]
        scale = np.float32(t_in) / np.float32(ylen)
        if idx is None:
            idx = np.minimum(np.floor(np.arange(ylen, dtype=np.float32) * scale).astype(np.int64), t_in - 1)
        return np.array(self._fn(mx.array(x), mx.array(idx.astype(np.int32))))
