"""IndexTTS-2.5 vocoder (BigVGAN v2, 22 kHz, 80 bands, 256x) in MLX, channels-last.

Re-implements indextts/s2mel/modules/bigvgan/bigvgan.py (AMPBlock1, transposed-conv upsamplers, conv_pre/post, clamp),
activations.py (SnakeBeta with log-scale alpha/beta) and alias_free_activation/torch (Activation1d: 2x upsample with a
12-tap Kaiser-sinc filter, activation, 2x low-pass downsample, replicate padding). The anti-aliasing filter is the same
for every channel and symmetric, so it is applied as 12 shifted, weighted slices (compiled with mx.compile) instead of a
grouped convolution.
Weights come from the loaded PyTorch BigVGAN (weight norm already removed by IndexTTS). Measured: 72-90 dB below the
signal against PyTorch; 0.52 s for a 1024-frame mel against 0.91 s in PyTorch on the Apple GPU.
"""
import mlx.core as mx
import numpy as np

from speech_mlx._common import to_np as _np
from speech_mlx._common import weight as _w


class Conv:
    def __init__(self, m):
        self.w = mx.array(np.transpose(_np(_w(m)), (0, 2, 1)))  # [out, k, in]
        self.b = mx.array(_np(m.bias)) if m.bias is not None else None
        self.pad, self.dil = m.padding[0], m.dilation[0]

    def __call__(self, x):
        y = mx.conv1d(x, self.w, padding=self.pad, dilation=self.dil)
        return y + self.b if self.b is not None else y


class ConvT:
    def __init__(self, m):
        self.w = mx.array(np.transpose(_np(_w(m)), (1, 2, 0)))  # torch [in, out, k] -> [out, k, in]
        self.b = mx.array(_np(m.bias)) if m.bias is not None else None
        self.stride, self.pad = m.stride[0], m.padding[0]
        assert m.output_padding[0] == 0 and m.dilation[0] == 1 and m.groups == 1

    def __call__(self, x):
        y = mx.conv_transpose1d(x, self.w, stride=self.stride, padding=self.pad)
        return y + self.b if self.b is not None else y


def _rep_pad(x, left, right):
    parts = []
    if left:
        parts.append(mx.repeat(x[:, :1], left, axis=1))
    parts.append(x)
    if right:
        parts.append(mx.repeat(x[:, -1:], right, axis=1))
    return mx.concatenate(parts, axis=1)


class Act:
    """Activation1d(SnakeBeta): upsample 2x, snake, downsample 2x."""

    def __init__(self, m):
        up, down, act = m.upsample, m.downsample, m.act
        assert up.ratio == 2 and down.ratio == 2 and act.alpha_logscale
        self.hu = [float(v) for v in _np(up.filter).reshape(-1)]
        self.hd = [float(v) for v in _np(down.lowpass.filter).reshape(-1)]
        assert np.allclose(self.hu, self.hu[::-1]) and np.allclose(self.hd, self.hd[::-1])
        self.up_pad, self.up_l, self.up_r, self.ku = up.pad, up.pad_left, up.pad_right, up.kernel_size
        self.dl, self.dr = down.lowpass.pad_left, down.lowpass.pad_right
        self.alpha = mx.exp(mx.array(_np(act.alpha)))
        self.inv_beta = 1.0 / (mx.exp(mx.array(_np(act.beta))) + act.no_div_by_zero)
        self._ready()

    def _ready(self):
        # compiled: the 24 shifted slices and the snake fuse into few kernels (measured 1.77 s -> 0.52 s for a
        # 1024-frame mel; PyTorch on the GPU 0.91 s); recompiles once per input shape (the worker pads to buckets)
        self._fn = mx.compile(self._run)

    def __call__(self, x):
        return self._fn(x)

    def _run(self, x):
        B, T, C = x.shape
        # upsample: 2 * conv_transpose1d(replicate-padded x, h, stride 2), cropped
        xr = _rep_pad(x, self.up_pad, self.up_pad)
        L = xr.shape[1]
        u = mx.stack([xr, mx.zeros_like(xr)], axis=2).reshape(B, 2 * L, C)[:, :2 * L - 1]
        k = self.ku
        u = mx.pad(u, [(0, 0), (k - 1, k - 1), (0, 0)])
        n = 2 * L - 1 + k - 1  # full-convolution length
        lo, hi = self.up_l, n - self.up_r
        y = 0
        for j, h in enumerate(self.hu):
            y = y + h * u[:, lo + j:hi + j]
        y = 2.0 * y
        # SnakeBeta
        y = y + self.inv_beta * mx.square(mx.sin(y * self.alpha))
        # downsample: replicate pad, 12-tap low-pass, stride 2
        yp = _rep_pad(y, self.dl, self.dr)
        m = (yp.shape[1] - len(self.hd)) // 2 + 1
        z = 0
        for j, h in enumerate(self.hd):
            z = z + h * yp[:, j:j + 2 * (m - 1) + 1:2]
        return z


class AMP:
    def __init__(self, m):
        self.c1 = [Conv(c) for c in m.convs1]
        self.c2 = [Conv(c) for c in m.convs2]
        self.a1 = [Act(a) for a in m.activations[::2]]
        self.a2 = [Act(a) for a in m.activations[1::2]]

    def __call__(self, x):
        for c1, c2, a1, a2 in zip(self.c1, self.c2, self.a1, self.a2):
            x = c2(a2(c1(a1(x)))) + x
        return x


class BigVGANMLX:
    def __init__(self, voc):
        assert not voc.use_tanh_at_final
        self.conv_pre = Conv(voc.conv_pre)
        self.ups = [[ConvT(u) for u in ups] for ups in voc.ups]
        self.res = [AMP(r) for r in voc.resblocks]
        self.nk = voc.num_kernels
        self.act_post = Act(voc.activation_post)
        self.conv_post = Conv(voc.conv_post)

    def __call__(self, mel):
        """mel: numpy/mx [B, 80, T] -> numpy waveform [B, 1, T * 256]."""
        x = self.conv_pre(mx.array(mel).transpose(0, 2, 1))
        for i, ups in enumerate(self.ups):
            for u in ups:
                x = u(x)
            xs = None
            for j in range(self.nk):
                r = self.res[i * self.nk + j](x)
                xs = r if xs is None else xs + r
            x = xs / self.nk
        x = self.conv_post(self.act_post(x))
        x = mx.clip(x, -1.0, 1.0)
        return np.array(x.transpose(0, 2, 1))
