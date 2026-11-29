"""IndexTTS-2.5 flow-matching decoder (DiT + WaveNet estimator, Euler solver with classifier-free guidance) in MLX.

Re-implements indextts/s2mel/modules/diffusion_transformer.py (DiT), gpt_fast/model.py (Transformer, AdaptiveLayerNorm,
RMSNorm, rotary embedding), wavenet.py (WN with SConv1d reflect padding) and flow_matching.py (solve_euler) for the
configuration in checkpoints/config.yaml (13 layers, width 512, 8 heads, U-ViT skips, long skip, WaveNet final layer,
style condition, no time/style tokens, not causal). Weights come from the loaded PyTorch CFM (weight norm folded in).
The noise is drawn by PyTorch and handed over, so the output equals PyTorch's up to rounding (measured: mel within
1.3e-4 of PyTorch's, values about 5; 1.5-1.8x faster than PyTorch on the Apple GPU).
"""
import math

import mlx.core as mx
import numpy as np
from mlx import nn

from speech_mlx._common import to_np as _np
from speech_mlx._common import weight as _eff_weight


class Lin:
    def __init__(self, m):
        self.w = mx.array(_np(_eff_weight(m)).T)
        self.b = mx.array(_np(m.bias)) if m.bias is not None else None

    def __call__(self, x):
        y = x @ self.w
        return y + self.b if self.b is not None else y


class Conv:
    """torch Conv1d [out, in, k] -> MLX conv1d on channels-last [B, T, C]."""

    def __init__(self, m, pad_reflect=False):
        w = _np(_eff_weight(m))
        self.k = w.shape[-1]
        self.dil = m.dilation[0]
        self.w = mx.array(np.transpose(w, (0, 2, 1)))  # [out, k, in]
        self.b = mx.array(_np(m.bias)) if m.bias is not None else None
        self.reflect = pad_reflect

    def __call__(self, x):
        if self.k > 1:
            total = (self.k - 1) * self.dil
            right = total // 2
            left = total - right
            if self.reflect:
                T = x.shape[1]
                li = mx.arange(left, 0, -1)
                ri = mx.arange(T - 2, T - 2 - right, -1)
                x = mx.concatenate([x[:, li], x, x[:, ri]], axis=1)
            else:
                x = mx.pad(x, [(0, 0), (left, right), (0, 0)])
        y = mx.conv1d(x, self.w, dilation=self.dil)
        return y + self.b if self.b is not None else y


def rms(x, w, eps):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w


class AdaNorm:
    def __init__(self, m):
        self.proj = Lin(m.project_layer)
        self.w = mx.array(_np(m.norm.weight))
        self.eps = m.norm.eps
        self.d = m.d_model

    def __call__(self, x, c):
        wb = self.proj(c)
        return wb[..., :self.d] * rms(x, self.w, self.eps) + wb[..., self.d:]


class TEmb:
    def __init__(self, m):
        self.freqs = mx.array(_np(m.freqs))
        self.scale = m.scale
        self.l1, self.l2 = Lin(m.mlp[0]), Lin(m.mlp[2])

    def __call__(self, t):
        a = self.scale * t[:, None] * self.freqs[None]
        e = mx.concatenate([mx.cos(a), mx.sin(a)], axis=-1)
        return self.l2(nn.silu(self.l1(e)))


class DiTMLX:
    def __init__(self, cfm):
        d = cfm.estimator
        tr = d.transformer
        assert not d.time_as_token and not d.style_as_token and d.long_skip_connection and d.final_layer_type == "wavenet"
        assert d.transformer_style_condition and not d.is_causal and tr.config.uvit_skip_connection
        self.in_ch = d.in_channels
        self.n_head, self.head_dim = tr.config.n_head, tr.config.head_dim
        self.rope_base = tr.config.rope_base
        self.layers = []
        for blk in tr.layers:
            a = blk.attention
            assert a.n_local_heads == a.n_head
            self.layers.append({"qkv": Lin(a.wqkv), "wo": Lin(a.wo), "w1": Lin(blk.feed_forward.w1), "w2": Lin(blk.feed_forward.w2),
                                "w3": Lin(blk.feed_forward.w3), "an": AdaNorm(blk.attention_norm), "fn": AdaNorm(blk.ffn_norm),
                                "skip": Lin(blk.skip_in_linear) if getattr(blk, "uvit_skip_connection", False) else None})
        n = tr.config.n_layer
        self.emit = [i for i in range(n) if i < n // 2]
        self.receive = [i for i in range(n) if i > n // 2]
        self.norm = AdaNorm(tr.norm)
        self.t_emb, self.t_emb2 = TEmb(d.t_embedder), TEmb(d.t_embedder2)
        self.cond_proj = Lin(d.cond_projection)
        self.merge = Lin(d.cond_x_merge_linear)
        self.skip_linear = Lin(d.skip_linear)
        self.conv1, self.res_proj = Lin(d.conv1), Lin(d.res_projection)
        self.conv2 = Conv(d.conv2)
        wn = d.wavenet
        self.wn_h = wn.hidden_channels
        self.wn_cond = Conv(wn.cond_layer.conv.conv)
        self.wn_in = [Conv(l.conv.conv, pad_reflect=l.pad_mode == "reflect") for l in wn.in_layers]
        self.wn_rs = [Conv(l.conv.conv) for l in wn.res_skip_layers]
        fl = d.final_layer
        self.fl_ada = Lin(fl.adaLN_modulation[1])
        self.fl_lin = Lin(fl.linear)
        self.fl_eps = fl.norm_final.eps
        self._ready()

    def _ready(self):
        self._est = self.estimator  # compiling it (mx.compile) measured only 5% faster

    def attention(self, L, x, mask):
        B, T, D = x.shape
        q, k, v = mx.split(L["qkv"](x), 3, axis=-1)
        q, k, v = (a.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3) for a in (q, k, v))
        q = mx.fast.rope(q, self.head_dim, traditional=True, base=self.rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=True, base=self.rope_base, scale=1.0, offset=0)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=mask)
        return L["wo"](y.transpose(0, 2, 1, 3).reshape(B, T, D))

    def estimator(self, x, prompt_x, x_mask, t, style, cond):
        """x, prompt_x: [B, T, 80]; x_mask: [1, T] bool; t: [B]; style: [B, 192]; cond: [B, T, 512] -> velocity [B, T, 80]."""
        B, T, _ = x.shape
        t1 = self.t_emb(t)
        cond = self.cond_proj(cond)
        x_in = mx.concatenate([x, prompt_x, cond, mx.broadcast_to(style[:, None, :], (B, T, style.shape[-1]))], axis=-1)
        h = self.merge(x_in)
        c = t1[:, None, :]
        amask = mx.broadcast_to(x_mask[:, None, None, :], (1, 1, T, T))
        skips = []
        for i, L in enumerate(self.layers):
            if i in self.receive and L["skip"] is not None:
                h = L["skip"](mx.concatenate([h, skips.pop()], axis=-1))
            h = h + self.attention(L, L["an"](h, c), amask)
            f = L["fn"](h, c)
            h = h + L["w2"](nn.silu(L["w1"](f)) * L["w3"](f))
            if i in self.emit:
                skips.append(h)
        x_res = self.norm(h, c)
        x_res = self.skip_linear(mx.concatenate([x_res, x], axis=-1))
        w = self.conv1(x_res)
        m = x_mask[:, :, None].astype(w.dtype)  # [1, T, 1]
        g = self.wn_cond(self.t_emb2(t)[:, None, :])  # [B, 1, 2*h*n]
        out = mx.zeros_like(w)
        hc = self.wn_h
        n = len(self.wn_in)
        for i in range(n):
            xi = self.wn_in[i](w)
            a = xi + g[..., i * 2 * hc:(i + 1) * 2 * hc]
            acts = mx.tanh(a[..., :hc]) * mx.sigmoid(a[..., hc:])
            rs = self.wn_rs[i](acts)
            if i < n - 1:
                w = (w + rs[..., :hc]) * m
                out = out + rs[..., hc:]
            else:
                out = out + rs
        y = out * m + self.res_proj(x_res)
        sh_sc = self.fl_ada(nn.silu(t1))
        shift, scale = sh_sc[:, None, :hc], sh_sc[:, None, hc:]
        mu_ = mx.mean(y, axis=-1, keepdims=True)
        var = mx.var(y, axis=-1, keepdims=True)
        y = (y - mu_) * mx.rsqrt(var + self.fl_eps)
        y = self.fl_lin(y * (1 + scale) + shift)
        return self.conv2(y)

    def solve_euler(self, z, x_len, prompt, mu, style, t_span, cfg_rate):
        """Same as BASECFM.solve_euler. z: [1, 80, T] noise; prompt: [1, 80, P]; mu: [1, T, 512]; style: [1, 192];
        x_len: valid frames (the rest is padding); t_span: list of floats. Returns [1, 80, T] (numpy)."""
        x = mx.array(z).transpose(0, 2, 1)  # [1, T, 80]
        T = x.shape[1]
        P = prompt.shape[-1]
        pr = mx.array(prompt).transpose(0, 2, 1)
        prompt_x = mx.concatenate([pr[:, :P], mx.zeros((1, T - P, self.in_ch))], axis=1)
        keep = (mx.arange(T) >= P)[None, :, None].astype(x.dtype)
        x = x * keep
        mu = mx.array(mu)
        style = mx.array(style)
        x_mask = (mx.arange(T) < x_len)[None]
        s_prompt = mx.concatenate([prompt_x, mx.zeros_like(prompt_x)], axis=0)
        s_style = mx.concatenate([style, mx.zeros_like(style)], axis=0)
        s_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
        t_span = np.asarray(t_span, dtype=np.float32)
        t = t_span[0]
        for step in range(1, len(t_span)):
            dt = np.float32(t_span[step] - t_span[step - 1])
            if cfg_rate > 0:
                d = self._est(mx.concatenate([x, x], axis=0), s_prompt, x_mask, mx.array(np.array([t, t], dtype=np.float32)), s_style, s_mu)
                dphi = (1.0 + cfg_rate) * d[:1] - cfg_rate * d[1:]
            else:
                dphi = self._est(x, prompt_x, x_mask, mx.array(np.array([t], dtype=np.float32)), style, mu)
            x = x + dt * dphi
            t = np.float32(t + dt)
            x = x * keep
            mx.async_eval(x)
        return np.array(x.transpose(0, 2, 1))
