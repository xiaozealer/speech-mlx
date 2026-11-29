"""dots.tts.edit (studio-dots-ai, Apache-2.0) in MLX, on the Apple GPU without PyTorch.

The editing model is the dots.tts text-to-speech architecture (Qwen2.5-1.5B LM, causal patch encoder, DiT flow head,
48 kHz AudioVAE, CAM++ speaker encoder) with different weights and a different input layout. The parts come from the MLX
port of dots.tts by sb1992 (github.com/sb1992/dots-tts-mlx, Apache-2.0, installed as a dependency); this module
adds what editing does differently, following the released runtime (dots_tts/edit_runtime.py, edit_model.py):

  * the source recording is resampled to 48 kHz (Kaiser sinc, 128 taps), its edge silences set to 250 ms, and padded to
    whole LM tokens (7680 samples); its VAE latents (sampled) fill the source's audio spans in the LM, all of them, and
    none enters the DiT's history;
  * the schedule is [原文本]source text [原语音]<gen_start><span>*S<gen_end>[编辑指令]instruction [编辑文本]target text
    [编辑后语音]<gen_start><span>*(500-S)<gen_end>, and decoding starts at the first target span;
  * speaker guidance (the x-vector of the source, scaled) is used as the instruction says (render via edit_instruction);
  * no generated patch is dropped and no onset trim is applied; the latents are decoded in one pass;
  * the ODE solvers are torchdiffeq's fixed-grid euler, midpoint and rk4 (3/8 rule), on its float32 time grid.

Weights: EditModel.from_pretrained (a Hugging Face repo or a folder written by convert.py). The LM, patch encoder and DiT run in `dtype` (bf16 = the released
values, or float32), the VAE and speaker encoder in float32.
"""
import math
import os

import dots_tts_mlx.speaker as _speaker
import mlx.core as mx
import numpy as np
import soundfile as sf
from dots_tts_mlx.dit import FlowSolver, fm_solver_step
from dots_tts_mlx.io_helper import IOHelper
from dots_tts_mlx.layers import Linear
from dots_tts_mlx.llm import DotsLLM
from dots_tts_mlx.loader import load_audiovae, load_coordinate_proj, load_dit, load_semantic_encoder, load_speaker
from dots_tts_mlx.model import DotsTtsModel, _AffineLayerNorm, _XvecProj
from dots_tts_mlx.speaker import kaldi_fbank
from dots_tts_mlx.text import DotsTokenizer

from . import edit_instruction as ei


def _stats_pooling(x):
    """CAM++ statistics pooling as the released runtime runs it (CAMPPlus._masked_stats_pooling: given the lengths,
    which the speaker front end always passes): mean and unbiased std, the variance clamped at 0.01. The port follows
    the unmasked StatsPool, which does not clamp; channels with a small variance then differ."""
    t = x.shape[1]
    mean = x.mean(axis=1)
    var = ((x - mean[:, None, :]) ** 2).sum(axis=1) / max(t - 1, 1)
    return mx.concatenate([mean, mx.sqrt(mx.maximum(var, 1e-2))], axis=1)


_speaker._stats_pooling = _stats_pooling

# ---------------------------------------------------------------- a faster AudioVAE
# The port runs each anti-aliased SnakeBeta (upsample x2 with a 12-tap filter, SnakeBeta, low-pass, downsample x2) as
# depthwise grouped convolutions, which are slow in MLX: about 10 s to decode 5 s of audio. This kernel does the three
# steps per channel in one pass, in float32, as mlx-speech's (appautomaton/mlx-speech, MIT) does for its port.
_ALIAS_FREE_SOURCE = """
    constexpr int K = 12;
    constexpr int R = 2;
    constexpr int PER = 16;
    constexpr int ACT = 2 * PER + K - 2;
    const int seg = int(thread_position_in_grid.x);
    const int c = int(thread_position_in_grid.y);
    const int b = int(thread_position_in_grid.z);
    const int L = int(inp_shape[1]);
    const int C = int(inp_shape[2]);
    const int start = seg * PER;
    if (start >= L) return;
    const float a = metal::precise::exp(float(alpha[c]));
    const float be = metal::precise::exp(float(beta[c]));
    float act[ACT];
    for (int i = 0; i < ACT; ++i) {
        int u = max(R * start - (K - 1) + i, 0);
        float up = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int o = u - k;
            if (o >= 0 && (o % R) == 0 && o / R < L) {
                up += float(inp[(b * L + o / R) * C + c]) * float(up_filter[c * K + k]);
            }
        }
        up *= float(R);
        const float s = metal::precise::sin(up * a);
        act[i] = up + (1.0f / (be + 1e-9f)) * (s * s);
    }
    const int n = min(PER, L - start);
    for (int j = 0; j < n; ++j) {
        float v = 0.0f;
        for (int k = 0; k < K; ++k) {
            v += act[R * j + k] * float(down_filter[c * K + k]);
        }
        out[(b * L + start + j) * C + c] = v;
    }
"""
_alias_free_kernel = None


def _alias_free(self, x):
    global _alias_free_kernel
    if self.ratio != 2 or self._k_up != 12 or self._k_down != 12 or not mx.metal.is_available():
        return _alias_free_eager(self, x)
    if _alias_free_kernel is None:
        _alias_free_kernel = mx.fast.metal_kernel(name="dots_edit_alias_free_snakebeta", input_names=["inp", "up_filter", "down_filter", "alpha", "beta"],
                                                  output_names=["out"], source=_ALIAS_FREE_SOURCE)
    x = x.astype(mx.float32)
    b, n, c = x.shape
    return _alias_free_kernel(inputs=[x, self.up_filter.astype(mx.float32), self.down_filter.astype(mx.float32), self.alpha.astype(mx.float32),
                                      self.beta.astype(mx.float32)], grid=((n + 15) // 16, c, b), threadgroup=(128, 1, 1),
                              output_shapes=[x.shape], output_dtypes=[mx.float32])[0]


from dots_tts_mlx import audiovae as _audiovae  # noqa: E402

_alias_free_eager = _audiovae._AliasFreeResampler.__call__
_audiovae._AliasFreeResampler.__call__ = _alias_free


SAMPLE_RATE = 48000
SOURCE_TEXT_PREFIX = "[原文本]"
SOURCE_AUDIO_PREFIX = "[原语音]"
INSTRUCTION_PREFIX = "[编辑指令]"
TARGET_TEXT_PREFIX = "[编辑文本]"
TARGET_AUDIO_PREFIX = "[编辑后语音]"
MAX_GENERATE_LENGTH = 500  # audio spans for source + target, the released runtime's default
EDGE_SILENCE_MS = 250.0
EDGE_SILENCE_TOP_DB = 30.0
ODE_METHODS = ("euler", "midpoint", "rk4")


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- audio (numpy, as torchaudio does it)
def _sinc_kernel(orig, new, width_taps, rolloff, window, dtype):
    g = math.gcd(int(orig), int(new))
    of, nf = int(orig) // g, int(new) // g
    base = min(of, nf) * rolloff
    width = math.ceil(width_taps * of / base)
    idx = np.arange(-width, width + of, dtype=dtype)[None, None] / of
    t = (np.arange(0, -nf, -1, dtype=dtype)[:, None, None] / nf + idx) * dtype(base)
    t = np.clip(t, -width_taps, width_taps)
    if window == "hann":
        win = np.cos(t * math.pi / width_taps / 2) ** 2
    else:  # kaiser, torchaudio's default beta
        beta = dtype(14.769656459379492)
        win = np.i0(beta * np.sqrt(np.clip(1 - (t / width_taps) ** 2, 0, None))) / np.i0(beta)
    t = t * dtype(math.pi)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(t == 0, dtype(1.0), np.sin(t) / t)
    k = k * win * dtype(base / of)
    return k[:, 0, :].astype(np.float32), width, of, nf


def resample(x, orig, new, *, width_taps=6, rolloff=0.99, window="hann", kernel_dtype=np.float64):
    """torchaudio's sinc resampling of a 1-D float32 signal (functional.resample builds the kernel in the signal's
    float32, transforms.Resample in float64; pass kernel_dtype to match)."""
    if int(orig) == int(new):
        return np.asarray(x, dtype=np.float32)
    kernel, width, of, nf = _sinc_kernel(orig, new, width_taps, rolloff, window, kernel_dtype)
    n = x.shape[-1]
    xp = np.pad(np.asarray(x, dtype=np.float32), (width, width + of))
    starts = np.arange((len(xp) - kernel.shape[-1]) // of + 1) * of
    frames = xp[starts[:, None] + np.arange(kernel.shape[-1])[None, :]]
    out = (frames @ kernel.T).reshape(-1)
    return out[: math.ceil(nf * n / of)].astype(np.float32)


def prepare_source(path, *, samples_per_token):
    """utils/audio.prepare_edit_source_audio: mono, 48 kHz, 250 ms edge silences, padded to whole LM tokens."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    y = data.T.mean(axis=0) if data.shape[1] > 1 else data[:, 0]
    if y.size == 0:
        raise ValueError("Edit source audio must not be empty.")
    y = resample(y, int(sr), SAMPLE_RATE, width_taps=128, rolloff=0.95, window="kaiser", kernel_dtype=np.float32)
    target = int(round(SAMPLE_RATE * EDGE_SILENCE_MS / 1000.0))
    amp = np.abs(y)
    peak = float(amp.max())
    if peak <= 0.0:
        y = np.pad(y[:target], (0, max(0, target - min(len(y), target))))
    else:
        loud = np.nonzero(amp > peak * 10.0 ** (-EDGE_SILENCE_TOP_DB / 20.0))[0]
        lead, trail = int(loud[0]), len(y) - int(loud[-1]) - 1
        y = np.pad(y, (target - lead, 0)) if target > lead else y[min(lead - target, len(y)):]
        if target > trail:
            y = np.pad(y, (0, target - trail))
        elif trail - target > 0:
            y = y[: -min(trail - target, len(y))]
    rem = len(y) % samples_per_token
    if rem:
        y = np.pad(y, (0, samples_per_token - rem))
    return y.astype(np.float32)


def ode_grid(nfe):
    """torchdiffeq's fixed grid for t=[0, 1], step_size=1/nfe, in float32."""
    step = 1.0 / int(nfe)
    one = np.float32(1.0)
    niters = int(np.ceil(np.float32(one / np.float32(step)) + np.float32(1.0)))
    t = np.arange(niters, dtype=np.float32) * np.float32(step)
    t[-1] = one
    return t


# ---------------------------------------------------------------- the model
class EditModel(DotsTtsModel):
    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/dots.tts.edit-mlx", revision=None, **kwargs):
        """A local folder of converted files (convert.py), or a Hugging Face repo id downloaded into its cache."""
        from speech_mlx.hub import local_path

        return cls.load(local_path(repo_or_path, revision), **kwargs)

    @classmethod
    def load(cls, path, dtype=mx.float32, lm_weights=mx.bfloat16):
        """dtype: what the LM, patch encoder and DiT compute in (float32, as the released runtime runs on the Mac, or
        bfloat16). lm_weights: what the LM's weights are kept in; bfloat16 is the released values, and with float32
        activations MLX widens them exactly at each product, so the results equal float32 weights in 3.3 GB less."""
        from dots_tts_mlx.config import ModelConfig

        path = str(path)
        cfg = ModelConfig.from_checkpoint(path)
        core = os.path.join(path, "core.safetensors")
        raw = mx.load(core)

        def lin(name):
            return Linear(raw[name + ".weight"].astype(dtype), raw[name + ".bias"].astype(dtype))

        m = cls(tokenizer=DotsTokenizer.from_pretrained(os.path.join(path, "tokenizer")),
                llm=DotsLLM.from_core(core, os.path.join(path, "llm_config.json"), dtype=lm_weights if dtype == mx.float32 else dtype),
                vae=load_audiovae(os.path.join(path, "vocoder.safetensors"), dtype=mx.float32, with_encoder=True),
                speaker=load_speaker(os.path.join(path, "speaker.safetensors"), dtype=mx.float32),
                flow_solver=FlowSolver(load_dit(core, dtype=dtype), load_coordinate_proj(core, dtype=dtype), latent_dim=cfg.latent_dim),
                patch_encoder=load_semantic_encoder(core, dtype=dtype),
                io_helper=IOHelper(os.path.join(path, "latent_stats.npz")),
                hidden_proj=lin("hidden_proj"), latent_proj=lin("latent_proj"),
                xvec_proj=_XvecProj(lin("xvec_proj.0"), _AffineLayerNorm(raw["xvec_proj.1.weight"].astype(dtype), raw["xvec_proj.1.bias"].astype(dtype))),
                patch_size=cfg.patch_size, hop_size=math.prod(cfg.vocoder.upsample_rates), latent_dim=cfg.latent_dim, dtype=dtype,
                mode=cfg.mode)
        if cfg.mode != "flow_matching":
            raise ValueError(f"expected the flow-matching editing model, found {cfg.mode}")
        m.max_audio_seconds = float(cfg.xvec_max_audio_seconds)
        m.set_hp_encoder(False)
        raw.clear()  # the weights now live in the model; lin() above is not called again
        m._velocity = mx.compile(m._velocity_cfg)
        return m

    def materialize(self):
        """Read every weight now (mx.load is lazy: otherwise the first edit pays for it)."""
        arrays = [self.llm._model.parameters(), self.llm._eos.parameters()]

        def walk(o, seen):
            if id(o) in seen:
                return
            seen.add(id(o))
            if isinstance(o, mx.array):
                arrays.append(o)
            elif isinstance(o, (list, tuple)):
                for x in o:
                    walk(x, seen)
            elif isinstance(o, dict):
                for x in o.values():
                    walk(x, seen)
            elif hasattr(o, "__dict__") and type(o).__module__.startswith("dots_tts_mlx"):
                for x in vars(o).values():
                    walk(x, seen)

        seen = set()
        for part in (self.vae, self.speaker, self.flow_solver, self.patch_encoder, self.hidden_proj, self.latent_proj, self.xvec_proj, self.io):
            walk(part, seen)
        mx.eval(arrays)

    @property
    def samples_per_token(self):
        return self.patch_size * self.hop_size

    # ---- parts
    def xvector(self, audio48k):
        """SpeakerXVectorFeatures: crop to 10 s (from the start: the released runtime picks a random start for longer
        audio), resample 48 -> 16 kHz (torchaudio Resample: Hann, 6 taps, rolloff 0.99), Kaldi fbank with mean norm,
        CAM++. Returns [1, 512] float32."""
        a = audio48k[: round(SAMPLE_RATE * self.max_audio_seconds)]
        a16 = resample(a, SAMPLE_RATE, 16000)
        a16 = a16[: math.ceil(len(a) * 16000 / SAMPLE_RATE)]
        fb = kaldi_fbank(a16, sample_rate=16000)
        return self.speaker(mx.array(fb, dtype=mx.float32)[None])

    def encode_latents(self, audio48k):
        """AudioVAE encoder -> [1, 256, T] (mean and log-std), float32."""
        v = self.vae
        if getattr(self, "hp_encoder", False):
            return v.encode(mx.array(audio48k, dtype=mx.float32)[None, None])
        x = v.encoder(mx.array(audio48k, dtype=mx.float32)[None, :, None])
        x = x @ v.enc_lin0_w.T + v.enc_lin0_b
        x = v.enc_slstm(x)
        x = x @ v.enc_lin2_w.T + v.enc_lin2_b
        return v.pre_proj(x).transpose(0, 2, 1)

    def set_hp_encoder(self, on):
        """on: the port's float32 tap-loop encoder (slow, tightest match); off: plain convolutions."""
        self.hp_encoder = bool(on)
        enc = self.vae.encoder
        for c in [enc.pre_conv, enc.post_conv, *enc.down_convs, self.vae.pre_proj] + [c for rs in enc.res_stacks for c in (*rs.convs1, *rs.convs2)]:
            c.hp = bool(on)
        self.vae.enc_slstm.hp = bool(on)

    def encode_patches(self, latents, state):
        """Patch encoder over denormalised latents [1, 4S, 128]: the LM embeddings [1, S, 1536], and `state` primed for
        decoding (as SemanticEncoderInference.prefill_with_state)."""
        pe = self.patch_encoder
        down = pe._downsample(latents)
        enc = pe.encoder.decode_step(pe.in_proj(down), state.layer_caches)
        state.conv_tail = latents[:, -pe.ds_proj.left_padding:, :]
        return pe._project_embeddings(enc, hp=False)

    def _velocity_cfg(self, t, z, input_seq, cfg_seq, mask, pos, g, guidance):
        return fm_solver_step(self.flow_solver.dit, self.flow_solver.coordinate_proj, t, z, input_sequence=input_seq,
                              cfg_sequence=cfg_seq, attn_mask=mask, pos_ids=pos, g_cond=g, guidance_scale=guidance)

    def velocity(self, t, z, seqs, guidance):
        """The DiT's guided velocity for the latent block (DiTSolver._flow_matching_velocity), compiled per sequence length."""
        input_seq, cfg_seq, mask, pos, g = seqs
        tt = mx.array([t], dtype=input_seq.dtype)
        if guidance == 0.0:  # vc + 0 * (vc - vu): the unconditional branch is not needed
            lat = input_seq.shape[1] - z.shape[1]
            zp = self.flow_solver.coordinate_proj(z).astype(input_seq.dtype)
            x = mx.concatenate([input_seq[:, :lat], zp], axis=1)
            return self.flow_solver.dit(x, tt, attn_mask=mask, pos_ids=pos, g_cond=g)[:, lat:]
        return self._velocity(tt, z, input_seq, cfg_seq, mask, pos, g, mx.array(guidance, dtype=input_seq.dtype))

    def solve(self, z, seqs, *, nfe, method, guidance):
        grid = ode_grid(nfe)
        for t0, t1 in zip(grid[:-1], grid[1:]):
            dt = float(t1 - t0)
            t0, t1 = float(t0), float(t1)
            if method == "euler":
                z = z + dt * self.velocity(t0, z, seqs, guidance)
            elif method == "midpoint":
                f0 = self.velocity(t0, z, seqs, guidance)
                z = z + dt * self.velocity(t0 + 0.5 * dt, z + f0 * (0.5 * dt), seqs, guidance)
            elif method == "rk4":
                k1 = self.velocity(t0, z, seqs, guidance)
                k2 = self.velocity(t0 + dt / 3, z + dt * k1 / 3, seqs, guidance)
                k3 = self.velocity(t0 + dt * 2 / 3, z + dt * (k2 - k1 / 3), seqs, guidance)
                k4 = self.velocity(t1, z + dt * (k1 - k2 + k3), seqs, guidance)
                z = z + (k1 + 3 * (k2 + k3) + k4) * dt * 0.125
            else:
                raise ValueError(f"ode_method must be one of {ODE_METHODS}")
            mx.eval(z)
        return z

    # ---- inputs
    def prepare(self, source_path, instruction, source_text=None, use_xvector="auto"):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be non-empty.")
        rendered_source, target = ei.render_source_text(instruction).strip(), ei.render_target_text(instruction).strip()
        source = (source_text or "").strip() or rendered_source
        if not source or not target:
            raise ValueError("the instruction renders an empty source or target transcript.")
        audio = prepare_source(source_path, samples_per_token=self.samples_per_token)
        n_src = (len(audio) + self.samples_per_token - 1) // self.samples_per_token
        if MAX_GENERATE_LENGTH <= n_src:
            raise ValueError(f"the source is too long for the editor ({n_src} audio tokens, at most {MAX_GENERATE_LENGTH - 1})")
        tk = self.tokenizer
        ids = []
        for prefix, value in ((SOURCE_TEXT_PREFIX, source),):
            ids += tk.encode(prefix) + tk.encode(value)
        ids += tk.encode(SOURCE_AUDIO_PREFIX) + [tk.audio_gen_start_id] + [tk.audio_gen_span_id] * n_src + [tk.audio_gen_end_id]
        ids += tk.encode(INSTRUCTION_PREFIX) + tk.encode(instruction)
        ids += tk.encode(TARGET_TEXT_PREFIX) + tk.encode(target)
        ids += tk.encode(TARGET_AUDIO_PREFIX) + [tk.audio_gen_start_id] + [tk.audio_gen_span_id] * (MAX_GENERATE_LENGTH - n_src) + [tk.audio_gen_end_id]
        return {"audio": audio, "n_src": n_src, "schedule": ids, "source_text": source, "target_text": target,
                "use_xvector": bool(ei.resolve_edit_use_xvector(use_xvector, instruction))}

    # ---- editing
    def voice_print(self, paths):
        """The mean speaker x-vector of other recordings of the voice (each prepared as an edit source is): what speaker
        guidance steers toward instead of the source's own when the studio gives the voice's real clips."""
        xs = [self.xvector(prepare_source(p, samples_per_token=1)) for p in paths]
        return mx.mean(mx.concatenate(xs, axis=0), axis=0, keepdims=True)

    def edit(self, inputs, *, num_steps=32, guidance_scale=1.0, speaker_scale=1.5, ode_method="euler", eos_threshold=0.8,
             noise=None, progress=None, should_stop=None, trace=None, speaker_audio=None):
        """Edit the prepared source (prepare()). Returns the 48 kHz waveform (float32 numpy) and the generated latents.
        noise(shape) -> mx.array supplies the latent-sampling and ODE start noise (default: mx.random.normal);
        progress(patches_done) is called after each patch; should_stop() -> True raises Stopped; trace (a dict) collects
        the intermediate values the parity check compares. speaker_audio: recordings of the voice whose mean x-vector
        guides instead of the source's (the released runtime always uses the source's)."""
        if ode_method not in ODE_METHODS:
            raise ValueError(f"ode_method must be one of {ODE_METHODS}")
        noise = noise or (lambda shape: mx.random.normal(shape))
        dt = self.dtype
        ids, audio, n_src = inputs["schedule"], inputs["audio"], inputs["n_src"]
        tk = self.tokenizer
        audio_ids = set(tk.audio_span_token_ids)
        spans = [i for i, t in enumerate(ids) if t in audio_ids]
        # speaker guidance
        g_cond = None
        if inputs["use_xvector"]:
            xv = self.voice_print(speaker_audio) if speaker_audio else self.xvector(audio)
            g_cond = self.xvec_proj((xv * float(speaker_scale)).astype(dt)).astype(dt)
            if trace is not None:
                trace["xvector"] = xv
        # source latents -> patch embeddings in the source spans
        dist = self.encode_latents(audio)  # [1, 256, T]
        mean, log_std = mx.split(dist, 2, axis=1)
        latents = (mean + noise(mean.shape) * mx.exp(log_std)).transpose(0, 2, 1)  # [1, T, 128], denormalised
        if latents.shape[1] != n_src * self.patch_size:
            raise RuntimeError(f"source latents {latents.shape[1]} do not match {n_src} audio tokens")
        self._patch_encoder_state = self.patch_encoder.init_decode_state(dtype=dt)
        self._streaming_decode = True
        emb = self.encode_patches(latents.astype(dt), self._patch_encoder_state)
        prefill_end = spans[n_src]
        embeds = self.llm._model.model.embed_tokens(mx.array(ids[:prefill_end], dtype=mx.int32)[None]).astype(dt)
        embeds[:, mx.array(spans[:n_src], dtype=mx.int32), :] = emb.astype(dt)
        cache = self.llm.make_cache()
        hiddens, _ = self.llm.step(inputs_embeds=embeds, cache=cache)
        mx.eval(hiddens)
        if trace is not None:
            trace.update(dist=dist, latents=latents, patch_emb=emb, prefill_hiddens=hiddens)
        self._fm_chunks, self._fm_cfg_chunks, self._fm_seq_len = [], [], 0
        self._append_hidden_chunk(hiddens[:, prefill_end - 1: prefill_end, :])
        llm_hiddens = hiddens[:, -1:, :]
        g_run = g_cond if g_cond is not None else mx.zeros((1, self.fm_hidden), dtype=dt)
        # decode the target spans
        out, position, end = [], prefill_end, False
        while position < len(ids) and not end:
            if ids[position] not in audio_ids:  # text after the target audio (only <gen_end>): consume and append
                nxt = next((p for p in spans if p > position), len(ids))
                e = self.llm._model.model.embed_tokens(mx.array(ids[position:nxt], dtype=mx.int32)[None]).astype(dt)
                llm_hiddens, cache = self.llm.step(inputs_embeds=e, cache=cache)
                self._append_hidden_chunk(llm_hiddens)
                position = nxt
                continue
            if should_stop is not None and should_stop():
                raise Stopped()
            stop_after = self._should_stop_after_current_audio(llm_hiddens, eos_threshold=eos_threshold)
            fm_len = self._fm_seq_len
            pad = mx.zeros((1, self.patch_size, self.fm_hidden), dtype=dt)
            seqs = (mx.concatenate(self._fm_chunks + [pad], axis=1), mx.concatenate(self._fm_cfg_chunks + [pad], axis=1),
                    self._build_fm_attn_mask(fm_len), self._build_fm_pos_ids(fm_len), g_run)
            z0 = noise((1, self.patch_size, self.latent_dim)).astype(dt)
            if trace is not None and "dit_inputs" not in trace:
                trace["dit_inputs"] = seqs
            patch = self.solve(z0, seqs, nfe=num_steps, method=ode_method, guidance=float(guidance_scale))
            self._append_history_chunk(patch)
            denorm = self.io.denormalize(patch)
            llm_hiddens, cache = self._reencode_and_step(cache, denorm)
            if position + 1 < len(ids) and ids[position + 1] in audio_ids:
                self._append_hidden_chunk(llm_hiddens)
            position += 1
            out.append(denorm)
            mx.eval(llm_hiddens, denorm)
            if progress is not None:
                progress(len(out))
            end = stop_after
        if not out:
            raise RuntimeError("the editor produced no audio (it ended at once)")
        gen = mx.concatenate(out, axis=1)  # [1, 4N, 128]
        wav = self.vae.decode(gen.astype(mx.float32).transpose(0, 2, 1))[:, 0, :]
        mx.eval(wav)
        return np.asarray(wav[0].astype(mx.float32)), gen
