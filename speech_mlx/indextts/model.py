"""IndexTTS (2.5 and 2.0) speaking a line, in MLX and numpy: no PyTorch in this process.

Loads the files convert.py wrote and redoes what the official infer_v2_5.py / infer_v2.py do around the networks:

  speaker clip   22 kHz and 16 kHz audio -> w2v-BERT features, mel prompt, CAM++ style vector, the decoder's prompt
                 condition (2.0: from the clip's quantized features), the clip's emotion vector (2.0: also the GPT's 32
                 speaker latents)
  delivery clip  w2v-BERT features -> emotion vector; the line uses speaker + alpha * (delivery - speaker)
  energy         optional: the line's emotion vector moves `energy` times along the voice's energy axis, the mean
                 emotion vector of its high-energy clips minus that of its low-energy clips (energy_axis); the
                 model has no pitch or loudness input, and its emotion space is where they live
  named emotion  instead of a delivery clip: weights for happy, angry, sad, afraid, disgusted, melancholic, surprised,
                 calm. The model has example vectors per emotion; for each, the example whose speaker sounds most like
                 this one is taken, and the line uses sum(weight * example) + (1 - sum(weights)) * the speaker's own
  text           normalised and tokenised (text.py), one pass per segment of at most 120 tokens
  GPT            prefix [padding][conditioning][text] -> speech codes, sampled (top-k 30, top-p 0.8, temperature 0.8,
                 repetition penalty 10), at most 1500 codes
  decoder input  2.5: codes -> semantic features (codec); 2.0: code embeddings + a second GPT pass over text and codes;
                 stretched to mel frames by the length regulator (1.72 frames per feature, times the pace factor in 2.5)
  decoder        flow matching from noise, prompted by the clip's mel, guidance 0.7; the vocoder turns the mel into audio
  output         segments joined with 200 ms of silence, the tail faded, 16-bit WAV at 22050 Hz

The decoder and the vocoder run on inputs padded to multiples of `pad_frames` mel frames (the noise is drawn at the true
length, the decoder masks the padding, both outputs are cut back): the vocoder's compiled functions are kept per input
length, so without padding every new line length would add a set.
Random numbers: the GPT samples with MLX's generator and the decoder's noise comes from numpy's, both seeded per line,
so a line is the same on every run and every machine.
Results that depend only on a clip are kept (64 clips), so alternating voices does not recompute them.
"""
import collections
import json
import logging
import os

import mlx.core as mx
import numpy as np

from speech_mlx.indextts import audio, store, text
from speech_mlx.indextts import gpt as gpt_mlx

_log = logging.getLogger(__name__)

CACHE_LIMIT_MB = 512  # MLX's pool of freed buffers
SAMPLE_RATE = 22050
SEGMENT_GAP_MS = 200
MAX_CODES = 1500
MAX_CLIP_S = 15
KEPT_CLIPS = 64
SAMPLING = {"repetition_penalty": 10.0, "temperature": 0.8, "top_k": 30, "top_p": 0.8}
GUIDANCE = 0.7
FRAMES_PER_FEATURE = 1.72


def time_steps(n):
    """n + 1 float32 times from 0 to 1, computed as torch.linspace does (from both ends towards the middle)."""
    step = np.float32(1.0) / np.float32(n)
    return np.array([np.float32(i) * step if i < (n + 1) / 2 else np.float32(1.0) - np.float32(n - i) * step for i in range(n + 1)], dtype=np.float32)


class IndexTTS:
    def __init__(self, folder, steps=16, pad_frames=128):
        """folder: the converted files (convert.py, or a download of the Hugging Face repo: from_pretrained)."""
        mx.set_cache_limit(CACHE_LIMIT_MB * 2**20)
        with open(os.path.join(folder, "manifest.json")) as f:
            self.info = json.load(f)
        self.version = self.info["version"]
        self.steps, self.pad_frames = steps, pad_frames
        self.gpt = gpt_mlx.SpeechGPT(**self.info["gpt"])
        self.gpt.load_weights(os.path.join(folder, "gpt.safetensors"), strict=True)
        mx.eval(self.gpt.parameters())
        self.net = {name: store.load(folder, name) for name in self.info["parts"]}  # the networks, by name (convert.py)
        t = store.load(folder, "tables")
        self.text_embedding, self.text_positions = np.array(t["text_embedding"]), np.array(t["text_positions"])
        cuts = np.cumsum(self.info["emotion_counts"])[:-1]  # the examples of each named emotion
        self.emotion_speakers, self.emotion_vectors = np.split(np.array(t["emotion_speakers"]), cuts), np.split(np.array(t["emotion_vectors"]), cuts)
        if self.version == "2.0":
            self.speed_embedding = np.array(t["speed_embedding"])
            self.gpt_layer = [(np.array(w), np.array(b)) for w, b in t["gpt_layer"]]
            self.text = text.Text20(folder)
        else:
            self.language_embedding = np.array(t["language_embedding"])
            self.speaker_projection = tuple(np.array(a) for a in t["speaker_projection"])
            self.text = text.Text25(folder, capacity=self.text_positions.shape[0])
        self._clips = collections.OrderedDict()
        self._axes = {}  # energy axes by their clips (energy_axis)
        self._adapters = {}  # the trained pitch/loudness adapter's weights, by file (adapter_vector)
        self.hits = collections.Counter()

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/IndexTTS-2.5-mlx", revision=None, **kwargs):
        """A local folder of converted files, or a Hugging Face repo id (downloaded once into the Hugging Face cache)."""
        from speech_mlx.hub import local_path

        return cls(local_path(repo_or_path, revision), **kwargs)

    # ---------------- clips
    def _kept(self, kind, path, make):
        st = os.stat(path)
        key = (kind, os.path.abspath(path), st.st_mtime_ns, st.st_size)
        if key in self._clips:
            self._clips.move_to_end(key)
            self.hits[kind + " hit"] += 1
            return self._clips[key]
        self.hits[kind + " miss"] += 1
        self._clips[key] = out = make()
        if len(self._clips) > KEPT_CLIPS:
            self._clips.popitem(last=False)
        return out

    def _features(self, audio16):
        """16 kHz audio -> w2v-BERT features [1, T, 1024], normalised as IndexTTS does."""
        feats, mask = audio.w2v_features(audio16)
        out = self.net["w2v"](feats, mask[0])
        mx.clear_cache()
        return out

    def _emotion(self, features):
        # the official code passes the feature width (1024) as the number of valid frames; every frame of a clip is valid
        out = self.net["emotion"](features, features.shape[-1])
        mx.clear_cache()
        return out

    def speaker(self, path):
        """Everything the line takes from the speaker clip (see the module text)."""
        def make():
            m = self.info["mel"]
            a22 = audio.load(path, m["sr"], MAX_CLIP_S)
            a16 = audio.resample_sinc(a22, m["sr"], 16000)
            feats = self._features(a16)
            mel = audio.mel(a22, m["sr"], m["n_fft"], m["hop"], m["win"], m["n_mels"], m["fmin"], m["fmax"])
            bands = audio.kaldi_fbank(a16)
            style = self.net["campplus"]((bands - bands.mean(axis=0, keepdims=True))[None])
            out = {"features": feats, "mel": mel, "style": style, "emotion": self._emotion(feats)}
            if self.version == "2.0":
                out["prompt"] = self.net["length_regulator"](self.net["codec"].quantize(feats)[1], mel.shape[-1])
                # the GPT's 32 speaker latents [1, 32, dim]; the length passed is the feature width, as in the official code
                out["latents"] = self.net["speaker"](feats.transpose(0, 2, 1), feats.shape[-1])
            else:
                out["prompt"] = self.net["length_regulator"](feats, mel.shape[-1])
            mx.clear_cache()
            return out
        return self._kept("speaker", path, make)

    def delivery(self, path):
        """The emotion vector [1, dim] of a clip, from its 16 kHz audio (the official code loads this clip at 16 kHz directly)."""
        return self._kept("delivery", path, lambda: self._emotion(self._features(audio.load(path, 16000, MAX_CLIP_S))))

    def energy_axis(self, pairs, cache=None):
        """The energy direction [1, dim] in the model's emotion space: for each {"hi": [clips], "lo": [clips]} the mean
        emotion vector of the high-energy clips minus that of the low-energy ones (of the same voice, so the voice itself
        cancels out), averaged over the pairs. cache: an .npy file that keeps it between runs."""
        key = json.dumps(pairs, sort_keys=True)
        if key in self._axes:
            return self._axes[key]
        if cache and os.path.exists(cache):
            axis = np.load(cache).astype(np.float32)
        else:
            def mean(paths):  # not through _kept: a few dozen clips would push the speakers' features out
                vs = []
                for p in paths:
                    vs.append(np.array(self._emotion(self._features(audio.load(p, 16000, MAX_CLIP_S))))[0])
                return np.mean(vs, axis=0)
            axis = np.mean([mean(pr["hi"]) - mean(pr["lo"]) for pr in pairs], axis=0)[None].astype(np.float32)
            if cache:
                np.save(cache + ".part.npy", axis)
                os.replace(cache + ".part.npy", cache)
        self._axes[key] = axis
        return axis

    def adapter_vector(self, path, features):
        """The trained pitch/loudness adapter's vector [1, dim] for features [log pitch ratio, level change / 10 dB] against
        the speaker clip (experiments/finetune_pitch): net(features) - net(0), so no change gives exactly the released model."""
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_mtime_ns)
        if key not in self._adapters:
            w = {k: np.array(v) for k, v in mx.load(path).items()}
            self._adapters = {key: [(w[f"{n}.weight"], w[f"{n}.bias"]) for n in ("l1", "l2", "out")]}
        silu = lambda x: x / (1.0 + np.exp(-x))

        def net(f):
            (w1, b1), (w2, b2), (w3, b3) = self._adapters[key]
            return silu(silu(f @ w1.T + b1) @ w2.T + b2) @ w3.T + b3

        f = np.asarray(features, dtype=np.float32)[None]
        return (net(f) - net(np.zeros_like(f))).astype(np.float32)

    def emotion_of(self, spk, job):
        """The line's emotion vector [1, dim]: the named emotions (emo_vector), or the delivery clip's at emo_alpha (none:
        the speaker clip's own); then `energy` along the energy axis when the job has one."""
        if job.get("emo_vector") is not None:
            emovec = self.named_emotion(spk, job["emo_vector"])
        else:
            emo, alpha = (job["emo"], job.get("emo_alpha", 1.0)) if job.get("emo") else (job["ref"], 1.0)
            emovec = spk["emotion"] + np.float32(alpha) * (self.delivery(emo) - spk["emotion"])
        if job.get("features") is not None and job.get("adapter"):
            emovec = np.asarray(emovec, dtype=np.float32) + self.adapter_vector(job["adapter"], job["features"])
        if job.get("energy") and job.get("energy_axis"):
            ax = job["energy_axis"]
            emovec = np.asarray(emovec, dtype=np.float32) + np.float32(job["energy"]) * self.energy_axis(ax["pairs"], ax.get("cache"))
        if job.get("offset") is not None:  # a composed delivery (the retired Manner 2 mode, in the git history): the voice's own vector plus this
            emovec = np.asarray(emovec, dtype=np.float32)
            # offset_relative (the retired Manner 2 mode, in the git history): the offset is in units of the voice, a share of the length of the very vector it is added to
            scale = float(np.linalg.norm(emovec)) if job.get("offset_relative") else 1.0
            emovec = emovec + np.float32(scale) * np.asarray(job["offset"], dtype=np.float32).reshape(1, -1)
        return emovec

    def named_emotion(self, spk, weights):
        """The emotion vector [1, dim] for weights over the model's named emotions (see the module text)."""
        w = np.asarray(weights, dtype=np.float32)
        style = spk["style"][0] / max(float(np.linalg.norm(spk["style"][0])), 1e-8)
        rows = []
        for speakers, vectors in zip(self.emotion_speakers, self.emotion_vectors):
            norms = np.maximum(np.linalg.norm(speakers, axis=1), 1e-8)
            rows.append(vectors[int(np.argmax(speakers @ style / norms))])  # the example from the most similar speaker
        return (w[:, None] * np.stack(rows)).sum(axis=0)[None] + (np.float32(1.0) - w.sum()) * spk["emotion"]

    # ---------------- the GPT
    def conditioning(self, spk, emovec):
        """The conditioning rows of the GPT's prefix, [1, n, dim]."""
        if self.version == "2.0":
            return np.concatenate([spk["latents"] + emovec[:, None], self.speed_embedding[1][None, None], self.speed_embedding[0][None, None]], axis=1)
        w, b = self.speaker_projection
        return np.concatenate([(spk["style"] @ w + b)[:, None] + emovec[:, None], np.zeros((1, 2, w.shape[1]), dtype=np.float32)], axis=1)

    def prefix(self, conds, tokens, lang=None):
        """[padding][conditioning][text] embeddings [1, s, dim] and their mask (0 = padding), as prepare_gpt_inputs builds them."""
        start, stop = self.info["start_text_token"], self.info["stop_text_token"]
        ids = [start] + [t for t in tokens if t not in (start, stop)] + [stop]
        emb = self.text_embedding[ids] + self.text_positions[:len(ids)]
        if lang is not None:
            emb = emb + self.language_embedding[lang]
        pad = len(tokens) + 2 - len(ids)
        rows = np.concatenate([np.zeros((pad, emb.shape[1]), dtype=np.float32), conds[0], emb]).astype(np.float32)
        return rows[None], np.array([0] * pad + [1] * (rows.shape[0] - pad + 1))  # the mask also covers the start token

    def codes(self, prefix, mask, seed, forced=None):
        """Sample speech codes for a prefix; returns the codes before the stop token and whether the stop token came."""
        toks = gpt_mlx.generate(self.gpt, prefix, start_token=self.info["start_mel_token"], stop_token=self.info["stop_mel_token"],
                                max_new_tokens=MAX_CODES, prefix_mask=mask, prefix_ids=(1,), seed=seed, forced=forced, **SAMPLING)
        mx.clear_cache()
        stop = self.info["stop_mel_token"]
        return (toks[:toks.index(stop)], True) if stop in toks else (toks, False)

    def codes_many(self, prefixes, masks, seeds, slots=8, on_done=None):
        """codes() for many prefixes in one token loop (gpt.generate_many): the codes each would get alone, in less time."""
        if len(prefixes) == 1 or slots <= 1:
            return [self.codes(p, m, s) for p, m, s in zip(prefixes, masks, seeds)]
        outs = gpt_mlx.generate_many(self.gpt, prefixes, start_token=self.info["start_mel_token"], stop_token=self.info["stop_mel_token"],
                                     max_new_tokens=MAX_CODES, prefix_masks=masks, seeds=seeds, slots=slots, prefix_ids=(1,), on_done=on_done, **SAMPLING)
        mx.clear_cache()
        stop = self.info["stop_mel_token"]
        return [(t[:t.index(stop)], True) if stop in t else (t, False) for t in outs]

    def latent(self, conds, tokens, codes):
        """2.0: the GPT's hidden states at the codes [1, len(codes), dim], from a pass over [conditioning][text][codes]."""
        ids = [self.info["start_text_token"]] + list(tokens) + [self.info["stop_text_token"]]
        txt = self.text_embedding[ids] + self.text_positions[:len(ids)]
        mel = [self.info["start_mel_token"]] + list(codes) + [self.info["stop_mel_token"]]
        mel_emb = self.gpt.mel_embedding(mx.array(mel)) + self.gpt.mel_pos(mx.arange(len(mel)))
        x = mx.concatenate([mx.array(np.concatenate([conds[0], txt]).astype(np.float32)), mel_emb])[None]
        h = self.gpt.final_norm(self.gpt.hidden(x)[:, conds.shape[1]:])
        out = np.array(h[:, -len(mel):][:, :-2])
        mx.clear_cache()
        return out

    # ---------------- codes -> audio
    def condition(self, codes, latent=None, duration_factor=1.0, weights=None):
        """The decoder's condition for the new speech, [1, frames, 512]. duration_factor: > 1 = slower: every speech code
        gets that many times its usual frames (the official 2.0 has no such control; the stretch is the same step 2.5 uses).
        weights: per speech code, how many times its usual frames it gets (on top of duration_factor): codes with a weight
        above 1 are held longer, which the decoder renders as a drawn-out sound (hold_weights)."""
        c = np.asarray(codes)[None]
        if self.version == "2.0":
            for w, b in self.gpt_layer:
                latent = latent @ w + b
            feats = self.net["codec"].embed(c) + latent
            frames = int(np.float32(len(codes)) * np.float32(FRAMES_PER_FEATURE))  # float32, as the official code computes it
            if duration_factor != 1.0:
                frames = int(len(codes) * FRAMES_PER_FEATURE * duration_factor)
        else:
            feats = self.net["codec"](c)
            frames = int(feats.shape[1] * FRAMES_PER_FEATURE * duration_factor)
        idx = None
        if weights is not None:
            per = feats.shape[1] // len(codes)  # features per speech code (1; 2 where the codec upsamples)
            w = np.repeat(np.asarray(weights, dtype=np.float64), per) if per > 1 else np.asarray(weights, dtype=np.float64)
            ends = np.cumsum(w) * (frames / len(w))  # the frame at which each feature ends
            frames = int(ends[-1])
            idx = np.minimum(np.searchsorted(ends, np.arange(frames) + 0.5), len(w) - 1).astype(np.int64)
        out = self.net["length_regulator"](feats, frames, idx)
        mx.clear_cache()
        return out

    def hold_weights(self, wav, n_codes, hold, duration_factor=1.0):
        """Weights for condition() that draw out the last syllable of a piece of speech by `hold` (2 = twice as long): from
        the audio of a first pass, the last stretch of at least 80 ms above 30% of the peak level is the last syllable(s);
        its last 240 ms, less the final 40 ms where it dies away, is the sound that is held."""
        per_code = len(wav) / n_codes  # samples per speech code (20 ms at factor 1)
        env = np.array([np.sqrt(np.mean(np.square(wav[int(k * per_code): int((k + 1) * per_code)])) + 1e-12) for k in range(n_codes)])
        active = env > 0.3 * env.max()
        end = n_codes
        while end > 0:
            while end > 0 and not active[end - 1]:
                end -= 1
            start = end
            while start > 0 and active[start - 1]:
                start -= 1
            if end - start >= 4 or start == 0:
                break
            end = start
        w = np.ones(n_codes)
        w[max(start, end - 12): max(start + 1, end - 2)] = hold
        return w

    def render(self, spk, codes, latent, duration_factor, hold, rng):
        """Speech codes -> audio [samples]; with hold > 1 a second pass draws out the last syllable (hold_weights)."""
        noise = lambda cond: rng.standard_normal((1, self.net["decoder"].in_ch, spk["prompt"].shape[1] + cond.shape[1]), dtype=np.float32)
        cond = self.condition(codes, latent, duration_factor)
        wav = self.vocode(self.decode(spk, cond, noise(cond)))
        if hold and hold > 1.0 and len(codes) >= 8:
            cond = self.condition(codes, latent, duration_factor, self.hold_weights(wav, len(codes), hold, duration_factor))
            wav = self.vocode(self.decode(spk, cond, noise(cond)))
        return wav

    def _up(self, n):
        return ((n + self.pad_frames - 1) // self.pad_frames) * self.pad_frames if self.pad_frames > 0 else n

    def decode(self, spk, cond, noise):
        """Prompt + condition -> the mel of the new speech [1, 80, frames]. noise: [1, 80, prompt frames + new frames]."""
        mu = np.concatenate([spk["prompt"], cond], axis=1)
        t = mu.shape[1]
        extra = self._up(t) - t
        mel = self.net["decoder"].solve_euler(np.pad(noise, ((0, 0), (0, 0), (0, extra))), t, spk["mel"], np.pad(mu, ((0, 0), (0, extra), (0, 0))),
                                       spk["style"], time_steps(self.steps), GUIDANCE)[..., :t]
        mx.clear_cache()
        return mel[:, :, spk["mel"].shape[-1]:]

    def vocode(self, mel):
        """mel [1, 80, frames] -> waveform [samples] in -1..1."""
        t = mel.shape[-1]
        wav = self.net["vocoder"](np.pad(mel, ((0, 0), (0, 0), (0, self._up(t) - t)), mode="edge"))
        mx.clear_cache()
        return wav[0, 0, :t * (wav.shape[-1] // self._up(t))]

    # ---------------- a line
    def speak(self, text, ref, out, emo=None, emo_alpha=1.0, duration_factor=1.0, seed=0, lang="ZH", progress=None, log=None, emo_vector=None,
              energy=0.0, energy_axis=None, features=None, adapter=None, hold=1.0, offset=None, offset_relative=False):
        """Speak `text` in the voice of the clip `ref`, with the delivery of the clip `emo` at strength emo_alpha (None: the
        speaker clip's own), and write it to `out`. emo_vector: weights of the model's eight named emotions, used instead
        of a delivery clip. duration_factor: > 1 = slower (2.5 only). lang: ZH or EN (2.5 only). energy, energy_axis: see
        emotion_of (energy_axis = {"pairs": [{"hi", "lo"}], "cache"}). features, adapter: see adapter_vector. hold: draw out
        the line's last syllable this many times (render). Returns the audio's seconds.
        offset: a vector [dim] added to the line's emotion vector (a composed delivery, emotion_of); offset_relative: it is
        a share of that vector's own length (emotion_of)."""
        say = progress or (lambda frac, stage: None)
        say(0.0, "reading the clips")
        spk = self.speaker(ref)
        emovec = self.emotion_of(spk, {"ref": ref, "emo": emo, "emo_alpha": emo_alpha, "emo_vector": emo_vector, "energy": energy, "energy_axis": energy_axis,
                                         "features": features, "adapter": adapter, "offset": offset, "offset_relative": offset_relative})
        conds = self.conditioning(spk, emovec)
        say(0.1, "text processing")
        if self.version == "2.0":
            segments, lang_id = self.text.segments(text), None
        else:
            segments, lang_id = self.text.segments(text, lang)
        rng = np.random.default_rng(seed)
        parts = []
        for i, tokens in enumerate(segments):
            say(0.2 + 0.7 * i / len(segments), f"speech synthesis {i + 1}/{len(segments)}")
            prefix, mask = self.prefix(conds, tokens, lang_id)
            codes, stopped = self.codes(prefix, mask, seed)
            if not stopped:
                (log or _log.warning)(f"segment {i + 1} reached the limit of {MAX_CODES} speech codes without a stop token ({len(tokens)} text tokens)")
            latent = self.latent(conds, tokens, codes) if self.version == "2.0" else None
            wav = self.render(spk, codes, latent, duration_factor, hold if i == len(segments) - 1 else 1.0, rng)
            parts.append(np.clip(32767.0 * wav, -32767.0, 32767.0))
            if i < len(segments) - 1:
                parts.append(np.zeros(int(SAMPLE_RATE * SEGMENT_GAP_MS / 1000), dtype=np.float32))
        say(0.9, "saving audio")
        pcm = audio.fade_tail(np.concatenate(parts), SAMPLE_RATE)
        audio.save_wav(out, pcm, SAMPLE_RATE)
        return len(pcm) / SAMPLE_RATE

    def speak_many(self, jobs, batch=8, progress=None, log=None):
        """Several lines in one go: jobs = [{text, ref, out, emo, emo_alpha, duration_factor, seed, lang, emo_vector}], the
        arguments of speak(). Returns the seconds of audio of each. The audio is what speak() writes for each line alone;
        the difference is that the text segments of all the lines go through the GPT's token loop `batch` at a time, a new
        one starting as soon as one ends (gpt.generate_many), where a step costs about the same for eight as for one."""
        say = progress or (lambda frac, stage: None)
        say(0.0, "reading the clips")
        lines, segs = [], []
        for n, j in enumerate(jobs):
            spk = self.speaker(j["ref"])
            emovec = self.emotion_of(spk, j)
            conds = self.conditioning(spk, emovec)
            if self.version == "2.0":
                segments, lang_id = self.text.segments(j["text"]), None
            else:
                segments, lang_id = self.text.segments(j["text"], j.get("lang", "ZH"))
            lines.append((spk, conds, segments))
            for i, tokens in enumerate(segments):
                prefix, mask = self.prefix(conds, tokens, lang_id)
                segs.append({"key": (n, i), "prefix": prefix, "mask": mask, "seed": j.get("seed", 0)})
        say(0.05, f"speech codes 0/{len(segs)}")
        got = self.codes_many([s["prefix"] for s in segs], [s["mask"] for s in segs], [s["seed"] for s in segs], batch,
                              on_done=lambda k: say(0.05 + 0.35 * k / len(segs), f"speech codes {k}/{len(segs)}"))
        codes = {s["key"]: c for s, c in zip(segs, got)}
        durs = []
        for n, (j, (spk, conds, segments)) in enumerate(zip(jobs, lines)):
            say(0.4 + 0.55 * n / len(jobs), f"speech synthesis {n + 1}/{len(jobs)}")
            rng = np.random.default_rng(j.get("seed", 0))
            parts = []
            for i, tokens in enumerate(segments):
                c, stopped = codes[(n, i)]
                if not stopped:
                    (log or _log.warning)(f"line {n + 1}, segment {i + 1} reached the limit of {MAX_CODES} speech codes without a stop token ({len(tokens)} text tokens)")
                latent = self.latent(conds, tokens, c) if self.version == "2.0" else None
                wav = self.render(spk, c, latent, j.get("duration_factor", 1.0), j.get("hold", 1.0) if i == len(segments) - 1 else 1.0, rng)
                parts.append(np.clip(32767.0 * wav, -32767.0, 32767.0))
                if i < len(segments) - 1:
                    parts.append(np.zeros(int(SAMPLE_RATE * SEGMENT_GAP_MS / 1000), dtype=np.float32))
            pcm = audio.fade_tail(np.concatenate(parts), SAMPLE_RATE)
            audio.save_wav(j["out"], pcm, SAMPLE_RATE)
            durs.append(len(pcm) / SAMPLE_RATE)
        return durs
