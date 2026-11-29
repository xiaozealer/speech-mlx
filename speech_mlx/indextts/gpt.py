"""IndexTTS-2.5 speech-token GPT and its sampling loop in MLX.

Re-implements GPT2InferenceModel and the transformers sampling loop that IndexTTS uses (indextts/gpt/model_v2_5.py,
transformers_gpt2.py, transformers_generation_utils.py) with the weights of the loaded PyTorch UnifiedVoice. Everything
that reads the speaker and delivery clips stays in PyTorch: the prefix embeddings ([pad][conditioning][text],
`inference_model.cached_mel_emb`) are handed over as they are.

What has to match the PyTorch path (each checked against it, see docs/notes/RESEARCH_mlx_ane.md):
- GPT-2 blocks: pre-LayerNorm (eps 1e-5), fused qkv stored as Conv1D [in, out], gelu_new (tanh approximation), GPT-2's
  ln_f, then lm_head = final_norm + mel_head.
- No positions inside the GPT (wpe is null). The mel embedding adds learned positions: the start token gets position 0
  and the k-th generated token gets position k + 1 (GPT2InferenceModel uses attention_mask length - prefix length).
- Left padding of the prefix (attention_mask 0) is masked out as a key at every step. A padded position may attend to
  itself only (its output is never used), which keeps its values finite.
- Sampling in transformers' order: repetition penalty over every id in the sequence so far (the fake prefix ids 1 and the
  start token included), temperature, top-k, top-p (at least one token), softmax, multinomial. Greedy: repetition
  penalty, then argmax. The candidates are cut to the top k before sorting, which gives the same distribution as
  sorting the whole vocabulary unless logits tie exactly at the k-th place.
- Stops on the stop token (kept in the output) or after max_new_tokens.
Measured: float32 logits within 2.5e-5 of PyTorch's, greedy decoding token-identical. MLX draws its own random numbers,
so a sampled line is a different take than PyTorch's for the same seed.
"""
import math

import mlx.core as mx
import numpy as np
from mlx import nn

READ_LAG = 2  # tokens are read back this many steps late, so the GPU always has the next steps queued (+9% speed)


def _gelu_new(x):
    return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


gelu_new = mx.compile(_gelu_new, shapeless=True)  # one fused kernel instead of eight


class KVCache:
    step = 256

    def __init__(self):
        self.k = self.v = None
        self.offset = 0

    def update(self, k, v):
        n = k.shape[2]
        if self.k is None or self.offset + n > self.k.shape[2]:
            grow = ((self.offset + n + self.step - 1) // self.step) * self.step
            nk = mx.zeros((k.shape[0], k.shape[1], grow, k.shape[3]), k.dtype)
            nv = mx.zeros_like(nk)
            if self.k is not None:
                nk[:, :, :self.offset] = self.k[:, :, :self.offset]
                nv[:, :, :self.offset] = self.v[:, :, :self.offset]
            self.k, self.v = nk, nv
        self.k[:, :, self.offset:self.offset + n] = k
        self.v[:, :, self.offset:self.offset + n] = v
        self.offset += n
        return self.k[:, :, :self.offset], self.v[:, :, :self.offset]


class Block(nn.Module):
    def __init__(self, dim, heads, eps):
        super().__init__()
        self.heads = heads
        self.ln_1 = nn.LayerNorm(dim, eps=eps)
        self.ln_2 = nn.LayerNorm(dim, eps=eps)
        self.c_attn = nn.Linear(dim, 3 * dim)
        self.c_proj = nn.Linear(dim, dim)
        self.c_fc = nn.Linear(dim, 4 * dim)
        self.mlp_proj = nn.Linear(4 * dim, dim)

    def __call__(self, x, cache, mask):
        b, t, d = x.shape
        h = self.heads
        q, k, v = mx.split(self.c_attn(self.ln_1(x)), 3, axis=-1)
        q, k, v = (a.reshape(b, t, h, d // h).transpose(0, 2, 1, 3) for a in (q, k, v))
        k, v = cache.update(k, v)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d // h), mask=mask)
        x = x + self.c_proj(a.transpose(0, 2, 1, 3).reshape(b, t, d))
        return x + self.mlp_proj(gelu_new(self.c_fc(self.ln_2(x))))


class SpeechGPT(nn.Module):
    def __init__(self, dim, heads, layers, n_codes, n_pos, eps=1e-5):
        super().__init__()
        self.blocks = [Block(dim, heads, eps) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim, eps=eps)
        self.final_norm = nn.LayerNorm(dim, eps=1e-5)
        self.mel_head = nn.Linear(dim, n_codes)
        self.mel_embedding = nn.Embedding(n_codes, dim)
        self.mel_pos = nn.Embedding(n_pos, dim)
        self.dtype = mx.float32

    def __call__(self, x, caches, mask=None):
        """mask: None (attend to everything cached), or a boolean [1, 1, q, k] (True = attend). Returns the last logits."""
        for blk, c in zip(self.blocks, caches):
            x = blk(x, c, mask)
        return self.mel_head(self.final_norm(self.ln_f(x[:, -1:])))[:, -1]

    def embed(self, tok, pos):
        return (self.mel_embedding(tok) + self.mel_pos(pos))[:, None]

    def hidden(self, x):
        """The GPT-2 body on a whole sequence [1, T, dim] (causal, no padding): last hidden states after ln_f, as
        transformers' GPT2Model(inputs_embeds=x).last_hidden_state (IndexTTS 2.0's extra pass for the decoder)."""
        caches = [KVCache() for _ in self.blocks]
        for blk, c in zip(self.blocks, caches):
            x = blk(x, c, "causal")
        return self.ln_f(x)


def from_torch(unified_voice, dtype=mx.float32):
    """Build the MLX model from a loaded IndexTTS UnifiedVoice (weights copied once through numpy)."""
    uv = unified_voice
    g = uv.gpt
    model = SpeechGPT(uv.model_dim, uv.heads, len(g.h), uv.mel_head.weight.shape[0], uv.mel_pos_embedding.emb.weight.shape[0], eps=g.h[0].ln_1.eps)
    t = lambda p: mx.array(p.detach().float().cpu().numpy()).astype(dtype)
    w = []
    for i, blk in enumerate(g.h):
        if blk.attn.scale_attn_by_inverse_layer_idx or type(blk.mlp.act).__name__ not in ("NewGELUActivation", "GELUTanh"):
            raise ValueError("unexpected GPT-2 configuration in the IndexTTS checkpoint")
        pre = f"blocks.{i}."  # transformers' Conv1D stores [in, out]; nn.Linear wants [out, in]
        w += [(pre + "ln_1.weight", t(blk.ln_1.weight)), (pre + "ln_1.bias", t(blk.ln_1.bias)),
              (pre + "ln_2.weight", t(blk.ln_2.weight)), (pre + "ln_2.bias", t(blk.ln_2.bias)),
              (pre + "c_attn.weight", t(blk.attn.c_attn.weight.T)), (pre + "c_attn.bias", t(blk.attn.c_attn.bias)),
              (pre + "c_proj.weight", t(blk.attn.c_proj.weight.T)), (pre + "c_proj.bias", t(blk.attn.c_proj.bias)),
              (pre + "c_fc.weight", t(blk.mlp.c_fc.weight.T)), (pre + "c_fc.bias", t(blk.mlp.c_fc.bias)),
              (pre + "mlp_proj.weight", t(blk.mlp.c_proj.weight.T)), (pre + "mlp_proj.bias", t(blk.mlp.c_proj.bias))]
    w += [("ln_f.weight", t(g.ln_f.weight)), ("ln_f.bias", t(g.ln_f.bias)),
          ("final_norm.weight", t(uv.final_norm.weight)), ("final_norm.bias", t(uv.final_norm.bias)),
          ("mel_head.weight", t(uv.mel_head.weight)), ("mel_head.bias", t(uv.mel_head.bias)),
          ("mel_embedding.weight", t(uv.mel_embedding.weight)), ("mel_pos.weight", t(uv.mel_pos_embedding.emb.weight))]
    model.load_weights(w, strict=True)
    mx.eval(model.parameters())
    model.dtype = dtype
    return model


def _penalised(logits, seen, rep_pen):
    return mx.where(seen, mx.where(logits < 0, logits * rep_pen, logits / rep_pen), logits)


def _topk_logits(logits, seen, rep_pen, temperature, top_k, top_p):
    """The sampling processors on the top-k candidates: [1, k] candidate ids and their final logits (-inf = dropped)."""
    logits = _penalised(logits, seen, rep_pen) / temperature
    k = min(top_k, logits.shape[-1])
    idx = mx.argpartition(-logits, k - 1, axis=-1)[..., :k]
    vals = mx.take_along_axis(logits, idx, axis=-1)
    order = mx.argsort(vals, axis=-1)  # ascending, as transformers' top-p
    idx = mx.take_along_axis(idx, order, axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    drop = mx.cumsum(mx.softmax(vals, axis=-1), axis=-1) <= (1 - top_p)
    drop = mx.concatenate([drop[..., :-1], mx.zeros_like(drop[..., -1:])], axis=-1)  # always keep the most likely token
    return idx, mx.where(drop, -mx.inf, vals)


def sampling_probs(logits, seen, rep_pen=10.0, temperature=0.8, top_k=30, top_p=0.8):
    """The distribution a token is drawn from, as probabilities [1, V] (for checks)."""
    idx, vals = _topk_logits(logits, seen, rep_pen, temperature, top_k, top_p)
    return mx.put_along_axis(mx.zeros_like(logits), idx, mx.softmax(vals, axis=-1), axis=-1)


_samplers = {}


def _choose(logits, seen, greedy, rep_pen, temperature, top_k, top_p, key):
    if greedy:
        return mx.argmax(_penalised(logits, seen, rep_pen), axis=-1)
    sig = (float(rep_pen), float(temperature), int(top_k), float(top_p))
    if sig not in _samplers:  # compiled once per sampling setting (the shapes are fixed: [1, V])
        def sample(lg, sn, ky, sig=sig):
            idx, vals = _topk_logits(lg, sn, *sig)
            pick = mx.random.categorical(vals, axis=-1, key=ky)
            return mx.take_along_axis(idx, pick[:, None], axis=-1)[:, 0]
        _samplers[sig] = mx.compile(sample)
    return _samplers[sig](logits, seen, key)


def generate(model, prefix_emb, *, start_token, stop_token, max_new_tokens, prefix_mask=None, prefix_ids=(1,), greedy=False,
             repetition_penalty=10.0, temperature=0.8, top_k=30, top_p=0.8, seed=0, forced=None, return_logits=False):
    """prefix_emb: numpy [1, s, dim] = the PyTorch cached_mel_emb; prefix_mask: its attention mask (1 = real, 0 = left
    padding; None = all real); prefix_ids: the (fake) ids of the prefix, for the repetition penalty.
    Returns the generated ids (the stop token included when produced); with return_logits also the float32 logits each
    token was chosen from. forced: ids to feed instead of choosing (teacher forcing, for comparisons with PyTorch)."""
    dt = model.dtype
    caches = [KVCache() for _ in model.blocks]
    n_codes = model.mel_head.weight.shape[0]
    seen = mx.zeros((1, n_codes), dtype=mx.bool_)
    seen[:, sorted(set(prefix_ids)) + [start_token]] = True
    x = mx.concatenate([mx.array(prefix_emb).astype(dt), model.embed(mx.array([start_token]), mx.array([0])).astype(dt)], axis=1)
    s = x.shape[1]
    valid = np.ones(s, dtype=bool) if prefix_mask is None else np.concatenate([np.asarray(prefix_mask).astype(bool).reshape(-1)[:s - 1], [True]])
    first = (np.tril(np.ones((s, s), dtype=bool)) & valid[None, :]) | np.eye(s, dtype=bool)
    padded, pad_cols = not valid.all(), mx.array(valid)
    key = mx.random.key(seed)
    logits = model(x, caches, mx.array(first)[None, None]).astype(mx.float32)
    out, logs, pending, done = [], [], [], False
    for i in range(min(max_new_tokens, len(forced)) if forced is not None else max_new_tokens):
        key, sub = mx.random.split(key)
        tok = mx.array([forced[i]]) if forced is not None else _choose(logits, seen, greedy, repetition_penalty, temperature, top_k, top_p, sub)
        if return_logits:
            logs.append(logits)
        dmask = mx.concatenate([pad_cols, mx.ones((i + 1,), dtype=mx.bool_)])[None, None, None] if padded else None
        nxt = model(model.embed(tok, mx.array([i + 2])).astype(dt), caches, dmask).astype(mx.float32)
        seen = mx.logical_or(seen, mx.arange(n_codes)[None] == tok[:, None])
        mx.async_eval(nxt, seen, tok)
        pending.append(tok)
        if len(pending) > READ_LAG:  # steps computed after the stop token are discarded: the output does not depend on the lag
            out.append(pending.pop(0).item())
            if out[-1] == stop_token:
                done = True
                break
        logits = nxt
    while not done and pending:
        out.append(pending.pop(0).item())
        done = out[-1] == stop_token
    if return_logits:
        return out, mx.concatenate(logs[:len(out)], axis=0)
    return out


REFILL_UNTIL = 1536  # no new sequence starts once the shared cache has this many columns (its memory: 24 layers x 2 x slots x 1280 x columns x 4 bytes)


def _start(model, prefix_emb, prefix_mask, start_token):
    """The first pass of generate() for one prefix, alone: (logits [1, V], its per-layer keys and values [1, h, s, d], which of its s positions are real)."""
    dt = model.dtype
    caches = [KVCache() for _ in model.blocks]
    x = mx.concatenate([mx.array(prefix_emb).astype(dt), model.embed(mx.array([start_token]), mx.array([0])).astype(dt)], axis=1)
    s = x.shape[1]
    valid = np.ones(s, dtype=bool) if prefix_mask is None else np.concatenate([np.asarray(prefix_mask).astype(bool).reshape(-1)[:s - 1], [True]])
    first = (np.tril(np.ones((s, s), dtype=bool)) & valid[None, :]) | np.eye(s, dtype=bool)
    logits = model(x, caches, mx.array(first)[None, None]).astype(mx.float32)
    return logits, [(c.k[:, :, :s], c.v[:, :, :s]) for c in caches], valid


def generate_many(model, prefixes, *, start_token, stop_token, max_new_tokens, prefix_masks=None, seeds=None, slots=8, prefix_ids=(1,),
                  repetition_penalty=10.0, temperature=0.8, top_k=30, top_p=0.8, on_done=None):
    """generate() for many prefixes [1, s, dim]; returns one list of ids per prefix (the stop token included when produced),
    the ids generate() gives each prefix alone (seeds: one per prefix, default 0).

    A step of the model costs about the same for eight sequences as for one (it reads every weight once), so up to `slots`
    sequences share each step. Every prefix has its first pass alone, exactly as in generate(); its keys and values are then
    copied into one cache shared by the slots, right before the column the next step writes, and the slot's mask hides
    every other column. When a sequence produces its stop token the next waiting prefix (the longest first, so that the
    short ones fill the end) takes over its slot the same way: the loop runs about total ids / slots steps, not the
    longest sequence of every batch. Sampling is per sequence, with the key stream generate() would use for its seed.
    on_done(k): called when the k-th sequence is complete."""
    n = len(prefixes)
    masks, seeds = prefix_masks or [None] * n, seeds or [0] * n
    n_codes = model.mel_head.weight.shape[0]
    seen0 = mx.zeros((1, n_codes), dtype=mx.bool_)
    seen0[:, sorted(set(prefix_ids)) + [start_token]] = True
    width = max(p.shape[1] for p in prefixes) + 1
    waiting = sorted(range(n), key=lambda k: -prefixes[k].shape[1])
    out, finished = [[] for _ in range(n)], 0
    keys = {}  # seed -> [the key of step 0, 1, ...]: generate()'s stream (key, sub = split(key) at every step)

    def sub(seed, step):
        ks = keys.setdefault(seed, [mx.random.key(seed)])  # [sub of step 0, sub of step 1, .., the key to go on from]
        while len(ks) < step + 2:
            key, s_ = mx.random.split(ks[-1])
            ks[-1:] = [s_, key]
        return ks[step]

    while waiting:  # one shared cache per round; a round stops taking new sequences at REFILL_UNTIL columns
        m = min(slots, len(waiting))
        owner, count, seens, rows = [None] * m, [0] * m, [seen0] * m, [None] * m
        firsts = []
        for b in range(m):
            owner[b] = waiting.pop(0)
            firsts.append(_start(model, prefixes[owner[b]], masks[owner[b]], start_token))
            rows[b] = firsts[b][0]
        caches = [KVCache() for _ in model.blocks]
        for li, c in enumerate(caches):  # the prefixes side by side, each right-aligned at column `width`
            pad = lambda a: mx.concatenate([mx.zeros((1, a.shape[1], width - a.shape[2], a.shape[3]), a.dtype), a], axis=2)
            c.k = mx.concatenate([pad(f[1][li][0]) for f in firsts], axis=0)
            c.v = mx.concatenate([pad(f[1][li][1]) for f in firsts], axis=0)
            c.offset = width
        valid = np.zeros((m, width + 512), dtype=bool)
        for b, f in enumerate(firsts):
            valid[b, width - len(f[2]):width] = f[2]
        pending = []
        base = mx.array(valid[:, :width])  # the mask as of the last time a sequence started; every column after it is real
        while any(o is not None for o in owner):  # steps queued for sequences that have ended are never read
            col = caches[0].offset
            if col >= valid.shape[1]:
                valid = np.concatenate([valid, np.zeros((m, 512), dtype=bool)], axis=1)
            toks = [_choose(rows[b], seens[b], False, repetition_penalty, temperature, top_k, top_p, sub(seeds[owner[b]], count[b]))
                    if owner[b] is not None else mx.array([stop_token]) for b in range(m)]
            tok = mx.concatenate(toks)
            valid[:, col] = True
            dmask = mx.concatenate([base, mx.ones((m, col + 1 - base.shape[1]), dtype=mx.bool_)], axis=1)[:, None, None]
            nxt = model(model.embed(tok, mx.array([c + 2 for c in count])).astype(model.dtype), caches, dmask).astype(mx.float32)
            seens = [mx.logical_or(seens[b], mx.arange(n_codes)[None] == toks[b][:, None]) if owner[b] is not None else seens[b] for b in range(m)]
            mx.async_eval(nxt, tok, *seens)
            pending.append((tok, list(owner)))
            count = [c + 1 if owner[b] is not None else c for b, c in enumerate(count)]
            rows = [nxt[b:b + 1] for b in range(m)]
            if len(pending) <= READ_LAG:
                continue
            toks_read, owners = pending.pop(0)  # read READ_LAG steps late, so the GPU always has the next steps queued
            for b, (t, o) in enumerate(zip(toks_read.tolist(), owners)):
                if o is None or o != owner[b]:
                    continue  # an empty slot, or a step the slot ran after its sequence had ended
                out[o].append(t)
                if t != stop_token and len(out[o]) < max_new_tokens:
                    continue
                finished += 1
                if on_done:
                    on_done(finished)
                owner[b] = None
                if waiting and caches[0].offset < REFILL_UNTIL:  # the next prefix takes the slot: its first pass alone, then into the cache
                    k = waiting.pop(0)
                    logits, kv, v = _start(model, prefixes[k], masks[k], start_token)
                    off, s = caches[0].offset, len(v)
                    for c, (ck, cv) in zip(caches, kv):
                        c.k[b:b + 1, :, off - s:off] = ck
                        c.v[b:b + 1, :, off - s:off] = cv
                    valid[b, :] = False
                    valid[b, off - s:off] = v
                    base = mx.array(valid[:, :off])
                    owner[b], count[b], seens[b], rows[b] = k, 0, seen0, logits
        mx.clear_cache()
    return out
