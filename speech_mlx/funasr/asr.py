"""FunASR's Paraformer-zh speech recognition and CT-Punc punctuation in MLX and numpy: no PyTorch, no FunASR.

Paraformer: 16 kHz audio -> Kaldi filterbanks (hamming window, 80 bins, on int16-scaled samples) -> low frame rate
(7 frames every 6) -> mean/variance normalisation (am.mvn) -> SAN-M encoder (MLX) -> CIF predictor (MLX network, the
integrate-and-fire in numpy exactly as FunASR's cif_v1, with its tail threshold) -> SAN-M decoder (MLX) -> greedy
tokens -> FunASR's own sentence_postprocess. One utterance at a time; for long recordings cut them first (FunASR uses
its fsmn-vad), as the model was trained on utterances.

CT-Punc: text -> FunASR's word split -> mini-sentences of 20 words, carried over at the last sentence end as FunASR does
-> embedding, SAN-M encoder (MLX), linear -> one of <unk> _ ， 。 ？ 、 after each word -> FunASR's text assembly.

Converted from the released models by speech_mlx.funasr.convert. Checked against FunASR in docs/PARITY.md.
"""
import json
import logging
import os

import mlx.core as mx
import numpy as np

from speech_mlx import features, store
from speech_mlx.funasr import text_utils
from speech_mlx.hub import local_path

_log = logging.getLogger(__name__)
LONG_INPUT_S = 60  # Paraformer is an utterance model: beyond this, cut the audio first (attention memory grows with length squared)


def load_audio(audio, sr=16000):
    """A path (any format soundfile reads; resampled when needed) or a float array already at `sr` -> float32 mono."""
    if isinstance(audio, (str, os.PathLike)):
        import soundfile as sf

        y, file_sr = sf.read(str(audio), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            import soxr

            y = soxr.resample(y, file_sr, sr)
        return y.astype(np.float32)
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:  # [channels, n] or [n, channels]: mix down
        y = y.mean(axis=0 if y.shape[0] <= y.shape[1] else 1)
    if y.ndim != 1:
        raise ValueError(f"audio must be a path or a 1-D (mono) or 2-D array, got shape {y.shape}")
    return y


def cif(hidden, alphas, threshold):
    """FunASR's cif_v1 for one utterance (numpy): hidden [T, d], alphas [T] -> acoustic embeddings [round(sum), d]."""
    prefix = np.cumsum(alphas.astype(np.float64)).astype(np.float32)
    floor = np.floor(prefix)
    shifted = np.floor(np.roll(prefix, 1))
    shifted[0] = 0
    fire = (floor - shifted) > 0
    fires = fire.astype(np.float32) + prefix - floor
    max_len = int(np.round(alphas.sum()))
    out = np.zeros((max_len, hidden.shape[1]), np.float32)
    if not fire.any():
        return out
    frames = np.cumsum(alphas[:, None] * hidden, axis=0, dtype=np.float32)[fire]
    shift_frames = np.roll(frames, 1, axis=0)
    shift_frames[0] = 0
    remains = (fires - np.floor(fires))[fire]
    remain_frames = remains[:, None] * hidden[fire]
    shift_remain = np.roll(remain_frames, 1, axis=0)
    shift_remain[0] = 0
    frames = frames - shift_frames + shift_remain - remain_frames
    n = min(len(frames), max_len)
    out[:n] = frames[:n]
    return out


class Paraformer:
    def __init__(self, folder):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        nets = store.load(folder, "paraformer")
        self.net, self.predictor = nets["net"], nets["predictor"]
        self.cmvn = features.load_cmvn(os.path.join(folder, "am.mvn"))
        with open(os.path.join(folder, "tokens.json"), encoding="utf-8") as f:
            self.tokens = json.load(f)

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/paraformer-zh-mlx", revision=None):
        return cls(local_path(repo_or_path, revision))

    def features(self, wave):
        fe = self.cfg["frontend"]
        x = features.kaldi_fbank(wave * 32768.0, fs=fe["fs"], num_mel_bins=fe["n_mels"], frame_length=min(fe["frame_length"], len(wave) / fe["fs"] * 1000),
                                 frame_shift=fe["frame_shift"], window_type=fe["window"])
        return features.apply_cmvn(features.apply_lfr(x, fe["lfr_m"], fe["lfr_n"]), self.cmvn)

    def token_ids(self, audio):
        """Audio -> the recognised token ids (sos, eos and blank removed)."""
        wave = load_audio(audio, self.cfg["frontend"]["fs"])
        if len(wave) > LONG_INPUT_S * self.cfg["frontend"]["fs"]:
            _log.warning("Paraformer: %.0f s of audio in one utterance; cut long recordings first (e.g. with a VAD)", len(wave) / self.cfg["frontend"]["fs"])
        feats = self.features(wave)
        if len(feats) == 0:
            return []
        enc = self.net.encode(feats[None], np.array([len(feats)]))[0]
        p = self.predictor
        alphas = p.alphas(enc)
        if p.tail > 0:  # FunASR's tail_process_fn: one extra frame of weight tail_threshold after the end
            alphas = np.concatenate([alphas, np.array([p.tail], np.float32)])
            enc = np.concatenate([enc, np.zeros((1, enc.shape[1]), np.float32)])
        n_tokens = int(np.floor(alphas.sum()))
        embeds = cif(enc, alphas, p.threshold)[:n_tokens]
        if n_tokens < 1:
            return []
        logits = self.net.decode(enc[None], np.array([len(enc)]), embeds[None], np.array([n_tokens]))[0]
        drop = {self.cfg["sos"], self.cfg["eos"], self.cfg["blank"]}
        return [int(t) for t in logits.argmax(-1) if int(t) not in drop]

    def transcribe(self, audio):
        """Audio (path or 16 kHz float array) -> text, as FunASR's AutoModel(model="paraformer-zh").generate gives it."""
        ids = self.token_ids(audio)
        if not ids:
            return ""
        return text_utils.sentence_postprocess([self.tokens[i] for i in ids])[0]


class CTPunc:
    def __init__(self, folder):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        nets = store.load(folder, "ct_punc")
        self.embed, self.encoder, self.out = nets["embed"], nets["encoder"], nets["out"]
        with open(os.path.join(folder, "tokens.json"), encoding="utf-8") as f:
            tokens = json.load(f)
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.unk = self.ids[self.cfg["unk"]]
        self.punc_list, self.end = self.cfg["punc_list"], self.cfg["sentence_end_id"]

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/ct-punc-mlx", revision=None):
        return cls(local_path(repo_or_path, revision))

    def _scores(self, ids):
        x = mx.take(self.embed, mx.array(np.asarray(ids, dtype=np.int32)), axis=0)[None]
        h = self.encoder(np.array(x), np.array([len(ids)]))
        y = mx.array(h) @ self.out[0] + self.out[1]
        return np.array(y)[0]

    def punctuate(self, text, split_size=20):
        """Text without punctuation -> the same text punctuated, as FunASR's AutoModel(model="ct-punc").generate."""
        if not text or not text.strip():
            return ""
        P = self.punc_list
        tokens = text_utils.split_words(text)
        tokens_int = [self.ids.get(t, self.unk) for t in tokens]
        mini = text_utils.split_to_mini_sentence(tokens, split_size)
        mini_id = text_utils.split_to_mini_sentence(tokens_int, split_size)
        cache, cache_id = [], np.array([], dtype=np.int32)
        out = ""
        for k in range(len(mini)):
            sent = cache + mini[k]
            sent_id = np.concatenate((cache_id, np.asarray(mini_id[k], dtype=np.int32)), axis=0)
            punc = self._scores(sent_id).argmax(-1).astype(np.int64)
            if k < len(mini) - 1:
                end, last_comma = -1, -1
                for i in range(len(punc) - 2, 1, -1):
                    if P[punc[i]] in ("。", "？"):
                        end = i
                        break
                    if last_comma < 0 and P[punc[i]] == "，":
                        last_comma = i
                if end < 0 and len(sent) > 200 and last_comma >= 0:
                    end = last_comma
                    punc[end] = self.end
                cache, cache_id = sent[end + 1:], sent_id[end + 1:]
                sent, punc = sent[:end + 1], punc[:end + 1]
            words = []
            for i in range(len(sent)):
                if (i == 0 or P[punc[i - 1]] in ("。", "？")) and len(sent[i][0].encode()) == 1:
                    sent[i] = sent[i].capitalize()
                if i == 0 and len(sent[i][0].encode()) == 1:
                    sent[i] = " " + sent[i]
                if i > 0 and len(sent[i][0].encode()) == 1 and len(sent[i - 1][0].encode()) == 1:
                    sent[i] = " " + sent[i]
                words.append(sent[i])
                if P[punc[i]] != "_":
                    mark = P[punc[i]]
                    if len(sent[i][0].encode()) == 1:
                        mark = {"，": ",", "。": ".", "？": "?"}.get(mark, mark)
                    words.append(mark)
            out += "".join(words)
        if out and out[-1] in ("，", "、"):
            out = out[:-1] + "。"
        elif out and out[-1] == ",":
            out = out[:-1] + "."
        elif out and out[-1] not in ("。", "？") and len(out[-1].encode()) != 1:
            out = out + "。"
        elif out and out[-1] not in (".", "?") and len(out[-1].encode()) == 1:
            out = out + "."
        return out
