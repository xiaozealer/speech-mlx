"""Text -> token ids for IndexTTS 2.5 and 2.0, without PyTorch.

The text normaliser and 2.0's tokenizer are IndexTTS's own: front.py in this folder, copied from indextts/utils/front.py
(it needs only wetext and sentencepiece). 2.5's tokenizer is a tiktoken encoding whose special tokens convert.py wrote
down (tokenizer.json); the two steps infer_v2_5.py does itself are redone here: pronunciation hints `<字|读音>` become
special-token pairs, and a text longer than the model's text window is split at punctuation. An optional glossary.yaml
in the converted folder is loaded into the normaliser, as the official code does from its checkpoint folder.
"""
import base64
import json
import os
import re

HINT = re.compile(r"<([^|>\n]+)\|([^>\n]+)>")  # <text|pronunciation>
PROTECTED = re.compile(r"<\|SPECIAL_TOKEN_\d+\|>.*?<\|SPECIAL_TOKEN_\d+\|>")
AFTER_PUNCTUATION = re.compile(r"(?<=[，。！？、；：,\.!\?;:\n])")
KANA = re.compile(r"[぀-ゟ]+|[゠-ヿ]+")


def _normalizer(folder):
    from speech_mlx.indextts import front

    tn = front.TextNormalizer(enable_glossary=True)
    tn.load()
    glossary = os.path.join(str(folder), "glossary.yaml")
    if os.path.exists(glossary):
        tn.load_glossary_from_yaml(glossary)
    return tn


class Text25:
    """IndexTTS 2.5: text -> one list of token ids per segment (each ends with the stop token) and the language id."""

    def __init__(self, folder, capacity):
        import tiktoken

        with open(os.path.join(folder, "tokenizer.json"), encoding="utf-8") as f:
            info = json.load(f)
        with open(os.path.join(folder, info["vocab"])) as f:
            ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in f if line.strip())}
        self.enc = tiktoken.Encoding(name=info["vocab"], explicit_n_vocab=len(ranks) + len(info["specials"]), pat_str=info["pattern"],
                                     mergeable_ranks=ranks, special_tokens=info["specials"])
        self.languages = info["languages"]
        self.capacity = capacity  # rows of the text position table
        self.tn = _normalizer(folder)

    def ids(self, text):
        return self.enc.encode(text, allowed_special="all")

    @staticmethod
    def hints(text):
        """`<字|读音>` -> the pronunciation wrapped in special tokens (2 for Chinese text, 1 otherwise); kana is spoken as it is."""
        def one(m):
            word, say = m.group(1), m.group(2).upper()
            if KANA.fullmatch(say):
                return f" {say} "
            token = "SPECIAL_TOKEN_2" if re.search(r"[一-鿿]", word) else "SPECIAL_TOKEN_1"
            return f"<|{token}|>{say}<|{token}|>"
        return HINT.sub(one, text)

    def split(self, text, budget):
        """Pieces of `text` of at most `budget` tokens each, cut after punctuation where possible; hints are never cut."""
        if len(self.ids(text)) <= budget:
            return [text]
        chunks, pos = [], 0
        for m in list(PROTECTED.finditer(text)) + [None]:
            plain = text[pos:m.start()] if m else text[pos:]
            for part in AFTER_PUNCTUATION.split(plain):
                if not part:
                    continue
                if len(self.ids(part)) <= budget:
                    chunks.append(part)
                    continue
                current = ""
                for ch in part:  # no punctuation to cut at: cut between characters
                    if current and len(self.ids(current + ch)) > budget:
                        chunks.append(current)
                        current = ch
                    else:
                        current += ch
                if current:
                    chunks.append(current)
            if m:
                chunks.append(m.group(0))
                pos = m.end()
        out, current = [], ""
        for chunk in chunks:
            if current and len(self.ids(current + chunk)) > budget:
                out.append(current)
                current = chunk
            else:
                current += chunk
        if current:
            out.append(current)
        return out or [text]

    def normalize(self, text):
        text = self.tn.clean_pattern.sub(lambda m: self.tn.char_rep_map[m.group()], text)
        text = self.hints(self.tn.normalize(text).lower())
        return re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", text)

    def segments(self, text, lang="ZH", max_tokens=120):
        prefix = f"<|{lang.lower()}|> "
        budget = max(1, min(max_tokens, self.capacity - 2) - len(self.ids(prefix)))
        return [self.ids(prefix + seg) + [1] for seg in self.split(self.normalize(text), budget)], self.languages.get(lang.lower(), self.languages["common"])


class Text20:
    """IndexTTS 2.0: text -> one list of token ids per segment (IndexTTS's own sentencepiece tokenizer and splitting)."""

    def __init__(self, folder):
        from speech_mlx.indextts import front

        self.tok = front.TextTokenizer(os.path.join(folder, "bpe.model"), _normalizer(folder))

    def segments(self, text, max_tokens=120):
        pieces = self.tok.tokenize(text)
        return [self.tok.convert_tokens_to_ids(seg) for seg in self.tok.split_segments(pieces, max_tokens)]
