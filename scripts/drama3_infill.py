"""Edit a recording with Fish Audio Drama 3 in MLX by infilling: the method of the Drama 3 technical report (section 5.5,
Figure 14), which mlx-audio's `fish_drama3` does not expose. Only the window is generated; the audio before and after
it is the recording's own codec tokens, decoded together with the new ones (nothing is pasted back).

  python scripts/drama3_infill.py --model zealerx/drama-3-mlx-4bit --source line.wav --start 2.72 --end 3.00 \
      --text "All day long they played, and in the morning they came to the Giant." --out edited.wav [--frames 6]

--start/--end: the window in seconds, from the first to the last word that changes (a deletion also covers the word
before it; an insertion is a window of zero length between two words). Word times can come from any aligner (Whisper
word timestamps, Paraformer character times). --text: the whole new transcript, which may carry Drama 3's direction
syntax over the window (`<sad>...</sad>`, `[sighs]`). --frames: the optional duration hint, the window's new length in
codec frames (about 21.5 per second): useful for word edits, best left out for edits that change the delivery.
The voice comes only from the kept audio, so leave some of the recording outside the window. Runs where mlx-audio
(0.6.5 or later) and the Drama 3 weights do: a Mac with 48 GB of memory or more.
"""
import argparse
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

SYSTEM = "fill in the missing part of the speech; the suffix follows <|fim_suffix|> and the prefix follows <|fim_prefix|>"


def infill(tts, source, start_s, end_s, text, frames=None, seed=0, max_frames=600, temperature=1.0, top_p=0.9):
    """Drama 3 model (mlx_audio load_model), a recording (path or mono samples at the model's rate), the window in seconds
    (end_s None: to the end), the new transcript -> (edited samples, the new frames' count)."""
    from mlx_audio.tts.models.fish_drama3.chunking import with_speaker_tag
    from mlx_audio.tts.models.fish_drama3.drama3 import _Voice

    fps = tts.sample_rate / tts.codec.frame_length
    codes = tts._encode_audio(tts._samples(source))  # [codebooks, T]
    T = codes.shape[1]
    a = max(0, min(T, round(start_s * fps)))
    b = T if end_s is None else max(a, min(T, round(end_s * fps)))
    hint = f" [audio tokens: {int(frames)}]" if frames else ""
    segments = [f"<|im_start|>system\n{SYSTEM}<|im_end|>\n", None, "<|im_start|>user\n", with_speaker_tag(text) + hint + "\n",
                "<|fim_suffix|>", codes[:, b:], "<|fim_prefix|>", codes[:, :a], "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"]
    width, rows, system_rows = 1 + tts.num_codebooks, [], 0
    for seg in segments:
        if seg is None:  # the system block ends here (its cache is reused across calls)
            system_rows = sum(len(r) for r in rows)
            continue
        if isinstance(seg, str):  # every string is tokenized on its own, as mlx-audio's build_frames does
            ids = tts.tokenizer.encode(seg).ids
            block = np.zeros((len(ids), width), dtype=np.int32)
            block[:, 0] = ids
        else:
            c = np.array(seg, dtype=np.int32)
            if c.shape[1] == 0:
                continue
            block = np.concatenate([c[:1] + tts.semantic_begin, c]).T
        rows.append(block)
    if not hasattr(tts, "_infill_voice"):
        tts._infill_voice = _Voice([])  # no reference block: the voice is in the kept audio
    mx.random.seed(seed)
    new = list(tts._frames(mx.array(np.concatenate(rows)), system_rows, tts._infill_voice, max_frames, temperature, None, top_p))
    whole = [codes[:, i] for i in range(a)] + new + [codes[:, i] for i in range(b, T)]
    tts.codec.reset_streaming_state()
    audio = np.array(tts._result(whole, 0, time.perf_counter(), False, True).audio)
    mx.clear_cache()
    return audio, len(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="zealerx/drama-3-mlx-4bit", help="Hugging Face repo or local folder of the MLX weights")
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, default=None, help="default: the end of the recording")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from mlx_audio.tts.utils import load_model

    tts = load_model(args.model)
    t0 = time.time()
    audio, n = infill(tts, args.source, args.start, args.end, args.text, args.frames, args.seed)
    sf.write(args.out, audio, tts.sample_rate)
    print(f"{args.out}: {n} new frames, {len(audio) / tts.sample_rate:.2f} s, in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
