# Fish Audio Drama 3 in MLX: what we measured

Measurements on our 4-bit MLX weights ([zealerx/drama-3-mlx-4bit](https://huggingface.co/zealerx/drama-3-mlx-4bit),
run with mlx-audio 0.6.5 `fish_drama3`) on an M3 Max, 2026-11-29/30. Built with Fish Audio.

## Speed and memory

24 GB loaded, 28.8 GB at its peak, about 1.85× real time after the first line. On a rented NVIDIA GPU, the full model
as released (FP8 experts, bf16) measured the same as the 4-bit version on words, pace and pitch, over 32 lines and two
takes each.

## Directions

Directions are free text in the line itself, as in the technical report's Appendix C: a style prefix `[words] line`,
point tags `[sighs]` and scoped tags `<whisper>...</whisper>`. We measured the style prefix on an English and a Chinese
line, with two seeds, against the same line with no direction:

| Direction | English line | Chinese line, Chinese words | Chinese line, English words |
|---|---|---|---|
| very slow | ×1.15–1.23 length | ×1.08–1.21 | ×1.01–1.08 |
| very fast | ×0.93–1.01 | ×0.86–0.99 | ×0.89–1.02 |
| whispering | −16 to −18 dB, almost no voiced frames | −7 to −12 dB | −9 to −15 dB |
| shouting, very loud | +6 to +8 dB | +11 to +12 dB | +8 to +9 dB |
| high pitch | +5 to +13 semitones | +2 to +7 st | +3 to +5 st |
| low pitch | −2 to −3 st | −2 st | −1 st |

So whisper, loud and high pitch are followed strongly; slow and low pitch moderately; "very fast" barely. Directions
written in Chinese work for a Chinese line about as well as English ones. Point tags at the start of a line (`[sighs]`,
`[laughs]`, `[gasps]`, `[hesitates]`, `[shushes]`, `[scoffs]`) all generated normally, in English and Chinese.

## Editing a recording

The model card's "editing as continuation" (`previous_takes`: the earlier take in context, then the new text) makes a
whole new take, so the words you did not change come out different too. The technical report also describes editing
by infilling (section 5.5, Figure 14), which keeps the rest of the recording as it was:

```
<|im_start|>system
fill in the missing part of the speech; the suffix follows <|fim_suffix|> and the prefix follows <|fim_prefix|><|im_end|>
<|im_start|>user
<|speaker:0|> {the whole new transcript} [audio tokens: N]
<|fim_suffix|>{audio after the window}<|fim_prefix|>{audio before the window}<|im_end|>
<|im_start|>assistant
<|voice|>
```

The model generates the window's audio until `<|im_end|>`, and the whole token sequence (before, new, after) is decoded
together. mlx-audio does not expose this; [scripts/drama3_infill.py](../scripts/drama3_infill.py) does it with the
model mlx-audio loads.

We compared it with dots.tts.edit ([zealerx/dots.tts.edit-mlx](https://huggingface.co/zealerx/dots.tts.edit-mlx)) on
seven edits (replace, insert and delete words, a sadder ending, a pause, a slower half-line, and a Chinese word swap):

| | dots.tts.edit | Drama 3 by infilling |
|---|---|---|
| Time per edit | 11–27 s | 0.4–2.2 s |
| Words right (Whisper, 7 edits) | 7 | 7 |
| Rest of the recording | re-synthesized by the model (once it changed an untouched word) | the recording's own tokens |
| A pause (`[pause]`) | 0.47 s of silence added | none |
| Emotion on a span, level 3 against a scoped tag (`<angry>...</angry>`) | louder and higher (angry +5 to +13 dB) | mostly slower, small changes in loudness and pitch |

By ear, word edits sounded very similar from the two, and dots.tts.edit was preferred for emotions. Infilling is the
fast choice for changing words; dots.tts.edit for pauses, emotion, pitch and rate. The voice comes only from the kept
audio, so an infill cannot change a whole line.
