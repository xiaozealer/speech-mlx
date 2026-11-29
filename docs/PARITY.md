# Parity with the PyTorch originals

Every port was checked against its PyTorch original on the same inputs, on an M3 Max (48 GB), MLX 0.32.4. "dB below
the signal": 10·log10(signal energy / difference energy). Checks marked (voicestudio) were run in the audiobook-voice-studio
project, where these ports were written; the code here produces byte-identical output to that code (checked for IndexTTS
2.5, 2.0 and dots.tts.edit on one line/edit each).

| Model | What was compared | Result |
|---|---|---|
| IndexTTS 2.5 / 2.0 | GPT logits; greedy decoding (voicestudio) | logits within 2.5e-5; tokens identical on 3 lines (308/308, 496/496, 271/271) |
| IndexTTS 2.5 / 2.0 | each network on captured inputs (voicestudio) | decoder mel within 1.3e-4; vocoder 72-90 dB below; codec, emotion, speaker conditioning, CAM++, w2v-BERT within 1e-4 of values ~1 |
| IndexTTS 2.5 / 2.0 | whole line vs the official PyTorch worker, same clips, seed 0 (voicestudio) | clip features and speech codes identical; waveform 78-87 dB below with the same decoder noise |
| dots.tts.edit | an edit with the same noise, float32 (voicestudio) | matches the PyTorch release |
| Paraformer-zh | one 9 s bank clip, FunASR AutoModel, fbank dither off | identical text; encoder within 8e-6, decoder logits within 3.2e-5, argmax identical on 954/954 tokens (voicestudio) |
| CT-Punc | 40 sentences of an episode transcript, punctuation removed | identical punctuated text |
| CAM++ (FunASR) | one 16 kHz clip | cosine 0.99999999999, max diff 1.2e-5 |
| emotion2vec+ large | one 16 kHz clip | scores within 5.5e-7, same top label |
| BS-RoFormer ep317 | 20 s of a stereo episode, audio-separator demix, overlap 4 | vocals 98.8 dB below, same length |
| UTMOS22 strong | one 16 kHz clip | MOS within 8.1e-6 |
| features.kaldi_fbank | 9 s clip vs FunASR's copy of torchaudio's kaldi.fbank | hamming: max 6.5e-4 on values ~13 (after LFR + CMVN: 9.4e-5); povey: mean 1.2e-5 |

The MLX side of every check ran in its own process; none imported PyTorch.

Inputs at another sample rate are resampled with soxr, which is not torchaudio's resampler: on a 32 kHz clip CAM++
then gave cosine 0.9975 and emotion2vec+ scores within 1.4e-3 against FunASR (Paraformer's text was still identical).
Feed 16 kHz audio for exact agreement.

FunASR's own frontend adds random dither to the filterbank input, so FunASR does not repeat itself run to run; the MLX
pipeline uses no dither. With dither on, MLX and PyTorch differ like two PyTorch runs (on a 5-minute episode: 2 of 953
characters, where PyTorch CPU vs GPU differ by 6).

## Speed (voicestudio, M3 Max)

| Model | PyTorch (MPS) | MLX |
|---|---|---|
| IndexTTS 2.5, 20 lines | 1.18x real time | 2.39x |
| IndexTTS 2.5, 17 lines with a delivery clip | 1.00x | 2.12x |
| IndexTTS 2.0, 17 lines with a delivery clip | 0.70x | 1.41x |
| BS-RoFormer, 20 turns | 2.82x real time | 3.86x |
| Paraformer + CT-Punc, per bank clip | 0.102 s | 0.080 s |
| CAM++, 5 min of speech | 7.2 s | 3.5 s |
| emotion2vec+, 726 clips | 25.0 s | 22.1 s |
| UTMOS22, 726 clips | 26 s | 34 s (the BiLSTM's 400 small steps per clip; PyTorch runs it as one call) |
