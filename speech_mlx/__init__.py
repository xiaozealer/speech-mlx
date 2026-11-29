"""MLX ports of speech models, each checked against its PyTorch original (docs/PARITY.md). No PyTorch at run time.

  speech_mlx.indextts      IndexTTS 2.5 and 2.0 zero-shot TTS              IndexTTS.from_pretrained(...).speak(...)
  speech_mlx.dots_edit     dots.tts.edit speech editing                    EditModel.load(...)
  speech_mlx.funasr        Paraformer-zh ASR, CT-Punc, CAM++, emotion2vec+  Paraformer / CTPunc / CAMPPlus / Emotion2vec
  speech_mlx.bs_roformer   BS-RoFormer vocal separation                    BSRoformer.from_pretrained(...).separate(...)
  speech_mlx.utmos         UTMOS22 strong MOS prediction                   UTMOS.from_pretrained(...).score(...)
  speech_mlx.port          porting toolkit: auto-convert, weights by name, layer-by-layer parity (docs/PORTING.md)

Weights: the Hugging Face repos named in README.md (converted with each package's convert module).
"""
__version__ = "0.1.0"
