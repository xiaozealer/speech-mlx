"""FunASR's CAM++ speaker embedding (funasr/campplus, 3D-Speaker's CAM++ trained on CN-Celeb) without PyTorch: audio ->
Kaldi filterbanks (80 bins, Povey window, on the waveform as it is) minus their mean -> CAM++ (MLX) -> 192-dim
embedding, as FunASR's AutoModel(model="cam++") computes it. The network is speech_mlx.indextts.campplus.CAMPPlusMLX,
the same port IndexTTS's speaker conditioning uses."""
import numpy as np

from speech_mlx import features, store
from speech_mlx.hub import local_path


class CAMPPlus:
    def __init__(self, folder):
        self.net = store.load(folder, "campplus")

    @classmethod
    def from_pretrained(cls, repo_or_path="zealerx/campplus-mlx", revision=None):
        return cls(local_path(repo_or_path, revision))

    def fbank(self, wave):
        f = features.kaldi_fbank(np.asarray(wave, dtype=np.float32), num_mel_bins=80)
        return f - f.mean(axis=0, keepdims=True)

    def embedding(self, audio):
        """Audio (path or 16 kHz float array) -> [192] float32."""
        from speech_mlx.funasr.asr import load_audio

        return np.asarray(self.net(self.fbank(load_audio(audio, 16000))[None]))[0]

    def embeddings(self, windows):
        """A batch of mean-normalised fbank windows [B, T, 80] -> [B, 192] (several windows of one recording at once)."""
        return np.asarray(self.net(np.asarray(windows, dtype=np.float32)))

