"""Parity of speech_mlx.utmos and speech_mlx.bs_roformer against the PyTorch originals, one sample each.
  utmos:       python check_utmos_sep.py utmos <weights dir> <16 kHz clip>          (needs torch)
  bs_roformer: python check_utmos_sep.py sep <weights dir> <audio file> <model dir>  (needs audio-separator + torch)"""
import json
import subprocess
import sys

import numpy as np

kind, W = sys.argv[1], sys.argv[2]


def mlx_side(code):
    res = subprocess.run([sys.executable, "-c", code + "\nimport sys; print('TORCH', 'torch' in sys.modules)"], capture_output=True, text=True)
    if res.returncode:
        sys.exit(res.stderr[-3000:])
    return res.stdout


if kind == "utmos":
    clip = sys.argv[3]
    out = mlx_side(f"from speech_mlx.utmos import UTMOS\nprint('SCORE', UTMOS.from_pretrained('{W}/utmos').score('{clip}'))")
    mlx = float([ln for ln in out.splitlines() if ln.startswith("SCORE")][0].split()[1])
    import soundfile as sf
    import torch
    y, sr = sf.read(clip, dtype="float32")
    m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    with torch.inference_mode():
        ref = float(m(torch.from_numpy(y)[None], sr))
    print(json.dumps({"torch_imported_by_mlx_side": "TORCH True" in out, "mlx": mlx, "torch": ref, "abs_diff": abs(mlx - ref)}))
else:
    audio, model_dir = sys.argv[3], sys.argv[4]
    import librosa
    mix, _ = librosa.load(audio, sr=44100, mono=False)
    mix = np.asarray(mix if mix.ndim == 2 else np.stack([mix, mix]), dtype=np.float32)[:, : 44100 * 20]
    np.save("/tmp/smx_mix.npy", mix)
    out = mlx_side(f"import numpy as np\nfrom speech_mlx.bs_roformer import BSRoformer\nm = BSRoformer.from_pretrained('{W}/bs_roformer')\n"
                   f"np.save('/tmp/smx_vocals_mlx.npy', m.separate(np.load('/tmp/smx_mix.npy'), overlap=4))")
    a = np.load("/tmp/smx_vocals_mlx.npy")
    from audio_separator.separator import Separator
    sep = Separator(model_file_dir=model_dir, output_dir="/tmp", output_format="WAV", log_level=40,
                    mdxc_params={"segment_size": 256, "overlap": 4, "batch_size": 1, "override_model_segment_size": False, "pitch_shift": 0})
    sep.load_model("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    r = sep.model_instance.demix(mix)
    b = np.asarray(r["Vocals"] if isinstance(r, dict) else r, dtype=np.float32)
    b = b[0] if b.ndim == 3 else b
    db = 10 * np.log10(np.sum(b ** 2) / max(np.sum((a - b) ** 2), 1e-20))
    print(json.dumps({"torch_imported_by_mlx_side": "TORCH True" in out, "shape_mlx": list(a.shape), "shape_torch": list(b.shape),
                      "difference_db_below_signal": round(float(db), 1), "max_abs_diff": float(np.abs(a - b).max())}))
