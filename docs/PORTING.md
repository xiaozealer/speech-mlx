# Porting a PyTorch model to MLX

How every model in this repo was ported, and the tools in `speech_mlx.port` that make the same steps quick for another
model. The goal each time: the same outputs as the PyTorch original on the same inputs, and no PyTorch at run time.

## 1. Read the official forward, not a paper

Port what the released code does, line by line: the layer order, where norms sit (pre or post), epsilon values, padding
rules, the exact activation (exact or tanh GELU), dtype tricks (a float64 cumsum, a float32 time grid), and everything
the inference script does around the network (feature extraction, chunking, sampling, post-processing). Most bugs in a
port are in this surrounding code, not in the matrix multiplies.

## 2. Build the MLX network

For a model made of standard layers, let `auto.convert` do it:

```python
from speech_mlx.port import auto
mlx_model = auto.convert(torch_model.eval())     # weights copied; channels-last inputs
```

It handles Linear, Conv1d/2d (stride, padding, dilation, groups), ConvTranspose1d/2d, Embedding, LayerNorm, RMSNorm,
GroupNorm, BatchNorm (running statistics), weight norm (both forms), Dropout/Identity, common activations, and
Sequential/ModuleList/ModuleDict of those. A module with its own `forward()` raises `UnsupportedModule` naming it.

For those, write the MLX module by hand with the same attribute names as the PyTorch one, and copy the weights by name:

```python
import mlx.nn as nn
from speech_mlx.port import weights

class BlockMLX(nn.Module):              # mirrors torch Block: same attribute names
    def __init__(self):
        super().__init__()
        self.norm, self.up, self.down = nn.LayerNorm(512), nn.Linear(512, 2048), nn.Linear(2048, 512)
    def __call__(self, x):
        return x + self.down(nn.gelu(self.up(self.norm(x))))

m = BlockMLX()
weights.load_torch_weights(m, torch_block)   # layouts converted; raises if names or shapes do not line up
```

Or register a converter so `auto.convert` handles your class everywhere it appears:

```python
@auto.register("Block")
def _(m, convert):
    out = BlockMLX(); weights.load_torch_weights(out, m); return out
```

Layouts: MLX convolutions are channels-last ([N, L, C], weights [out, k, in/groups]); PyTorch's are channels-first.
`weights.conv_weight` converts, `weights.effective_weight` folds weight norm.

## 3. Save without the code that built it

`speech_mlx.store.save(tree, folder, name)` writes any tree of MLX arrays, numbers, lists, dicts and speech_mlx objects as
safetensors + a JSON shape; `load()` rebuilds it with no constructor and no PyTorch. Plain `mlx.nn.Module`s can use
MLX's own `save_weights` / `load_weights` instead.

## 4. Prove it matches, from the inside out

```python
from speech_mlx.port import parity
r = parity.layerwise(torch_model, mlx_model, [x], mlx_inputs=[x_channels_last])
r["first_divergence"]     # the first layer whose output differs beyond rel_tol, or None
parity.compare(ref, out)  # max_abs, rel, dB below the signal, cosine
```

Then check the whole pipeline (features in, text or audio out) against the original on real inputs, and run the MLX side
in its own process with `parity.no_torch(code)` to prove nothing pulls PyTorch in. What "matches" means here:
identical tokens or text; embeddings at cosine 0.99999 or better; audio 70 dB or more below the signal. Where outputs
are sampled, compare with the same noise or greedy decoding; sampled takes are judged by ear.

## Things that cost time before (check these first)

- **PyTorch on the Apple GPU can be wrong.** PyTorch 2.8's `layer_norm` on MPS was off by up to 0.07 on low-variance
  input (fixed by PyTorch 2.15). A port checked against PyTorch on MPS can look broken when the reference is.
  `parity.devices(model, [x])` compares PyTorch on the CPU and on MPS layer by layer; under 2.8 it names the LayerNorm.
- **Random preprocessing.** FunASR's filterbank adds dither, so FunASR does not repeat itself; compare with dither off.
- **Resampling.** Different resamplers (soxr, torchaudio, librosa) give slightly different audio: CAM++ moved from
  cosine 0.99999999999 to 0.9975 on a 32 kHz clip. Resample once and feed both sides the same 16 kHz audio.
- **float64 steps.** Some code sums in float64 (Paraformer's CIF cumsum); do the same in numpy.
- **Hidden renumbering.** One diarizer turned "unassigned" (-2) into a speaker via `np.unique`; read post-processing
  code as carefully as the network.
- **Compile per shape.** `mx.compile` specialises on input shape; with a new length every call (speech), compiling costs
  more than it saves. Measure both on real inputs.
- **Memory on MPS.** PyTorch's MPS allocator keeps freed buffers, and its high watermark counts MLX's buffers too when
  both run in one process; cap MLX's cache (`mx.set_cache_limit`) and free PyTorch modules you replaced.
