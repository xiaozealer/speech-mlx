"""speech_mlx.port against real PyTorch layers (skipped when PyTorch is not installed)."""
import importlib.util
import unittest

import numpy as np

HAVE_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class Port(unittest.TestCase):
    def setUp(self):
        import torch

        torch.manual_seed(0)
        self.rng = np.random.default_rng(0)

    def run_both(self, tm, x, channels_last=True):
        import torch

        from speech_mlx.port import auto, parity

        mm = auto.convert(tm.eval())
        with torch.no_grad():
            ref = tm(torch.from_numpy(x)).numpy()
        xm = np.moveaxis(x, 1, -1) if channels_last and x.ndim >= 3 else x
        import mlx.core as mx

        out = np.array(mm(mx.array(xm)))
        return parity.compare(ref, out)

    def test_conv_norm_activation_stack(self):
        import torch.nn as tnn

        bn = tnn.BatchNorm1d(8)
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
        tm = tnn.Sequential(tnn.Conv1d(4, 8, 3, padding=1), bn, tnn.GELU(), tnn.Conv1d(8, 8, 5, stride=2, padding=2, groups=2, dilation=1),
                            tnn.GroupNorm(2, 8), tnn.SiLU(), tnn.Conv1d(8, 6, 3, dilation=2), tnn.LeakyReLU(0.1))
        c = self.run_both(tm, self.rng.standard_normal((2, 4, 50)).astype(np.float32))
        self.assertLess(c["rel"], 1e-5)

    def test_mlp_with_layernorm(self):
        import torch.nn as tnn

        tm = tnn.Sequential(tnn.Linear(16, 32), tnn.LayerNorm(32), tnn.ReLU(), tnn.Dropout(0.3), tnn.Linear(32, 8), tnn.Tanh())
        c = self.run_both(tm, self.rng.standard_normal((3, 7, 16)).astype(np.float32), channels_last=False)
        self.assertLess(c["rel"], 1e-5)

    def test_transposed_conv_and_conv2d(self):
        import torch.nn as tnn

        c = self.run_both(tnn.ConvTranspose1d(4, 6, 4, stride=2, padding=1), self.rng.standard_normal((2, 4, 20)).astype(np.float32))
        self.assertLess(c["rel"], 1e-5)
        c = self.run_both(tnn.Sequential(tnn.Conv2d(3, 5, 3, padding=1, stride=2), tnn.ReLU()), self.rng.standard_normal((2, 3, 12, 10)).astype(np.float32))
        self.assertLess(c["rel"], 1e-5)

    def test_weight_norm_is_folded(self):
        import torch.nn as tnn
        from torch.nn.utils import parametrizations, weight_norm

        old = weight_norm(tnn.Conv1d(4, 6, 3, padding=1))
        new = parametrizations.weight_norm(tnn.Conv1d(4, 6, 3, padding=1))
        x = self.rng.standard_normal((1, 4, 30)).astype(np.float32)
        for m in (old, new):
            self.assertLess(self.run_both(m, x)["rel"], 1e-5)

    def test_hand_written_port_filled_by_name(self):
        import mlx.core as mx
        import mlx.nn as nn
        import torch
        import torch.nn as tnn

        from speech_mlx.port import parity, weights

        class Block(tnn.Module):  # a custom forward: residual MLP with a gate
            def __init__(self):
                super().__init__()
                self.norm, self.up, self.gate, self.down = tnn.LayerNorm(16), tnn.Linear(16, 32), tnn.Linear(16, 32), tnn.Linear(32, 16)

            def forward(self, x):
                h = self.norm(x)
                return x + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))

        class BlockMLX(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm, self.up, self.gate, self.down = nn.LayerNorm(16), nn.Linear(16, 32), nn.Linear(16, 32), nn.Linear(32, 16)

            def __call__(self, x):
                h = self.norm(x)
                return x + self.down(nn.silu(self.gate(h)) * self.up(h))

        tm, mm = Block().eval(), BlockMLX()
        self.assertEqual(weights.load_torch_weights(mm, tm), [])
        x = self.rng.standard_normal((2, 5, 16)).astype(np.float32)
        with torch.no_grad():
            ref = tm(torch.from_numpy(x)).numpy()
        self.assertLess(parity.compare(ref, mm(mx.array(x)))["rel"], 1e-5)
        with self.assertRaises(ValueError):  # a shape that does not line up is refused
            weights.load_torch_weights(nn.Linear(3, 3), tnn.Linear(4, 4))

    def test_custom_module_is_refused_by_name(self):
        import torch.nn as tnn

        from speech_mlx.port import auto

        class Odd(tnn.Module):
            def forward(self, x):
                return x * 2

        with self.assertRaises(auto.UnsupportedModule) as cm:
            auto.convert(tnn.Sequential(tnn.Linear(2, 2), Odd()))
        self.assertIn("1", str(cm.exception))

    def test_layerwise_finds_the_broken_layer(self):
        import mlx.core as mx
        import torch.nn as tnn

        from speech_mlx.port import auto, parity

        tm = tnn.Sequential(tnn.Linear(8, 16), tnn.ReLU(), tnn.Linear(16, 16), tnn.ReLU(), tnn.Linear(16, 4)).eval()
        mm = auto.convert(tm)
        x = [self.rng.standard_normal((3, 8)).astype(np.float32)]
        self.assertIsNone(parity.layerwise(tm, mm, x)["first_divergence"])
        mm.layers[2].weight = mm.layers[2].weight + 0.05 * mx.ones(mm.layers[2].weight.shape)
        self.assertEqual(parity.layerwise(tm, mm, x)["first_divergence"], "2")

    def test_no_torch(self):
        from speech_mlx.port import parity

        self.assertFalse(parity.no_torch("import numpy")[0])
        self.assertTrue(parity.no_torch("import torch")[0])


if __name__ == "__main__":
    unittest.main()
