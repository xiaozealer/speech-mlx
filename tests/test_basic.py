"""Tests that need no weights: storage round trip, features, CIF firing, STFT, FunASR's text helpers."""
import os
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from speech_mlx import features, store
from speech_mlx.bs_roformer import istft, stft
from speech_mlx.funasr import text_utils
from speech_mlx.funasr.asr import cif
from speech_mlx.funasr.paraformer import CIFPredictorMLX


class Store(unittest.TestCase):
    def test_round_trip_rebuilds_objects_and_arrays(self):
        p = CIFPredictorMLX.__new__(CIFPredictorMLX)
        rng = np.random.default_rng(0)
        p.left, p.right = 1, 1
        p.conv_w = mx.array(rng.standard_normal((8, 3, 8)).astype(np.float32))
        p.conv_b = mx.zeros((8,))
        p.out = (mx.array(rng.standard_normal((8, 1)).astype(np.float32)), mx.zeros((1,)))
        p.threshold, p.smooth, p.noise, p.tail, p.tail_mask = 1.0, 1.0, 0.0, 0.45, True
        tree = {"predictor": p, "table": np.arange(6, dtype=np.float32).reshape(2, 3), "names": ["a", "b"]}
        with tempfile.TemporaryDirectory() as d:
            store.save(tree, d, "t")
            back = store.load(d, "t")
        q = back["predictor"]
        self.assertIsInstance(q, CIFPredictorMLX)
        self.assertEqual((q.left, q.tail, back["names"]), (1, 0.45, ["a", "b"]))
        h = rng.standard_normal((20, 8)).astype(np.float32)
        np.testing.assert_allclose(q.alphas(h), p.alphas(h), atol=0)
        np.testing.assert_array_equal(back["table"], tree["table"])

    def test_foreign_classes_are_refused(self):
        class Outside:
            pass
        with tempfile.TemporaryDirectory() as d, self.assertRaises(TypeError):
            store.save({"x": Outside()}, d, "t")


class Features(unittest.TestCase):
    def test_lfr_matches_funasr(self):
        x = np.arange(11 * 2, dtype=np.float32).reshape(11, 2)
        # FunASR's apply_lfr on the same input (3 copies of the first frame in front, rows every 6 frames)
        expected = [[0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7], [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]
        np.testing.assert_array_equal(features.apply_lfr(x, 7, 6), expected)

    def test_lfr_pads_with_the_last_frame(self):
        x = np.arange(13 * 2, dtype=np.float32).reshape(13, 2)
        y = features.apply_lfr(x, 7, 6)
        self.assertEqual(y.shape, (3, 14))
        np.testing.assert_array_equal(y[2].reshape(7, 2)[-3:], np.repeat(x[-1:], 3, axis=0))

    def test_cmvn_file(self):
        text = "<Nnet>\n<AddShift> 2 2\n<LearnRateCoef> 0 [ -1 -2 ]\n<Rescale> 2 2\n<LearnRateCoef> 0 [ 0.5 2 ]\n</Nnet>\n"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "am.mvn")
            open(path, "w").write(text)
            cmvn = features.load_cmvn(path)
        np.testing.assert_array_equal(features.apply_cmvn(np.array([[3.0, 4.0]], np.float32), cmvn), [[1.0, 4.0]])

    def test_fbank_shape(self):
        y = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
        self.assertEqual(features.kaldi_fbank(y).shape, (98, 80))


class CIF(unittest.TestCase):
    def test_fires_once_per_unit_of_weight(self):
        hidden = np.eye(6, dtype=np.float32)
        alphas = np.array([0.5, 0.5, 0.25, 0.75, 0.6, 0.4], np.float32)
        out = cif(hidden, alphas, 1.0)
        self.assertEqual(out.shape, (3, 6))
        np.testing.assert_allclose(out[0], [0.5, 0.5, 0, 0, 0, 0], atol=1e-6)  # the first token integrates frames 0-1
        np.testing.assert_allclose(out.sum(1), [1.0, 1.0, 1.0], atol=1e-6)


class STFT(unittest.TestCase):
    def test_inverse_restores_the_signal(self):
        x = np.random.default_rng(0).standard_normal((2, 441 * 40)).astype(np.float32)
        X = stft(x, 2048, 441, 2048)
        y = istft(X, 2048, 441, 2048)
        n = y.shape[1]
        np.testing.assert_allclose(y, x[:, :n], atol=1e-4)


class Text(unittest.TestCase):
    def test_funasr_helpers(self):
        self.assertEqual(text_utils.sentence_postprocess(["你", "好", "hel@@", "lo", "world"])[0], "你好hello world")
        self.assertEqual(text_utils.split_to_mini_sentence(list("abcde"), 2), [["a", "b"], ["c", "d"], ["e"]])


if __name__ == "__main__":
    unittest.main()
