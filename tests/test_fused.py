"""Checks the fused kernels against PyTorch's own operations. Run with Irodori-TTS's Python:

    python -m unittest discover tests
"""

import importlib.util
import os
import tempfile
import unittest

import torch
from torch.nn import functional

from irodori_tts_rocm_fast import weights

GPU = torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


def error(got, want):
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


class Weights(unittest.TestCase):
    def test_reads_what_safetensors_wrote(self):
        from safetensors.torch import save_file

        # More than one part long, and a tensor that is no multiple of anything.
        stored = {"long": torch.randn(3, 2_000_001), "short": torch.randn(7), "whole": torch.arange(5), "one": torch.tensor(2.5)}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x.safetensors")
            save_file(stored, path)
            plain = weights.load(path, "cpu")
            half = weights.load(path, "cpu", torch.bfloat16)
        for name, tensor in stored.items():
            self.assertTrue(torch.equal(plain[name], tensor), name)
        self.assertTrue(torch.equal(half["long"], stored["long"].bfloat16()))
        self.assertEqual(half["whole"].dtype, torch.int64)


@unittest.skipUnless(GPU, "needs a GPU and triton")
class Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def random(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def test_attention(self):
        from irodori_tts_rocm_fast.attention import attend

        q, k, v = self.random(1, 20, 131, 64), self.random(1, 20, 333, 64), self.random(1, 20, 333, 64)
        want = functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
        self.assertLess(error(attend(q, k, v), want), 0.01)

    def test_swiglu(self):
        from irodori_tts_rocm_fast.attention import swiglu

        x, up, down = self.random(50, 64), self.random(2 * 300, 64), self.random(64, 300)
        a, b = functional.linear(x.float(), up.float()).chunk(2, 1)
        want = functional.linear(functional.silu(a) * b, down.float())
        self.assertLess(error(swiglu(x, up, down), want), 0.01)

    def test_decoder(self):
        from irodori_tts_rocm_fast.decoder import DistilledDecoder, OnDevice
        from irodori_tts_rocm_fast.kernels import speed_up

        plain = DistilledDecoder(64, 48000).requires_grad_(False)
        latent = torch.randn(2, 32, 37)
        want = plain(latent)
        fast = DistilledDecoder(64, 48000).requires_grad_(False)
        fast.load_state_dict(plain.state_dict())
        fast = OnDevice(speed_up(fast.to("cuda", torch.bfloat16)), torch.device("cuda"), torch.bfloat16)
        got = fast(latent)
        self.assertEqual(got.shape, want.shape)
        self.assertLess(error(got, want), 0.03)


if __name__ == "__main__":
    unittest.main()
