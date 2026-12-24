"""Dtype and mixed-precision tests on a tiny random encoder.

CUDA and MPS tests are skipped where the device is absent; a skip means NOT
validated on that backend.
"""

import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("torch is not installed")

from src.finetune.pooling import masked_mean_pool, weighted_user_pool
from test_model import batch_of, tiny_model

HAS_CUDA = torch.cuda.is_available()
HAS_MPS = torch.backends.mps.is_available()


class PrecisionTests(unittest.TestCase):
    def run_step(self, model, batch, autocast_dtype=None):
        """Forward and backward; checks the head input dtype and returns the output."""
        device = batch.input_ids.device.type
        seen = []
        handle = model.head.register_forward_pre_hook(lambda module, args: seen.append(args[0].dtype))
        try:
            model.train()
            model.zero_grad()
            with torch.autocast(device, dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None):
                output = model(**batch.model_inputs())
            output.float().pow(2).mean().backward()
        finally:
            handle.remove()
        self.assertEqual(seen, [model.head.linear.weight.dtype])
        self.assertEqual(tuple(output.shape), (batch.num_users, 5))
        self.assertTrue(bool(torch.isfinite(output).all()))
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertTrue(bool(torch.isfinite(p.grad).all()), name)
                self.assertEqual(p.grad.dtype, p.dtype, name)
        return output

    def check_autocast(self, device, dtype):
        model, batch = tiny_model("partial", 2, dropout=0.0).to(device), batch_of(0, 1, 2).to(device)
        model.eval()
        with torch.no_grad():
            reference = model(**batch.model_inputs())
            with torch.autocast(device, dtype=dtype):
                mixed = model(**batch.model_inputs())
        torch.testing.assert_close(mixed.float(), reference, rtol=0, atol=5e-2)
        self.run_step(model, batch, dtype)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    def check_converted(self, device, dtype):
        for mode, k in (("frozen", None), ("partial", 2)):
            with self.subTest(mode=mode):
                model = tiny_model(mode, k).to(device=device, dtype=dtype)
                output = self.run_step(model, batch_of(0, 1, 2).to(device))
                self.assertEqual(output.dtype, dtype)

    def test_float32_forward_backward(self):
        output = self.run_step(tiny_model("partial", 2), batch_of(0, 1, 2))
        self.assertEqual(output.dtype, torch.float32)

    def test_low_precision_pooling_accumulates_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                hidden = torch.full((2, 3000, 4), 1.0, dtype=dtype)
                chunks = masked_mean_pool(hidden, torch.ones(2, 3000, dtype=torch.long))
                users = weighted_user_pool(chunks.to(dtype), torch.tensor([0, 0]), torch.tensor([3000, 3000]), 1)
                for result in (chunks, users):
                    self.assertEqual(result.dtype, torch.float32)
                    self.assertTrue(torch.equal(result, torch.ones_like(result)))

    def test_cpu_autocast_bfloat16(self):
        self.check_autocast("cpu", torch.bfloat16)

    def test_cpu_autocast_float16(self):
        self.check_autocast("cpu", torch.float16)

    def test_cpu_converted_float16(self):
        self.check_converted("cpu", torch.float16)

    def test_cpu_converted_bfloat16(self):
        self.check_converted("cpu", torch.bfloat16)

    @unittest.skipUnless(HAS_MPS, "MPS is not available")
    def test_mps_autocast_float16(self):
        self.check_autocast("mps", torch.float16)

    @unittest.skipUnless(HAS_MPS, "MPS is not available")
    def test_mps_converted_float16(self):
        self.check_converted("mps", torch.float16)

    def check_lora(self, device, dtype=None):
        """F2 forward and backward; adapters and head stay float32 master weights."""
        model, batch = tiny_model("lora", dropout=0.0).to(device), batch_of(0, 1, 2).to(device)
        self.run_step(model, batch, dtype)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    def test_cpu_lora_float32_and_autocast(self):
        for dtype in (None, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.check_lora("cpu", dtype)

    @unittest.skipUnless(HAS_MPS, "MPS is not available")
    def test_mps_lora_float32(self):
        self.check_lora("mps")

    @unittest.skipUnless(HAS_CUDA, "CUDA is not available")
    def test_cuda_lora_autocast_float16(self):
        self.check_lora("cuda", torch.float16)

    @unittest.skipUnless(HAS_CUDA, "CUDA is not available")
    def test_cuda_autocast_float16(self):
        self.check_autocast("cuda", torch.float16)


if __name__ == "__main__":
    unittest.main()
