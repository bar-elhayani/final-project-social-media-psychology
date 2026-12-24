"""Loader tests with tiny synthetic checkpoints written to a temporary directory."""

import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import RobertaForMaskedLM
except ImportError:
    raise unittest.SkipTest("torch, transformers and safetensors are not installed")

from src.finetune.backbone import BackboneLoadError, build_pretrained_regressor, load_pretrained_encoder
from test_model import tiny_config

TINY = {"model_type": "roberta", "hidden_size": 32, "num_hidden_layers": 3, "pad_token_id": 1}


class BackboneTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        torch.manual_seed(7)
        self.source = RobertaForMaskedLM(tiny_config())
        self.source.save_pretrained(self.directory)
        self.weights = self.directory / "model.safetensors"

    def rewrite(self, change):
        state = load_file(self.weights)
        change(state)
        save_file(state, self.weights, metadata={"format": "pt"})

    def load(self):
        return load_pretrained_encoder(self.directory, expected_config=TINY)

    def build(self, mode, k=None, seed=5):
        return build_pretrained_regressor(
            self.directory, mode=mode, unfreeze_last_k=k, head_seed=seed, expected_config=TINY)[0]

    def test_loads_saved_weights_without_pooler_or_lm_head(self):
        encoder, report = self.load()
        self.assertIsNone(encoder.pooler)
        self.assertEqual((report.missing_keys, report.mismatched_keys), ((), ()))
        self.assertTrue(report.unexpected_keys)
        self.assertTrue(all(key.startswith("lm_head.") for key in report.unexpected_keys))
        saved = self.source.roberta.state_dict()
        for name, value in encoder.state_dict().items():
            self.assertTrue(torch.equal(value, saved[name]), name)
            self.assertEqual(value.dtype, torch.float32)

    def test_missing_encoder_weight_is_rejected(self):
        self.rewrite(lambda s: s.pop("roberta.encoder.layer.2.output.dense.weight"))
        with self.assertRaisesRegex(BackboneLoadError, "1 missing"):
            self.load()

    def test_shape_mismatch_is_rejected(self):
        self.rewrite(lambda s: s.update({"roberta.encoder.layer.0.output.dense.weight": torch.zeros(3, 3)}))
        with self.assertRaises(BackboneLoadError):
            self.load()

    def test_unexplained_unexpected_key_is_rejected(self):
        self.rewrite(lambda s: s.update({"roberta.encoder.layer.9.output.dense.weight": torch.zeros(2)}))
        with self.assertRaisesRegex(BackboneLoadError, "1 unexplained"):
            self.load()

    def test_incompatible_configuration_is_rejected(self):
        with self.assertRaisesRegex(BackboneLoadError, "hidden_size"):
            load_pretrained_encoder(self.directory)  # expects roberta-base

    def test_no_fallback_to_other_formats_or_random_weights(self):
        torch.save(self.source.state_dict(), self.directory / "pytorch_model.bin")
        self.weights.unlink()
        with self.assertRaisesRegex(BackboneLoadError, "model.safetensors"):
            self.load()

    def test_no_network(self):
        def refuse(*args, **kwargs):
            raise AssertionError("network access attempted")

        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "getaddrinfo", refuse):
            self.load()

    def test_modes_get_independent_encoders_and_equal_heads(self):
        torch.manual_seed(99)
        state = torch.get_rng_state()
        frozen, partial = self.build("frozen"), self.build("partial", 2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNot(frozen.encoder, partial.encoder)
        self.assertFalse(any(p.requires_grad for p in frozen.encoder.parameters()))
        self.assertTrue(any(p.requires_grad for p in partial.encoder.parameters()))
        for name, value in frozen.state_dict().items():
            self.assertTrue(torch.equal(value, partial.state_dict()[name]), name)
        other = self.build("frozen", seed=6)
        self.assertFalse(torch.equal(frozen.head.linear.weight, other.head.linear.weight))


if __name__ == "__main__":
    unittest.main()
