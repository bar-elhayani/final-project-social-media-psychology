"""Smoke tests with the real pretrained encoder. Synthetic text only.

Engineering checks only: the head is untrained, so predictions mean nothing.
Skipped without the files unless ``TRAITSCOPE_REQUIRE_PRETRAINED=1``.
Directories: ``TRAITSCOPE_ENCODER_DIR`` and ``TRAITSCOPE_ROBERTA_DIR``.
"""

import gc
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("torch is not installed")

from src.finetune.backbone import (
    ENCODER_FILES,
    WEIGHTS_BYTES,
    WEIGHTS_SHA256,
    build_production_regressor,
    build_pretrained_regressor,
)
from src.finetune.artifacts import verify_artifact
from src.finetune.checkpointing import load_checkpoint
from src.finetune.config import TrainingConfig
from src.finetune.training import build_optimizer, production_run
from test_benchmark_contract import write_synthetic_manifest
from src.finetune.collator import UserBatchCollator
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.roberta_tokenizer import load_roberta_tokenizer


def _directory(variable, default):
    return Path(os.environ.get(variable, default)).expanduser()


ENCODER_DIR = _directory("TRAITSCOPE_ENCODER_DIR", "~/.cache/traitscope-arch2/roberta-base-encoder")
TOKENIZER_DIR = _directory("TRAITSCOPE_ROBERTA_DIR", "~/.cache/traitscope-arch2/roberta-base")

# 24 adapted projections, rank 8, hidden size 768.
LORA = 24 * 2 * 768 * 8
ADAPTED = [f"encoder.encoder.layer.{i}.attention.self.{name}" for i in range(12) for name in ("query", "value")]
# RobertaModel without pooler; head = LayerNorm(768) + Linear(768, 5).
TOTAL, BLOCK, HEAD = 124_055_040 + 5_381, 7_087_872, 5_381
SEED = 2026


def setUpModule():
    missing = [name for name in ENCODER_FILES if not (ENCODER_DIR / name).is_file()]
    if missing or not TOKENIZER_DIR.is_dir():
        if os.environ.get("TRAITSCOPE_REQUIRE_PRETRAINED") == "1":
            raise FileNotFoundError("pretrained encoder or tokenizer files are missing")
        raise unittest.SkipTest("pretrained encoder files are not available")


def synthetic_batch():
    tokenizer = load_roberta_tokenizer(TOKENIZER_DIR)
    records = [UserRecord("synthetic_0", ["The garden was quiet today. " * 120], [1, 2, 3, 4, 5]),
               UserRecord("synthetic_1", ["Rain is expected on Friday."], [5, 4, 3, 2, 1])]
    data = UserChunkDataset(records, tokenizer, 512)
    return UserBatchCollator(tokenizer.pad_token_id, supervised=True)([data[0], data[1]])


class PretrainedTests(unittest.TestCase):
    def test_weights_match_pinned_revision(self):
        weights = ENCODER_DIR / "model.safetensors"
        self.assertEqual(weights.stat().st_size, WEIGHTS_BYTES)
        digest = hashlib.sha256()
        with weights.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        self.assertEqual(digest.hexdigest(), WEIGHTS_SHA256)

    def check_mode(self, mode, k):
        model, report = build_pretrained_regressor(ENCODER_DIR, mode=mode, unfreeze_last_k=k, head_seed=SEED)
        self.assertEqual((report.missing_keys, report.mismatched_keys), ((), ()))
        config = model.encoder.config
        self.assertEqual((config.hidden_size, config.num_hidden_layers, config.max_position_embeddings),
                         (768, 12, 514))
        self.assertIsNone(model.encoder.pooler)

        counts = model.parameter_report()
        trainable_encoder = (k or 0) * BLOCK
        self.assertEqual(counts["total"], TOTAL)
        self.assertEqual(counts["trainable_encoder"], trainable_encoder)
        self.assertEqual(counts["trainable_head"], HEAD)
        self.assertEqual(counts["frozen"], TOTAL - HEAD - trainable_encoder)
        print(f"\n{mode} k={k}: {counts}\nunused checkpoint keys: {list(report.unexpected_keys)}")

        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        blocks = tuple(f"encoder.encoder.layer.{i}." for i in range(12 - (k or 0), 12))
        self.assertTrue(all(name.startswith("head.") or name.startswith(blocks) for name in trainable))

        batch = synthetic_batch()
        model.eval()
        with torch.no_grad():
            output = model(**batch.model_inputs())
        self.assertEqual(tuple(output.shape), (2, 5))
        self.assertTrue(bool(torch.isfinite(output).all()))

        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        torch.manual_seed(SEED)
        model.train()
        torch.nn.functional.mse_loss(model(**batch.model_inputs()), batch.targets).backward()
        optimizer.step()
        for name, p in model.named_parameters():
            if name in trainable:
                self.assertTrue(bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0), name)
                self.assertFalse(torch.equal(p, before[name]), name)
            else:
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)

    def test_production_verification_and_build(self):
        self.assertEqual(verify_artifact(ENCODER_DIR).kind, "pinned")
        model, source = build_production_regressor(ENCODER_DIR, mode="frozen", head_seed=SEED)
        self.assertEqual((source.kind, model.parameter_report()["total"]), ("pinned", TOTAL))
        gc.collect()

    def test_production_run_on_synthetic_manifest(self):
        """One epoch, a few short synthetic users: the strict path with real files."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_synthetic_manifest(root / "manifest", status="approved")
            run = production_run(
                TrainingConfig(max_epochs=1, effective_batch_size=2, physical_batch_size=2),
                manifest_dir=root / "manifest", expected_manifest_hash=manifest.content_hash,
                encoder_dir=ENCODER_DIR, tokenizer_dir=TOKENIZER_DIR,
                checkpoint_dir=root / "run", device="cpu")
            result = run.fit()
            provenance = load_checkpoint(root / "run" / "last.pt")["provenance"]
        self.assertEqual((provenance["source"]["kind"], provenance["tokenizer"]["kind"]), ("pinned", "pinned"))
        self.assertEqual(result.history[0]["val_coverage"]["coverage_requested"], 1.0)
        gc.collect()

    def check_f2(self, device):
        frozen, _ = build_pretrained_regressor(ENCODER_DIR, mode="frozen", head_seed=SEED)
        batch = synthetic_batch().to(device)
        with torch.no_grad():
            expected = frozen.eval().to(device)(**batch.model_inputs())
        del frozen
        gc.collect()

        model, _ = build_pretrained_regressor(ENCODER_DIR, mode="lora", head_seed=SEED)
        counts = model.parameter_report()
        print(f"\nlora: { {k: v for k, v in counts.items() if k not in ('adapted_modules', 'trainable_layers')} }")
        self.assertEqual(counts["adapted_modules"], ADAPTED)
        self.assertEqual(counts["total"], TOTAL + LORA)
        self.assertEqual((counts["trainable_lora"], counts["trainable_head"], counts["trainable_total"]),
                         (294_912, HEAD, 300_293))
        self.assertEqual(counts["frozen_encoder"], TOTAL - HEAD)
        model.to(device).eval()
        with torch.no_grad():
            output = model(**batch.model_inputs())
        self.assertTrue(bool(torch.isfinite(output).all()))
        # B is zero, so only nondeterministic backend kernels can differ.
        torch.testing.assert_close(output, expected, rtol=0, atol=1e-6 if device == "cpu" else 1e-5)

        config = TrainingConfig(mode="lora")
        optimizer = build_optimizer(model, config)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        torch.manual_seed(SEED)
        model.train()
        for _ in range(2):  # B starts at zero: A learns only from the second step
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(model(**batch.model_inputs()), batch.targets / 100).backward()
            optimizer.step()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertTrue(bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0), name)
                self.assertFalse(torch.equal(p, before[name]), name)
            else:
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)
        with torch.no_grad():
            self.assertTrue(bool(torch.isfinite(model.eval()(**batch.model_inputs())).all()))

    def test_f2_lora_cpu(self):
        self.check_f2("cpu")
        gc.collect()

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available")
    def test_f2_lora_mps_float32(self):
        self.check_f2("mps")
        gc.collect()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_f2_lora_cuda_float32(self):
        self.check_f2("cuda")
        gc.collect()

    def test_f2_production_run_on_synthetic_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_synthetic_manifest(root / "manifest", status="approved")
            run = production_run(
                TrainingConfig(mode="lora", max_epochs=1, effective_batch_size=2, physical_batch_size=2),
                manifest_dir=root / "manifest", expected_manifest_hash=manifest.content_hash,
                encoder_dir=ENCODER_DIR, tokenizer_dir=TOKENIZER_DIR,
                checkpoint_dir=root / "run", device="cpu")
            run.fit()
            saved = load_checkpoint(root / "run" / "last.pt")
        provenance = saved["provenance"]
        self.assertEqual((provenance["source"]["kind"], provenance["tokenizer"]["kind"], provenance["mode"]),
                         ("pinned", "pinned", "lora"))
        self.assertEqual(len(provenance["lora"]["adapted_modules"]), 24)
        self.assertIn("peft", saved["environment"])
        gc.collect()

    def test_f0_frozen(self):
        self.check_mode("frozen", None)
        gc.collect()

    def test_f1_last_two_blocks(self):
        self.check_mode("partial", 2)
        gc.collect()


if __name__ == "__main__":
    unittest.main()
