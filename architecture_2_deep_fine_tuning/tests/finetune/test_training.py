"""Trainer tests on tiny random encoders and synthetic users."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import transformers  # noqa: F401
except ImportError:
    raise unittest.SkipTest("torch and transformers are not installed")

from src.benchmark.splits import SplitError
from src.finetune import training
from src.finetune.artifacts import synthetic_source
from src.finetune.checkpointing import BEST_NAME, LAST_NAME, CheckpointError, load_checkpoint, save_checkpoint
from src.finetune.collator import UserBatchCollator
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.normalization import ScoreNormalizer, ScoreRangeError
from src.finetune.training import (
    Trainer, TrainingError, build_optimizer, evaluate, parameter_groups, resolve_precision, train_one_group,
)
from synthetic_experiment import (
    MAX_FRACTION_OF_MEAN_BASELINE, overfit_config, run, synthetic_dataset, tiny_model,
)
from test_chunking import FakeTokenizer, words
from test_model import PAD

CPU = torch.device("cpu")


def collate(data, indices):
    return UserBatchCollator(PAD, supervised=True)([data[i] for i in indices])


def scaler(enabled=False):
    return torch.amp.GradScaler("cpu", enabled=enabled)


def update(model, optimizer, data, parts, *, clip=1.0, grad_scaler=None):
    normalizer = ScoreNormalizer()
    batches = [collate(data, part) for part in parts]
    return train_one_group(model, optimizer, grad_scaler or scaler(), batches,
                           [normalizer.normalize(b.targets) for b in batches], clip_norm=clip, device=CPU)


def state(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


class OptimizerTests(unittest.TestCase):
    def check(self, mode, expected_names):
        config = overfit_config(mode, encoder_lr=2e-5, head_lr=1e-3, weight_decay=0.01)
        model = tiny_model(config)
        groups = parameter_groups(model, config)
        self.assertEqual([g["name"] for g in groups], expected_names)
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        for group in groups:
            self.assertEqual(group["lr"], 2e-5 if group["name"].startswith("encoder") else 1e-3)
            decayed = not group["name"].endswith("no_decay")
            self.assertEqual(group["weight_decay"], 0.01 if decayed else 0.0)
            self.assertTrue(all((p.ndim > 1) == decayed for p in group["params"]))

    def test_frozen_has_only_head_groups(self):
        self.check("frozen", ["head_decay", "head_no_decay"])

    def test_partial_has_encoder_and_head_groups(self):
        self.check("partial", ["encoder_decay", "encoder_no_decay", "head_decay", "head_no_decay"])


class AccumulationTests(unittest.TestCase):
    """Dropout is off, so splitting a group must not change the update."""

    def setUp(self):
        self.data = synthetic_dataset(11)

    def run_updates(self, groups, **kwargs):
        config = overfit_config("partial", encoder_lr=1e-3, head_lr=1e-2, weight_decay=0.01)
        model = tiny_model(config)
        model.train()
        optimizer = build_optimizer(model, config)
        sums = [update(model, optimizer, self.data, parts, **kwargs)[0] for parts in groups]
        return state(model), sums, optimizer

    def assert_same(self, a, b):
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=2e-6, msg=name)

    def test_unequal_parts_match_one_large_batch(self):
        whole, sums, _ = self.run_updates([[list(range(7))]])
        split, split_sums, _ = self.run_updates([[[0, 1, 2, 3], [4, 5], [6]]])
        self.assert_same(whole, split)
        self.assertAlmostEqual(sums[0], split_sums[0], places=5)

    def test_incomplete_final_group_and_step_count(self):
        reference, _, _ = self.run_updates([[list(range(8))], [[8, 9, 10]]])
        accumulated, _, optimizer = self.run_updates([[[0, 1, 2], [3, 4, 5], [6, 7]], [[8, 9], [10]]])
        self.assert_same(reference, accumulated)
        steps = {int(s["step"]) for s in optimizer.state.values()}
        self.assertEqual(steps, {2})

    def test_dividing_by_part_count_would_differ(self):
        """Guards the tolerance: the naive rule is detectably different."""
        config = overfit_config("frozen")
        parts = [[0, 1, 2, 3], [4]]
        gradients = []
        for naive in (False, True):
            model = tiny_model(config)
            for part in parts:
                batch = collate(self.data, part)
                target = ScoreNormalizer().normalize(batch.targets)
                prediction = model(**batch.model_inputs())
                error = (prediction - target).square()
                (error.mean() / 2 if naive else error.sum() / 25).backward()
            gradients.append(model.head.linear.weight.grad)
        self.assertGreater(float((gradients[0] - gradients[1]).abs().max()), 1e-3)

    def test_gradients_do_not_leak_between_updates(self):
        together, _, _ = self.run_updates([[[0, 1, 2]], [[3, 4, 5]]])
        config = overfit_config("partial", encoder_lr=1e-3, head_lr=1e-2, weight_decay=0.01)
        model = tiny_model(config)
        model.train()
        optimizer = build_optimizer(model, config)
        update(model, optimizer, self.data, [[0, 1, 2]])
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p, 100.0)  # stale gradients must be discarded
        update(model, optimizer, self.data, [[3, 4, 5]])
        self.assert_same(together, state(model))

    def test_clipping_applies_to_the_accumulated_gradient(self):
        config = overfit_config("frozen")
        model = tiny_model(config)
        groups = parameter_groups(model, config)
        for group in groups:
            group["lr"] = 1.0  # so the parameter change equals the clipped gradient
        optimizer = torch.optim.SGD(groups, lr=1.0)
        before = state(model)
        update(model, optimizer, self.data, [[0, 1], [2]], clip=1e-3)
        moved = torch.cat([(state(model)[n] - before[n]).flatten() for n in before])
        self.assertAlmostEqual(float(moved.norm()), 1e-3, places=6)

    def test_enabled_scaler_matches_and_skips_overflow(self):
        plain, _, _ = self.run_updates([[[0, 1], [2]]])
        scaled, _, _ = self.run_updates([[[0, 1], [2]]], grad_scaler=scaler(enabled=True))
        self.assert_same(plain, scaled)

        config = overfit_config("frozen")
        model = tiny_model(config)
        optimizer = build_optimizer(model, config)
        grad_scaler = scaler(enabled=True)
        model.head.linear.weight.register_hook(lambda g: g * float("inf"))
        before, scale = state(model), 2.0 ** 16
        _, applied = update(model, optimizer, self.data, [[0, 1]], grad_scaler=grad_scaler)
        self.assertFalse(applied)
        self.assertLess(grad_scaler.get_scale(), scale)
        for name, value in state(model).items():
            self.assertTrue(torch.equal(value, before[name]), name)
        with self.assertRaisesRegex(TrainingError, "non-finite gradient"):
            update(model, optimizer, self.data, [[0, 1]])

    def test_precision_policy(self):
        self.assertEqual(resolve_precision(CPU, "fp32"), (None, False))
        self.assertEqual(resolve_precision(CPU, "bf16"), (torch.bfloat16, False))
        self.assertEqual(resolve_precision(torch.device("cuda"), "fp16"), (torch.float16, True))
        for device, precision in (("cpu", "fp16"), ("mps", "fp16"), ("mps", "bf16")):
            with self.assertRaises(TrainingError):
                resolve_precision(torch.device(device), precision)


class TrainerCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.train = synthetic_dataset(10)
        self.val = synthetic_dataset(6, offset=400, seed=1)

    def trainer(self, name="run", mode="partial", model=None, device="cpu", **changes):
        # Dropout is on here, so resuming must also restore the random state.
        values = dict(dropout=0.2, max_epochs=4, effective_batch_size=4, physical_batch_size=3,
                      encoder_lr=1e-3, head_lr=1e-2, weight_decay=0.01)
        config = overfit_config(mode, **{**values, **changes})
        return Trainer(model or tiny_model(config), config, source=synthetic_source("tiny"),
                       pad_token_id=PAD, checkpoint_dir=self.root / name, device=device)


class CheckpointTests(TrainerCase):
    def test_resume_equals_uninterrupted_run(self):
        full = self.trainer("full")
        full_result = full.fit(self.train, self.val)
        self.trainer("split").fit(self.train, self.val, stop_after_epochs=2)
        torch.manual_seed(987654)  # a new process would have another state
        resumed = self.trainer("split")
        result = resumed.fit(self.train, self.val, resume=True)
        self.assertEqual(result.history, full_result.history)
        self.assertEqual(result.global_step, 4 * 3)
        for name, value in state(full.model).items():
            self.assertTrue(torch.equal(value, state(resumed.model)[name]), name)

    def test_best_and_last_contents(self):
        trainer = self.trainer()
        result = trainer.fit(self.train, self.val)
        best, last = (load_checkpoint(self.root / "run" / n) for n in (BEST_NAME, LAST_NAME))
        self.assertNotIn("optimizer", best)
        self.assertEqual(best["epoch"], result.best_epoch)
        self.assertEqual(best["val_macro_pearson"], max(r["val_macro_pearson"] for r in result.history))
        for key in ("model", "optimizer", "epoch", "global_step", "early_stopping", "rng", "provenance"):
            self.assertIn(key, last)
        provenance = last["provenance"]
        self.assertEqual((provenance["mode"], provenance["unfreeze_last_k"]), ("partial", 2))
        self.assertEqual(provenance["source"]["kind"], "synthetic")
        self.assertEqual(provenance["normalization"], {"score_min": 0.0, "score_max": 100.0})
        self.assertNotIn("synthetic_0_", repr(provenance))
        self.assertEqual(sorted(p.name for p in (self.root / "run").iterdir()), [BEST_NAME, LAST_NAME])

    def test_best_checkpoint_reloads_to_the_same_predictions(self):
        trainer = self.trainer()
        result = trainer.fit(self.train, self.val)
        best = load_checkpoint(self.root / "run" / BEST_NAME)
        other = tiny_model(trainer.config)
        other.load_state_dict(best["model"])
        again = evaluate(other, self.val, collator=trainer.collator, normalizer=trainer.normalizer, batch_size=3, device=CPU)
        self.assertEqual(again.selection_metric, result.best_score)

    def test_resume_refuses_other_settings_or_data(self):
        self.trainer().fit(self.train, self.val, stop_after_epochs=1)
        with self.assertRaisesRegex(CheckpointError, "config.head_lr"):
            self.trainer(head_lr=5e-2).fit(self.train, self.val, resume=True)
        with self.assertRaisesRegex(CheckpointError, "data"):
            self.trainer().fit(synthetic_dataset(10, seed=5), self.val, resume=True)
        longer = self.trainer(max_epochs=6).fit(self.train, self.val, resume=True)
        self.assertEqual(len(longer.history), 6)

    def test_existing_run_is_not_overwritten(self):
        self.trainer().fit(self.train, self.val, stop_after_epochs=1)
        with self.assertRaisesRegex(CheckpointError, "already holds a run"):
            self.trainer().fit(self.train, self.val)

    def test_failed_write_keeps_the_previous_file(self):
        path = self.root / "a.pt"
        save_checkpoint(path, {"epoch": 1})
        with mock.patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            save_checkpoint(path, {"epoch": 2})
        self.assertEqual(load_checkpoint(path)["epoch"], 1)
        self.assertEqual([p.name for p in self.root.iterdir()], ["a.pt"])

    def test_pickled_objects_are_not_executed(self):
        path = self.root / "bad.pt"
        torch.save({"format_version": 1, "object": UserRecord}, path)
        with self.assertRaises(CheckpointError):
            load_checkpoint(path)

    def test_directory_inside_a_git_tree_is_refused(self):
        (self.root / ".git").mkdir()
        with self.assertRaisesRegex(CheckpointError, "git"):
            self.trainer()


class FitTests(TrainerCase):
    def test_early_stopping_and_undefined_metric(self):
        """A one-user validation set has no correlation: no best checkpoint, then stop."""
        result = self.trainer(max_epochs=10, patience=2).fit(self.train, synthetic_dataset(1, offset=400))
        self.assertEqual((len(result.history), result.stopped_early), (2, True))
        self.assertEqual((result.best_epoch, result.best_score), (None, None))
        self.assertFalse((self.root / "run" / BEST_NAME).exists())
        self.assertTrue((self.root / "run" / LAST_NAME).exists())
        self.assertIsNotNone(result.history[0]["val_mse"])

    def test_best_epoch_follows_the_validation_metric(self):
        scores = iter([0.1, 0.4, 0.2, 0.3, 0.9])
        original = training.evaluate

        def fake(*args, **kwargs):
            result = original(*args, **kwargs)
            metrics = mock.Mock(macro_pearson=next(scores), to_dict=lambda: {})
            return training.Evaluation(result.cohort, 0, result.mse, metrics,
                                       result.user_ids, result.predictions)

        with mock.patch.object(training, "evaluate", fake):
            result = self.trainer(max_epochs=10, patience=2).fit(self.train, self.val)
        self.assertEqual((result.best_epoch, result.best_score, len(result.history)), (2, 0.4, 4))
        self.assertEqual(load_checkpoint(self.root / "run" / BEST_NAME)["epoch"], 2)

    def test_non_finite_predictions_are_counted_not_dropped(self):
        trainer = self.trainer()
        with torch.no_grad():
            trainer.model.head.linear.bias[0] = float("nan")
        result = evaluate(trainer.model, self.val, collator=trainer.collator,
                          normalizer=trainer.normalizer, batch_size=4, device=CPU)
        self.assertEqual((result.num_failed, result.num_predicted, result.coverage_eligible), (6, 0, 0.0))
        self.assertIsNone(result.metrics)
        self.assertIsNone(result.mse)
        self.assertIsNone(result.selection_metric)
        self.assertEqual(tuple(result.predictions.shape), (6, 5))

    def test_evaluation_keeps_order_mode_and_hides_values(self):
        trainer = self.trainer()
        trainer.model.train()
        kwargs = dict(collator=trainer.collator, normalizer=trainer.normalizer, device=CPU)
        small = evaluate(trainer.model, self.val, batch_size=2, **kwargs)
        large = evaluate(trainer.model, self.val, batch_size=6, **kwargs)
        torch.testing.assert_close(small.predictions, large.predictions, rtol=0, atol=1e-3)
        self.assertTrue(trainer.model.training)
        self.assertEqual(small.user_ids, tuple(self.val[i].user_id for i in range(6)))
        self.assertNotIn("synthetic_400", repr(small))
        self.assertNotIn("tensor", repr(small))

    def test_excluded_users_are_reported(self):
        records = [UserRecord(f"u{i}", [words(i * 10, 4)], [10 * i] * 5) for i in range(3)]
        records += [UserRecord("empty", [""], [1] * 5), UserRecord("unlabeled", [words(90, 3)])]
        data = UserChunkDataset(records, FakeTokenizer(), 16)
        result = self.trainer(max_epochs=1).fit(data, self.val)
        self.assertEqual(result.cohorts["train"], {
            "requested": 5, "eligible": 3,
            "excluded": {"not_in_dataset": 0, "no_content_and_label": 0, "no_content": 1, "no_label": 1}})

    def test_overlap_and_bad_labels_fail_before_training(self):
        with self.assertRaisesRegex(SplitError, "both"):
            self.trainer().fit(self.train, self.train)
        bad = UserChunkDataset([UserRecord("x", [words(0, 3)], [101] * 5)], FakeTokenizer(), 16)
        with self.assertRaises(ScoreRangeError):
            self.trainer().fit(self.train, bad)
        self.assertEqual(list((self.root / "run").iterdir()), [])

    def test_model_and_config_must_agree(self):
        with self.assertRaisesRegex(TrainingError, "disagree"):
            self.trainer(model=tiny_model(overfit_config("frozen")))

    def test_bf16_cpu_autocast(self):
        result = self.trainer(precision="bf16", max_epochs=2).fit(self.train, self.val)
        self.assertEqual(result.skipped_steps, 0)
        self.assertLess(result.history[-1]["train_mse"], result.history[0]["train_mse"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available")
    def test_mps_checkpoint_loads_on_cpu(self):
        """Portability of weights, not bit-for-bit equality across backends."""
        trainer = self.trainer("mps", device="mps", max_epochs=1)
        trainer.fit(self.train, self.val)
        saved = load_checkpoint(self.root / "mps" / LAST_NAME)
        other = tiny_model(trainer.config)
        other.load_state_dict(saved["model"])
        kwargs = dict(collator=trainer.collator, normalizer=trainer.normalizer, batch_size=3)
        on_mps = evaluate(trainer.model, self.val, device=torch.device("mps"), **kwargs)
        on_cpu = evaluate(other, self.val, device=CPU, **kwargs)
        torch.testing.assert_close(on_mps.predictions, on_cpu.predictions, rtol=0, atol=0.1)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available")
    def test_mps_train_and_resume(self):
        self.trainer("mps", device="mps").fit(self.train, self.val, stop_after_epochs=2)
        result = self.trainer("mps", device="mps").fit(self.train, self.val, resume=True)
        self.assertEqual(len(result.history), 4)
        self.assertLess(result.history[-1]["train_mse"], result.history[0]["train_mse"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_fp16_train(self):
        result = self.trainer(precision="fp16", device="cuda").fit(self.train, self.val)
        self.assertLess(result.history[-1]["train_mse"], result.history[0]["train_mse"])


class SyntheticOverfitTests(unittest.TestCase):
    def check(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            out = run(mode, directory, max_epochs=120)
        history, fit = out["result"].history, out["fit"]
        self.assertLess(history[-1]["train_mse"], 0.05 * history[0]["train_mse"])
        self.assertLess(fit.mse, MAX_FRACTION_OF_MEAN_BASELINE * out["baseline_mse"])
        self.assertEqual(out["changed"], out["trainable"])
        self.assertEqual(history[-1]["val_coverage"]["predicted"], 8)
        self.assertEqual(set(history[-1]["val_metrics"]["pearson"]), set("OCEAN"))

    def test_f0_learns_the_tiny_set(self):
        self.check("frozen")

    def test_f1_learns_the_tiny_set(self):
        self.check("partial")


if __name__ == "__main__":
    unittest.main()
