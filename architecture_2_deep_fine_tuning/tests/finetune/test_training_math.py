"""Normalization, loss, metrics and configuration, against hand-computed values."""

import math
import unittest

try:
    import torch
    import transformers  # noqa: F401
except ImportError:
    raise unittest.SkipTest("torch and transformers are not installed")

from src.finetune.config import TrainingConfig
from src.finetune.losses import LossInputError, squared_error_sum, user_mse
from src.finetune.metrics import regression_metrics
from src.finetune.normalization import ScoreNormalizer, ScoreRangeError
from src.finetune.training import EarlyStopping, epoch_groups


class NormalizationTests(unittest.TestCase):
    def test_maps_and_inverts_in_order(self):
        scores = torch.tensor([[0.0, 25.0, 50.0, 75.0, 100.0]])
        normalizer = ScoreNormalizer()
        normalized = normalizer.normalize(scores)
        torch.testing.assert_close(normalized, torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0]]))
        torch.testing.assert_close(normalizer.denormalize(normalized), scores)

    def test_inverse_never_clips(self):
        raw = torch.tensor([[-0.5, 1.5, 0.0, 1.0, 2.0]])
        torch.testing.assert_close(ScoreNormalizer().denormalize(raw),
                                   torch.tensor([[-50.0, 150.0, 0.0, 100.0, 200.0]]))

    def test_out_of_range_or_nan_is_rejected_without_values(self):
        for bad in (-0.001, 100.001, float("nan")):
            with self.assertRaises(ScoreRangeError) as caught:
                ScoreNormalizer().normalize(torch.tensor([[1.0, bad, 1.0, 1.0, 1.0]]))
            self.assertIn("traits: C", str(caught.exception))
            self.assertNotIn("100.001", str(caught.exception))

    def test_range_is_validated(self):
        for low, high in ((1, 1), (2, 1), (0, float("inf"))):
            with self.assertRaises(ValueError):
                ScoreNormalizer(low, high)


class LossTests(unittest.TestCase):
    def test_mean_over_users_and_traits(self):
        predictions = torch.zeros(2, 5)
        targets = torch.tensor([[1.0, 1, 1, 1, 1], [3.0, 0, 0, 0, 0]])
        self.assertAlmostEqual(float(squared_error_sum(predictions, targets)), 14.0)
        self.assertAlmostEqual(float(user_mse(predictions, targets)), 1.4)
        self.assertAlmostEqual(float(user_mse(predictions, targets, num_users=4)), 0.7)

    def test_parts_add_up_to_the_group_mean(self):
        torch.manual_seed(0)
        p, t = torch.rand(7, 5), torch.rand(7, 5)
        parts = sum(user_mse(p[a:b], t[a:b], num_users=7) for a, b in ((0, 4), (4, 6), (6, 7)))
        torch.testing.assert_close(parts, user_mse(p, t))

    def test_invalid_inputs(self):
        ok = torch.zeros(2, 5)
        nan = ok.clone()
        nan[0, 0] = float("nan")
        for p, t in ((ok, ok[:1]), (torch.zeros(2, 4), torch.zeros(2, 4)), (nan, ok), (ok, nan),
                     (torch.zeros(0, 5), torch.zeros(0, 5))):
            with self.assertRaises(LossInputError):
                user_mse(p, t)
        with self.assertRaises(LossInputError):
            user_mse(ok, ok, num_users=1)


class MetricTests(unittest.TestCase):
    def test_hand_computed_values(self):
        t = torch.tensor([[1.0, 1, 1, 1, 1], [2.0, 2, 2, 2, 2], [3.0, 3, 3, 3, 3]])
        p = t.clone()
        p[:, 1] = torch.tensor([3.0, 2, 1])   # reversed
        p[:, 2] = torch.tensor([2.0, 4, 6])   # scaled
        p[:, 3] = torch.tensor([1.0, 3, 2])   # r = 0.5
        m = regression_metrics(p, t)
        for trait, expected in zip("OCEAN", (1.0, -1.0, 1.0, 0.5, 1.0)):
            self.assertAlmostEqual(m.pearson[trait], expected, places=12)
        self.assertAlmostEqual(m.macro_pearson, 0.5, places=12)
        self.assertAlmostEqual(m.mae["E"], 2.0)
        self.assertAlmostEqual(m.rmse["E"], math.sqrt(14 / 3))
        self.assertAlmostEqual(m.macro_mae, (0 + 4 / 3 + 2 + 2 / 3 + 0) / 5)

    def test_constant_column_leaves_macro_undefined(self):
        t = torch.tensor([[1.0, 1, 1, 5, 1], [2.0, 2, 2, 5, 2]])
        p = torch.tensor([[7.0, 1, 1, 1, 1], [7.0, 2, 2, 2, 2]])
        m = regression_metrics(p, t)
        self.assertEqual(m.undefined, {"O": "constant predictions", "A": "constant labels"})
        self.assertIsNone(m.pearson["O"])
        self.assertIsNone(m.macro_pearson)
        self.assertAlmostEqual(m.pearson["C"], 1.0)
        self.assertEqual(m.num_users, 2)

    def test_one_user(self):
        m = regression_metrics(torch.ones(1, 5), torch.zeros(1, 5))
        self.assertIsNone(m.macro_pearson)
        self.assertEqual(set(m.undefined.values()), {"fewer than 2 users"})


class EarlyStoppingTests(unittest.TestCase):
    def test_ties_small_gains_and_patience(self):
        stopper = EarlyStopping(patience=3, min_delta=0.01)
        flags = [stopper.update(s, i + 1) for i, s in enumerate((0.2, 0.3, 0.3, 0.305, 0.29))]
        self.assertEqual(flags, [True, True, False, False, False])
        self.assertEqual((stopper.best_epoch, stopper.best_score, stopper.should_stop), (2, 0.3, True))

    def test_improvement_resets_patience(self):
        stopper = EarlyStopping(patience=2, min_delta=0.0)
        for epoch, score in enumerate((0.1, 0.1, 0.2), 1):
            stopper.update(score, epoch)
        self.assertEqual((stopper.bad_epochs, stopper.should_stop), (0, False))

    def test_undefined_is_never_best(self):
        stopper = EarlyStopping(patience=2, min_delta=0.0)
        self.assertFalse(stopper.update(None, 1))
        self.assertFalse(stopper.update(float("nan"), 2))
        self.assertIsNone(stopper.best_epoch)
        self.assertTrue(stopper.should_stop)


class ConfigAndOrderTests(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        config = TrainingConfig(mode="partial", unfreeze_last_k=2)
        self.assertEqual((config.encoder_lr, config.head_lr, config.weight_decay, config.dropout,
                          config.max_epochs, config.patience, config.effective_batch_size,
                          config.gradient_clip_norm), (2e-5, 1e-3, 0.01, 0.1, 10, 3, 16, 1.0))
        self.assertEqual(TrainingConfig.from_dict(config.to_dict()), config)

    def test_invalid_settings(self):
        for changes in ({"mode": "partial"}, {"unfreeze_last_k": 2}, {"physical_batch_size": 17},
                        {"precision": "int8"}, {"head_lr": 0.0}, {"max_epochs": 0}):
            with self.assertRaises(ValueError):
                TrainingConfig(**changes)

    def test_group_sizes_and_deterministic_order(self):
        config = TrainingConfig(effective_batch_size=16, physical_batch_size=6, seed=3)
        groups = epoch_groups(range(37), config, epoch=0)
        self.assertEqual([[len(part) for part in group] for group in groups], [[6, 6, 4], [6, 6, 4], [5]])
        flat = [i for group in groups for part in group for i in part]
        self.assertEqual(sorted(flat), list(range(37)))
        self.assertEqual(groups, epoch_groups(range(37), config, epoch=0))
        self.assertNotEqual(groups, epoch_groups(range(37), config, epoch=1))


if __name__ == "__main__":
    unittest.main()
