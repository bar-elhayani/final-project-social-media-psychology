"""Held-out statistical analysis on synthetic data only."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.benchmark.contract import BenchmarkRecord, load_manifest, pseudonymize, write_manifest
from src.finetune import heldout_analysis as h

SALT = b"synthetic-test-salt-only"
SOURCES = {"name": "synthetic", "version": "0", "sources": [{"name": "synthetic.csv", "sha256": "0" * 64}]}
TEST_USERS = 30


def naive_average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return np.array(ranks)


def make_data(seed=0, n=TEST_USERS):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 101, (n, 5)).astype(float)
    prediction = 0.3 * target + rng.normal(35, 10, (n, 5))
    return prediction, target


class MetricTests(unittest.TestCase):
    def test_ranks_average_ties(self):
        x = np.array([[3.0, 1.0, 3.0, 2.0, 3.0, 1.0]])
        self.assertEqual(h.average_ranks(x)[0].tolist(), [5.0, 1.5, 5.0, 3.0, 5.0, 1.5])
        values = np.random.default_rng(1).integers(0, 6, (4, 25)).astype(float)
        for row, ranks in zip(values, h.average_ranks(values)):
            self.assertTrue(np.allclose(naive_average_ranks(list(row)), ranks))

    def test_pearson_and_spearman_against_independent_computation(self):
        pred, target = make_data()
        base = target.mean(axis=0)
        values = h.trait_metrics(pred, target, base)
        for i in range(5):
            self.assertAlmostEqual(values["pearson"][i], np.corrcoef(pred[:, i], target[:, i])[0, 1])
            expected = np.corrcoef(naive_average_ranks(list(pred[:, i])), naive_average_ranks(list(target[:, i])))[0, 1]
            self.assertAlmostEqual(values["spearman"][i], expected)
            self.assertAlmostEqual(values["mae"][i], np.abs(pred[:, i] - target[:, i]).mean())
            self.assertAlmostEqual(values["baseline_rmse"][i], math.sqrt(((base[i] - target[:, i]) ** 2).mean()))

    def test_constant_column_is_undefined_not_zero(self):
        pred, target = make_data()
        pred[:, 2] = 7.0
        self.assertTrue(np.isnan(h.trait_metrics(pred, target, target.mean(axis=0))["pearson"][2]))

    def test_batch_shape_matches_single_computation(self):
        pred, target = make_data()
        base = target.mean(axis=0)
        batch = h.trait_metrics(np.stack([pred, pred[::-1]]), np.stack([target, target[::-1]]), base)
        single = h.trait_metrics(pred, target, base)
        for name in h.QUANTITIES:
            self.assertTrue(np.allclose(batch[name][0], single[name]))
            self.assertTrue(np.allclose(batch[name][1], single[name]))

    def test_holm(self):
        self.assertTrue(np.allclose(h.holm([0.01, 0.04, 0.03, 0.005, 0.5]), [0.04, 0.09, 0.09, 0.025, 0.5]))
        self.assertEqual(h.holm([0.5, 0.9]), [1.0, 1.0])  # 2 * 0.5, then the running maximum
        self.assertEqual(h.holm([0.4, 0.6]), [0.8, 0.8])
        self.assertEqual(h.holm([0.9, 0.9]), [1.0, 1.0])


class UndefinedMacroTests(unittest.TestCase):
    def test_macro_is_undefined_if_any_trait_is(self):
        self.assertTrue(np.isnan(h.macro(np.array([0.1, 0.2, 0.3, 0.4, np.nan]))))
        self.assertAlmostEqual(float(h.macro(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))), 0.3)

    def test_point_estimate_is_none_instead_of_a_four_trait_average(self):
        pred, target = make_data()
        pred[:, 2] = 7.0
        estimates = h.point_estimates(pred, target, target.mean(axis=0))
        self.assertIsNone(estimates["pearson"]["macro"])
        self.assertIsNone(estimates["pearson"]["per_trait"]["E"])
        self.assertIsNotNone(estimates["pearson"]["per_trait"]["O"])
        self.assertIsNotNone(estimates["mae"]["macro"])  # error metrics stay defined

    def test_bootstrap_counts_and_excludes_undefined_macro_draws(self):
        pred, target = make_data(n=30)
        pred[:, 0] = 5.0
        pred[0, 0] = 6.0   # the column varies only if user 0 is drawn
        result = h.bootstrap(pred, target, target.mean(axis=0), resamples=400)
        undefined = result["undefined_resamples"]["pearson"]
        self.assertTrue(0 < undefined < 400)
        self.assertEqual(undefined + result["defined_macro_resamples"]["pearson"], 400)
        self.assertEqual(result["undefined_resamples"]["mae"], 0)
        # the same draws recomputed by hand
        rng = np.random.default_rng(h.BOOTSTRAP_SEED)
        index = rng.integers(0, 30, size=(250, 30))
        first = h.trait_metrics(pred[index], target[index], target.mean(axis=0))["pearson"]
        self.assertEqual(int(np.isnan(first).any(axis=1).sum()) > 0, True)
        macros = np.concatenate([h.macro(first)])
        self.assertTrue(np.isnan(macros).sum() > 0)
        self.assertEqual(len(result["pearson"]["macro"]), 2)

    def test_entirely_undefined_macro_gives_no_interval(self):
        pred, target = make_data(n=30)
        pred[:, 3] = 1.0
        result = h.bootstrap(pred, target, target.mean(axis=0), resamples=50)
        self.assertEqual(result["undefined_resamples"]["pearson"], 50)
        self.assertIsNone(result["pearson"]["macro"])
        self.assertIsNone(result["pearson"]["per_trait"]["A"])
        self.assertIsNotNone(result["pearson"]["per_trait"]["O"])

    def test_no_misleading_permutation_p_for_undefined_correlation(self):
        pred, target = make_data(n=30)
        pred[:, 1] = 2.0
        result = h.permutation_tests(pred, target, target.mean(axis=0), permutations=100)
        self.assertIsNone(result["macro_pearson"]["p"])
        self.assertIsNone(result["per_trait_pearson"]["C"]["p"])
        self.assertIsNone(result["per_trait_pearson"]["C"]["p_holm"])
        self.assertEqual(result["holm_family"], ["O", "E", "A", "N"])
        for trait in "OEAN":
            self.assertGreater(result["per_trait_pearson"][trait]["p"], 0)
        self.assertIsNotNone(result["paired_mae_difference"]["p"])


class ResamplingTests(unittest.TestCase):
    def test_bootstrap_matches_a_plain_loop_over_the_same_draws(self):
        pred, target = make_data()
        base = target.mean(axis=0)
        result = h.bootstrap(pred, target, base, resamples=40, seed=5, batch=16)  # the batch size does not change the draws
        self.assertEqual(h.bootstrap(pred, target, base, resamples=40, seed=5, batch=250)["pearson"], result["pearson"])
        rng = np.random.default_rng(5)
        draws = []
        while len(draws) < 40:
            for row in rng.integers(0, TEST_USERS, size=(min(250, 40 - len(draws)), TEST_USERS)):
                draws.append(row)
        reference = result
        macros = [np.mean([np.corrcoef(pred[d][:, i], target[d][:, i])[0, 1] for i in range(5)]) for d in draws]
        self.assertTrue(np.allclose(reference["pearson"]["macro"], np.percentile(macros, [2.5, 97.5])))
        maes = [np.mean([np.abs(pred[d][:, i] - target[d][:, i]).mean() - np.abs(base[i] - target[d][:, i]).mean()
                         for i in range(5)]) for d in draws]
        self.assertTrue(np.allclose(reference["mae_difference"]["macro"], np.percentile(maes, [2.5, 97.5])))

    def test_bootstrap_is_reproducible_and_interval_contains_estimate(self):
        pred, target = make_data()
        base = target.mean(axis=0)
        a = h.bootstrap(pred, target, base, resamples=500, seed=1)
        self.assertEqual(a, h.bootstrap(pred, target, base, resamples=500, seed=1))
        self.assertNotEqual(a["pearson"], h.bootstrap(pred, target, base, resamples=500, seed=2)["pearson"])
        estimate = h.point_estimates(pred, target, base)["pearson"]["macro"]
        low, high = a["pearson"]["macro"]
        self.assertTrue(low < estimate < high)

    def test_permutation_p_values_match_a_plain_loop(self):
        pred, target = make_data()
        base = target.mean(axis=0)
        count, seed = 60, 9
        result = h.permutation_tests(pred, target, base, permutations=count, seed=seed)
        rng = np.random.default_rng(seed)
        order = np.argsort(rng.random((count, TEST_USERS)), axis=1)
        swap = rng.random((count, TEST_USERS)) < 0.5
        observed = [np.corrcoef(pred[:, i], target[:, i])[0, 1] for i in range(5)]
        extreme = sum(abs(np.mean([np.corrcoef(pred[o][:, i], target[:, i])[0, 1] for i in range(5)]))
                      >= abs(np.mean(observed)) - 1e-12 for o in order)
        self.assertAlmostEqual(result["macro_pearson"]["p"], (extreme + 1) / (count + 1))
        gap = np.mean(np.abs(pred - target) - np.abs(base - target))
        extreme_mae = 0
        for mask in swap:
            signs = np.where(mask, -1.0, 1.0)[:, None]
            extreme_mae += abs(np.mean(signs * (np.abs(pred - target) - np.abs(base - target)))) >= abs(gap) - 1e-12
        self.assertAlmostEqual(result["paired_mae_difference"]["p"], (extreme_mae + 1) / (count + 1))
        extreme_rmse = 0
        observed_rmse = np.mean(np.sqrt(((pred - target) ** 2).mean(axis=0))) - np.mean(np.sqrt(((base - target) ** 2).mean(axis=0)))
        for mask in swap:
            m = np.where(mask[:, None], (base - target) ** 2, (pred - target) ** 2)
            b = np.where(mask[:, None], (pred - target) ** 2, (base - target) ** 2)
            extreme_rmse += abs(np.sqrt(m.mean(axis=0)).mean() - np.sqrt(b.mean(axis=0)).mean()) >= abs(observed_rmse) - 1e-12
        self.assertAlmostEqual(result["paired_rmse_difference"]["p"], (extreme_rmse + 1) / (count + 1))

    def test_signal_gives_the_minimum_p_and_noise_does_not(self):
        rng = np.random.default_rng(3)
        target = rng.integers(0, 101, (60, 5)).astype(float)
        base = target.mean(axis=0)
        strong = h.permutation_tests(target + rng.normal(0, 2, target.shape), target, base, permutations=400, seed=1)
        self.assertEqual(strong["macro_pearson"]["p"], 1 / 401)
        noise = h.permutation_tests(rng.normal(50, 10, target.shape), target, base, permutations=400, seed=1)
        self.assertGreater(noise["macro_pearson"]["p"], 0.05)
        self.assertGreater(min(v["p_holm"] for v in noise["per_trait_pearson"].values()), 0.05)

    def test_a_better_than_baseline_model_has_a_small_paired_p(self):
        rng = np.random.default_rng(4)
        target = rng.integers(0, 101, (80, 5)).astype(float)
        result = h.permutation_tests(target + rng.normal(0, 3, target.shape), target, np.full(5, 50.0), permutations=400)
        self.assertLess(result["paired_mae_difference"]["p"], 0.01)
        self.assertLess(result["paired_rmse_difference"]["estimate"], 0)


class InputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        rng = np.random.default_rng(7)
        keys = [pseudonymize(f"user{i}", SALT) for i in range(50)]
        self.splits = ["train"] * 14 + ["validation"] * 6 + ["test"] * TEST_USERS
        self.targets = rng.integers(0, 101, (50, 5)).astype(float)
        records = [BenchmarkRecord(k, s, (f"w{i} w{i + 1} w{i + 2} w{i + 3} w{i + 4}",), tuple(t))
                   for i, (k, s, t) in enumerate(zip(keys, self.splits, self.targets))]
        manifest = write_manifest(
            self.root / "m", records, manifest_id="synthetic", manifest_version="1", status="approved",
            dataset=SOURCES, preprocessing={"protocol_version": "x", "parameters": {"words_per_user": 5, "seed": 1},
                                            "code_version": "x"},
            split={"split_id": "s", "method": "fixed", "seed": 1, "ratios": [0.28, 0.12, 0.6]})
        self.hash = manifest.content_hash
        self.test_keys = [r.user_key for r in manifest.split_records("test")]
        self.test_targets = np.array([r.targets for r in manifest.split_records("test")])
        self.predictions = 0.4 * self.test_targets + rng.normal(30, 8, self.test_targets.shape)

    def write_predictions(self, rows=None, name="p.jsonl"):
        rows = rows if rows is not None else [{"user_key": k, "prediction": list(map(float, v))}
                                              for k, v in zip(self.test_keys, self.predictions)]
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def rejected(self, pattern, rows):
        with self.assertRaisesRegex(h.AnalysisError, pattern):
            h.load_test_arrays(self.root / "m", self.hash, self.write_predictions(rows))

    def good_rows(self):
        return [{"user_key": k, "prediction": list(map(float, v))} for k, v in zip(self.test_keys, self.predictions)]

    def test_valid_input_aligns_with_the_manifest_and_uses_only_training_means(self):
        data = h.load_test_arrays(self.root / "m", self.hash, self.write_predictions(list(reversed(self.good_rows()))))
        self.assertTrue(np.allclose(data["predictions"], self.predictions))
        self.assertTrue(np.allclose(data["targets"], self.test_targets))
        self.assertTrue(np.allclose(data["baseline"], self.targets[:14].mean(axis=0)))
        self.assertEqual(data["train_users"], 14)

    def test_invalid_predictions_are_rejected_without_leaking_values(self):
        rows = self.good_rows()
        self.rejected("29 predictions", rows[:-1])
        self.rejected("repeats a user", rows[:-1] + [rows[0]])
        self.rejected("differ from the test split", rows[:-1] + [{**rows[-1], "user_key": "u_" + "0" * 32}])
        for bad in (None, "x", float("nan"), float("inf"), True):
            broken = [{**rows[0], "prediction": [bad] + rows[0]["prediction"][1:]}] + rows[1:]
            with self.assertRaisesRegex(h.AnalysisError, "nonfinite|malformed"):
                h.load_test_arrays(self.root / "m", self.hash, self.write_predictions(broken))
        self.rejected("wrong shape", [{**rows[0], "prediction": [1.0, 2.0]}] + rows[1:])
        path = self.write_predictions(rows)
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(h.AnalysisError, "empty"):
            h.load_test_arrays(self.root / "m", self.hash, path)

    def test_manifest_must_match_its_hash(self):
        with self.assertRaises(Exception):
            h.load_test_arrays(self.root / "m", "0" * 64, self.write_predictions())

    def summary_for(self, predictions, *, full=True):
        base = self.targets[:14].mean(axis=0)
        values = h.trait_metrics(predictions, self.test_targets, base)
        traits = ["O", "C", "E", "A", "N"]
        test = {
            "macro_pearson": values["pearson"].mean(), "macro_mae": values["mae"].mean(), "macro_rmse": values["rmse"].mean(),
            "spearman": {**dict(zip(traits, values["spearman"])), "macro": values["spearman"].mean()},
            "pearson": dict(zip(traits, values["pearson"])),
            "train_mean_baseline": {"mae": dict(zip(traits, values["baseline_mae"])),
                                    "rmse": dict(zip(traits, values["baseline_rmse"]))}}
        summary = {"test": test}
        if full:
            test.update({"mae": dict(zip(traits, values["mae"])), "rmse": dict(zip(traits, values["rmse"])),
                         "num_users": TEST_USERS,
                         "coverage": {"requested": TEST_USERS, "eligible": TEST_USERS, "predicted": TEST_USERS,
                                      "failed": 0, "coverage_eligible": 1.0, "coverage_requested": 1.0}})
            summary["manifest_sha256"] = self.hash
        return summary

    def run_with(self, summary, **kw):
        path = self.root / "s.json"
        path.write_text(json.dumps(summary, default=float))
        return h.run(self.root / "m", self.hash, self.write_predictions(), path,
                     bootstrap_resamples=kw.get("b", 20), permutations=kw.get("p", 20))

    def test_end_to_end_and_reproduction_check(self):
        report = self.run_with(self.summary_for(self.predictions), b=300, p=300)
        self.assertEqual(report["inputs"]["test_users"], TEST_USERS)
        repro = report["reproduction_of_recorded_metrics"]
        self.assertLess(repro["correlations"]["largest_absolute_difference"], 1e-9)
        self.assertLess(repro["score_scale"]["largest_absolute_difference"], 1e-9)
        self.assertGreater(repro["score_scale"]["metrics_compared"], 20)  # per-trait MAE and RMSE included
        self.assertEqual(report["test_summary_checks"]["fields_checked"], ["manifest_sha256", "num_users", "coverage"])
        self.assertEqual(set(report["permutation_tests"]["per_trait_pearson"]), set("OCEAN"))
        text = json.dumps(report)
        for key in self.test_keys:
            self.assertNotIn(key, text)
        with self.assertRaisesRegex(h.AnalysisError, "differ from the recorded"):
            self.run_with(self.summary_for(self.predictions + 1.0))

    def test_summary_without_optional_fields_is_still_accepted(self):
        report = self.run_with(self.summary_for(self.predictions, full=False))
        self.assertEqual(report["test_summary_checks"]["fields_checked"], [])

    def test_summary_must_belong_to_this_manifest_and_these_predictions(self):
        good = self.summary_for(self.predictions)
        wrong_hash = {**good, "manifest_sha256": "1" * 64}
        with self.assertRaisesRegex(h.AnalysisError, "different manifest hash"):
            self.run_with(wrong_hash)
        wrong_users = json.loads(json.dumps(good, default=float))
        wrong_users["test"]["num_users"] = TEST_USERS + 1
        with self.assertRaisesRegex(h.AnalysisError, "declares 31 evaluated users"):
            self.run_with(wrong_users)
        for field, value in (("predicted", TEST_USERS - 1), ("failed", 1), ("coverage_requested", 0.9),
                             ("requested", TEST_USERS + 5)):
            broken = json.loads(json.dumps(good, default=float))
            broken["test"]["coverage"][field] = value
            with self.assertRaisesRegex(h.AnalysisError, "coverage is inconsistent"):
                self.run_with(broken)

    def test_per_trait_scale_metrics_are_verified_with_the_documented_tolerance(self):
        for name, location in (("mae", ("test", "mae", "C")), ("rmse", ("test", "rmse", "N")),
                               ("baseline mae", ("test", "train_mean_baseline", "mae", "O")),
                               ("baseline rmse", ("test", "train_mean_baseline", "rmse", "E"))):
            summary = json.loads(json.dumps(self.summary_for(self.predictions), default=float))
            node = summary
            for part in location[:-1]:
                node = node[part]
            node[location[-1]] += 5e-6       # float32-sized noise: accepted
            self.run_with(summary)
            node[location[-1]] += 1e-4       # a real discrepancy: rejected
            with self.assertRaisesRegex(h.AnalysisError, "score_scale"):
                self.run_with(summary)
        summary = json.loads(json.dumps(self.summary_for(self.predictions), default=float))
        summary["test"]["pearson"]["A"] += 1e-4
        with self.assertRaisesRegex(h.AnalysisError, "correlations"):
            self.run_with(summary)

    def test_undefined_correlation_must_be_undefined_in_both(self):
        pred = self.predictions.copy()
        pred[:, 2] = 3.0
        summary = self.summary_for(pred)
        summary["test"]["macro_pearson"] = None
        summary["test"]["pearson"]["E"] = None
        summary["test"]["spearman"]["E"] = None
        summary["test"]["spearman"]["macro"] = None
        rows = [{"user_key": k, "prediction": list(map(float, v))} for k, v in zip(self.test_keys, pred)]
        path = self.root / "s.json"
        path.write_text(json.dumps(summary, default=float))
        report = h.run(self.root / "m", self.hash, self.write_predictions(rows), path,
                       bootstrap_resamples=20, permutations=20)
        self.assertIsNone(report["point_estimates"]["pearson"]["macro"])
        summary["test"]["pearson"]["E"] = 0.1  # recorded value although the correlation is undefined
        path.write_text(json.dumps(summary, default=float))
        with self.assertRaisesRegex(h.AnalysisError, "correlations"):
            h.run(self.root / "m", self.hash, self.write_predictions(rows), path, bootstrap_resamples=5, permutations=5)

    def test_command_line_writes_aggregates_only(self):
        predictions = self.write_predictions()
        summary, output = self.root / "s.json", self.root / "out.json"
        summary.write_text(json.dumps(self.summary_for(self.predictions), default=float))
        argv = ["--manifest-dir", str(self.root / "m"), "--manifest-hash", self.hash, "--predictions", str(predictions),
                "--test-summary", str(summary), "--output", str(output), "--bootstrap-resamples", "50", "--permutations", "50"]
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(h.main(argv), 0)
        self.assertEqual(json.loads(output.read_text())["bootstrap"]["resamples"], 50)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(h.main(argv[:3] + ["0" * 64] + argv[4:]), 1)


if __name__ == "__main__":
    unittest.main()
