"""Synthetic tests for the nine-run validation comparison (no real results are used)."""

from __future__ import annotations

import copy
import csv
import tempfile
import unittest
from pathlib import Path

from src.finetune import validation_comparison as vc

HASH = "ab" * 32
TRAITS = vc.TRAITS


def make_run(mode: str, seed: int, scores: list[float], *, patience: int = 3, max_epochs: int = 10) -> dict:
    best = max(range(len(scores)), key=lambda i: scores[i])
    epochs = len(scores)
    config = {"mode": mode, "seed": seed, "patience": patience, **vc.EXPECTED_CONFIG,
              "max_epochs": max_epochs, "encoder_lr": 2e-5, **vc.EXPECTED_MODE_CONFIG[mode]}
    config["patience"] = patience
    summary = {
        "mode": mode, "seed": seed, "best_epoch": best + 1, "best_val_macro_pearson": scores[best],
        "epochs_run": epochs, "stopped_early": epochs - (best + 1) >= patience,
        "validation": {
            "num_users": 172, "macro_pearson": scores[best], "macro_mae": 26.0, "macro_rmse": 30.0,
            "pearson": {t: 0.2 for t in TRAITS}, "spearman": {**{t: 0.2 for t in TRAITS}, "macro": 0.21},
            "coverage": {"requested": 172, "predicted": 172, "failed": 0, "coverage_requested": 1.0}},
        "parameters": {"total": 10**8, "trainable_total": vc.EXPECTED_TRAINABLE[mode],
                       "trainable_lora": vc.EXPECTED_LORA_TRAINABLE[mode]},
        "runtime_seconds": {"training_epochs": 10.0 * epochs}, "device": "NVIDIA GeForce RTX 4090",
        "peak_memory_mib": {"peak_allocated_mib": 1024.0, "peak_reserved_mib": 2048.0},
        "optimizer_steps": 50 * epochs, "skipped_steps": 0,
        "users": {"train": {"requested": 800, "eligible": 800, "excluded": {"a": 0}},
                  "validation": {"requested": 172, "eligible": 172, "excluded": {"a": 0}}},
        "config": config,
        "reproducibility": {"git_commit": "unknown", "environment": {"torch": "x", "peft": mode},
                            "benchmark": {"manifest_sha256": HASH, "status": "approved"},
                            "tokenizer": {"sha": "t"}, "weights": {"sha": "w"}},
        "history": [{"epoch": i + 1, "val_macro_pearson": float(s)} for i, s in enumerate(scores)],
    }
    sessions = [{"epoch": i + 1, "seconds": 10.0} for i in range(epochs)]
    return {"name": f"{mode}_seed{seed}_{HASH[:8]}", "summary": summary, "sessions": sessions}


def make_runs() -> dict:
    runs = {}
    for k, mode in enumerate(vc.VARIANTS):
        for j, seed in enumerate(vc.SEEDS):
            base = 0.20 + 0.01 * k + 0.002 * j
            runs[(mode, seed)] = make_run(mode, seed, [base - 0.02, base, base - 0.01, base - 0.02, base - 0.03])
    return runs


class ValidationComparisonTest(unittest.TestCase):
    def test_consistent_runs_pass_and_aggregate(self):
        runs = make_runs()
        self.assertEqual(vc.check_runs(runs, HASH), [])
        result = vc.build_results(runs, HASH, source_commit="c" * 40)
        self.assertAlmostEqual(result["variants"]["F1"]["pearson"]["mean"],
                               sum(r["pearson"] for r in result["runs"] if r["variant"] == "F1") / 3)
        self.assertEqual(set(result["highest_validation_pearson_by_seed"].values()), {"F2"})
        self.assertFalse(result["provenance"]["source_commit_is_runtime_verified"])
        self.assertEqual(result["provenance"]["recorded_git_commit_in_summaries"], ["unknown"])
        self.assertAlmostEqual(result["variants"]["F0"]["efficiency"]["mean_seconds_per_epoch"], 10.0)
        self.assertAlmostEqual(result["variants"]["F0"]["efficiency"]["mean_peak_allocated_gib"], 1.0)

    def test_sample_sd(self):
        self.assertAlmostEqual(vc._mean_sd([1.0, 2.0, 3.0])["sd"], 1.0)

    def _violation(self, mutate, text):
        runs = make_runs()
        mutate(runs)
        problems = vc.check_runs(runs, HASH)
        self.assertTrue(any(text in p for p in problems), problems)
        with self.assertRaises(vc.ConsistencyError):
            vc.build_results(runs, HASH)

    def test_missing_run(self):
        self._violation(lambda r: r.pop(("lora", 44)), "missing run lora seed 44")

    def test_skipped_step(self):
        self._violation(lambda r: r[("partial", 43)]["summary"].update(skipped_steps=1), "skipped optimizer steps")

    def test_duplicate_epoch_in_history(self):
        def mutate(r):
            r[("partial", 44)]["summary"]["history"][3]["epoch"] = 3
        self._violation(mutate, "history epochs")

    def test_sessions_differ_from_history(self):
        self._violation(lambda r: r[("frozen", 42)]["sessions"].pop(), "sessions.jsonl epochs")

    def test_wrong_manifest_hash(self):
        def mutate(r):
            r[("frozen", 42)]["summary"]["reproducibility"]["benchmark"]["manifest_sha256"] = "00" * 32
        self._violation(mutate, "manifest hash differs")

    def test_coverage_below_full(self):
        def mutate(r):
            cov = r[("lora", 42)]["summary"]["validation"]["coverage"]
            cov.update(predicted=171, failed=1, coverage_requested=171 / 172)
        self._violation(mutate, "coverage")

    def test_config_change(self):
        self._violation(lambda r: r[("lora", 43)]["summary"]["config"].update(lora_r=16), "lora_r")

    def test_best_epoch_mismatch(self):
        self._violation(lambda r: r[("frozen", 43)]["summary"].update(best_epoch=1), "best_epoch")

    def test_optimizer_step_count(self):
        self._violation(lambda r: r[("frozen", 44)]["summary"].update(optimizer_steps=1), "optimizer steps")

    def test_different_weights_identity(self):
        def mutate(r):
            r[("partial", 42)]["summary"]["reproducibility"]["weights"] = {"sha": "other"}
        self._violation(mutate, "weights identity differs")

    def test_csv_output(self):
        result = vc.build_results(make_runs(), HASH)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            vc.write_csv(result, path)
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        kinds = [r["row_type"] for r in rows]
        self.assertEqual(kinds.count("run"), 9)
        self.assertEqual(kinds.count("mean"), 3)
        self.assertEqual(kinds.count("sd"), 3)


if __name__ == "__main__":
    unittest.main()
