"""Verify and compare finished validation runs of F0, F1 and F2 (aggregate summaries only).

    python -m src.finetune.validation_comparison --runs-dir RUNS --manifest-hash H --output-dir OUT

Reads ``summary.json`` and ``sessions.jsonl`` of every run directory, checks that the runs are consistent
with each other and with the planned experiment, and writes ``validation_results.json`` and
``validation_results.csv``. Nothing participant-level is read. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

TRAITS = ("O", "C", "E", "A", "N")
VARIANTS = {"frozen": "F0", "partial": "F1", "lora": "F2"}
SEEDS = (42, 43, 44)
EXPECTED_TRAINABLE = {"frozen": 5381, "partial": 14181125, "lora": 300293}
EXPECTED_LORA_TRAINABLE = {"frozen": 0, "partial": 0, "lora": 294912}
EXPECTED_CONFIG = {
    "head_lr": 0.001, "weight_decay": 0.01, "dropout": 0.1, "loss": "mse", "max_epochs": 10, "patience": 3,
    "min_delta": 0.0001, "primary_metric": "macro_pearson", "effective_batch_size": 16, "physical_batch_size": 8,
    "gradient_clip_norm": 1.0, "precision": "fp32", "shuffle": True, "score_min": 0.0, "score_max": 100.0,
    "backbone": "FacebookAI/roberta-base",
}
EXPECTED_MODE_CONFIG = {
    "frozen": {"unfreeze_last_k": None, "lora_lr": None, "lora_r": None},
    "partial": {"unfreeze_last_k": 2, "encoder_lr": 2e-5, "lora_lr": None, "lora_r": None},
    "lora": {"unfreeze_last_k": None, "lora_lr": 1e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
             "lora_target_modules": ["query", "value"]},
}
MIB_PER_GIB = 1024.0
REPLACED_COMMIT_NOTE = (
    "The cluster copy had no git metadata, so every summary records git_commit 'unknown' and the field is left "
    "as recorded. The commit below is the one named by the recorded code-transfer procedure; the runtime did not "
    "verify it.")


class ConsistencyError(ValueError):
    """The runs are not what the experiment plan says. The message lists every problem found."""


def _same(a: Any, b: Any) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) if isinstance(a, float) or isinstance(b, float) else a == b


def load_runs(runs_dir: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    for directory in sorted(Path(runs_dir).iterdir()):
        summary_file = directory / "summary.json"
        if not summary_file.is_file():
            continue
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        sessions_file = directory / "sessions.jsonl"
        sessions = ([json.loads(line) for line in sessions_file.read_text().splitlines() if line.strip()]
                    if sessions_file.is_file() else [])
        key = (summary["mode"], summary["seed"])
        if key in runs:
            raise ConsistencyError(f"two run directories for {key[0]} seed {key[1]}")
        runs[key] = {"name": directory.name, "summary": summary, "sessions": sessions}
    return runs


def check_runs(runs: Mapping[tuple[str, int], Mapping[str, Any]], manifest_hash: str) -> list[str]:
    problems: list[str] = []
    expected_keys = {(m, s) for m in VARIANTS for s in SEEDS}
    for key in sorted(expected_keys - set(runs)):
        problems.append(f"missing run {key[0]} seed {key[1]}")
    for key in sorted(set(runs) - expected_keys):
        problems.append(f"unexpected run {key[0]} seed {key[1]}")
    reference: dict[str, Any] = {}
    for key in sorted(runs):
        mode, seed = key
        run, summary = runs[key], runs[key]["summary"]
        label = f"{VARIANTS.get(mode, mode)} seed {seed}"

        def need(condition: bool, text: str) -> None:
            if not condition:
                problems.append(f"{label}: {text}")

        history, sessions, config = summary["history"], run["sessions"], summary["config"]
        epochs = [row["epoch"] for row in history]
        need(epochs == list(range(1, len(epochs) + 1)), "history epochs are not 1..n exactly once")
        need(summary["epochs_run"] == len(history), "epochs_run differs from the history length")
        need([s["epoch"] for s in sessions] == epochs, "sessions.jsonl epochs differ from the history")
        scores = [row["val_macro_pearson"] for row in history]
        need(all(isinstance(v, float) and math.isfinite(v) for v in scores), "a validation score is undefined")
        if scores and all(isinstance(v, float) for v in scores):
            best = max(range(len(scores)), key=lambda i: scores[i])
            need(summary["best_epoch"] == best + 1, "best_epoch is not the highest validation epoch")
            need(_same(summary["best_val_macro_pearson"], scores[best]), "best score differs from the history")
            need(_same(summary["validation"]["macro_pearson"], summary["best_val_macro_pearson"]) or
                 math.isclose(summary["validation"]["macro_pearson"], summary["best_val_macro_pearson"], abs_tol=1e-6),
                 "re-evaluated best checkpoint differs from the recorded best score")
        stopped_by_patience = summary["epochs_run"] - summary["best_epoch"] >= config["patience"]
        need(summary["stopped_early"] == stopped_by_patience and
             (stopped_by_patience or summary["epochs_run"] == config["max_epochs"]),
             "stopping does not follow patience or the epoch limit")
        steps_per_epoch = math.ceil(summary["users"]["train"]["eligible"] / config["effective_batch_size"])
        need(summary["optimizer_steps"] == steps_per_epoch * summary["epochs_run"],
             "optimizer steps differ from epochs times steps per epoch")
        need(summary["skipped_steps"] == 0, "skipped optimizer steps")
        for name, cohort in (("train", summary["users"]["train"]), ("validation", summary["users"]["validation"])):
            need(cohort["requested"] == cohort["eligible"] and not any(cohort["excluded"].values()),
                 f"{name} users were excluded")
        cov = summary["validation"]["coverage"]
        need(cov["predicted"] == cov["requested"] == 172 and cov["failed"] == 0 and cov["coverage_requested"] == 1.0,
             "validation coverage is not 100%")
        need(summary["parameters"]["trainable_total"] == EXPECTED_TRAINABLE.get(mode), "trainable parameters differ")
        need(summary["parameters"]["trainable_lora"] == EXPECTED_LORA_TRAINABLE.get(mode), "LoRA parameters differ")
        need(config["mode"] == mode and config["seed"] == seed, "config mode or seed differ from the summary")
        for name, value in {**EXPECTED_CONFIG, **EXPECTED_MODE_CONFIG.get(mode, {})}.items():
            actual = config.get(name)
            need(actual == value or (isinstance(value, float) and actual is not None and _same(actual, value))
                 or (isinstance(value, list) and list(actual or []) == value), f"config {name} differs from the plan")
        if mode == "frozen":
            need(config.get("encoder_lr") == 2e-5, "encoder_lr was changed")  # unused in F0 but recorded
        repro = summary["reproducibility"]
        need(repro["benchmark"]["manifest_sha256"] == manifest_hash, "manifest hash differs")
        need(repro["benchmark"]["status"] == "approved", "manifest was not approved")
        need(run["name"].endswith(manifest_hash[:8]), "run directory name does not carry the manifest hash")
        shared = {"benchmark": repro["benchmark"], "tokenizer": repro["tokenizer"], "weights": repro["weights"],
                  "environment": {k: v for k, v in repro["environment"].items() if k != "peft"}}
        for name, value in shared.items():
            if name not in reference:
                reference[name] = value
            elif reference[name] != value:
                problems.append(f"{label}: {name} identity differs from the other runs")
        need(summary["device"] == "NVIDIA GeForce RTX 4090", "device differs from the other runs")
    return problems


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values)}  # sample SD (n - 1)


def build_results(runs: Mapping[tuple[str, int], Mapping[str, Any]], manifest_hash: str, *,
                  source_commit: str | None = None, jobs: Sequence[Mapping[str, Any]] | None = None,
                  notes: Sequence[str] = ()) -> dict[str, Any]:
    problems = check_runs(runs, manifest_hash)
    if problems:
        raise ConsistencyError("; ".join(problems))
    per_run, variants = [], {}
    for mode, label in VARIANTS.items():
        rows = []
        for seed in SEEDS:
            summary, sessions = runs[(mode, seed)]["summary"], runs[(mode, seed)]["sessions"]
            val = summary["validation"]
            rows.append({
                "variant": label, "mode": mode, "seed": seed, "run": runs[(mode, seed)]["name"],
                "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                "stopped_early": summary["stopped_early"], "optimizer_steps": summary["optimizer_steps"],
                "skipped_steps": summary["skipped_steps"],
                "pearson": val["macro_pearson"], "spearman": val["spearman"]["macro"],
                "mae": val["macro_mae"], "rmse": val["macro_rmse"],
                "pearson_by_trait": {t: val["pearson"][t] for t in TRAITS},
                "coverage": val["coverage"]["coverage_requested"], "users": val["num_users"],
                "trainable_parameters": summary["parameters"]["trainable_total"],
                "total_parameters": summary["parameters"]["total"],
                "peak_allocated_gib": summary["peak_memory_mib"]["peak_allocated_mib"] / MIB_PER_GIB,
                "peak_reserved_gib": summary["peak_memory_mib"]["peak_reserved_mib"] / MIB_PER_GIB,
                "training_seconds": summary["runtime_seconds"]["training_epochs"],
                "seconds_per_epoch": summary["runtime_seconds"]["training_epochs"] / summary["epochs_run"],
                "recorded_epoch_seconds": sum(s["seconds"] for s in sessions),
            })
        per_run.extend(rows)
        aggregate: dict[str, Any] = {name: _mean_sd([r[name] for r in rows])
                                     for name in ("pearson", "spearman", "mae", "rmse")}
        aggregate["pearson_by_trait"] = {t: _mean_sd([r["pearson_by_trait"][t] for r in rows]) for t in TRAITS}
        aggregate["efficiency"] = {
            "trainable_parameters": rows[0]["trainable_parameters"],
            "mean_peak_allocated_gib": statistics.fmean(r["peak_allocated_gib"] for r in rows),
            "mean_peak_reserved_gib": statistics.fmean(r["peak_reserved_gib"] for r in rows),
            # Mean over seeds of each run's training seconds divided by its epochs.
            "mean_seconds_per_epoch": statistics.fmean(r["seconds_per_epoch"] for r in rows),
            "mean_total_training_seconds": statistics.fmean(r["training_seconds"] for r in rows),
            "mean_best_epoch": statistics.fmean(r["best_epoch"] for r in rows),
        }
        variants[label] = aggregate
    best_by_seed = {}  # which variant has the highest validation macro Pearson for each seed
    for seed in SEEDS:
        at = {r["variant"]: r["pearson"] for r in per_run if r["seed"] == seed}
        best_by_seed[str(seed)] = max(at, key=at.get)
    summary0 = runs[("frozen", 42)]["summary"]
    results = {
        "report": "architecture2_validation_comparison",
        "manifest_sha256": manifest_hash,
        "validation_users": 172, "train_users": summary0["users"]["train"]["eligible"],
        "seeds": list(SEEDS), "sd_definition": "sample standard deviation (n - 1) across the three seeds",
        "highest_validation_pearson_by_seed": best_by_seed,
        "variants": variants, "runs": per_run,
        "common_identity": {k: summary0["reproducibility"][k] for k in ("tokenizer", "weights")},
        "environment": summary0["reproducibility"]["environment"],
        "provenance": {
            "recorded_git_commit_in_summaries": sorted({r["summary"]["reproducibility"]["git_commit"]
                                                        for r in runs.values()}),
            "source_commit_of_code_transfer": source_commit,
            "source_commit_is_runtime_verified": False, "note": REPLACED_COMMIT_NOTE,
            # Evidence from a file-hash check of the cluster copy, taken from the jobs file when one is recorded.
            "cluster_file_checks": [dict(job) for job in (jobs or []) if job.get("stage") == "provenance check"]},
        "slurm_jobs": list(jobs or []),
        "notes": list(notes),
    }
    return results


CSV_COLUMNS = ["row_type", "variant", "seed", "best_epoch", "epochs_run", "optimizer_steps", "pearson", "spearman",
               "mae", "rmse", *[f"pearson_{t}" for t in TRAITS], "coverage", "trainable_parameters",
               "peak_allocated_gib", "peak_reserved_gib", "training_seconds", "seconds_per_epoch"]


def write_csv(results: Mapping[str, Any], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, CSV_COLUMNS)
        writer.writeheader()
        for r in results["runs"]:
            writer.writerow({"row_type": "run", **{k: r[k] for k in (
                "variant", "seed", "best_epoch", "epochs_run", "optimizer_steps", "pearson", "spearman", "mae", "rmse",
                "coverage", "trainable_parameters", "peak_allocated_gib", "peak_reserved_gib", "training_seconds",
                "seconds_per_epoch")}, **{f"pearson_{t}": r["pearson_by_trait"][t] for t in TRAITS}})
        for label, v in results["variants"].items():
            for kind in ("mean", "sd"):
                row = {"row_type": kind, "variant": label,
                       **{k: v[k][kind] for k in ("pearson", "spearman", "mae", "rmse")},
                       **{f"pearson_{t}": v["pearson_by_trait"][t][kind] for t in TRAITS}}
                if kind == "mean":
                    e = v["efficiency"]
                    row.update(trainable_parameters=e["trainable_parameters"], peak_allocated_gib=e["mean_peak_allocated_gib"],
                               peak_reserved_gib=e["mean_peak_reserved_gib"], training_seconds=e["mean_total_training_seconds"],
                               seconds_per_epoch=e["mean_seconds_per_epoch"], best_epoch=e["mean_best_epoch"])
                writer.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.finetune.validation_comparison",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--manifest-hash", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--jobs-file", help="JSON list of Slurm job records (aggregate, no personal data)")
    args = parser.parse_args(argv)
    try:
        jobs = json.loads(Path(args.jobs_file).read_text()) if args.jobs_file else None
        results = build_results(load_runs(args.runs_dir), args.manifest_hash, source_commit=args.source_commit,
                                jobs=jobs)
    except (ConsistencyError, OSError, KeyError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(results, out / "validation_results.csv")
    print(json.dumps({k: round(v["pearson"]["mean"], 6) for k, v in results["variants"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
