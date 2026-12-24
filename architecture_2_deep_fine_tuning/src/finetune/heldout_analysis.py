"""Statistical analysis of one finished held-out evaluation: bootstrap intervals and permutation tests.

    python -m src.finetune.heldout_analysis --manifest-dir M --manifest-hash H \
        --predictions test_predictions.jsonl --test-summary test_summary.json --output statistical_results.json

Inputs: the approved manifest (validated with its expected hash), the participant-level predictions of the
selected model and its aggregate test summary. Only aggregate numbers are written. The predictions are read
locally and never copied. Needs NumPy.

Baseline: every user gets the mean of the *training* labels of each trait.
Bootstrap: users are resampled with replacement as whole units, so the five traits of a user stay paired.
Permutation: prediction vectors are shuffled among users with targets fixed (correlations), and model and
baseline errors are swapped within each user, all traits together (paired error differences).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..benchmark.contract import TRAIT_ORDER, load_manifest

BOOTSTRAP_SEED, PERMUTATION_SEED = 20261222, 20261223
BATCH = 250  # resamples per batch
TRAITS = list(TRAIT_ORDER)
QUANTITIES = ("pearson", "spearman", "mae", "rmse", "baseline_mae", "baseline_rmse")


class AnalysisError(ValueError):
    """Inputs are inconsistent. Messages hold counts only, never keys or values."""


# --- inputs -------------------------------------------------------------------

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_test_arrays(manifest_dir: str | Path, expected_hash: str, predictions_path: str | Path) -> dict[str, Any]:
    """Validated arrays: test predictions and targets in the manifest's order, and the training means."""
    manifest = load_manifest(manifest_dir, expected_hash=expected_hash, require_approved=True)
    test = manifest.split_records("test")
    train = manifest.split_records("train")
    if any(r.targets is None for r in test + train):
        raise AnalysisError("a train or test user has no targets")
    predictions: dict[str, list[float]] = {}
    with Path(predictions_path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                raise AnalysisError(f"predictions line {number} is empty")
            try:
                row = json.loads(line)
                key, values = row["user_key"], row["prediction"]
            except (ValueError, KeyError, TypeError):
                raise AnalysisError(f"predictions line {number} is malformed") from None
            if not isinstance(key, str) or not isinstance(values, list) or len(values) != len(TRAITS):
                raise AnalysisError(f"predictions line {number} has the wrong shape")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise AnalysisError(f"predictions line {number} has a missing or nonfinite value")
            if key in predictions:
                raise AnalysisError(f"predictions line {number} repeats a user")
            predictions[key] = [float(v) for v in values]
    expected = {r.user_key for r in test}
    if len(predictions) != len(expected):
        raise AnalysisError(f"{len(predictions)} predictions for {len(expected)} test users")
    if set(predictions) != expected:
        raise AnalysisError("the prediction users differ from the test split")
    order = [r.user_key for r in test]
    return {
        "manifest": manifest,
        "predictions": np.array([predictions[k] for k in order], dtype=np.float64),
        "targets": np.array([r.targets for r in test], dtype=np.float64),
        "baseline": np.mean(np.array([r.targets for r in train], dtype=np.float64), axis=0),
        "train_users": len(train),
    }


# --- metrics ------------------------------------------------------------------

def average_ranks(x: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Ranks along the last axis, ties given their average rank. Shape is kept."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    out = np.empty(flat.shape, dtype=np.float64)
    for start in range(0, flat.shape[0], chunk):
        block = flat[start:start + chunk]
        below = (block[:, None, :] < block[:, :, None]).sum(axis=-1)
        equal = (block[:, None, :] == block[:, :, None]).sum(axis=-1)
        out[start:start + chunk] = below + (equal + 1) / 2
    return out.reshape(shape)


def pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlation along axis -2 (users) for arrays [..., N, 5]; NaN where a variance is zero."""
    x = x - x.mean(axis=-2, keepdims=True)
    y = y - y.mean(axis=-2, keepdims=True)
    denominator = np.sqrt((x * x).sum(axis=-2) * (y * y).sum(axis=-2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, (x * y).sum(axis=-2) / denominator, np.nan)


def trait_metrics(pred: np.ndarray, target: np.ndarray, baseline: np.ndarray) -> dict[str, np.ndarray]:
    """The six per-trait quantities for arrays [..., N, 5]. ``baseline`` is [5] (training means)."""
    base = np.broadcast_to(baseline, pred.shape)
    err, berr = pred - target, base - target
    return {
        "pearson": pearson(pred, target),
        "spearman": pearson(np.swapaxes(average_ranks(np.swapaxes(pred, -1, -2)), -1, -2),
                            np.swapaxes(average_ranks(np.swapaxes(target, -1, -2)), -1, -2)),
        "mae": np.abs(err).mean(axis=-2), "rmse": np.sqrt((err ** 2).mean(axis=-2)),
        "baseline_mae": np.abs(berr).mean(axis=-2), "baseline_rmse": np.sqrt((berr ** 2).mean(axis=-2)),
    }


def macro(values: np.ndarray) -> np.ndarray:
    """Mean over the five traits. Like the benchmark definition (``src.finetune.metrics``), it is undefined
    (NaN) as soon as one trait value is undefined; fewer than five traits are never averaged."""
    return values.mean(axis=-1)


def summarize(per_trait: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-trait quantities plus the paired differences, all with a trailing trait axis of 5."""
    out = dict(per_trait)
    out["mae_difference"] = per_trait["mae"] - per_trait["baseline_mae"]
    out["rmse_difference"] = per_trait["rmse"] - per_trait["baseline_rmse"]
    return out


NAMES = QUANTITIES + ("mae_difference", "rmse_difference")


def point_estimates(pred: np.ndarray, target: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    values = summarize(trait_metrics(pred, target, baseline))
    return {name: {"macro": None if np.isnan(macro(v)) else float(macro(v)),
                   "per_trait": {t: (None if np.isnan(x) else float(x)) for t, x in zip(TRAITS, v)}}
            for name, v in values.items()}


# --- bootstrap and permutations -------------------------------------------------

def bootstrap(pred, target, baseline, *, resamples: int, seed: int = BOOTSTRAP_SEED, batch: int = BATCH) -> dict[str, Any]:
    n = pred.shape[0]
    rng = np.random.default_rng(seed)
    collected: dict[str, list[np.ndarray]] = {name: [] for name in NAMES}
    done = 0
    while done < resamples:
        size = min(batch, resamples - done)
        index = rng.integers(0, n, size=(size, n))
        values = summarize(trait_metrics(pred[index], target[index], baseline))
        for name in NAMES:
            collected[name].append(values[name])
        done += size
    result: dict[str, Any] = {"resamples": resamples, "seed": seed, "interval": "percentile 2.5 to 97.5",
                              "undefined_resamples": {}, "defined_macro_resamples": {},
                              "undefined_rule": "a macro draw is undefined if any of the five trait values is; "
                                                "undefined draws are excluded from the interval and counted"}
    for name in NAMES:
        draws = np.concatenate(collected[name])
        macros = macro(draws)  # NaN when any of the five traits is undefined in that resample
        undefined = int(np.isnan(macros).sum())
        result["undefined_resamples"][name] = undefined  # macro draws excluded from the macro interval
        result["defined_macro_resamples"][name] = int(macros.size - undefined)

        def interval(sample: np.ndarray) -> list[float] | None:
            sample = sample[~np.isnan(sample)]
            return None if sample.size == 0 else [float(v) for v in np.percentile(sample, [2.5, 97.5])]

        result[name] = {"macro": interval(macros),
                        "per_trait": {t: interval(draws[:, i]) for i, t in enumerate(TRAITS)}}
    return result


def holm(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def permutation_tests(pred, target, baseline, *, permutations: int, seed: int = PERMUTATION_SEED,
                      batch: int = BATCH) -> dict[str, Any]:
    n = pred.shape[0]
    observed = trait_metrics(pred, target, baseline)
    r_obs = observed["pearson"]
    defined = ~np.isnan(r_obs)
    r_macro = float(r_obs.mean())  # NaN if any trait correlation is undefined
    mae_obs = float(observed["mae"].mean() - observed["baseline_mae"].mean())
    rmse_obs = float(observed["rmse"].mean() - observed["baseline_rmse"].mean())

    err_abs, base_abs = np.abs(pred - target), np.abs(baseline - target)
    err_sq, base_sq = (pred - target) ** 2, (baseline - target) ** 2
    per_user_gap = (err_abs - base_abs).mean(axis=1)  # macro MAE gap contribution of each user
    tolerance = 1e-12
    extreme_trait, extreme_macro, extreme_mae, extreme_rmse = np.zeros(5, int), 0, 0, 0
    rng = np.random.default_rng(seed)
    done = 0
    while done < permutations:
        size = min(batch, permutations - done)
        order = np.argsort(rng.random((size, n)), axis=1)      # shuffles whole prediction vectors
        swap = rng.random((size, n)) < 0.5                     # swaps model and baseline within a user
        r = pearson(pred[order], np.broadcast_to(target, (size, n, 5)))
        with np.errstate(invalid="ignore"):
            extreme_trait += (np.abs(r) >= np.abs(r_obs) - tolerance).sum(axis=0)  # False where undefined
            extreme_macro += int((np.abs(r.mean(axis=1)) >= abs(r_macro) - tolerance).sum())
        gap = (np.where(swap, -1.0, 1.0) * per_user_gap).mean(axis=1)
        extreme_mae += int((np.abs(gap) >= abs(mae_obs) - tolerance).sum())
        model_sq = np.where(swap[:, :, None], base_sq, err_sq)
        other_sq = np.where(swap[:, :, None], err_sq, base_sq)
        diff = np.sqrt(model_sq.mean(axis=1)).mean(axis=1) - np.sqrt(other_sq.mean(axis=1)).mean(axis=1)
        extreme_rmse += int((np.abs(diff) >= abs(rmse_obs) - tolerance).sum())
        done += size

    def p(count) -> float:
        return float((int(count) + 1) / (permutations + 1))

    # An undefined observed correlation gets no p-value; Holm then covers the defined traits only.
    raw = {i: p(extreme_trait[i]) for i in range(5) if defined[i]}
    adjusted = dict(zip(raw, holm(list(raw.values())))) if raw else {}
    return {
        "permutations": permutations, "seed": seed, "correction": "(extreme + 1) / (permutations + 1), two-sided",
        "holm_family": [TRAITS[i] for i in raw],
        "macro_pearson": ({"estimate": r_macro, "p": p(extreme_macro)} if defined.all()
                          else {"estimate": None, "p": None, "note": "undefined: at least one trait correlation is undefined"}),
        "per_trait_pearson": {t: ({"estimate": float(r_obs[i]), "p": raw[i], "p_holm": adjusted[i]} if defined[i]
                                  else {"estimate": None, "p": None, "p_holm": None}) for i, t in enumerate(TRAITS)},
        "paired_mae_difference": {"estimate": mae_obs, "p": p(extreme_mae)},
        "paired_rmse_difference": {"estimate": rmse_obs, "p": p(extreme_rmse)},
    }


# --- reproduction of the recorded test summary ------------------------------------

CORRELATION_TOLERANCE = 1e-6   # correlations are unitless and computed in float64 on both sides
SCORE_TOLERANCE = 1e-5         # score-scale metrics: the recorded baseline came from float32 training means


def _undefined_equal(computed: float | None, recorded: float | None) -> bool:
    return computed is None and recorded is None


def compare_with_summary(point: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """Largest absolute differences between the recomputed metrics and those recorded at evaluation time.

    Correlations (macro and per trait) are compared with a unitless tolerance and the score-scale metrics (MAE,
    RMSE and the training-mean baseline, macro and per trait) with an absolute tolerance in score points. An
    undefined value must be undefined on both sides. Per-trait MAE and RMSE are compared when the summary
    records them (summaries of other architectures may omit them).
    """
    test = summary["test"]
    base = test["train_mean_baseline"]
    correlation: dict[str, tuple[Any, Any]] = {
        "macro_pearson": (point["pearson"]["macro"], test["macro_pearson"]),
        "macro_spearman": (point["spearman"]["macro"], test["spearman"]["macro"]),
    }
    score: dict[str, tuple[Any, Any]] = {
        "macro_mae": (point["mae"]["macro"], test["macro_mae"]),
        "macro_rmse": (point["rmse"]["macro"], test["macro_rmse"]),
        "baseline_macro_mae": (point["baseline_mae"]["macro"], float(np.mean(list(base["mae"].values())))),
        "baseline_macro_rmse": (point["baseline_rmse"]["macro"], float(np.mean(list(base["rmse"].values())))),
    }
    for trait in TRAITS:
        correlation[f"pearson_{trait}"] = (point["pearson"]["per_trait"][trait], test["pearson"][trait])
        correlation[f"spearman_{trait}"] = (point["spearman"]["per_trait"][trait], test["spearman"][trait])
        score[f"baseline_mae_{trait}"] = (point["baseline_mae"]["per_trait"][trait], base["mae"][trait])
        score[f"baseline_rmse_{trait}"] = (point["baseline_rmse"]["per_trait"][trait], base["rmse"][trait])
        for name in ("mae", "rmse"):
            if isinstance(test.get(name), Mapping) and trait in test[name]:
                score[f"{name}_{trait}"] = (point[name]["per_trait"][trait], test[name][trait])

    def largest(group: Mapping[str, tuple[Any, Any]]) -> tuple[float, str]:
        differences = {}
        for key, (computed, recorded) in group.items():
            if _undefined_equal(computed, recorded):
                differences[key] = 0.0
            elif computed is None or recorded is None:
                differences[key] = math.inf
            else:
                differences[key] = abs(float(computed) - float(recorded))
        worst = max(differences, key=differences.get)
        return differences[worst], worst

    c_diff, c_name = largest(correlation)
    s_diff, s_name = largest(score)
    return {"correlations": {"largest_absolute_difference": c_diff, "worst_metric": c_name,
                             "metrics_compared": len(correlation), "tolerance": CORRELATION_TOLERANCE},
            "score_scale": {"largest_absolute_difference": s_diff, "worst_metric": s_name,
                            "metrics_compared": len(score), "tolerance": SCORE_TOLERANCE}}


def check_test_summary(summary: Mapping[str, Any], manifest_hash: str, matched_predictions: int) -> dict[str, Any]:
    """Consistency of the recorded test summary with the manifest and the matched predictions.

    ``manifest_sha256``, ``test.num_users`` and ``test.coverage`` are checked when the summary declares them, so
    synthetic fixtures and summaries of other architectures that omit a field remain usable. Declared values
    must agree; the result lists which fields were checked.
    """
    checked: list[str] = []
    if "manifest_sha256" in summary:
        if summary["manifest_sha256"] != manifest_hash:
            raise AnalysisError("the test summary was produced with a different manifest hash")
        checked.append("manifest_sha256")
    test = summary["test"]
    if "num_users" in test:
        if test["num_users"] != matched_predictions:
            raise AnalysisError(f"the test summary declares {test['num_users']} evaluated users but "
                                f"{matched_predictions} predictions matched the test split")
        checked.append("num_users")
    coverage = test.get("coverage")
    if coverage is not None:
        problems = []
        if coverage.get("predicted") != matched_predictions:
            problems.append("predicted users differ from the matched predictions")
        if coverage.get("failed", 0) != 0:
            problems.append("failed users are recorded")
        requested, predicted = coverage.get("requested"), coverage.get("predicted")
        for field in ("coverage_requested", "coverage_eligible"):
            if field in coverage and requested and not math.isclose(coverage[field], predicted / requested, abs_tol=1e-9):
                problems.append(f"{field} is not predicted / requested")
        if requested is not None and requested != matched_predictions:
            problems.append("requested users differ from the matched predictions")
        if problems:
            raise AnalysisError("test summary coverage is inconsistent: " + "; ".join(problems))
        checked.append("coverage")
    return {"fields_checked": checked}


def run(manifest_dir, manifest_hash, predictions, test_summary, *, bootstrap_resamples=20000,
        permutations=20000) -> dict[str, Any]:
    data = load_test_arrays(manifest_dir, manifest_hash, predictions)
    pred, target, baseline = data["predictions"], data["targets"], data["baseline"]
    summary = json.loads(Path(test_summary).read_text(encoding="utf-8"))
    summary_checks = check_test_summary(summary, manifest_hash, int(pred.shape[0]))
    point = point_estimates(pred, target, baseline)
    check = compare_with_summary(point, summary)
    for group in ("correlations", "score_scale"):
        if check[group]["largest_absolute_difference"] > check[group]["tolerance"]:
            raise AnalysisError(f"the recomputed metrics differ from the recorded test summary by "
                                f"{check[group]['largest_absolute_difference']:.3g} "
                                f"(metric {check[group]['worst_metric']}, {group})")
    return {
        "report": "heldout_statistical_analysis",
        "inputs": {"manifest_sha256": manifest_hash, "test_users": int(pred.shape[0]),
                   "train_users_for_baseline": data["train_users"],
                   "predictions_file_sha256": sha256_file(predictions),
                   "test_summary_sha256": sha256_file(test_summary)},
        "test_summary_checks": summary_checks,
        "baseline": "constant prediction: mean training label of each trait",
        "reproduction_of_recorded_metrics": check,
        "point_estimates": point,
        "bootstrap": bootstrap(pred, target, baseline, resamples=bootstrap_resamples),
        "permutation_tests": permutation_tests(pred, target, baseline, permutations=permutations),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
        "notes": [
            "Intervals and p-values condition on the selected checkpoint and this held-out cohort. They do not "
            "capture uncertainty across training seeds or alternative data splits.",
            "Monte Carlo results depend on the random generator and on the batch layout (250 per batch, "
            "permutations and swaps interleaved); another implementation gives slightly different values.",
            "A macro correlation is undefined if any of the five trait correlations is undefined.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.finetune.heldout_analysis", description=__doc__.split("\n")[0])
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--manifest-hash", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--test-summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=20000)
    args = parser.parse_args(argv)
    try:
        report = run(args.manifest_dir, args.manifest_hash, args.predictions, args.test_summary,
                     bootstrap_resamples=args.bootstrap_resamples, permutations=args.permutations)
    except (AnalysisError, OSError, KeyError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    macro_p = report["permutation_tests"]["macro_pearson"]
    reproduction = report["reproduction_of_recorded_metrics"]
    print(json.dumps({"macro_pearson": macro_p["estimate"], "p": macro_p["p"],
                      "reproduction_difference_correlations": reproduction["correlations"]["largest_absolute_difference"],
                      "reproduction_difference_score_scale": reproduction["score_scale"]["largest_absolute_difference"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
