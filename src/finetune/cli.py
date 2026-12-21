"""Command line over ``production_run``: train, data statistics, final test, comparison.

    python -m src.finetune.cli train         --mode frozen|partial|lora ...
    python -m src.finetune.cli data-stats    ...   chunks per user (train and validation)
    python -m src.finetune.cli evaluate-test ...   once, after model selection
    python -m src.finetune.cli compare       RUN_DIR ...

Every printed line and summary file is aggregate. Run directories must be
outside git working trees.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

from ..benchmark.contract import TRAIT_ORDER, load_manifest
from .artifacts import tokenizer_identity
from .backbone import build_production_regressor
from .benchmark_adapter import benchmark_identity, build_dataset
from .checkpointing import BEST_NAME, LAST_NAME, load_checkpoint, prepare_directory
from .collator import UserBatchCollator
from .config import TrainingConfig
from .metrics import regression_metrics
from .normalization import ScoreNormalizer
from .roberta_tokenizer import load_roberta_tokenizer
from .training import Evaluation, environment, evaluate, load_model_weights, production_run

SUMMARY_NAME, TEST_SUMMARY_NAME, SESSIONS_NAME = "summary.json", "test_summary.json", "sessions.jsonl"
ROOT = Path(__file__).resolve().parents[2]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _ranks(values: torch.Tensor) -> torch.Tensor:
    """Ranks with ties averaged."""
    _, inverse, counts = torch.unique(values, sorted=True, return_inverse=True, return_counts=True)
    ends = torch.cumsum(counts, 0).double()
    return (ends - (counts.double() - 1) / 2)[inverse]


def spearman(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float | None]:
    ranked = [torch.stack([_ranks(x[:, i]) for i in range(x.shape[1])], dim=1) for x in (predictions, targets)]
    values = regression_metrics(*ranked).pearson
    defined = [v for v in values.values() if v is not None]
    return {**values, "macro": sum(defined) / len(defined) if len(defined) == len(TRAIT_ORDER) else None}


def _targets(dataset) -> torch.Tensor:
    return torch.tensor([dataset[i].target for i in range(len(dataset)) if dataset[i].target is not None],
                        dtype=torch.float32)


def report_metrics(result: Evaluation, dataset, train) -> dict[str, Any]:
    """Model metrics next to the predict-the-training-mean baseline."""
    by_id = {dataset[i].user_id: dataset[i].target for i in range(len(dataset))}
    truth = torch.tensor([by_id[u] for u in result.user_ids], dtype=torch.float32)
    mean = _targets(train).mean(dim=0)
    error = mean.expand_as(truth) - truth
    metrics = result.metrics.to_dict()
    return {
        **metrics,
        "spearman": spearman(result.predictions, truth),
        "train_mean_baseline": {
            "mae": dict(zip(TRAIT_ORDER, error.abs().mean(dim=0).tolist())),
            "rmse": dict(zip(TRAIT_ORDER, error.square().mean(dim=0).sqrt().tolist())),
        },
        "coverage": result.coverage_report(),
    }


def _config(args: argparse.Namespace) -> TrainingConfig:
    values: dict[str, Any] = {"mode": args.mode, "precision": args.precision, "seed": args.seed}
    if args.mode == "partial":
        values["unfreeze_last_k"] = 2
    if args.mode == "frozen" and args.encoder_lr is not None:
        raise ValueError("--encoder-lr has no effect in frozen mode")
    for name in ("encoder_lr", "head_lr", "lora_lr", "physical_batch_size", "effective_batch_size",
                 "max_epochs", "patience"):
        if getattr(args, name) is not None:
            values[name] = getattr(args, name)
    return TrainingConfig(**values)


def _device_memory(device: torch.device) -> dict[str, float] | None:
    if device.type != "cuda":
        return None
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}


def train(args: argparse.Namespace) -> dict[str, Any]:
    config = _config(args)
    device = torch.device(args.device)
    directory = prepare_directory(args.output_dir)
    last, best = directory / LAST_NAME, directory / BEST_NAME
    if args.resume == "never" and (last.exists() or best.exists()):
        raise ValueError("the output directory already holds a run")
    if best.exists() and not last.exists():
        best.unlink()  # stopped inside the first epoch, between the two writes
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.monotonic()
    run = production_run(config, manifest_dir=args.manifest_dir, expected_manifest_hash=args.manifest_hash,
                         encoder_dir=args.encoder_dir, tokenizer_dir=args.tokenizer_dir,
                         checkpoint_dir=directory, device=device)
    setup_seconds = time.monotonic() - started

    result = None
    while True:  # one epoch per call: progress is visible and each epoch is timed
        if last.exists():
            done = load_checkpoint(last)
            if done["early_stopping"]["bad_epochs"] >= config.patience or done["epoch"] >= config.max_epochs:
                if result is None:  # nothing left to train; fit() only reports
                    result = run.fit(resume=True, allow_environment_change=args.allow_environment_change)
                break
        epoch_started = time.monotonic()
        result = run.fit(resume=last.exists(), stop_after_epochs=1,
                         allow_environment_change=args.allow_environment_change)
        row = result.history[-1]
        record = {"epoch": row["epoch"], "seconds": round(time.monotonic() - epoch_started, 1),
                  "train_mse": row["train_mse"], "val_mse": row["val_mse"],
                  "val_macro_pearson": row["val_macro_pearson"], "finished": _now(),
                  "memory": _device_memory(device)}
        with (directory / SESSIONS_NAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    if result.best_epoch is None:
        raise RuntimeError("no epoch had a defined validation macro Pearson; there is no best model")
    # Evaluate the best checkpoint itself, not the weights of the final epoch.
    trainer = run.trainer
    payload = load_model_weights(trainer.model, best, source=trainer.source)
    if payload["epoch"] != result.best_epoch:
        raise RuntimeError("best.pt does not match the recorded best epoch; rerun this variant from scratch")
    evaluation = evaluate(trainer.model, run.validation, collator=trainer.collator, normalizer=trainer.normalizer,
                          batch_size=config.physical_batch_size, device=device, strict=True,
                          autocast_dtype=trainer.autocast_dtype)
    epochs = [json.loads(line) for line in (directory / SESSIONS_NAME).read_text().splitlines()]
    peaks = [e["memory"] for e in epochs if e["memory"]]
    parameters = trainer.model.parameter_report()
    provenance = payload["provenance"]
    summary = {
        "finished": _now(), "mode": config.mode, "seed": config.seed,
        "best_epoch": result.best_epoch, "best_val_macro_pearson": result.best_score,
        "epochs_run": len(result.history), "stopped_early": result.stopped_early,
        "validation": report_metrics(evaluation, run.validation, run.train),
        "parameters": {k: parameters[k] for k in (
            "total", "frozen", "trainable_total", "trainable_lora", "trainable_head", "trainable_percent")},
        "runtime_seconds": {"training_epochs": sum(e["seconds"] for e in epochs),
                            "setup_last_session": round(setup_seconds, 1)},
        "device": payload["environment"].get("gpu", payload["environment"]["device"]),
        "peak_memory_mib": None if not peaks else {k: max(p[k] for p in peaks) for k in peaks[0]},
        "optimizer_steps": result.global_step, "skipped_steps": result.skipped_steps,
        "users": result.cohorts,
        "config": config.to_dict(),
        "reproducibility": {"git_commit": _commit(), "environment": payload["environment"],
                            "benchmark": provenance["benchmark"], "tokenizer": provenance["tokenizer"],
                            "weights": provenance["source"]},
        "history": [{k: row[k] for k in ("epoch", "train_mse", "val_mse", "val_macro_pearson")}
                    for row in result.history],
    }
    _write_json(directory / SUMMARY_NAME, summary)
    print(json.dumps({k: summary[k] for k in ("mode", "best_epoch", "best_val_macro_pearson", "peak_memory_mib")}))
    return summary


def evaluate_test(args: argparse.Namespace) -> dict[str, Any]:
    """The final test evaluation of one finished run. Never used for selection."""
    if not args.confirm_final_test:
        raise ValueError("pass --confirm-final-test once all model selection is finished")
    directory = Path(args.run_dir).expanduser()
    target = directory / TEST_SUMMARY_NAME
    if target.exists():
        raise ValueError(f"{TEST_SUMMARY_NAME} already exists; the test split is evaluated once per run")
    if not (directory / SUMMARY_NAME).is_file():
        raise ValueError("training has not finished in this run directory")
    device = torch.device(args.device)
    payload = load_checkpoint(directory / BEST_NAME)
    provenance = payload["provenance"]
    config = TrainingConfig.from_dict(provenance["config"])
    manifest = load_manifest(args.manifest_dir, expected_hash=args.manifest_hash, require_approved=True)
    identity = tokenizer_identity(args.tokenizer_dir)
    if provenance["benchmark"] != benchmark_identity(manifest) or provenance["tokenizer"] != identity:
        raise ValueError("the manifest or tokenizer differs from the one this run was trained with")
    tokenizer = load_roberta_tokenizer(args.tokenizer_dir)
    model, source = build_production_regressor(
        args.encoder_dir, mode=config.mode, head_seed=config.seed, unfreeze_last_k=config.unfreeze_last_k,
        dropout=config.dropout, lora=config.lora_settings())
    load_model_weights(model, directory / BEST_NAME, source=source)
    model.to(device)
    data = {split: build_dataset(manifest, split, tokenizer, 512, tokenizer_identity=identity,
                                 final_evaluation=split == "test")
            for split in ("train", "test")}
    result = evaluate(model, data["test"], collator=UserBatchCollator(tokenizer.pad_token_id, supervised=True),
                      normalizer=ScoreNormalizer(config.score_min, config.score_max),
                      batch_size=config.physical_batch_size, device=device, strict=True)
    if result.metrics is None:
        raise RuntimeError("test metrics are undefined")
    summary = {"finished": _now(), "mode": config.mode, "seed": config.seed, "best_epoch": payload["epoch"],
               "manifest_sha256": args.manifest_hash, "test": report_metrics(result, data["test"], data["train"])}
    if args.save_predictions:  # participant-level: keep it with the manifest, never in git
        with (directory / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for user, prediction in zip(result.user_ids, result.predictions.tolist()):
                handle.write(json.dumps({"user_key": user, "prediction": prediction}) + "\n")
    _write_json(target, summary)
    print(json.dumps(summary, indent=2))
    return summary


def data_stats(args: argparse.Namespace) -> dict[str, Any]:
    """Chunks per user after real tokenization: what decides GPU memory."""
    manifest = load_manifest(args.manifest_dir, expected_hash=args.manifest_hash)
    identity = tokenizer_identity(args.tokenizer_dir)
    tokenizer = load_roberta_tokenizer(args.tokenizer_dir)
    out: dict[str, Any] = {"manifest_status": manifest.status}
    for split in ("train", "validation"):  # the test split is not opened
        data = build_dataset(manifest, split, tokenizer, 512, tokenizer_identity=identity)
        chunks = sorted(len(data[i].chunking.chunks) for i in range(len(data)))

        def quantile(q: float) -> int:
            return chunks[min(len(chunks) - 1, math.ceil(q * len(chunks)) - 1)]

        out[split] = {"users": len(chunks), "chunks_total": sum(chunks), "mean": statistics.fmean(chunks),
                      "median": quantile(0.5), "p95": quantile(0.95), "max": chunks[-1]}
    print(json.dumps(out, indent=2))
    return out


def compare(args: argparse.Namespace) -> str:
    """A Markdown table of finished runs. Validation only unless test summaries exist."""
    lines = ["| run | mode | seed | best epoch | val macro r | test macro r | val macro MAE | trainable | peak MiB |",
             "|---|---|---|---|---|---|---|---|---|"]
    manifests = set()
    for run in args.runs:
        directory = Path(run).expanduser()
        summary = json.loads((directory / SUMMARY_NAME).read_text())
        manifests.add(summary["reproducibility"]["benchmark"]["manifest_sha256"])
        test_file = directory / TEST_SUMMARY_NAME
        test = f"{json.loads(test_file.read_text())['test']['macro_pearson']:.3f}" if test_file.is_file() else "-"
        peak = summary["peak_memory_mib"]
        lines.append(
            f"| {directory.name} | {summary['mode']} | {summary['seed']} | {summary['best_epoch']} | "
            f"{summary['best_val_macro_pearson']:.3f} | {test} | {summary['validation']['macro_mae']:.2f} | "
            f"{summary['parameters']['trainable_total']:,} | "
            f"{'-' if peak is None else round(peak['peak_allocated_mib'])} |")
    if len(manifests) > 1:
        raise ValueError("the runs used different manifests and cannot be compared")
    table = "\n".join(lines)
    print(table)
    return table


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m src.finetune.cli")
    commands = root.add_subparsers(dest="command", required=True)

    def shared(command: argparse.ArgumentParser, *names: str) -> None:
        for name in ("manifest-dir", "manifest-hash", "tokenizer-dir", *names):
            command.add_argument(f"--{name}", required=True)

    command = commands.add_parser("train")
    shared(command, "encoder-dir", "output-dir")
    command.add_argument("--mode", required=True, choices=("frozen", "partial", "lora"))
    command.add_argument("--device", default="cuda")
    command.add_argument("--precision", default="fp32", choices=("fp32", "bf16", "fp16"))
    command.add_argument("--seed", type=int, default=42)
    for name, kind in (("encoder-lr", float), ("head-lr", float), ("lora-lr", float), ("physical-batch-size", int),
                       ("effective-batch-size", int), ("max-epochs", int), ("patience", int)):
        command.add_argument(f"--{name}", type=kind)
    command.add_argument("--resume", default="auto", choices=("auto", "never"))
    command.add_argument("--allow-environment-change", action="store_true",
                         help="resume on another GPU or library version, without bit-exactness")
    command.set_defaults(handler=train)

    command = commands.add_parser("evaluate-test")
    shared(command, "encoder-dir", "run-dir")
    command.add_argument("--device", default="cuda")
    command.add_argument("--confirm-final-test", action="store_true")
    command.add_argument("--save-predictions", action="store_true")
    command.set_defaults(handler=evaluate_test)

    command = commands.add_parser("data-stats")
    shared(command)
    command.set_defaults(handler=data_stats)

    command = commands.add_parser("compare")
    command.add_argument("runs", nargs="+")
    command.set_defaults(handler=compare)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
