"""Supervised training of ``HierarchicalTraitRegressor``.

One optimizer update uses the mean gradient over the users of one accumulation
group: every physical batch contributes ``squared_error_sum / (group_users * 5)``.
This holds for unequal physical batches and for a smaller final group.

Every report distinguishes requested, eligible and predicted users. With
``strict_cohort`` an exclusion that was not approved stops the run.

Resume needs the same experiment (data, settings, weights, tokenizer). It also
needs the same device type and library versions unless the caller allows a
change; after such a change, results are not expected to match bit for bit.

Batch order is a function of ``(seed, epoch)`` alone, so resuming needs no
sampler state. Resume works at epoch boundaries.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import platform
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Sequence

import torch
from torch import nn

from ..benchmark.contract import canonical_digest, load_manifest
from ..benchmark.splits import validate_split_rosters

from .artifacts import SourceIdentity, tokenizer_identity
from .backbone import build_production_regressor
from .benchmark_adapter import build_dataset
from .checkpointing import (
    BEST_NAME, LAST_NAME, CheckpointError, load_checkpoint, prepare_directory, save_checkpoint,
)
from .collator import UserBatchCollator
from .config import TrainingConfig
from .dataset import TRAIT_ORDER, UserChunkDataset
from .losses import squared_error_sum, user_mse
from .metrics import RegressionMetrics, regression_metrics
from .model import HierarchicalTraitRegressor
from .normalization import ScoreNormalizer
from .roberta_tokenizer import load_roberta_tokenizer

MAX_CONSECUTIVE_SKIPPED_STEPS = 10
# Settings that may differ between the original run and a resumed one.
_RESUMABLE_CHANGES = frozenset({"max_epochs"})


class TrainingError(RuntimeError):
    """Training cannot continue correctly. The message has no data values."""


# --- optimizer --------------------------------------------------------------

def parameter_groups(model: HierarchicalTraitRegressor, config: TrainingConfig) -> list[dict[str, Any]]:
    """Trainable parameters only, split by module and by weight decay.

    One-dimensional parameters (biases and LayerNorm weights) are not decayed.
    In F2 the encoder's trainable parameters are the LoRA adapters.
    """
    groups = []
    adapters = (("lora", model.encoder, config.lora_lr) if config.mode == "lora"
                else ("encoder", model.encoder, config.encoder_lr))
    for module_name, module, lr in (adapters, ("head", model.head, config.head_lr)):
        trainable = [p for p in module.parameters() if p.requires_grad]
        for suffix, params, decay in (
            ("decay", [p for p in trainable if p.ndim > 1], config.weight_decay),
            ("no_decay", [p for p in trainable if p.ndim <= 1], 0.0),
        ):
            if params:
                groups.append({"name": f"{module_name}_{suffix}", "params": params,
                               "lr": lr, "weight_decay": decay})
    grouped = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(grouped) != len(set(grouped)) or set(grouped) != expected:
        raise TrainingError("optimizer groups do not cover the trainable parameters exactly once")
    return groups


def build_optimizer(model: HierarchicalTraitRegressor, config: TrainingConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(parameter_groups(model, config))


# --- precision --------------------------------------------------------------

def resolve_precision(device: torch.device, precision: str) -> tuple[torch.dtype | None, bool]:
    """Return ``(autocast dtype or None, use gradient scaler)``; refuse the rest."""
    if precision == "fp32":
        return None, False
    if precision == "bf16" and device.type == "cpu":
        return torch.bfloat16, False
    if precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    if precision == "fp16" and device.type == "cuda":
        return torch.float16, True
    raise TrainingError(f"precision {precision!r} is not supported on device {device.type!r}")


# --- batching and one update ------------------------------------------------

def epoch_groups(indices: Sequence[int], config: TrainingConfig, epoch: int) -> list[list[list[int]]]:
    """Accumulation groups of physical batches of user indices."""
    order = list(indices)
    if config.shuffle:
        generator = torch.Generator().manual_seed(config.seed * 1_000_003 + epoch)
        order = [order[i] for i in torch.randperm(len(order), generator=generator).tolist()]
    size, part = config.effective_batch_size, config.physical_batch_size
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    return [[group[i:i + part] for i in range(0, len(group), part)] for group in groups]


def train_one_group(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    batches: Sequence[Any],
    targets: Sequence[torch.Tensor],
    *,
    clip_norm: float,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[float, bool]:
    """Accumulate one group and update once.

    ``targets`` are normalized, one tensor per batch. Returns the group's summed
    squared error and whether the optimizer step was applied.
    """
    group_users = sum(batch.num_users for batch in batches)
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for batch, target in zip(batches, targets):
        autocast = (contextlib.nullcontext() if autocast_dtype is None
                    else torch.autocast(device.type, dtype=autocast_dtype))
        with autocast:
            predictions = model(**batch.to(device).model_inputs())
        target = target.to(device)
        loss = user_mse(predictions, target, num_users=group_users)
        scaler.scale(loss).backward()
        with torch.no_grad():
            total += float(squared_error_sum(predictions, target))
    # Order matters: unscale, then clip the true gradients, then step.
    scaler.unscale_(optimizer)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    norm = torch.nn.utils.clip_grad_norm_(params, clip_norm)
    finite = bool(torch.isfinite(norm))
    if not finite and not scaler.is_enabled():
        raise TrainingError("non-finite gradient without gradient scaling")
    scaler.step(optimizer)  # an enabled scaler skips the step on non-finite gradients
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return total, finite


# --- cohort -----------------------------------------------------------------

class CohortError(RuntimeError):
    """The evaluated or trained users are not the approved cohort. No IDs in messages."""


EXCLUSION_REASONS: tuple[str, ...] = ("not_in_dataset", "no_content_and_label", "no_content", "no_label")


@dataclass(frozen=True)
class Cohort:
    """Who was asked for, who can be used, and why the others cannot."""

    requested: int
    indices: tuple[int, ...]  # eligible users, in dataset order
    excluded: dict[str, int]  # exclusive reasons; sums to requested - eligible
    outside_request: int  # in the dataset but not requested

    @property
    def eligible(self) -> int:
        return len(self.indices)


def resolve_cohort(
    dataset: UserChunkDataset,
    requested_ids: Iterable[str] | None = None,
    *,
    strict: bool = False,
    approved_exclusions: Collection[str] = (),
) -> Cohort:
    """Eligible means: has content and a label. ``requested_ids`` defaults to the dataset roster.

    ``strict`` rejects every exclusion not listed in ``approved_exclusions``, and
    every dataset user that was not requested.
    """
    requested = list(dataset.roster if requested_ids is None else requested_ids)
    if not requested:
        raise CohortError("no users were requested")
    if any(not isinstance(i, str) or not i.strip() for i in requested) or len(set(requested)) != len(requested):
        raise CohortError("requested user identifiers must be present and unique")
    wanted = set(requested)
    excluded = dict.fromkeys(EXCLUSION_REASONS, 0)
    indices: list[int] = []
    present: set[str] = set()
    unapproved = outside = 0
    for index in range(len(dataset)):
        example = dataset[index]
        if example.user_id not in wanted:
            outside += 1
            continue
        present.add(example.user_id)
        no_content, no_label = not example.chunking.chunks, example.target is None
        if not (no_content or no_label):
            indices.append(index)
            continue
        reason = "no_content_and_label" if no_content and no_label else "no_content" if no_content else "no_label"
        excluded[reason] += 1
        unapproved += example.user_id not in approved_exclusions
    absent = wanted - present
    excluded["not_in_dataset"] = len(absent)
    unapproved += len(absent - set(approved_exclusions))
    if strict and (unapproved or outside):
        reasons = ", ".join(f"{name}={count}" for name, count in excluded.items() if count)
        raise CohortError(
            f"strict cohort: {unapproved} unapproved exclusions ({reasons or 'none'}), "
            f"{outside} users outside the request"
        )
    return Cohort(len(requested), tuple(indices), excluded, outside)


# --- validation -------------------------------------------------------------

@dataclass(frozen=True)
class Evaluation:
    cohort: Cohort
    num_failed: int  # eligible users without a finite prediction
    mse: float | None  # normalized scale
    metrics: RegressionMetrics | None  # original scale
    user_ids: tuple[str, ...] = field(repr=False)  # eligible users
    predictions: torch.Tensor = field(repr=False)  # raw, original scale, unclipped

    @property
    def num_requested(self) -> int:
        return self.cohort.requested

    @property
    def num_eligible(self) -> int:
        return self.cohort.eligible

    @property
    def num_predicted(self) -> int:
        return self.num_eligible - self.num_failed

    @property
    def coverage_eligible(self) -> float:
        return self.num_predicted / self.num_eligible

    @property
    def coverage_requested(self) -> float:
        return self.num_predicted / self.num_requested

    @property
    def selection_metric(self) -> float | None:
        return None if self.metrics is None else self.metrics.macro_pearson

    def coverage_report(self) -> dict[str, Any]:
        return {
            "requested": self.num_requested, "eligible": self.num_eligible,
            "excluded": dict(self.cohort.excluded), "outside_request": self.cohort.outside_request,
            "predicted": self.num_predicted, "failed": self.num_failed,
            "coverage_eligible": self.coverage_eligible, "coverage_requested": self.coverage_requested,
        }


def evaluate(
    model: HierarchicalTraitRegressor,
    dataset: UserChunkDataset,
    *,
    collator: UserBatchCollator,
    normalizer: ScoreNormalizer,
    batch_size: int,
    device: torch.device,
    requested_ids: Iterable[str] | None = None,
    strict: bool = False,
    approved_exclusions: Collection[str] = (),
    autocast_dtype: torch.dtype | None = None,
) -> Evaluation:
    """Predict every eligible requested user, then compute metrics over all of them.

    The caller passes the requested cohort, not a pre-filtered list, so coverage
    cannot be overstated. If any prediction is not finite, no metric is reported;
    with ``strict`` that is an error.
    """
    cohort = resolve_cohort(dataset, requested_ids, strict=strict, approved_exclusions=approved_exclusions)
    if not cohort.indices:
        raise CohortError("no eligible users to evaluate")
    indices = cohort.indices
    was_training = model.training
    model.eval()
    predictions, targets, user_ids = [], [], []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = collator([dataset[i] for i in indices[start:start + batch_size]])
            autocast = (contextlib.nullcontext() if autocast_dtype is None
                        else torch.autocast(device.type, dtype=autocast_dtype))
            with autocast:
                output = model(**batch.to(device).model_inputs())
            predictions.append(output.float().cpu())
            targets.append(batch.targets.cpu())
            user_ids.extend(batch.user_ids)
    model.train(was_training)

    raw, truth = torch.cat(predictions), torch.cat(targets)
    failed = int((~torch.isfinite(raw).all(dim=1)).sum())
    if failed and strict:
        raise CohortError(f"strict cohort: {failed} eligible users have no finite prediction")
    original = normalizer.denormalize(raw)
    mse = metrics = None
    if not failed:
        mse = float(user_mse(raw, normalizer.normalize(truth)))
        metrics = regression_metrics(original, truth)
    return Evaluation(cohort, failed, mse, metrics, tuple(user_ids), original)


# --- reloading a model ------------------------------------------------------

def load_model_weights(
    model: HierarchicalTraitRegressor, checkpoint: str | Path, *, source: SourceIdentity
) -> dict[str, Any]:
    """Load ``best.pt`` or ``last.pt`` into a model built the same way; return the payload.

    Settings such as LoRA alpha are not tensors, so ``load_state_dict`` alone
    would accept a wrong one. Mode, unfrozen blocks, LoRA settings, adapted
    modules, target order and the base weights are compared first.
    """
    payload = load_checkpoint(Path(checkpoint))
    saved = payload["provenance"]
    lora = (None if model.lora is None
            else {**model.lora.to_dict(), "adapted_modules": list(model.adapted_modules)})
    expected = {"mode": model.mode, "unfreeze_last_k": model.unfreeze_last_k, "lora": lora,
                "source": source.to_dict(), "target_order": list(TRAIT_ORDER)}
    differences = [key for key, value in expected.items() if saved.get(key) != value]
    if differences:
        raise CheckpointError("the checkpoint does not fit this model: " + ", ".join(differences))
    model.load_state_dict(payload["model"])
    return payload


# --- early stopping ---------------------------------------------------------

@dataclass
class EarlyStopping:
    """Higher is better. Only a gain above ``min_delta`` counts, so ties keep the earlier epoch.

    An undefined metric (``None``) never becomes the best and counts against patience.
    """

    patience: int
    min_delta: float
    best_score: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0

    def update(self, score: float | None, epoch: int) -> bool:
        improved = (score is not None and math.isfinite(score)
                    and (self.best_score is None or score > self.best_score + self.min_delta))
        if improved:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


# --- trainer ----------------------------------------------------------------

def data_fingerprint(dataset: UserChunkDataset) -> str:
    """One hash over every user, in order: membership, chunks, all masks and labels.

    User IDs enter only as inputs to the hash. That avoids storing them, but it
    is not anonymization: someone holding a candidate dataset can test whether
    it produces the same hash.
    """
    digest = hashlib.sha256(f"max_length={dataset.max_sequence_length};users={len(dataset)}".encode())
    for index in range(len(dataset)):
        example = dataset[index]
        chunks = tuple((c.input_ids, c.attention_mask, c.pooling_mask) for c in example.chunking.chunks)
        item = (hashlib.sha256(example.user_id.encode()).hexdigest(), chunks, example.target)
        digest.update(repr(item).encode())
    return digest.hexdigest()


def environment(device: torch.device, *, mode: str | None = None) -> dict[str, str]:
    """Versions and backend. No host or user names.

    ``peft`` is recorded only for F2, so existing F0 and F1 checkpoints stay resumable.
    """
    values = {"python": platform.python_version(), "machine": platform.machine(),
              "system": platform.system(), "device": device.type}
    packages = ("torch", "transformers", "tokenizers", "safetensors", "numpy")
    for package in packages + (("peft",) if mode == "lora" else ()):
        try:
            values[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            values[package] = "not installed"
    if device.type == "cuda":
        values["gpu"] = torch.cuda.get_device_name(device)
        values["cuda"] = str(torch.version.cuda)
    return values


@dataclass(frozen=True)
class TrainingResult:
    history: list[dict[str, Any]]
    best_epoch: int | None
    best_score: float | None
    global_step: int
    skipped_steps: int
    stopped_early: bool
    cohorts: dict[str, dict[str, Any]]


class Trainer:
    def __init__(
        self,
        model: HierarchicalTraitRegressor,
        config: TrainingConfig,
        *,
        source: SourceIdentity,
        pad_token_id: int,
        checkpoint_dir: str | Path,
        device: str | torch.device = "cpu",
        strict_cohort: bool = False,
        approved_exclusions: Collection[str] = (),
    ) -> None:
        if (model.mode, model.unfreeze_last_k, model.head.dropout.p, model.lora) != (
                config.mode, config.unfreeze_last_k or 0, config.dropout, config.lora_settings()):
            raise TrainingError("model and config disagree on mode, unfrozen blocks, dropout or LoRA settings")
        self.device = torch.device(device)
        self.autocast_dtype, use_scaler = resolve_precision(self.device, config.precision)
        self.model = model.to(self.device)
        self.config = config
        self.source = source
        self.strict_cohort = strict_cohort
        self.approved_exclusions = frozenset(approved_exclusions)
        self.collator = UserBatchCollator(pad_token_id, supervised=True)
        self.normalizer = ScoreNormalizer(config.score_min, config.score_max)
        self.directory = prepare_directory(checkpoint_dir)
        self.optimizer = build_optimizer(self.model, config)
        # Only CUDA fp16 scales; the disabled scaler is a pass-through on every device.
        self.scaler = torch.amp.GradScaler("cuda" if use_scaler else "cpu", enabled=use_scaler)

    # -- helpers

    def _prepare(self, dataset: UserChunkDataset, name: str) -> Cohort:
        cohort = resolve_cohort(dataset, strict=self.strict_cohort,
                                approved_exclusions=self.approved_exclusions)
        if not cohort.indices:
            raise TrainingError(f"{name} set has no labeled users with content")
        # Fail on out-of-range labels before any training happens.
        self.normalizer.normalize(
            torch.tensor([dataset[i].target for i in cohort.indices], dtype=torch.float32))
        return cohort

    def _experiment(self, train: UserChunkDataset, validation: UserChunkDataset) -> dict[str, Any]:
        """Check that both sets belong to one benchmark and return its identity."""
        if self.strict_cohort and (train.benchmark is None or train.tokenizer_identity is None):
            raise TrainingError("a strict run needs datasets built from a benchmark manifest")
        if (train.benchmark, train.tokenizer_identity) != (validation.benchmark, validation.tokenizer_identity):
            raise TrainingError("training and validation come from different benchmarks or tokenizers")
        if train.benchmark is not None:
            if (train.split, validation.split) != ("train", "validation"):
                raise TrainingError("expected the train split for fitting and validation for selection")
            declared = train.benchmark["targets"]
            if (declared["score_min"], declared["score_max"]) != (self.config.score_min, self.config.score_max):
                raise TrainingError("the configured score range differs from the manifest")
        elif "test" in (train.split, validation.split):
            raise TrainingError("test data cannot be used for fitting or selection")
        return {"benchmark": train.benchmark, "tokenizer": train.tokenizer_identity}

    def _rng_state(self) -> dict[str, torch.Tensor]:
        state = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        if self.device.type == "mps":
            state["mps"] = torch.mps.get_rng_state()
        return state

    def _restore_rng(self, state: dict[str, torch.Tensor]) -> None:
        torch.set_rng_state(state["cpu"])
        if self.device.type == "cuda" and "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], self.device)
        if self.device.type == "mps" and "mps" in state:
            torch.mps.set_rng_state(state["mps"])

    def _provenance(self, train: UserChunkDataset, validation: UserChunkDataset) -> dict[str, Any]:
        rosters = {"train": train.roster, "validation": validation.roster}
        return {
            **self._experiment(train, validation),
            "config": self.config.to_dict(), "source": self.source.to_dict(),
            "data": {"train": data_fingerprint(train), "validation": data_fingerprint(validation)},
            "roster": {name: {"size": len(ids), "sha256": canonical_digest(sorted(ids))}
                       for name, ids in rosters.items()},
            "approved_exclusions_sha256": canonical_digest(sorted(self.approved_exclusions)),
            "strict_cohort": self.strict_cohort,
            "target_order": list(TRAIT_ORDER),
            "mode": self.model.mode, "unfreeze_last_k": self.model.unfreeze_last_k,
            "normalization": {"score_min": self.config.score_min, "score_max": self.config.score_max},
            # Only for F2: a new key would make older F0 and F1 runs look different.
            **({} if self.model.lora is None else {
                "lora": {**self.model.lora.to_dict(), "adapted_modules": list(self.model.adapted_modules)}}),
        }

    def _check_identity(
        self, saved: Mapping[str, Any], current: Mapping[str, Any], allow_environment_change: bool
    ) -> None:
        old, new = saved["provenance"], current
        differences = [
            f"config.{key}" for key in sorted(set(old["config"]) | set(new["config"]))
            if key not in _RESUMABLE_CHANGES and old["config"].get(key) != new["config"].get(key)
        ]
        differences += [key for key in sorted(set(old) | set(new))
                        if key != "config" and old.get(key) != new.get(key)]
        if differences:
            raise CheckpointError("cannot resume, these differ: " + ", ".join(differences))
        here = environment(self.device, mode=self.model.mode)
        changed = [f"environment.{k}" for k in sorted(set(here) | set(saved["environment"]))
                   if saved["environment"].get(k) != here.get(k)]
        if changed and not allow_environment_change:
            raise CheckpointError(
                "cannot resume exactly, these differ: " + ", ".join(changed)
                + " (allow_environment_change=True continues without that guarantee)")

    # -- main loop

    def fit(
        self,
        train_data: UserChunkDataset,
        val_data: UserChunkDataset,
        *,
        resume: bool = False,
        stop_after_epochs: int | None = None,
        allow_environment_change: bool = False,
        reserved_rosters: Mapping[str, Sequence[str]] | None = None,
    ) -> TrainingResult:
        """Train up to ``config.max_epochs``. ``stop_after_epochs`` limits this call only."""
        config = self.config
        # Overlap is checked on the full rosters, before any user is excluded.
        # ``reserved_rosters`` adds IDs (typically test) that must not appear here.
        rosters = {"train": train_data.roster, "validation": val_data.roster}
        for name, ids in (reserved_rosters or {}).items():
            if name in rosters:
                raise TrainingError("reserved_rosters is only for splits that are not being used")
            rosters[name] = ids
        validate_split_rosters(rosters, required=("train", "validation"))
        train_cohort = self._prepare(train_data, "training")
        val_cohort = self._prepare(val_data, "validation")
        train_indices = train_cohort.indices
        provenance = self._provenance(train_data, val_data)
        last, best = self.directory / LAST_NAME, self.directory / BEST_NAME
        stopper = EarlyStopping(config.patience, config.min_delta)
        history: list[dict[str, Any]] = []
        start_epoch = global_step = skipped = consecutive_skips = 0

        if resume:
            saved = load_checkpoint(last)
            self._check_identity(saved, provenance, allow_environment_change)
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.scaler.load_state_dict(saved["scaler"])
            stopper = EarlyStopping(**saved["early_stopping"])
            history = list(saved["history"])
            start_epoch, global_step = saved["epoch"], saved["global_step"]
            skipped = saved["skipped_steps"]
            self._restore_rng(saved["rng"])
        else:
            if last.exists() or best.exists():
                raise CheckpointError("the directory already holds a run; pass resume=True or use another")
            torch.manual_seed(config.seed)

        epochs_run = 0
        for epoch in range(start_epoch, config.max_epochs):
            if stopper.should_stop or (stop_after_epochs is not None and epochs_run >= stop_after_epochs):
                break
            self.model.train()
            error_sum, users = 0.0, 0
            for group in epoch_groups(train_indices, config, epoch):
                batches = [self.collator([train_data[i] for i in part]) for part in group]
                targets = [self.normalizer.normalize(batch.targets) for batch in batches]
                group_sum, applied = train_one_group(
                    self.model, self.optimizer, self.scaler, batches, targets,
                    clip_norm=config.gradient_clip_norm, device=self.device,
                    autocast_dtype=self.autocast_dtype)
                error_sum += group_sum
                users += sum(batch.num_users for batch in batches)
                if applied:
                    global_step, consecutive_skips = global_step + 1, 0
                else:
                    skipped, consecutive_skips = skipped + 1, consecutive_skips + 1
                    if consecutive_skips >= MAX_CONSECUTIVE_SKIPPED_STEPS:
                        raise TrainingError("too many consecutive skipped optimizer steps")

            result = evaluate(
                self.model, val_data, collator=self.collator, normalizer=self.normalizer,
                batch_size=config.physical_batch_size, device=self.device,
                strict=self.strict_cohort, approved_exclusions=self.approved_exclusions,
                autocast_dtype=self.autocast_dtype)
            improved = stopper.update(result.selection_metric, epoch + 1)
            metrics = None if result.metrics is None else result.metrics.to_dict()
            history.append({
                "epoch": epoch + 1, "train_mse": error_sum / (users * 5), "val_mse": result.mse,
                "val_macro_pearson": result.selection_metric, "val_metrics": metrics,
                "val_coverage": result.coverage_report(), "global_step": global_step,
                "skipped_steps": skipped, "is_best": improved, "device": self.device.type,
            })
            common = {"model": self.model.state_dict(), "provenance": provenance,
                      "environment": environment(self.device, mode=self.model.mode),
                      "epoch": epoch + 1, "global_step": global_step}
            if improved:
                save_checkpoint(best, {**common, "val_macro_pearson": stopper.best_score,
                                       "val_metrics": metrics})
            save_checkpoint(last, {
                **common, "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                "early_stopping": dict(vars(stopper)), "history": history,
                "skipped_steps": skipped, "rng": self._rng_state(),
            })
            epochs_run += 1

        cohorts = {
            name: {"requested": c.requested, "eligible": c.eligible, "excluded": dict(c.excluded)}
            for name, c in (("train", train_cohort), ("validation", val_cohort))
        }
        return TrainingResult(history, stopper.best_epoch, stopper.best_score, global_step, skipped,
                              stopper.should_stop, cohorts)


@dataclass(frozen=True)
class ProductionRun:
    trainer: Trainer
    train: UserChunkDataset
    validation: UserChunkDataset

    def fit(self, **kwargs: Any) -> TrainingResult:
        return self.trainer.fit(self.train, self.validation, **kwargs)


def production_run(
    config: TrainingConfig,
    *,
    manifest_dir: str | Path,
    expected_manifest_hash: str,
    encoder_dir: str | Path,
    tokenizer_dir: str | Path,
    checkpoint_dir: str | Path,
    device: str | torch.device,
    max_sequence_length: int = 512,
    approved_exclusions: Collection[str] = (),
) -> ProductionRun:
    """Strict run: approved manifest, pinned tokenizer and weights, no silent exclusions.

    ``expected_manifest_hash`` is the value the team recorded when approving; the
    ``status`` field alone can be edited by anyone. The test split is never used
    for fitting or selection.
    """
    manifest = load_manifest(manifest_dir, expected_hash=expected_manifest_hash, require_approved=True)
    identity = tokenizer_identity(tokenizer_dir)
    tokenizer = load_roberta_tokenizer(tokenizer_dir)
    model, source = build_production_regressor(
        encoder_dir, mode=config.mode, head_seed=config.seed,
        unfreeze_last_k=config.unfreeze_last_k, dropout=config.dropout, lora=config.lora_settings())
    datasets = [build_dataset(manifest, split, tokenizer, max_sequence_length, tokenizer_identity=identity)
                for split in ("train", "validation")]
    trainer = Trainer(model, config, source=source, pad_token_id=tokenizer.pad_token_id,
                      checkpoint_dir=checkpoint_dir, device=device, strict_cohort=True,
                      approved_exclusions=approved_exclusions)
    return ProductionRun(trainer, *datasets)
