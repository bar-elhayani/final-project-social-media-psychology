"""Validation metrics for model selection. Not the team's final evaluator.

Metrics are computed once over all validation users, never averaged over batches.
An undefined value is ``None`` with a reason; it is never replaced by zero, and a
macro value exists only if all five traits have a value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .dataset import TRAIT_ORDER

# A column whose spread is this small relative to its magnitude counts as constant.
CONSTANT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class RegressionMetrics:
    num_users: int
    pearson: dict[str, float | None]
    mae: dict[str, float]
    rmse: dict[str, float]
    macro_pearson: float | None
    macro_mae: float
    macro_rmse: float
    undefined: dict[str, str]  # trait -> reason

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def _is_constant(column: torch.Tensor) -> bool:
    scale = max(1.0, float(column.abs().max()))
    return float(column.max() - column.min()) <= CONSTANT_TOLERANCE * scale


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> RegressionMetrics:
    """``predictions`` and ``targets`` are [N, 5] on the original score scale."""
    if predictions.shape != targets.shape or predictions.ndim != 2 or predictions.shape[1] != len(TRAIT_ORDER):
        raise ValueError("predictions and targets must both have shape [N, 5]")
    if predictions.shape[0] == 0:
        raise ValueError("no users to evaluate")
    p, t = predictions.detach().cpu().double(), targets.detach().cpu().double()
    if not (bool(torch.isfinite(p).all()) and bool(torch.isfinite(t).all())):
        raise ValueError("predictions and targets must be finite")
    error = p - t
    mae = error.abs().mean(dim=0)
    rmse = error.square().mean(dim=0).sqrt()

    pearson: dict[str, float | None] = {}
    undefined: dict[str, str] = {}
    for index, trait in enumerate(TRAIT_ORDER):
        x, y = p[:, index], t[:, index]
        causes = []
        if x.shape[0] < 2:
            causes.append("fewer than 2 users")
        else:
            if _is_constant(x):
                causes.append("constant predictions")
            if _is_constant(y):
                causes.append("constant labels")
        if causes:
            pearson[trait], undefined[trait] = None, ", ".join(causes)
            continue
        x, y = x - x.mean(), y - y.mean()
        value = float((x * y).sum() / (x.norm() * y.norm()))
        pearson[trait] = max(-1.0, min(1.0, value))

    values = [v for v in pearson.values() if v is not None]
    return RegressionMetrics(
        num_users=p.shape[0],
        pearson=pearson,
        mae={trait: float(mae[i]) for i, trait in enumerate(TRAIT_ORDER)},
        rmse={trait: float(rmse[i]) for i, trait in enumerate(TRAIT_ORDER)},
        macro_pearson=sum(values) / len(values) if len(values) == len(TRAIT_ORDER) else None,
        macro_mae=float(mae.mean()),
        macro_rmse=float(rmse.mean()),
        undefined=undefined,
    )
