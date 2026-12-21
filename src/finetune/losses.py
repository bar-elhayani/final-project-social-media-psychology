"""User-level multi-task MSE with equal weight per user and per trait.

``loss = sum_{users, traits} (prediction - target)^2 / (B * 5)``
"""

from __future__ import annotations

import torch

from .dataset import TRAIT_ORDER


class LossInputError(ValueError):
    """Predictions or targets are malformed. The message has no values."""


def squared_error_sum(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Unreduced building block: the sum over all users and traits."""
    if predictions.ndim != 2 or predictions.shape[1] != len(TRAIT_ORDER) or predictions.shape[0] == 0:
        raise LossInputError("predictions must have shape [B, 5] with B >= 1")
    if targets.shape != predictions.shape:
        raise LossInputError("targets must have the same shape as predictions")
    if not bool(torch.isfinite(targets).all()):
        raise LossInputError("targets are not finite")
    if not bool(torch.isfinite(predictions).all()):
        raise LossInputError("predictions are not finite")
    return (predictions.float() - targets.float()).square().sum()


def user_mse(predictions: torch.Tensor, targets: torch.Tensor, *, num_users: int | None = None) -> torch.Tensor:
    """Mean squared error per user and trait.

    ``num_users`` is the size of the whole accumulation group when these rows are
    only part of it. Summing the backward passes of all parts then gives the
    gradient of the mean over the group, whatever the part sizes are.
    """
    total = squared_error_sum(predictions, targets)
    users = predictions.shape[0] if num_users is None else num_users
    if users < predictions.shape[0]:
        raise LossInputError("num_users cannot be smaller than the batch")
    return total / (users * len(TRAIT_ORDER))
