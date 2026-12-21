"""Linear, reversible score scaling. Separate from the model; never clips.

The input range is configured, never inferred from data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .dataset import TRAIT_ORDER


class ScoreRangeError(ValueError):
    """A score is outside the configured range. The message has no values."""


@dataclass(frozen=True)
class ScoreNormalizer:
    score_min: float = 0.0
    score_max: float = 100.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.score_min) and math.isfinite(self.score_max)):
            raise ValueError("score range must be finite")
        if not self.score_min < self.score_max:
            raise ValueError("score_min must be below score_max")

    @property
    def width(self) -> float:
        return self.score_max - self.score_min

    def normalize(self, scores: torch.Tensor) -> torch.Tensor:
        """Map [score_min, score_max] to [0, 1]. ``scores`` is [N, 5] in OCEAN order."""
        if scores.ndim != 2 or scores.shape[1] != len(TRAIT_ORDER):
            raise ValueError("scores must have shape [N, 5]")
        bad = ~torch.isfinite(scores) | (scores < self.score_min) | (scores > self.score_max)
        if bool(bad.any()):
            traits = [t for i, t in enumerate(TRAIT_ORDER) if bool(bad[:, i].any())]
            raise ScoreRangeError(
                f"{int(bad.sum())} scores outside [{self.score_min}, {self.score_max}] or not finite "
                f"(traits: {', '.join(traits)})"
            )
        return (scores - self.score_min) / self.width

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        """Inverse map. Predictions outside the range stay outside it."""
        return values * self.width + self.score_min
