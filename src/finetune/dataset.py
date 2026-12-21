"""One example per user. No cleaning, selection, splitting or label scaling.

``UserChunkDataset`` implements ``__len__`` and ``__getitem__``, which is what a
PyTorch map-style dataset needs. Batching and padding belong to a later collator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Iterable, Mapping, Sequence, Union

from ..benchmark.contract import TRAIT_ORDER
from .chunking import ChunkingResult, ChunkingStatus, Tokenizer, chunk_segments

RawTarget = Union[Mapping[str, float], Sequence[float]]


class InvalidTargetError(ValueError):
    """A personality target is malformed. Messages never include the values."""


@dataclass(frozen=True)
class UserRecord:
    """Input from the shared data pipeline: already cleaned, selected and ordered.

    ``user_id`` may be a real username, so it is left out of ``repr``.
    """

    user_id: str = field(repr=False)
    segments: Sequence[str] = field(repr=False)
    target: RawTarget | None = field(default=None, repr=False)


@dataclass(frozen=True)
class UserExample:
    user_id: str = field(repr=False)
    segments: tuple[str, ...] = field(repr=False)
    chunking: ChunkingResult
    target: tuple[float, ...] | None = field(default=None, repr=False)  # TRAIT_ORDER

    @property
    def status(self) -> ChunkingStatus:
        return self.chunking.status

    @property
    def coverage(self) -> float | None:
        return self.chunking.coverage


def validate_target(target: RawTarget | None) -> tuple[float, ...] | None:
    """Return the target as floats in ``TRAIT_ORDER``; values are not rescaled.

    Accepts a mapping with exactly the keys O, C, E, A, N, or a list/tuple of
    five numbers already in that order. No range is enforced yet because the
    shared label contract is not final.
    """
    if target is None:
        return None
    if isinstance(target, Mapping):
        if set(target) != set(TRAIT_ORDER):
            raise InvalidTargetError("target mapping must have exactly the keys O, C, E, A, N")
        values = [target[trait] for trait in TRAIT_ORDER]
    elif isinstance(target, (list, tuple)):
        values = list(target)
    else:
        raise InvalidTargetError("target must be a mapping, list, tuple or None")
    if len(values) != len(TRAIT_ORDER):
        raise InvalidTargetError(f"target must have {len(TRAIT_ORDER)} values, got {len(values)}")
    for trait, value in zip(TRAIT_ORDER, values):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise InvalidTargetError(f"target value for {trait} must be a finite number")
    return tuple(float(value) for value in values)


class UserChunkDataset:
    """Eagerly chunk each user's segments. Users are never merged.

    Users with no usable content stay in the dataset with status ``NO_CONTENT``
    and no chunks.

    ``usable_indices`` (has content) is for inference. ``labeled_usable_indices``
    (has content and a target) is for supervised training. A training pipeline
    must itself enforce the label availability it expects and report every
    excluded user (count and reason), never drop them silently.
    """

    def __init__(
        self,
        records: Iterable[UserRecord],
        tokenizer: Tokenizer,
        max_sequence_length: int,
        *,
        split: str | None = None,
        benchmark: Mapping[str, object] | None = None,
        tokenizer_identity: Mapping[str, object] | None = None,
        roster: Sequence[str] | None = None,
    ) -> None:
        """The keyword arguments are provenance, set by ``benchmark_adapter``.

        ``roster`` is every user the split must contain, kept even if ``records``
        were filtered, so that a missing user is noticed.
        """
        self.max_sequence_length = max_sequence_length
        self.split = split
        self.benchmark = None if benchmark is None else dict(benchmark)
        self.tokenizer_identity = None if tokenizer_identity is None else dict(tokenizer_identity)
        examples: list[UserExample] = []
        seen: set[str] = set()
        for position, record in enumerate(records):
            if not isinstance(record.user_id, str) or not record.user_id.strip():
                raise ValueError(f"record {position}: user_id must be a non-empty string")
            if record.user_id in seen:
                raise ValueError(f"record {position}: duplicate user_id")
            seen.add(record.user_id)
            if isinstance(record.segments, (str, bytes)):
                raise TypeError(f"record {position}: segments must be a sequence of strings")
            segments = tuple(record.segments)
            examples.append(
                UserExample(
                    user_id=record.user_id,
                    segments=segments,
                    chunking=chunk_segments(segments, tokenizer, max_sequence_length),
                    target=validate_target(record.target),
                )
            )
        self._examples = tuple(examples)
        self._roster = None if roster is None else tuple(roster)

    def __len__(self) -> int:
        return len(self._examples)

    @property
    def roster(self) -> tuple[str, ...]:
        """Requested user IDs. Do not log them."""
        if self._roster is not None:
            return self._roster
        return tuple(ex.user_id for ex in self._examples)

    def __getitem__(self, index: int) -> UserExample:
        return self._examples[index]

    @property
    def usable_indices(self) -> tuple[int, ...]:
        """Examples with chunked content, with or without a target (inference)."""
        return tuple(i for i, ex in enumerate(self._examples) if ex.status is ChunkingStatus.OK)

    @property
    def labeled_usable_indices(self) -> tuple[int, ...]:
        """Examples with chunked content and a valid target (supervised training)."""
        return tuple(i for i in self.usable_indices if self._examples[i].target is not None)
