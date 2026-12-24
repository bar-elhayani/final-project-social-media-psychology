"""Turn a list of ``UserExample`` into one flat batch of right-padded chunks.

Users are never dropped here. A user without content, or without a target in
supervised mode, is an error; choose indices with ``usable_indices`` or
``labeled_usable_indices`` before batching, and report what was excluded.

Error messages give positions in the batch only, never user IDs, text or labels.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import torch

from .chunking import ChunkingStatus
from .dataset import TRAIT_ORDER, UserExample
from .roberta_tokenizer import UnsafeEncodingError


class NoContentError(ValueError):
    """A user in the batch has no chunked content."""


class MissingTargetError(ValueError):
    """A user in a supervised batch has no target."""


@dataclass(frozen=True, repr=False)
class UserBatch:
    """B users flattened into C chunks of common length L. No raw text.

    ``repr`` shows only shapes and counts: token IDs can be decoded back to text.
    """

    input_ids: torch.Tensor  # [C, L] long
    attention_mask: torch.Tensor  # [C, L] long
    pooling_mask: torch.Tensor  # [C, L] long
    chunk_to_user: torch.Tensor  # [C] long, non-decreasing
    content_token_count: torch.Tensor  # [C] long
    user_ids: tuple[str, ...]
    num_users: int
    targets: torch.Tensor | None = None  # [B, 5] float32, O C E A N

    def __repr__(self) -> str:
        chunks, length = self.input_ids.shape
        targets = None if self.targets is None else tuple(self.targets.shape)
        return (
            f"UserBatch(num_users={self.num_users}, num_chunks={chunks}, "
            f"chunk_length={length}, targets_shape={targets})"
        )

    def model_inputs(self) -> dict[str, Any]:
        """Keyword arguments for the model. Targets are deliberately absent."""
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "pooling_mask": self.pooling_mask,
            "chunk_to_user": self.chunk_to_user,
            "content_token_count": self.content_token_count,
            "num_users": self.num_users,
        }

    def to(self, device: torch.device | str) -> "UserBatch":
        moved = {
            name: value.to(device)
            for name, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }
        return replace(self, **moved)


class UserBatchCollator:
    """``supervised=True`` requires a target per user; otherwise ``targets`` is ``None``."""

    def __init__(self, pad_token_id: int, *, supervised: bool) -> None:
        if type(pad_token_id) is not int or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative int")
        self.pad_token_id = pad_token_id
        self.supervised = supervised

    def __call__(self, examples: Sequence[UserExample]) -> UserBatch:
        if not examples:
            raise ValueError("cannot collate an empty batch")
        empty = [i for i, ex in enumerate(examples) if ex.status is not ChunkingStatus.OK or not ex.chunking.chunks]
        if empty:
            raise NoContentError(f"users at batch positions {empty} have no content")
        if self.supervised:
            unlabeled = [i for i, ex in enumerate(examples) if ex.target is None]
            if unlabeled:
                raise MissingTargetError(f"users at batch positions {unlabeled} have no target")

        chunks = [(user, chunk) for user, ex in enumerate(examples) for chunk in ex.chunking.chunks]
        length = max(len(chunk) for _, chunk in chunks)
        input_ids = torch.full((len(chunks), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(chunks), length), dtype=torch.long)
        pooling_mask = torch.zeros((len(chunks), length), dtype=torch.long)
        for row, (_, chunk) in enumerate(chunks):
            size = len(chunk)
            input_ids[row, :size] = torch.tensor(chunk.input_ids, dtype=torch.long)
            attention_mask[row, :size] = torch.tensor(chunk.attention_mask, dtype=torch.long)
            pooling_mask[row, :size] = torch.tensor(chunk.pooling_mask, dtype=torch.long)
        if bool(((input_ids == self.pad_token_id) & (pooling_mask == 1)).any()):
            raise UnsafeEncodingError("content contains the padding token ID")

        targets = None
        if self.supervised:
            targets = torch.tensor([ex.target for ex in examples], dtype=torch.float32)
            assert targets.shape == (len(examples), len(TRAIT_ORDER))
        return UserBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pooling_mask=pooling_mask,
            chunk_to_user=torch.tensor([user for user, _ in chunks], dtype=torch.long),
            content_token_count=torch.tensor([c.content_token_count for _, c in chunks], dtype=torch.long),
            user_ids=tuple(ex.user_id for ex in examples),
            num_users=len(examples),
            targets=targets,
        )


def create_position_ids(
    attention_mask: torch.Tensor, padding_idx: int, max_position_embeddings: int
) -> torch.Tensor:
    """RoBERTa position IDs from a right-padded attention mask.

    Attended positions (content, BOS, separators, EOS) are numbered from
    ``padding_idx + 1``; padding gets ``padding_idx``. Token IDs are not used.
    """
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [C, L]")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise ValueError("attention_mask must contain only 0 and 1")
    mask = attention_mask.long()
    if not bool((mask.sum(dim=1) > 0).all()):
        raise ValueError("every chunk needs at least one attended position")
    if bool((mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("chunks must be right-padded without gaps")
    position_ids = mask.cumsum(dim=1) * mask + padding_idx
    highest = int(position_ids.max())
    if highest >= max_position_embeddings:
        raise ValueError(
            f"position {highest} does not fit max_position_embeddings={max_position_embeddings}"
        )
    return position_ids
