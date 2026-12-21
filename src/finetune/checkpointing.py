"""Atomic checkpoint files that can be read without executing pickled code.

Two files per run: ``best.pt`` (inference: weights and provenance) and
``last.pt`` (resume: also optimizer, counters and random generator states).
Checkpoints hold no text, user IDs or labels.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch

BEST_NAME, LAST_NAME = "best.pt", "last.pt"
FORMAT_VERSION = 2  # 2: provenance covers benchmark, tokenizer, masks and membership


class CheckpointError(RuntimeError):
    """A checkpoint is missing, unreadable or belongs to a different run."""


def prepare_directory(directory: str | Path) -> Path:
    """Create the directory. Anything inside a git working tree is refused."""
    directory = Path(directory).expanduser().resolve()
    if any((parent / ".git").exists() for parent in (directory, *directory.parents)):
        raise CheckpointError("the checkpoint directory must be outside git working trees")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write to a temporary file in the same directory, then rename over ``path``."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            torch.save({**payload, "format_version": FORMAT_VERSION}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load with ``weights_only=True``: only tensors and plain containers.

    Still load only files this project wrote.
    """
    if not path.is_file():
        raise CheckpointError(f"{path.name} does not exist")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CheckpointError(f"{path.name} could not be read: {type(error).__name__}") from error
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(f"{path.name} has an unknown format")
    return payload
