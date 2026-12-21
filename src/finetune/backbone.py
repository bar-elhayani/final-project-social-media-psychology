"""Load the pinned pretrained RoBERTa encoder from a local directory.

Only ``config.json`` and ``model.safetensors`` are used and nothing is
downloaded. A missing or mismatched encoder weight is an error, so a randomly
initialized encoder can never pass as a pretrained one.

Each call returns a new encoder: ``HierarchicalTraitRegressor`` changes its
encoder's flags and train/eval state, so modes must never share an instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from transformers import RobertaConfig, RobertaModel

from .artifacts import PINNED_ROBERTA_BASE, SourceIdentity, verify_artifact
from .lora import LoraSettings
from .model import HierarchicalTraitRegressor
from .roberta_tokenizer import MODEL_ID, REVISION

ENCODER_FILES: tuple[str, ...] = ("config.json", "model.safetensors")
WEIGHTS_SHA256 = PINNED_ROBERTA_BASE.weights_sha256
WEIGHTS_BYTES = PINNED_ROBERTA_BASE.weights_bytes

ROBERTA_BASE_CONFIG: Mapping[str, Any] = {
    "model_type": "roberta",
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "intermediate_size": 3072,
    "vocab_size": 50265,
    "max_position_embeddings": 514,
    "type_vocab_size": 1,
    "pad_token_id": 1,
    "bos_token_id": 0,
    "eos_token_id": 2,
}

# Checkpoint entries an encoder without a pooler is expected to leave unused:
# the masked-LM head, the pooler, and position buffers saved by older versions.
_IGNORABLE_PREFIXES = ("lm_head.", "pooler.", "roberta.pooler.")
_IGNORABLE_KEYS = frozenset(
    f"{prefix}embeddings.{name}" for prefix in ("", "roberta.") for name in ("position_ids", "token_type_ids")
)


class BackboneLoadError(RuntimeError):
    """The pretrained encoder could not be loaded exactly."""


@dataclass(frozen=True)
class BackboneReport:
    model_id: str
    revision: str
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    mismatched_keys: tuple[str, ...]


def load_pretrained_encoder(
    directory: str | Path, *, expected_config: Mapping[str, Any] = ROBERTA_BASE_CONFIG
) -> tuple[RobertaModel, BackboneReport]:
    """Return a float32 ``RobertaModel`` without pooler, plus the key report.

    This checks configuration and key compatibility, not file identity.
    Production training must use ``build_production_regressor``.
    """
    directory = Path(directory).expanduser()
    missing_files = [name for name in ENCODER_FILES if not (directory / name).is_file()]
    if missing_files:
        raise BackboneLoadError(f"encoder directory is missing: {', '.join(missing_files)}")

    config = RobertaConfig.from_pretrained(str(directory), local_files_only=True)
    differences = [
        f"{name}={getattr(config, name, None)!r} (expected {value!r})"
        for name, value in expected_config.items()
        if getattr(config, name, None) != value
    ]
    if differences:
        raise BackboneLoadError("incompatible configuration: " + "; ".join(differences))

    try:
        encoder, info = RobertaModel.from_pretrained(
            str(directory),
            config=config,
            add_pooling_layer=False,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            output_loading_info=True,
        )
    except Exception as error:
        raise BackboneLoadError(f"checkpoint could not be loaded: {type(error).__name__}") from error

    report = BackboneReport(
        model_id=MODEL_ID,
        revision=REVISION,
        missing_keys=tuple(sorted(info["missing_keys"])),
        unexpected_keys=tuple(sorted(info["unexpected_keys"])),
        mismatched_keys=tuple(sorted(str(key) for key in info["mismatched_keys"])),
    )
    unexplained = [
        key
        for key in report.unexpected_keys
        if key not in _IGNORABLE_KEYS and not key.startswith(_IGNORABLE_PREFIXES)
    ]
    if report.missing_keys or report.mismatched_keys or unexplained or info.get("error_msgs"):
        raise BackboneLoadError(
            f"checkpoint does not match the encoder: {len(report.missing_keys)} missing, "
            f"{len(report.mismatched_keys)} mismatched, {len(unexplained)} unexplained unexpected keys "
            f"(first: {(list(report.missing_keys) + list(report.mismatched_keys) + unexplained)[:3]})"
        )
    return encoder, report


def build_pretrained_regressor(
    directory: str | Path,
    *,
    mode: str,
    head_seed: int,
    unfreeze_last_k: int | None = None,
    dropout: float = 0.1,
    expected_config: Mapping[str, Any] = ROBERTA_BASE_CONFIG,
    lora: LoraSettings | None = None,
) -> tuple[HierarchicalTraitRegressor, BackboneReport]:
    """Fresh encoder plus a head initialized from ``head_seed``.

    The same seed gives F0, F1 and F2 identical heads, and F2 the same initial
    adapters. The caller's global RNG state is restored afterwards.
    """
    encoder, report = load_pretrained_encoder(directory, expected_config=expected_config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(head_seed)
        model = HierarchicalTraitRegressor(
            encoder, mode=mode, unfreeze_last_k=unfreeze_last_k, dropout=dropout, lora=lora
        )
    return model, report


def build_production_regressor(
    directory: str | Path,
    *,
    mode: str,
    head_seed: int,
    unfreeze_last_k: int | None = None,
    dropout: float = 0.1,
    lora: LoraSettings | None = None,
) -> tuple[HierarchicalTraitRegressor, SourceIdentity]:
    """Verify the pinned files, then build. There is deliberately no override.

    Call once, before a training run.
    """
    identity = verify_artifact(directory, PINNED_ROBERTA_BASE)
    model, _ = build_pretrained_regressor(
        directory, mode=mode, head_seed=head_seed, unfreeze_last_k=unfreeze_last_k, dropout=dropout,
        lora=lora)
    return model, identity
