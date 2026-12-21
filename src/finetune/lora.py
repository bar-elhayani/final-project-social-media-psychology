"""LoRA adapters on the self-attention projections of a RoBERTa encoder (F2).

Each adapted linear layer computes

    y = W x + b + (alpha / r) * B A dropout(x)

with ``W`` and ``b`` frozen, ``A`` of shape [r, d] and ``B`` of shape [d, r].
``B`` starts at zero, so a new F2 model computes the same function as the
pretrained encoder. PEFT injects the adapters into the existing encoder in
place; the encoder is not wrapped. ``peft`` is imported only when F2 is used.

The default values are initial engineering choices, not tuned ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from transformers import RobertaModel

# Names of the self-attention projections that may be adapted.
ALLOWED_TARGETS: tuple[str, ...] = ("query", "key", "value")


@dataclass(frozen=True)
class LoraSettings:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("query", "value")

    def __post_init__(self) -> None:
        for name in ("r", "alpha"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"LoRA {name} must be a positive int")
        dropout = self.dropout
        if type(dropout) not in (int, float) or not (math.isfinite(dropout) and 0.0 <= dropout < 1.0):
            raise ValueError("LoRA dropout must be in [0, 1)")
        targets = self.target_modules
        if isinstance(targets, str) or not targets:
            raise ValueError("LoRA target_modules must be a non-empty sequence of names")
        targets = list(targets)
        unsupported = [name for name in targets if name not in ALLOWED_TARGETS]
        if unsupported:
            raise ValueError(f"unsupported LoRA target modules {unsupported}; choose from {ALLOWED_TARGETS}")
        if len(set(targets)) != len(targets):
            raise ValueError("LoRA target_modules must not repeat")
        # One canonical order, so that equal settings compare equal.
        object.__setattr__(self, "target_modules", tuple(n for n in ALLOWED_TARGETS if n in targets))

    def to_dict(self) -> dict[str, Any]:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout,
                "target_modules": list(self.target_modules)}


def target_paths(encoder: RobertaModel, settings: LoraSettings) -> tuple[str, ...]:
    """Full module names, relative to the encoder, in every Transformer block."""
    return tuple(f"encoder.layer.{index}.attention.self.{name}"
                 for index in range(len(encoder.encoder.layer))
                 for name in settings.target_modules)


def adapter_modules(encoder: RobertaModel) -> dict[str, torch.nn.Module]:
    """Every module that carries LoRA weights, by name."""
    return {name: module for name, module in encoder.named_modules() if hasattr(module, "lora_A")}


def inject_lora(encoder: RobertaModel, settings: LoraSettings) -> tuple[str, ...]:
    """Add the adapters in place, verify where they went and return those names.

    Only the adapter weights end up trainable. Adapter initialization draws from
    a forked CPU generator, so the caller's random state does not move.
    """
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError as error:
        raise ImportError("mode='lora' needs the peft package (see requirements-arch2.txt)") from error

    if settings.r > encoder.config.hidden_size:
        raise ValueError("LoRA r cannot exceed the hidden size")
    expected = target_paths(encoder, settings)
    present = dict(encoder.named_modules())
    if any(not isinstance(present.get(path), torch.nn.Linear) for path in expected):
        raise ValueError("the encoder does not have the expected self-attention projections")
    peft_config = LoraConfig(
        r=settings.r, lora_alpha=settings.alpha, lora_dropout=float(settings.dropout),
        target_modules=list(expected), bias="none", init_lora_weights=True)
    with torch.random.fork_rng(devices=[]):
        inject_adapter_in_model(peft_config, encoder)

    adapted = adapter_modules(encoder)
    if set(adapted) != set(expected):
        raise RuntimeError(f"PEFT adapted {len(adapted)} modules, expected these {len(expected)} paths")
    encoder.requires_grad_(False)
    for name, parameter in encoder.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            parameter.requires_grad_(True)
    return expected
