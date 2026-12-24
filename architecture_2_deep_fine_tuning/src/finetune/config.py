"""Settings of one training run. Initial experimental values, not tuned ones."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .lora import LoraSettings
from .model import MODES
from .roberta_tokenizer import MODEL_ID

PRECISIONS: tuple[str, ...] = ("fp32", "bf16", "fp16")
_LORA_DEFAULTS = LoraSettings()
# Provisional starting point, not an optimized value.
DEFAULT_LORA_LR = 1e-4


@dataclass(frozen=True)
class TrainingConfig:
    mode: str = "frozen"
    unfreeze_last_k: int | None = None  # 2 for the planned partial run
    backbone: str = MODEL_ID
    encoder_lr: float = 2e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    dropout: float = 0.1
    loss: str = "mse"
    max_epochs: int = 10
    patience: int = 3
    min_delta: float = 1e-4
    primary_metric: str = "macro_pearson"
    effective_batch_size: int = 16
    physical_batch_size: int = 4
    gradient_clip_norm: float = 1.0
    precision: str = "fp32"
    shuffle: bool = True
    seed: int = 0
    score_min: float = 0.0
    score_max: float = 100.0
    # F2 only. They stay None in the other modes; in "lora" mode None means default.
    lora_r: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float | None = None
    lora_target_modules: tuple[str, ...] | None = None
    lora_lr: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if (self.mode == "partial") != bool(self.unfreeze_last_k):
            raise ValueError("unfreeze_last_k is required for 'partial' and only for it")
        self._resolve_lora()
        if self.loss != "mse":
            raise ValueError("only 'mse' is implemented")
        if self.primary_metric != "macro_pearson":
            raise ValueError("only 'macro_pearson' is implemented")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        for name in ("max_epochs", "patience", "effective_batch_size", "physical_batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive int")
        if self.physical_batch_size > self.effective_batch_size:
            raise ValueError("physical_batch_size cannot exceed effective_batch_size")
        for name in ("encoder_lr", "head_lr", "gradient_clip_norm"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ValueError(f"{name} must be positive")
        if self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("weight_decay and min_delta cannot be negative")

    def _resolve_lora(self) -> None:
        names = ("lora_r", "lora_alpha", "lora_dropout", "lora_target_modules", "lora_lr")
        if self.mode != "lora":
            given = [name for name in names if getattr(self, name) is not None]
            if given:
                raise ValueError(f"only mode='lora' uses {', '.join(given)}")
            return
        if self.unfreeze_last_k is not None:
            raise ValueError("unfreeze_last_k is not used with mode='lora'")
        if self.encoder_lr != type(self).encoder_lr:
            raise ValueError("mode='lora' does not use encoder_lr; set lora_lr")
        settings = LoraSettings(
            r=_LORA_DEFAULTS.r if self.lora_r is None else self.lora_r,
            alpha=_LORA_DEFAULTS.alpha if self.lora_alpha is None else self.lora_alpha,
            dropout=_LORA_DEFAULTS.dropout if self.lora_dropout is None else self.lora_dropout,
            target_modules=(_LORA_DEFAULTS.target_modules if self.lora_target_modules is None
                            else self.lora_target_modules))
        lr = DEFAULT_LORA_LR if self.lora_lr is None else self.lora_lr
        if not (math.isfinite(lr) and lr > 0):
            raise ValueError("lora_lr must be positive")
        for name, value in (("lora_r", settings.r), ("lora_alpha", settings.alpha),
                            ("lora_dropout", settings.dropout),
                            ("lora_target_modules", settings.target_modules), ("lora_lr", lr)):
            object.__setattr__(self, name, value)

    def lora_settings(self) -> LoraSettings | None:
        if self.mode != "lora":
            return None
        return LoraSettings(self.lora_r, self.lora_alpha, self.lora_dropout, self.lora_target_modules)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "TrainingConfig":
        return cls(**values)
