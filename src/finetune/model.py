"""Hierarchical multi-task regressor: shared RoBERTa, two mean poolings, one head.

Adaptation modes:

* ``"frozen"`` (F0): the whole encoder is frozen and always in eval mode.
* ``"partial"`` (F1): only the last K Transformer blocks are trainable.
  Embeddings and earlier blocks stay frozen and in eval mode; the trainable
  blocks follow ``model.train()`` / ``model.eval()``.
* ``"lora"`` (F2): all pretrained weights are frozen and the encoder stays in
  eval mode; LoRA adapters are trainable and only their dropout follows
  ``model.train()`` / ``model.eval()`` (see ``lora.py``).

The head follows ``model.train()`` / ``model.eval()`` in all modes. Outputs are
raw regression values in O, C, E, A, N order: no softmax, sigmoid or clipping.

Precision: the intended training setup is autocast with float32 master
parameters. Pooling accumulates in float32 and its result is cast to the head's
dtype, so explicit lower-precision conversion also runs where the backend can.

The model never downloads anything. It is built from a given ``RobertaModel``
or ``RobertaConfig``. A given encoder instance is modified in place (its
``requires_grad`` flags, train/eval state and, in ``"lora"`` mode, added
adapter layers).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Union

import torch
from torch import nn
from transformers import RobertaConfig, RobertaModel

from .collator import create_position_ids
from .dataset import TRAIT_ORDER
from .lora import LoraSettings, adapter_modules, inject_lora
from .pooling import masked_mean_pool, weighted_user_pool
from .roberta_tokenizer import UnsafeEncodingError

MODES: tuple[str, ...] = ("frozen", "partial", "lora")


class HierarchicalTraitRegressor(nn.Module):
    def __init__(
        self,
        encoder: Union[RobertaModel, RobertaConfig],
        *,
        mode: str,
        unfreeze_last_k: int | None = None,
        dropout: float = 0.1,
        lora: LoraSettings | None = None,
    ) -> None:
        super().__init__()
        if isinstance(encoder, RobertaConfig):
            encoder = RobertaModel(encoder, add_pooling_layer=False)
        if not isinstance(encoder, RobertaModel):
            raise TypeError("encoder must be a RobertaModel or a RobertaConfig")
        if encoder.pooler is not None:
            raise ValueError("build the encoder with add_pooling_layer=False")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if adapter_modules(encoder):
            raise ValueError("the encoder already carries adapters; build a new one")
        if mode == "lora":
            if unfreeze_last_k is not None:
                raise ValueError("unfreeze_last_k is not used with mode='lora'")
            unfreeze_last_k = 0
            lora = LoraSettings() if lora is None else lora
            if not isinstance(lora, LoraSettings):
                raise TypeError("lora must be a LoraSettings")
        elif lora is not None:
            raise ValueError("LoRA settings are only valid with mode='lora'")
        blocks = encoder.encoder.layer
        if mode == "lora":
            pass
        elif mode == "frozen":
            if unfreeze_last_k not in (None, 0):
                raise ValueError("unfreeze_last_k is only valid with mode='partial'")
            unfreeze_last_k = 0
        elif type(unfreeze_last_k) is not int or not 1 <= unfreeze_last_k <= len(blocks):
            raise ValueError(f"mode='partial' needs unfreeze_last_k in 1..{len(blocks)}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.mode = mode
        self.unfreeze_last_k = unfreeze_last_k
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(
            OrderedDict(
                norm=nn.LayerNorm(hidden),
                dropout=nn.Dropout(dropout),
                linear=nn.Linear(hidden, len(TRAIT_ORDER)),
            )
        )
        self._trainable_block_indices = tuple(range(len(blocks) - unfreeze_last_k, len(blocks)))
        encoder.requires_grad_(False)
        for index in self._trainable_block_indices:
            blocks[index].requires_grad_(True)
        # After the head, so that the head's initial weights match F0 and F1.
        self.lora = lora
        self.adapted_modules = () if lora is None else inject_lora(encoder, lora)
        self.train(self.training)

    def train(self, mode: bool = True) -> "HierarchicalTraitRegressor":
        """Keep every frozen part of the encoder in eval mode."""
        super().train(mode)
        self.encoder.eval()
        for index in self._trainable_block_indices:
            self.encoder.encoder.layer[index].train(mode)
        if self.adapted_modules:
            for module in adapter_modules(self.encoder).values():
                module.lora_dropout.train(mode)
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pooling_mask: torch.Tensor,
        chunk_to_user: torch.Tensor,
        content_token_count: torch.Tensor,
        num_users: int,
    ) -> torch.Tensor:
        """All C chunks in one encoder pass; returns [B, 5]."""
        if input_ids.ndim != 2 or not input_ids.shape == attention_mask.shape == pooling_mask.shape:
            raise ValueError("input_ids, attention_mask and pooling_mask must share shape [C, L]")
        config = self.encoder.config
        if not bool(((input_ids >= 0) & (input_ids < config.vocab_size)).all()):
            raise ValueError("input_ids outside the encoder vocabulary")
        if bool(((pooling_mask == 1) & (attention_mask == 0)).any()):
            raise ValueError("pooling_mask selects padding positions")
        if not torch.equal(pooling_mask.sum(dim=1), content_token_count):
            raise ValueError("content_token_count disagrees with pooling_mask")
        padding_idx = self.encoder.embeddings.padding_idx
        if bool(((input_ids == padding_idx) & (attention_mask == 1)).any()):
            raise UnsafeEncodingError("an attended position holds the padding token ID")
        position_ids = create_position_ids(attention_mask, padding_idx, config.max_position_embeddings)
        hidden_states = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids
        ).last_hidden_state
        chunk_representations = masked_mean_pool(hidden_states, pooling_mask)
        users = weighted_user_pool(chunk_representations, chunk_to_user, content_token_count, num_users)
        # Pooling accumulates in float32; the head may hold another dtype (e.g. model.half()).
        return self.head(users.to(self.head.linear.weight.dtype))

    def parameter_report(self) -> dict[str, Any]:
        def count(module: nn.Module, trainable: bool) -> int:
            return sum(p.numel() for p in module.parameters() if p.requires_grad is trainable)

        total = sum(p.numel() for p in self.parameters())
        encoder_trainable = count(self.encoder, True)
        head_trainable = count(self.head, True)
        layers = [f"encoder.encoder.layer.{i}" for i in self._trainable_block_indices]
        adapted = [f"encoder.{name}" for name in self.adapted_modules]
        layers += adapted
        layers += [f"head.{name}" for name, m in self.head.named_children() if any(True for _ in m.parameters())]
        lora_parameters = sum(p.numel() for name, p in self.encoder.named_parameters() if ".lora_" in name)
        return {
            "total": total,
            "frozen_encoder": count(self.encoder, False),
            "trainable_lora": lora_parameters,
            "trainable_total": encoder_trainable + head_trainable,
            "adapted_modules": adapted,
            "trainable_encoder": encoder_trainable,
            "trainable_head": head_trainable,
            "frozen": total - encoder_trainable - head_trainable,
            "trainable_percent": 100.0 * (encoder_trainable + head_trainable) / total,
            "trainable_layers": layers,
        }
