"""Tiny synthetic overfitting run for F0, F1 and F2. An engineering check only.

The labels are random, so nothing here says anything about personality
prediction. The question is whether the pipeline can fit 16 users.

The learning rates are far above the planned real ones, and dropout is off,
because the encoder is tiny and randomly initialized.

Run from the repository root: python tests/finetune/synthetic_experiment.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "tests" / "finetune")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch

from src.finetune.artifacts import synthetic_source
from src.finetune.collator import UserBatchCollator
from src.finetune.config import TrainingConfig
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.model import HierarchicalTraitRegressor
from src.finetune.training import Trainer, evaluate
from test_chunking import FakeTokenizer, words
from test_model import PAD, tiny_config

# Accept when the training MSE is below this fraction of what predicting the
# per-trait mean would give, i.e. the model learned far more than the mean.
MAX_FRACTION_OF_MEAN_BASELINE = 0.1


def synthetic_dataset(users: int, *, offset: int = 0, seed: int = 0) -> UserChunkDataset:
    generator = torch.Generator().manual_seed(seed)
    labels = (torch.rand(users, 5, generator=generator) * 100).tolist()
    records = []
    for index in range(users):
        first = offset + index * 20
        segments = [words(first, 3 + index % 9)] + ([words(first + 12, 7)] if index % 3 == 0 else [])
        records.append(UserRecord(f"synthetic_{offset}_{index}", segments, labels[index]))
    return UserChunkDataset(records, FakeTokenizer(), 16)


def tiny_model(config: TrainingConfig) -> HierarchicalTraitRegressor:
    torch.manual_seed(config.seed)
    encoder_config = tiny_config(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    return HierarchicalTraitRegressor(
        encoder_config, mode=config.mode, unfreeze_last_k=config.unfreeze_last_k, dropout=config.dropout,
        lora=config.lora_settings())


def overfit_config(mode: str, **changes) -> TrainingConfig:
    values = dict(mode=mode, unfreeze_last_k=2 if mode == "partial" else None,
                  head_lr=3e-2, weight_decay=0.0, dropout=0.0,
                  max_epochs=300, patience=1000, effective_batch_size=8, physical_batch_size=3, seed=13)
    # The adapters have their own learning rate and dropout settings.
    values.update({"lora_lr": 3e-3, "lora_dropout": 0.0} if mode == "lora" else {"encoder_lr": 3e-3})
    return TrainingConfig(**{**values, **changes})


def run(mode: str, directory: str | Path, **changes) -> dict:
    config = overfit_config(mode, **changes)
    model = tiny_model(config)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    train, validation = synthetic_dataset(16), synthetic_dataset(8, offset=400, seed=1)
    trainer = Trainer(model, config, source=synthetic_source("tiny-roberta"), pad_token_id=PAD,
                      checkpoint_dir=directory)
    result = trainer.fit(train, validation)
    fit = evaluate(model, train, collator=UserBatchCollator(PAD, supervised=True), normalizer=trainer.normalizer,
                   batch_size=4, device=torch.device("cpu"))
    targets = trainer.normalizer.normalize(torch.tensor([train[i].target for i in range(len(train))]))
    baseline = float((targets - targets.mean(dim=0)).square().mean())
    changed = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    return {"result": result, "fit": fit, "baseline_mse": baseline,
            "changed": changed, "trainable": trainable}


if __name__ == "__main__":
    for mode in ("frozen", "partial", "lora"):
        with tempfile.TemporaryDirectory() as directory:
            out = run(mode, directory)
        history = out["result"].history
        print(f"\n{mode}: mean-predictor MSE {out['baseline_mse']:.5f}")
        print("epoch  train_mse  val_mse  val_macro_pearson")
        for row in history:
            if row["epoch"] in (1, 5, 10, 25, 50, 100, 150, 200, 250, 300):
                pearson = row["val_macro_pearson"]
                shown = "undefined" if pearson is None else f"{pearson:+.3f}"
                print(f"{row['epoch']:5d}  {row['train_mse']:.6f}  {row['val_mse']:.4f}   {shown}")
        fit = out["fit"]
        print(f"final train MSE {fit.mse:.6f} = {fit.mse / out['baseline_mse']:.4f} of baseline; "
              f"train macro Pearson {fit.metrics.macro_pearson:.4f}; "
              f"changed {len(out['changed'])}/{len(out['trainable'])} trainable tensors, "
              f"frozen changed: {len(out['changed'] - out['trainable'])}")
        if mode == "lora":
            adapters = [name for name in out["trainable"] if ".lora_" in name]
            print(f"adapter tensors changed: {len(out['changed'] & set(adapters))}/{len(adapters)}")
