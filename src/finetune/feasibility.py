"""GPU memory and speed of F0, F1 and F2 on synthetic users of a given length.

    python -m src.finetune.feasibility --encoder-dir DIR --output report.json

Uses the pretrained weights with random token IDs: no participant data and no
text. One measurement is a forward and backward pass over one physical batch
plus an optimizer step. Nothing is truncated; a batch that does not fit is
reported as such.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from .backbone import build_pretrained_regressor
from .collator import UserBatch
from .config import TrainingConfig
from .training import build_optimizer, resolve_precision, train_one_group

MODES = ("frozen", "partial", "lora")
SAFE_FRACTION = 0.85  # of total VRAM, leaving room for fragmentation and longer users


def synthetic_users(users: int, chunks: int, *, seed: int = 0, length: int = 512) -> UserBatch:
    generator = torch.Generator().manual_seed(seed)
    rows = users * chunks
    input_ids = torch.randint(10, 50_000, (rows, length), generator=generator)
    input_ids[:, 0], input_ids[:, -1] = 0, 2
    attention = torch.ones_like(input_ids)
    pooling = attention.clone()
    pooling[:, 0] = pooling[:, -1] = 0
    return UserBatch(
        input_ids=input_ids, attention_mask=attention, pooling_mask=pooling,
        chunk_to_user=torch.arange(users).repeat_interleave(chunks), content_token_count=pooling.sum(dim=1),
        targets=torch.rand(users, 5, generator=generator), num_users=users,
        user_ids=tuple(f"synthetic_{i}" for i in range(users)))


def gpu_report(device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0], "torch": torch.__version__,
                           "cuda_build": torch.version.cuda, "device": device.type}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        out.update(gpu=properties.name, vram_mib=properties.total_memory / 2**20,
                   compute_capability=f"{properties.major}.{properties.minor}",
                   bf16_supported=torch.cuda.is_bf16_supported())
        if shutil.which("nvidia-smi"):
            out["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True).stdout.strip()
    return out


def measure(model, config, optimizer, scaler, batch, device, autocast_dtype, repeats: int) -> dict[str, Any]:
    times = []
    for attempt in range(repeats + 1):  # the first one warms up and allocates optimizer state
        if attempt == 1 and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        train_one_group(model, optimizer, scaler, [batch], [batch.targets], clip_norm=config.gradient_clip_norm,
                        device=device, autocast_dtype=autocast_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if attempt:
            times.append(time.perf_counter() - started)
    out = {"fits": True, "seconds_per_step": sum(times) / len(times)}
    out["chunks_per_second"] = batch.input_ids.shape[0] / out["seconds_per_step"]
    if device.type == "cuda":
        out["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    report: dict[str, Any] = {"environment": gpu_report(device), "precision": args.precision,
                              "chunks_per_user": args.chunks_per_user, "results": {}, "recommendation": {}}
    autocast_dtype, use_scaler = resolve_precision(device, args.precision)
    limit = None if device.type != "cuda" else SAFE_FRACTION * report["environment"]["vram_mib"]
    for mode in MODES:
        config = TrainingConfig(mode=mode, unfreeze_last_k=2 if mode == "partial" else None,
                                precision=args.precision)
        rows, best = [], {}
        for chunks in args.chunks_per_user:
            for users in args.batch_sizes:
                model, _ = build_pretrained_regressor(
                    args.encoder_dir, mode=mode, unfreeze_last_k=config.unfreeze_last_k, head_seed=0,
                    lora=config.lora_settings())
                row: dict[str, Any] = {"users": users, "chunks_per_user": chunks}
                try:
                    model.to(device).train()
                    optimizer = build_optimizer(model, config)
                    scaler = torch.amp.GradScaler("cuda" if use_scaler else "cpu", enabled=use_scaler)
                    row.update(measure(model, config, optimizer, scaler, synthetic_users(users, chunks),
                                       device, autocast_dtype, args.repeats))
                except torch.cuda.OutOfMemoryError:
                    row["fits"] = False
                model = optimizer = scaler = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                rows.append(row)
                print(json.dumps({"mode": mode, **row}), flush=True)
                if not row["fits"]:
                    break
                if limit is None or row["peak_reserved_mib"] <= limit:
                    best[chunks] = users
        report["results"][mode] = rows
        longest = max(args.chunks_per_user)
        report["recommendation"][mode] = (
            {"physical_batch_size": best[longest], "sized_for_chunks_per_user": longest} if longest in best
            else {"problem": f"one user with {longest} chunks does not fit safely; do not truncate, "
                             "report this before changing anything"})
    Path(args.output).expanduser().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["recommendation"], indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m src.finetune.feasibility")
    root.add_argument("--encoder-dir", required=True)
    root.add_argument("--output", required=True)
    root.add_argument("--device", default="cuda")
    root.add_argument("--precision", default="fp32", choices=("fp32", "bf16", "fp16"))
    # About 1,000 words are 1,300 to 1,500 tokens, so 3 chunks; the higher values cover token-heavy users.
    root.add_argument("--chunks-per-user", type=int, nargs="+", default=[3, 4, 6])
    root.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    root.add_argument("--repeats", type=int, default=3)
    return root


if __name__ == "__main__":
    run(parser().parse_args())
