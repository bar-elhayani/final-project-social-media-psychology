"""Manifest records -> ``UserRecord`` -> ``UserChunkDataset`` for Architecture 2.

Every user of the split goes into the dataset, including users without content
or labels, so exclusions stay visible in coverage reports. The test split is
refused unless the caller states that this is the final evaluation.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..benchmark.contract import TRAIT_ORDER, Manifest, canonical_digest
from .dataset import UserChunkDataset, UserRecord


class BenchmarkAccessError(RuntimeError):
    """The requested use of a split is not allowed."""


def user_records(manifest: Manifest, split: str, *, final_evaluation: bool = False) -> list[UserRecord]:
    if split == "test" and not final_evaluation:
        raise BenchmarkAccessError("the test split is only for the final evaluation")
    return [
        UserRecord(
            user_id=r.user_key,
            segments=r.segments,
            target=None if r.targets is None else dict(zip(TRAIT_ORDER, r.targets)),
        )
        for r in manifest.split_records(split)
    ]


def benchmark_identity(manifest: Manifest) -> dict[str, Any]:
    """What a checkpoint stores about the benchmark: versions and hashes only."""
    header = manifest.header
    return {
        "manifest_id": header["manifest_id"],
        "manifest_version": header["manifest_version"],
        "manifest_sha256": manifest.content_hash,
        "status": header["status"],
        "dataset": {"name": header["dataset"]["name"], "version": header["dataset"]["version"],
                    "sources_sha256": canonical_digest(header["dataset"]["sources"])},
        "preprocessing": {"protocol_version": header["preprocessing"]["protocol_version"],
                          "code_version": header["preprocessing"]["code_version"],
                          "parameters_sha256": canonical_digest(header["preprocessing"]["parameters"])},
        "split_id": header["split"]["split_id"],
        "split_assignment_sha256": manifest.split_hash(),
        "cohort_sha256": manifest.cohort_hash(),
        "targets": dict(header["targets"]),
    }


def build_dataset(
    manifest: Manifest,
    split: str,
    tokenizer: Any,
    max_sequence_length: int,
    *,
    tokenizer_identity: Mapping[str, Any],
    final_evaluation: bool = False,
) -> UserChunkDataset:
    records = user_records(manifest, split, final_evaluation=final_evaluation)
    return UserChunkDataset(
        records, tokenizer, max_sequence_length,
        split=split,
        benchmark=benchmark_identity(manifest),
        tokenizer_identity=dict(tokenizer_identity),
        roster=tuple(r.user_id for r in records),
    )
