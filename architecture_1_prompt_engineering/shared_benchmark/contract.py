"""Shared benchmark manifest, version 1.0 (proposal, pending team approval).

A manifest is a directory with two files:

* ``manifest.json``: the header (dataset, preprocessing, targets, split).
* ``users.jsonl``: one user per line, in the order all architectures must use.

Records carry a pseudonymous key, a split, the already selected and ordered
text segments and the targets. No other field is allowed, so usernames, gender,
subreddit or flair cannot travel along as model inputs.

Pseudonymization is not anonymization: the text itself can identify a person,
and whoever holds the salt can link a username to its key. Treat manifests as
personal data and keep them outside version control.

Error messages give line numbers and counts, never keys, text or scores.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .splits import SPLITS, validate_split_rosters

CONTRACT_VERSION = "1.0"
TRAIT_ORDER: tuple[str, ...] = ("O", "C", "E", "A", "N")
STATUSES: tuple[str, ...] = ("synthetic", "proposed", "approved")
HEADER_NAME, RECORDS_NAME = "manifest.json", "users.jsonl"

RATIO_TOLERANCE = 1e-6  # allowed |sum(split.ratios) - 1|

_USER_KEY = re.compile(r"u_[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RECORD_FIELDS = frozenset({"user_key", "split", "segments", "targets"})
_HEADER_FIELDS: Mapping[str, frozenset[str]] = {
    "dataset": frozenset({"name", "version", "sources"}),
    "preprocessing": frozenset({"protocol_version", "parameters", "code_version"}),
    "targets": frozenset({"order", "score_min", "score_max"}),
    "split": frozenset({"split_id", "method", "seed", "ratios"}),
}
_TOP_FIELDS = frozenset(_HEADER_FIELDS) | {
    "contract_version", "manifest_id", "manifest_version", "status", "num_users", "records_sha256",
}


class ManifestError(ValueError):
    """The manifest breaks the contract."""


def pseudonymize(identifier: str, salt: bytes) -> str:
    """Keyed hash of a username. The salt is a team secret and is never stored here."""
    if len(salt) < 16:
        raise ValueError("salt must be at least 16 bytes")
    if not identifier.strip():
        raise ValueError("identifier is empty")
    digest = hmac.new(salt, identifier.strip().casefold().encode("utf-8"), hashlib.sha256)
    return "u_" + digest.hexdigest()[:32]


def canonical_digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BenchmarkRecord:
    user_key: str = field(repr=False)
    split: str
    segments: tuple[str, ...] = field(repr=False)
    targets: tuple[float, ...] | None = field(default=None, repr=False)  # TRAIT_ORDER

    def to_json(self) -> dict[str, Any]:
        targets = None if self.targets is None else dict(zip(TRAIT_ORDER, self.targets))
        return {"user_key": self.user_key, "split": self.split,
                "segments": list(self.segments), "targets": targets}


@dataclass(frozen=True)
class Manifest:
    header: Mapping[str, Any] = field(repr=False)
    records: tuple[BenchmarkRecord, ...] = field(repr=False)

    def __repr__(self) -> str:
        sizes = {name: len(self.split_records(name)) for name in SPLITS}
        return f"Manifest(id={self.header['manifest_id']!r}, status={self.status!r}, users={sizes})"

    @property
    def status(self) -> str:
        return self.header["status"]

    @property
    def content_hash(self) -> str:
        """Covers the header and, through ``records_sha256``, every record and their order."""
        return canonical_digest(self.header)

    def split_records(self, split: str) -> tuple[BenchmarkRecord, ...]:
        if split not in SPLITS:
            raise ManifestError("unknown split")
        return tuple(r for r in self.records if r.split == split)

    def cohort_hash(self) -> str:
        return canonical_digest(sorted(r.user_key for r in self.records))

    def split_hash(self) -> str:
        return canonical_digest(sorted((r.user_key, r.split) for r in self.records))


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int too large for a float
        return False


def _is_count(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _is_text(value: Any) -> bool:
    """A string that can be written as UTF-8 (no lone surrogates)."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_name(value: Any) -> bool:
    return _is_text(value) and bool(value.strip())


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _is_json_value(value: Any) -> bool:
    """Plain JSON with string keys and finite numbers."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, str):
        return _is_text(value)
    if isinstance(value, (int, float)):
        return _finite_number(value)
    if isinstance(value, list):
        return all(_is_json_value(v) for v in value)
    if isinstance(value, dict):
        return all(_is_text(k) and _is_json_value(v) for k, v in value.items())
    return False


def _parse_record(data: Any, line: int, low: float, high: float) -> BenchmarkRecord:
    def fail(reason: str) -> None:
        raise ManifestError(f"{RECORDS_NAME} line {line}: {reason}")

    if not isinstance(data, dict) or set(data) != _RECORD_FIELDS:
        fail(f"fields must be exactly {', '.join(sorted(_RECORD_FIELDS))}")
    if not isinstance(data["user_key"], str) or not _USER_KEY.fullmatch(data["user_key"]):
        fail("user_key is not a pseudonymous key (u_ and 32 hex characters)")
    if data["split"] not in SPLITS:
        fail("unknown split")
    segments = data["segments"]
    if not isinstance(segments, list) or not all(_is_text(s) for s in segments):
        fail("segments must be a list of UTF-8 strings")
    targets = data["targets"]
    if targets is not None:
        if not isinstance(targets, dict) or set(targets) != set(TRAIT_ORDER):
            fail("targets must be null or an object with exactly O, C, E, A, N")
        if not all(_finite_number(v) and low <= v <= high for v in targets.values()):
            fail("targets must be finite numbers inside the declared score range")
        targets = tuple(float(targets[t]) for t in TRAIT_ORDER)
    return BenchmarkRecord(data["user_key"], data["split"], tuple(segments), targets)


def _validate_header(header: Any) -> None:
    """Check every field's type and meaning. Messages name fields, never values."""

    def require(condition: bool, rule: str) -> None:
        if not condition:
            raise ManifestError(rule)

    require(isinstance(header, dict) and set(header) == _TOP_FIELDS,
            f"header fields must be exactly {', '.join(sorted(_TOP_FIELDS))}")
    require(header["contract_version"] == CONTRACT_VERSION, "unsupported contract_version")
    require(isinstance(header["status"], str) and header["status"] in STATUSES,
            f"status must be one of {', '.join(STATUSES)}")
    for name, fields in _HEADER_FIELDS.items():
        require(isinstance(header[name], dict) and set(header[name]) == fields,
                f"header.{name} fields must be exactly {', '.join(sorted(fields))}")
    require(_is_name(header["manifest_id"]), "manifest_id must be a non-empty string")
    require(_is_name(header["manifest_version"]), "manifest_version must be a non-empty string")
    require(_is_count(header["num_users"]), "num_users must be a non-negative integer")
    require(_is_sha256(header["records_sha256"]), "records_sha256 must be 64 lowercase hex characters")

    dataset = header["dataset"]
    for name in ("name", "version"):
        require(_is_name(dataset[name]), f"dataset.{name} must be a non-empty string")
    sources = dataset["sources"]
    require(isinstance(sources, list), "dataset.sources must be a list")
    require(bool(sources) or header["status"] == "synthetic",
            "dataset.sources cannot be empty unless the manifest is synthetic")
    names = set()
    for position, source in enumerate(sources, 1):
        label = f"dataset.sources entry {position}"
        require(isinstance(source, dict) and set(source) == {"name", "sha256"},
                f"{label}: fields must be exactly name, sha256")
        require(_is_name(source["name"]) and "/" not in source["name"] and "\\" not in source["name"],
                f"{label}: name must be a file name without a path")
        require(_is_sha256(source["sha256"]), f"{label}: sha256 must be 64 lowercase hex characters")
        require(source["name"] not in names, f"{label}: repeated name")
        names.add(source["name"])

    preprocessing = header["preprocessing"]
    for name in ("protocol_version", "code_version"):
        require(_is_name(preprocessing[name]), f"preprocessing.{name} must be a non-empty string")
    parameters = preprocessing["parameters"]
    require(isinstance(parameters, dict) and _is_json_value(parameters),
            "preprocessing.parameters must be an object of JSON values with finite numbers")
    require("words_per_user" not in parameters or _is_count(parameters["words_per_user"], 1),
            "preprocessing.parameters.words_per_user must be a positive integer")
    require("seed" not in parameters or _is_count(parameters["seed"]),
            "preprocessing.parameters.seed must be a non-negative integer")

    split = header["split"]
    for name in ("split_id", "method"):
        require(_is_name(split[name]), f"split.{name} must be a non-empty string")
    require(_is_count(split["seed"]), "split.seed must be a non-negative integer")
    ratios = split["ratios"]
    require(isinstance(ratios, list) and len(ratios) == len(SPLITS)
            and all(_finite_number(r) and r > 0 for r in ratios),
            "split.ratios must be three finite positive numbers (train, validation, test)")
    require(abs(math.fsum(ratios) - 1.0) <= RATIO_TOLERANCE, "split.ratios must sum to 1")

    targets = header["targets"]
    require(targets["order"] == list(TRAIT_ORDER), "targets.order must be O, C, E, A, N")
    low, high = targets["score_min"], targets["score_max"]
    require(_finite_number(low) and _finite_number(high) and low < high,
            "targets score range is invalid")


def _validate_records(records: Sequence[BenchmarkRecord], required: Sequence[str]) -> None:
    validate_split_rosters(
        {name: [r.user_key for r in records if r.split == name] for name in SPLITS}, required=required)
    # The same whole text under two keys in different splits is leakage too.
    owners: dict[str, str] = {}
    leaked = 0
    for record in records:
        text = [s.strip() for s in record.segments if s.strip()]
        if not text:
            continue
        digest = canonical_digest(sorted(text))
        leaked += owners.setdefault(digest, record.split) != record.split
    if leaked:
        raise ManifestError(f"{leaked} users have the same full text as a user in another split")


def write_manifest(
    directory: str | Path,
    records: Iterable[BenchmarkRecord],
    *,
    manifest_id: str,
    manifest_version: str,
    status: str,
    dataset: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    split: Mapping[str, Any],
    score_min: float = 0.0,
    score_max: float = 100.0,
    required_splits: Sequence[str] = SPLITS,
) -> Manifest:
    """Validate and write. Only synthetic manifests may go inside a git working tree.

    This function selects no users and assigns no splits: it records decisions
    made elsewhere.
    """
    directory = Path(directory).expanduser().resolve()
    if status != "synthetic" and any((p / ".git").exists() for p in (directory, *directory.parents)):
        raise ManifestError("real manifests must be written outside git working trees")
    parsed, lines = [], []
    header = {
        "contract_version": CONTRACT_VERSION, "manifest_id": manifest_id,
        "manifest_version": manifest_version, "status": status, "dataset": dataset,
        "preprocessing": preprocessing, "split": split,
        "targets": {"order": list(TRAIT_ORDER), "score_min": score_min, "score_max": score_max},
        "num_users": 0, "records_sha256": "0" * 64,  # filled in below
    }
    _validate_header(header)
    for line, record in enumerate(records, 1):
        # Checked here because serializing would silently turn a string into a list
        # of characters, or drop extra target values.
        if not isinstance(record.segments, (tuple, list)) or not (
                record.targets is None or len(record.targets) == len(TRAIT_ORDER)):
            raise ManifestError(f"{RECORDS_NAME} line {line}: segments or targets have the wrong shape")
        data = record.to_json()
        parsed.append(_parse_record(data, line, score_min, score_max))
        lines.append(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n")
    _validate_records(parsed, required_splits)
    raw = "".join(lines).encode("utf-8")
    header.update(num_users=len(parsed), records_sha256=hashlib.sha256(raw).hexdigest())
    directory.mkdir(parents=True, exist_ok=True)
    (directory / RECORDS_NAME).write_bytes(raw)
    (directory / HEADER_NAME).write_text(json.dumps(header, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return Manifest(header, tuple(parsed))


def load_manifest(
    directory: str | Path,
    *,
    expected_hash: str | None = None,
    require_approved: bool = False,
    required_splits: Sequence[str] = SPLITS,
) -> Manifest:
    """Read and validate everything. Nothing is skipped or repaired.

    ``require_approved`` needs ``expected_hash``, the value recorded at approval:
    the ``status`` field alone can be edited by anyone.
    """
    if expected_hash is not None and not _is_sha256(expected_hash):
        raise ManifestError("expected_hash must be 64 lowercase hex characters")
    if require_approved and expected_hash is None:
        raise ManifestError("require_approved needs the approved manifest's expected_hash")
    directory = Path(directory).expanduser()
    for name in (HEADER_NAME, RECORDS_NAME):
        if not (directory / name).is_file():
            raise ManifestError(f"{name} is missing")
    try:
        header = json.loads((directory / HEADER_NAME).read_text(encoding="utf-8"))
    except (ValueError, RecursionError):  # includes decoding errors and oversized integers
        raise ManifestError(f"{HEADER_NAME} is not valid UTF-8 JSON") from None
    _validate_header(header)
    raw = (directory / RECORDS_NAME).read_bytes()
    if hashlib.sha256(raw).hexdigest() != header["records_sha256"]:
        raise ManifestError(f"{RECORDS_NAME} does not match records_sha256")
    low, high = header["targets"]["score_min"], header["targets"]["score_max"]
    records = []
    # split on "\n" only: JSON text may contain U+2028, which splitlines() would cut.
    for line, text in enumerate(raw.split(b"\n"), 1):
        if not text:
            continue
        try:
            data = json.loads(text.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ManifestError(f"{RECORDS_NAME} line {line}: not valid UTF-8 JSON") from None
        records.append(_parse_record(data, line, low, high))
    if len(records) != header["num_users"]:
        raise ManifestError("number of records differs from num_users")
    _validate_records(records, required_splits)
    manifest = Manifest(header, tuple(records))
    if expected_hash is not None and manifest.content_hash != expected_hash:
        raise ManifestError("manifest hash differs from the expected one")
    if require_approved and manifest.status != "approved":
        raise ManifestError(f"manifest status is {manifest.status!r}, not 'approved'")
    return manifest
