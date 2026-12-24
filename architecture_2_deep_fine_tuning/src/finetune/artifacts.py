"""Identity check of the pretrained files, run once before a training run.

The files carry no revision number, so identity is established by content: the
size and hash of both files must equal what Hugging Face publishes for the
pinned revision. ``model.safetensors`` is checked with SHA-256 (its LFS object
ID) and ``config.json`` with its git blob ID, which is SHA-1 based.

Passing another ``ArtifactSpec`` is for small test fixtures only; the result is
then labeled ``"fixture"``, never ``"pinned"``.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from .roberta_tokenizer import MODEL_ID, REVISION


class ArtifactVerificationError(RuntimeError):
    """A pretrained file is missing, corrupted or different from the pinned one."""


@dataclass(frozen=True)
class ArtifactSpec:
    model_id: str
    revision: str
    weights_bytes: int
    weights_sha256: str
    config_bytes: int
    config_git_sha1: str


PINNED_ROBERTA_BASE = ArtifactSpec(
    model_id=MODEL_ID,
    revision=REVISION,
    weights_bytes=498_818_054,
    weights_sha256="5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
    config_bytes=481,
    config_git_sha1="8db5e7ac5bfc9ec8b613b776009300fe3685d957",
)


@dataclass(frozen=True)
class SourceIdentity:
    """Where the initial weights came from. Stored in every checkpoint."""

    kind: str  # "pinned", "fixture" or "synthetic"
    model_id: str
    revision: str
    weights_sha256: str
    config_git_sha1: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def synthetic_source(name: str) -> SourceIdentity:
    """For randomly initialized test models, which have no pretrained files."""
    return SourceIdentity("synthetic", name, "", "", "")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# (size, git blob ID) published for the pinned revision.
PINNED_TOKENIZER_FILES: Mapping[str, tuple[int, str]] = {
    "config.json": (481, "8db5e7ac5bfc9ec8b613b776009300fe3685d957"),
    "tokenizer.json": (1_355_863, "ad0bcbeb288f0d1373d88e0762e66357f55b8311"),
    "tokenizer_config.json": (25, "34ddbd64a4cd3f2d9d8a9120d3662d0bf91baead"),
    "vocab.json": (898_823, "5606f48548d99a9829d10a96cd364b816b02cd21"),
    "merges.txt": (456_318, "226b0752cac7789c48f0cb3ec53eda48b7be36cc"),
}
# The loading options of ``load_roberta_tokenizer``; they change the token IDs.
TOKENIZER_OPTIONS: Mapping[str, bool] = {"add_prefix_space": False, "split_special_tokens": True}


def tokenizer_identity(directory: str | Path, *, pinned: bool = True) -> dict[str, object]:
    """Fingerprint the tokenizer files; with ``pinned`` require the published ones.

    Pass ``pinned=False`` only for test fixtures; the result says ``"fixture"``.
    """
    directory = Path(directory).expanduser()
    files: dict[str, str] = {}
    for name, (size, expected) in PINNED_TOKENIZER_FILES.items():
        path = directory / name
        if not path.is_file():
            raise ArtifactVerificationError(f"tokenizer file {name} is missing")
        files[name] = git_blob_sha1(path)
        if pinned and (path.stat().st_size != size or files[name] != expected):
            raise ArtifactVerificationError(f"tokenizer file {name} differs from the pinned revision")
    return {"kind": "pinned" if pinned else "fixture", "model_id": MODEL_ID, "revision": REVISION,
            "files": files, "options": dict(TOKENIZER_OPTIONS)}


def verify_artifact(directory: str | Path, spec: ArtifactSpec = PINNED_ROBERTA_BASE) -> SourceIdentity:
    directory = Path(directory).expanduser()
    checks = (
        ("config.json", spec.config_bytes, spec.config_git_sha1, git_blob_sha1),
        ("model.safetensors", spec.weights_bytes, spec.weights_sha256, file_sha256),
    )
    for name, size, expected, digest in checks:
        path = directory / name
        if not path.is_file():
            raise ArtifactVerificationError(f"{name} is missing")
        actual_size = path.stat().st_size
        if actual_size != size:
            raise ArtifactVerificationError(f"{name}: size {actual_size} bytes, expected {size}")
        if digest(path) != expected:
            raise ArtifactVerificationError(f"{name}: checksum differs from the pinned revision")
    return SourceIdentity(
        kind="pinned" if spec == PINNED_ROBERTA_BASE else "fixture",
        model_id=spec.model_id,
        revision=spec.revision,
        weights_sha256=spec.weights_sha256,
        config_git_sha1=spec.config_git_sha1,
    )
