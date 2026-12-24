from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any
import yaml

TRAITS = ("O", "C", "E", "A", "N")
LAYERS = (1, 9, 18, 27, 35, 36)
SPLITS = ("train", "validation", "test")
RESEARCH_COMMAND = "RUN REAL EXPERIMENTS"

class ContractError(ValueError):
    """Non-sensitive contract failure."""

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)

def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def text_hash(comments: list[str]) -> str:
    return digest(comments)

def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))

def yaml_config(path: Path) -> dict:
    result = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    require(isinstance(result, dict), "Invalid config")
    return result

def code_hash() -> str:
    root = Path(__file__).parent
    files = list(root.glob("*.py")) + list((root.parent/"benchmark").glob("*.py"))
    return digest({p.relative_to(root.parent).as_posix():file_hash(p) for p in sorted(files)})

def private_root(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    # Never place real derived data under a Git checkout.
    require(not any((p / ".git").exists() for p in (path, *path.parents)), "Private root must be outside Git checkout")
    return path
