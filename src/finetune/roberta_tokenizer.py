"""RoBERTa-specific tokenizer loading and content-safety checks.

``chunking.py`` stays model-agnostic. This wrapper satisfies its ``Tokenizer``
protocol and guarantees that text content never encodes to a structural special
token (BOS, EOS/SEP, PAD or MASK). A PAD ID inside attended content would also
shift RoBERTa's default position IDs.

The text is never edited. With ``split_special_tokens=True`` a literal string
such as ``<pad>`` is tokenized as ordinary characters. If a structural special ID
still appears, ``UnsafeEncodingError`` is raised.

``<unk>`` is not rejected: it does not change the layout or the position IDs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .chunking import TokenizerContractError

MODEL_ID = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


class UnsafeEncodingError(ValueError):
    """Content encoded to a structural special token. The message has no text."""


class RobertaContentTokenizer:
    """Encodes content only; refuses structural special IDs in the result."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self.hf_tokenizer = hf_tokenizer
        self.cls_token_id: int = hf_tokenizer.cls_token_id
        self.sep_token_id: int = hf_tokenizer.sep_token_id
        self.pad_token_id: int = hf_tokenizer.pad_token_id
        self.model_max_length: int = hf_tokenizer.model_max_length
        structural = (
            hf_tokenizer.bos_token_id,
            hf_tokenizer.eos_token_id,
            hf_tokenizer.cls_token_id,
            hf_tokenizer.sep_token_id,
            hf_tokenizer.pad_token_id,
            hf_tokenizer.mask_token_id,
        )
        if any(token_id is None for token_id in structural):
            raise TokenizerContractError("tokenizer is missing a structural special token")
        self.structural_ids: frozenset[int] = frozenset(structural)

    def __call__(self, text: str, *, add_special_tokens: bool = False, truncation: bool = False) -> dict[str, list[int]]:
        if add_special_tokens or truncation:
            raise TokenizerContractError("content encoding requires add_special_tokens=False and truncation=False")
        # verbose=False silences the length warning: long inputs are chunked afterwards.
        ids = self.hf_tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        found = sorted(self.structural_ids.intersection(ids))
        if found:
            raise UnsafeEncodingError(f"content encoded to structural special token IDs {found}")
        return {"input_ids": list(ids)}


def load_roberta_tokenizer(
    directory: str | Path,
    *,
    add_prefix_space: bool = False,
    split_special_tokens: bool = True,
) -> RobertaContentTokenizer:
    """Load from a local directory only; never touches the network."""
    directory = Path(directory).expanduser()
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"tokenizer directory is missing: {', '.join(missing)}")

    from transformers import RobertaTokenizer  # imported lazily: Phase 1 needs no packages

    hf_tokenizer = RobertaTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        add_prefix_space=add_prefix_space,
        split_special_tokens=split_special_tokens,
    )
    return RobertaContentTokenizer(hf_tokenizer)
