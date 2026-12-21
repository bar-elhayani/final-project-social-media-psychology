"""Turn one user's ordered text segments into unpadded, fixed-capacity chunks.

Layout of a chunk (RoBERTa-style contract)::

    BOS  seg_a tokens  SEP  seg_b tokens  EOS

BOS is the tokenizer's ``cls_token_id``; SEP and EOS are its ``sep_token_id``.

Coverage is defined against the canonical content-token sequence: each non-blank
segment tokenized on its own with ``add_special_tokens=False`` and
``truncation=False``. This is NOT necessarily what tokenizing the concatenated
text would give, and decoded text is never compared.

This module does no cleaning, selection or splitting of users. Error messages
never include segment text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence

# Hugging Face uses a huge sentinel when a tokenizer has no known maximum length.
_UNSET_MODEL_MAX_LENGTH = 10**9


class TokenizerContractError(ValueError):
    """The tokenizer does not satisfy the interface this module needs."""


class CoverageError(RuntimeError):
    """The chunks do not reproduce the canonical content tokens exactly."""


class Tokenizer(Protocol):
    """Minimal interface. ``model_max_length`` is optional but checked if present."""

    cls_token_id: int
    sep_token_id: int

    def __call__(self, text: str, *, add_special_tokens: bool, truncation: bool) -> Mapping[str, Any]:
        ...


class TokenKind(Enum):
    CONTENT = "content"
    SEPARATOR = "separator"
    BOS = "bos"
    EOS = "eos"


class ChunkingStatus(Enum):
    OK = "ok"
    NO_CONTENT = "no_content"


@dataclass(frozen=True)
class Span:
    """Maps a slice of a chunk back to a slice of one segment (end-exclusive)."""

    segment_index: int
    token_start: int
    token_end: int
    chunk_start: int
    chunk_end: int


@dataclass(frozen=True)
class Chunk:
    input_ids: tuple[int, ...] = field(repr=False)
    attention_mask: tuple[int, ...] = field(repr=False)
    pooling_mask: tuple[int, ...] = field(repr=False)
    token_kinds: tuple[TokenKind, ...] = field(repr=False)
    spans: tuple[Span, ...]
    content_token_count: int

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass(frozen=True)
class ChunkingResult:
    status: ChunkingStatus
    chunks: tuple[Chunk, ...]
    # One entry per input segment, in order; empty for skipped segments.
    canonical_tokens: tuple[tuple[int, ...], ...] = field(repr=False)
    skipped_segments: tuple[int, ...]

    @property
    def total_content_tokens(self) -> int:
        return sum(len(ids) for ids in self.canonical_tokens)

    @property
    def covered_content_tokens(self) -> int:
        return sum(chunk.content_token_count for chunk in self.chunks)

    @property
    def coverage(self) -> float | None:
        """Covered / canonical tokens, or ``None`` when there is no content."""
        total = self.total_content_tokens
        return self.covered_content_tokens / total if total else None


def _is_token_id(value: object) -> bool:
    return type(value) is int and value >= 0


def _validate_tokenizer(tokenizer: Any, max_sequence_length: int) -> tuple[int, int]:
    if not callable(tokenizer):
        raise TokenizerContractError("tokenizer must be callable")
    ids = []
    for name in ("cls_token_id", "sep_token_id"):
        value = getattr(tokenizer, name, None)
        if not _is_token_id(value):
            raise TokenizerContractError(f"tokenizer.{name} must be a non-negative int")
        ids.append(value)
    model_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max, int) and model_max < _UNSET_MODEL_MAX_LENGTH:
        if max_sequence_length > model_max:
            raise ValueError(
                f"max_sequence_length={max_sequence_length} exceeds tokenizer.model_max_length={model_max}"
            )
    return ids[0], ids[1]


def _tokenize(tokenizer: Tokenizer, text: str, index: int) -> tuple[int, ...]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    try:
        ids = encoded["input_ids"]
    except (KeyError, TypeError) as error:
        raise TokenizerContractError(f"segment {index}: tokenizer output has no 'input_ids'") from error
    if not isinstance(ids, (list, tuple)) or not all(_is_token_id(i) for i in ids):
        raise TokenizerContractError(f"segment {index}: 'input_ids' must be a flat list of non-negative ints")
    return tuple(ids)


class _ChunkBuilder:
    """Accumulates the body of one chunk (everything between BOS and EOS)."""

    def __init__(self, capacity: int, bos_id: int, sep_id: int) -> None:
        self.capacity = capacity
        self.bos_id = bos_id
        self.sep_id = sep_id
        self._reset()

    def _reset(self) -> None:
        self.ids: list[int] = []
        self.kinds: list[TokenKind] = []
        self.spans: list[Span] = []

    def room_for_new_segment(self) -> int:
        """Content tokens that fit if another segment is added (separator included)."""
        separator = 1 if self.ids else 0
        return self.capacity - len(self.ids) - separator

    def add(self, segment_index: int, token_start: int, piece: Sequence[int]) -> None:
        if self.ids:
            self.ids.append(self.sep_id)
            self.kinds.append(TokenKind.SEPARATOR)
        chunk_start = len(self.ids) + 1  # +1 for BOS
        self.ids.extend(piece)
        self.kinds.extend([TokenKind.CONTENT] * len(piece))
        self.spans.append(
            Span(segment_index, token_start, token_start + len(piece), chunk_start, chunk_start + len(piece))
        )

    def flush(self, out: list[Chunk]) -> None:
        if not self.ids:
            return
        input_ids = (self.bos_id, *self.ids, self.sep_id)
        kinds = (TokenKind.BOS, *self.kinds, TokenKind.EOS)
        # Masks come from token kind (provenance), never from token-ID equality.
        pooling = tuple(int(kind is TokenKind.CONTENT) for kind in kinds)
        out.append(
            Chunk(
                input_ids=input_ids,
                attention_mask=(1,) * len(input_ids),
                pooling_mask=pooling,
                token_kinds=kinds,
                spans=tuple(self.spans),
                content_token_count=sum(pooling),
            )
        )
        self._reset()


def _verify_chunk(
    chunk: Chunk,
    number: int,
    max_sequence_length: int,
    bos_id: int | None,
    sep_id: int | None,
) -> list[tuple[int, int, int]]:
    """Check one unpadded chunk; return its (segment, position, token_id) triples."""

    def fail(reason: str) -> None:
        raise CoverageError(f"chunk {number}: {reason}")

    size = len(chunk.input_ids)
    if size > max_sequence_length:
        fail(f"length {size} exceeds {max_sequence_length}")
    if not len(chunk.attention_mask) == len(chunk.pooling_mask) == len(chunk.token_kinds) == size:
        fail("mask lengths differ from input_ids")
    if not all(_is_token_id(i) for i in chunk.input_ids):
        fail("input_ids must be non-negative ints")
    for name in ("attention_mask", "pooling_mask"):
        if not all(type(v) is int and v in (0, 1) for v in getattr(chunk, name)):
            fail(f"{name} must contain only 0 and 1")
    if not all(v == 1 for v in chunk.attention_mask):
        fail("attention_mask of an unpadded chunk must be all ones")
    if not chunk.spans:
        fail("has no content tokens")

    # The layout is fully determined by the spans: BOS, span, (SEP, span)*, EOS.
    kinds = [TokenKind.BOS]
    triples: list[tuple[int, int, int]] = []
    for span_number, span in enumerate(chunk.spans):
        bounds = (span.segment_index, span.token_start, span.token_end, span.chunk_start, span.chunk_end)
        if not all(_is_token_id(v) for v in bounds):
            fail("span fields must be non-negative ints")
        if span_number:
            kinds.append(TokenKind.SEPARATOR)
        length = span.chunk_end - span.chunk_start
        if length < 1 or length != span.token_end - span.token_start:
            fail("span is empty or its lengths disagree")
        if span.chunk_start != len(kinds) or span.chunk_end > size - 1:
            fail("span boundaries do not match the chunk layout")
        kinds.extend([TokenKind.CONTENT] * length)
        for offset in range(length):
            token_id = chunk.input_ids[span.chunk_start + offset]
            triples.append((span.segment_index, span.token_start + offset, token_id))
    kinds.append(TokenKind.EOS)

    if len(kinds) != size:
        fail("spans do not account for every content position")
    if tuple(chunk.token_kinds) != tuple(kinds):
        fail("token_kinds disagree with span provenance")
    if tuple(chunk.pooling_mask) != tuple(int(k is TokenKind.CONTENT) for k in kinds):
        fail("pooling_mask disagrees with provenance")
    if chunk.content_token_count != len(triples):
        fail("content_token_count disagrees with provenance")

    for token_id, kind in zip(chunk.input_ids, kinds):
        if kind is TokenKind.BOS and bos_id is not None and token_id != bos_id:
            fail("wrong BOS token id")
        if kind in (TokenKind.SEPARATOR, TokenKind.EOS) and sep_id is not None and token_id != sep_id:
            fail("wrong separator or EOS token id")
    return triples


def verify_coverage(
    result: ChunkingResult,
    max_sequence_length: int,
    *,
    bos_id: int | None = None,
    sep_id: int | None = None,
) -> None:
    """Raise ``CoverageError`` unless the result is internally consistent.

    Checks every chunk's layout, masks, kinds and spans, the status, and that
    the chunks reproduce the canonical tokens exactly. BOS and separator IDs are
    checked only when ``bos_id`` and ``sep_id`` are given. Chunks must be unpadded.
    """
    expected = [
        (segment, position, token_id)
        for segment, ids in enumerate(result.canonical_tokens)
        for position, token_id in enumerate(ids)
    ]
    expected_status = ChunkingStatus.OK if expected else ChunkingStatus.NO_CONTENT
    if result.status is not expected_status:
        raise CoverageError("status is inconsistent with the presence of content")
    if result.skipped_segments != tuple(i for i, ids in enumerate(result.canonical_tokens) if not ids):
        raise CoverageError("skipped_segments disagrees with the canonical tokens")

    actual: list[tuple[int, int, int]] = []
    for number, chunk in enumerate(result.chunks):
        actual.extend(_verify_chunk(chunk, number, max_sequence_length, bos_id, sep_id))
    if actual != expected:
        raise CoverageError("chunked content tokens differ from the canonical sequence")
    if result.covered_content_tokens != result.total_content_tokens:
        raise CoverageError("content token totals disagree")


def chunk_segments(segments: Sequence[str], tokenizer: Tokenizer, max_sequence_length: int) -> ChunkingResult:
    """Greedily pack ordered segments into chunks of at most ``max_sequence_length``.

    Whole segments stay together. A segment longer than an empty chunk starts a
    new chunk and is cut into consecutive pieces; its last piece may share a
    chunk with later segments. Chunks do not overlap and are not padded.

    Blank segments (empty or whitespace only) are skipped without calling the
    tokenizer. Segments that tokenize to nothing are skipped too.
    """
    if type(max_sequence_length) is not int or max_sequence_length < 3:
        raise ValueError("max_sequence_length must be an int >= 3 (BOS + 1 content token + EOS)")
    if isinstance(segments, (str, bytes)):
        raise TypeError("segments must be a sequence of strings, not a single string")
    bos_id, sep_id = _validate_tokenizer(tokenizer, max_sequence_length)

    canonical: list[tuple[int, ...]] = []
    skipped: list[int] = []
    for index, text in enumerate(segments):
        if not isinstance(text, str):
            raise TypeError(f"segment {index} is not a string")
        ids = _tokenize(tokenizer, text, index) if text.strip() else ()
        canonical.append(ids)
        if not ids:
            skipped.append(index)

    capacity = max_sequence_length - 2  # BOS and EOS
    builder = _ChunkBuilder(capacity, bos_id, sep_id)
    chunks: list[Chunk] = []
    for index, ids in enumerate(canonical):
        if not ids:
            continue
        if len(ids) <= builder.room_for_new_segment():
            builder.add(index, 0, ids)
        elif len(ids) <= capacity:
            builder.flush(chunks)
            builder.add(index, 0, ids)
        else:
            builder.flush(chunks)
            for start in range(0, len(ids), capacity):
                builder.flush(chunks)
                builder.add(index, start, ids[start : start + capacity])
    builder.flush(chunks)

    result = ChunkingResult(
        status=ChunkingStatus.OK if chunks else ChunkingStatus.NO_CONTENT,
        chunks=tuple(chunks),
        canonical_tokens=tuple(canonical),
        skipped_segments=tuple(skipped),
    )
    verify_coverage(result, max_sequence_length, bos_id=bos_id, sep_id=sep_id)
    return result
