"""Synthetic tests for src.finetune.chunking. No real data, no third-party packages."""

import random
import unittest
from dataclasses import replace

from src.finetune.chunking import (
    ChunkingStatus,
    CoverageError,
    TokenKind,
    TokenizerContractError,
    chunk_segments,
    verify_coverage,
)

BOS, SEP = 0, 2


class FakeTokenizer:
    """Whitespace tokenizer. 'w<n>' -> 100 + n; '<sep>' and '<bos>' collide with special IDs."""

    cls_token_id = BOS
    sep_token_id = SEP
    model_max_length = 512

    def __init__(self):
        self.calls = []

    def __call__(self, text, *, add_special_tokens, truncation):
        self.calls.append((add_special_tokens, truncation))
        special = {"<bos>": BOS, "<sep>": SEP, "<none>": None}
        ids = [special[w] if w in special else 100 + int(w[1:]) for w in text.split()]
        return {"input_ids": [i for i in ids if i is not None]}


def words(start, count):
    return " ".join(f"w{i}" for i in range(start, start + count))


def content(chunk):
    return [t for t, keep in zip(chunk.input_ids, chunk.pooling_mask) if keep]


def flat(result):
    return [t for chunk in result.chunks for t in content(chunk)]


class ChunkingTests(unittest.TestCase):
    MAX = 10  # capacity 8

    def run_chunking(self, segments, max_len=None):
        return chunk_segments(segments, FakeTokenizer(), max_len or self.MAX)

    def test_t01_single_short_segment(self):
        result = self.run_chunking([words(0, 3)])
        self.assertEqual(result.status, ChunkingStatus.OK)
        self.assertEqual(result.chunks[0].input_ids, (BOS, 100, 101, 102, SEP))
        self.assertEqual(result.coverage, 1.0)

    def test_t02_multiple_short_segments_one_chunk(self):
        result = self.run_chunking([words(0, 2), words(2, 2)])
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.chunks[0].input_ids, (BOS, 100, 101, SEP, 102, 103, SEP))

    def test_t03_exact_capacity(self):
        result = self.run_chunking([words(0, 8)])
        self.assertEqual([len(c) for c in result.chunks], [10])

    def test_t03b_exact_capacity_with_separator(self):
        result = self.run_chunking([words(0, 3), words(3, 4)])
        self.assertEqual([len(c) for c in result.chunks], [10])

    def test_t03c_separator_counts_against_capacity(self):
        result = self.run_chunking([words(0, 4), words(4, 4)])
        self.assertEqual([c.content_token_count for c in result.chunks], [4, 4])

    def test_t04_capacity_exceeded_by_one(self):
        result = self.run_chunking([words(0, 9)])
        self.assertEqual([c.content_token_count for c in result.chunks], [8, 1])

    def test_t05_segment_needs_several_chunks(self):
        result = self.run_chunking([words(0, 30)])
        self.assertEqual([c.content_token_count for c in result.chunks], [8, 8, 8, 6])
        self.assertEqual([(s.token_start, s.token_end) for c in result.chunks for s in c.spans],
                         [(0, 8), (8, 16), (16, 24), (24, 30)])

    def test_t06_mixed_segments_with_splitting(self):
        result = self.run_chunking([words(0, 3), words(3, 12), words(15, 2)])
        self.assertEqual([[s.segment_index for s in c.spans] for c in result.chunks], [[0], [1], [1, 2]])

    def test_t07_empty_and_blank_segments(self):
        tokenizer = FakeTokenizer()
        result = chunk_segments(["", "   \n\t", words(0, 2), ""], tokenizer, self.MAX)
        self.assertEqual(result.skipped_segments, (0, 1, 3))
        self.assertEqual(tokenizer.calls, [(False, False)])
        self.assertEqual(len(result.chunks), 1)

    def test_t08_no_usable_text(self):
        for segments in ([], [""], ["  ", "\n"], ["<none>"]):
            with self.subTest(n=len(segments)):
                result = self.run_chunking(segments)
                self.assertEqual(result.status, ChunkingStatus.NO_CONTENT)
                self.assertEqual(result.chunks, ())
                self.assertIsNone(result.coverage)

    def test_t09_never_exceeds_max_length(self):
        segments = [words(i * 50, n) for i, n in enumerate([1, 7, 8, 9, 40, 2])]
        for max_len in (3, 4, 5, 10, 17, 512):
            with self.subTest(max_len=max_len):
                result = self.run_chunking(segments, max_len)
                self.assertTrue(all(len(c) <= max_len for c in result.chunks))
                self.assertEqual(len(flat(result)), 67)

    def test_t10_t11_t12_exact_ordered_reconstruction(self):
        segments = [words(0, 5), words(5, 20), words(25, 1), words(26, 6)]
        result = self.run_chunking(segments)
        self.assertEqual(flat(result), [100 + i for i in range(32)])

    def test_t10b_verification_detects_damage(self):
        good = self.run_chunking([words(0, 12)])
        for chunks in (good.chunks[:1], good.chunks + good.chunks[-1:], good.chunks[::-1]):
            damaged = type(good)(good.status, chunks, good.canonical_tokens, good.skipped_segments)
            with self.assertRaises(CoverageError):
                verify_coverage(damaged, self.MAX)

    def test_t13_t14_special_and_separator_excluded_from_pooling(self):
        chunk = self.run_chunking([words(0, 2), words(2, 2)]).chunks[0]
        for kind, keep in zip(chunk.token_kinds, chunk.pooling_mask):
            self.assertEqual(keep, int(kind is TokenKind.CONTENT))
        self.assertEqual(chunk.pooling_mask, (0, 1, 1, 0, 1, 1, 0))

    def test_t15_attention_mask_valid(self):
        for chunk in self.run_chunking([words(0, 20)]).chunks:
            self.assertEqual(chunk.attention_mask, (1,) * len(chunk))

    def test_t16_content_count_matches_pooling_mask(self):
        for chunk in self.run_chunking([words(0, 20), words(20, 3)]).chunks:
            self.assertEqual(chunk.content_token_count, sum(chunk.pooling_mask))

    def test_t17_deterministic(self):
        segments = [words(0, 5), words(5, 20)]
        self.assertEqual(self.run_chunking(segments), self.run_chunking(segments))

    def test_t22_invalid_length(self):
        for bad in (2, 0, -1, 10.0, True, None, 513):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                chunk_segments([words(0, 1)], FakeTokenizer(), bad)

    def test_t22b_invalid_tokenizer(self):
        class NoSep(FakeTokenizer):
            sep_token_id = None

        class Nested(FakeTokenizer):
            def __call__(self, text, **kwargs):
                return {"input_ids": [[1, 2]]}

        class NoIds(FakeTokenizer):
            def __call__(self, text, **kwargs):
                return {}

        for tokenizer in (object(), NoSep(), Nested(), NoIds()):
            with self.subTest(type(tokenizer).__name__), self.assertRaises(TokenizerContractError):
                chunk_segments([words(0, 1)], tokenizer, self.MAX)

    def test_t22c_unset_model_max_length_is_ignored(self):
        class Unset(FakeTokenizer):
            model_max_length = int(1e30)

        self.assertEqual(chunk_segments([words(0, 1)], Unset(), 1024).coverage, 1.0)

    def test_t23_content_ids_equal_to_special_ids(self):
        result = self.run_chunking(["<sep> w1 <bos>", "<sep>"])
        chunk = result.chunks[0]
        self.assertEqual(chunk.input_ids, (BOS, SEP, 101, BOS, SEP, SEP, SEP))
        self.assertEqual(chunk.pooling_mask, (0, 1, 1, 1, 0, 1, 0))
        self.assertEqual(flat(result), [SEP, 101, BOS, SEP])

    def test_rejects_bad_segment_types(self):
        with self.assertRaises(TypeError):
            self.run_chunking("w1 w2")
        with self.assertRaises(TypeError):
            self.run_chunking([None])

    def test_randomized_invariants(self):
        rng = random.Random(42)
        for trial in range(500):
            max_len = rng.randint(3, 40)
            capacity = max_len - 2
            lengths = [rng.choice([0, 1, rng.randint(1, 100)]) for _ in range(rng.randint(0, 25))]
            segments, start = [], 0
            for n in lengths:
                segments.append(words(start, n))
                start += n
            result = self.run_chunking(segments, max_len)
            with self.subTest(trial=trial):
                self.assertEqual(flat(result), [100 + i for i in range(start)])
                self.assertTrue(all(len(c) <= max_len for c in result.chunks))
                pieces = {}
                for chunk in result.chunks:
                    for span in chunk.spans:
                        pieces[span.segment_index] = pieces.get(span.segment_index, 0) + 1
                for index, count in pieces.items():
                    expected = -(-lengths[index] // capacity)
                    self.assertEqual(count, expected)
                # Greedy: the next chunk's first segment could not have joined the previous chunk.
                for left, right in zip(result.chunks, result.chunks[1:]):
                    first = right.spans[0]
                    if first.token_start == 0 and lengths[first.segment_index] <= capacity:
                        self.assertGreater(len(left) + 1 + lengths[first.segment_index], max_len)


class CorruptionTests(unittest.TestCase):
    """Each test damages one thing in an otherwise valid result."""

    MAX = 10

    def setUp(self):
        # One chunk: BOS 100 101 SEP 102 103 EOS
        self.good = chunk_segments([words(0, 2), words(2, 2)], FakeTokenizer(), self.MAX)

    def assert_rejected(self, result, **ids):
        with self.assertRaises(CoverageError):
            verify_coverage(result, self.MAX, **ids)

    def with_chunk(self, **changes):
        return replace(self.good, chunks=(replace(self.good.chunks[0], **changes),))

    def with_span(self, number, **changes):
        spans = list(self.good.chunks[0].spans)
        spans[number] = replace(spans[number], **changes)
        return self.with_chunk(spans=tuple(spans))

    def test_uncorrupted_result_passes(self):
        verify_coverage(self.good, self.MAX)
        verify_coverage(self.good, self.MAX, bos_id=BOS, sep_id=SEP)

    def test_attention_mask_all_zeros(self):
        self.assert_rejected(self.with_chunk(attention_mask=(0,) * 7))

    def test_attention_mask_not_binary(self):
        self.assert_rejected(self.with_chunk(attention_mask=(1, 1, 2, 1, 1, 1, 1)))

    def test_pooling_mask_not_binary(self):
        for value in (2, -1, True, 1.0):
            with self.subTest(value=value):
                self.assert_rejected(self.with_chunk(pooling_mask=(0, value, 1, 0, 1, 1, 0)))

    def test_pooling_mask_includes_separator(self):
        self.assert_rejected(self.with_chunk(pooling_mask=(0, 1, 1, 1, 1, 1, 0)))

    def test_wrong_token_kinds(self):
        kinds = self.good.chunks[0].token_kinds
        for position in range(len(kinds)):
            wrong = TokenKind.SEPARATOR if kinds[position] is TokenKind.CONTENT else TokenKind.CONTENT
            with self.subTest(position=position):
                damaged = kinds[:position] + (wrong,) + kinds[position + 1:]
                self.assert_rejected(self.with_chunk(token_kinds=damaged))

    def test_status_no_content_with_chunks(self):
        self.assert_rejected(replace(self.good, status=ChunkingStatus.NO_CONTENT))

    def test_status_ok_without_content(self):
        empty = chunk_segments([""], FakeTokenizer(), self.MAX)
        self.assert_rejected(replace(empty, status=ChunkingStatus.OK))

    def test_invalid_span_boundaries(self):
        for changes in ({"chunk_start": 0, "chunk_end": 2}, {"chunk_start": -6, "chunk_end": -4},
                        {"chunk_start": 5, "chunk_end": 7}, {"chunk_start": 50, "chunk_end": 52},
                        {"chunk_end": 4}, {"token_start": 1, "token_end": 3}):
            with self.subTest(**changes):
                self.assert_rejected(self.with_span(1, **changes))

    def test_content_missing_from_spans(self):
        self.assert_rejected(self.with_chunk(spans=self.good.chunks[0].spans[:1]))

    def test_chunk_without_content(self):
        empty = replace(self.good.chunks[0], input_ids=(BOS, SEP), attention_mask=(1, 1), pooling_mask=(0, 0),
                        token_kinds=(TokenKind.BOS, TokenKind.EOS), spans=(), content_token_count=0)
        self.assert_rejected(replace(self.good, chunks=self.good.chunks + (empty,)))

    def test_wrong_content_count(self):
        self.assert_rejected(self.with_chunk(content_token_count=3))

    def test_wrong_skipped_segments(self):
        self.assert_rejected(replace(self.good, skipped_segments=(0,)))

    def test_wrong_special_token_ids(self):
        for position in (0, 3, 6):
            with self.subTest(position=position):
                ids = list(self.good.chunks[0].input_ids)
                ids[position] = 99
                self.assert_rejected(self.with_chunk(input_ids=tuple(ids)), bos_id=BOS, sep_id=SEP)


if __name__ == "__main__":
    unittest.main()
