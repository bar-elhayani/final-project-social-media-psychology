"""Integration tests with a local FacebookAI/roberta-base tokenizer. Synthetic text only.

Tokenizer directory: ``TRAITSCOPE_ROBERTA_DIR`` (default
``~/.cache/traitscope-arch2/roberta-base``). Tests are skipped when the assets or
``transformers`` are missing, unless ``TRAITSCOPE_REQUIRE_ROBERTA=1``, which
turns that into a failure. The acceptance run must set it.
"""

import os
import socket
import unittest
from pathlib import Path
from unittest import mock

from src.finetune.chunking import ChunkingStatus, TokenKind, chunk_segments, verify_coverage
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.roberta_tokenizer import (
    REQUIRED_FILES,
    UnsafeEncodingError,
    load_roberta_tokenizer,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

DIRECTORY = Path(os.environ.get("TRAITSCOPE_ROBERTA_DIR", "~/.cache/traitscope-arch2/roberta-base")).expanduser()
REQUIRED = os.environ.get("TRAITSCOPE_REQUIRE_ROBERTA") == "1"
BOS, PAD, EOS, UNK, MASK = 0, 1, 2, 3, 50264
LITERALS = ("<s>", "</s>", "<pad>", "<unk>", "<mask>")
MAX = 512


def setUpModule():
    global TOKENIZER
    try:
        TOKENIZER = load_roberta_tokenizer(DIRECTORY)
    except (ImportError, FileNotFoundError) as error:
        if REQUIRED:
            raise
        raise unittest.SkipTest(f"RoBERTa tokenizer unavailable: {type(error).__name__}")


def text_of(word_count, word="signal"):
    return " ".join([word] * word_count)


class RobertaIntegrationTests(unittest.TestCase):
    def ids(self, text, tokenizer=None):
        return (tokenizer or TOKENIZER)(text)["input_ids"]

    def decode(self, ids):
        return TOKENIZER.hf_tokenizer.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=False)

    def text_with_length(self, count):
        """A text that encodes to exactly ``count`` content tokens (measured, not assumed)."""
        text = "a" + " a" * (count - 1)
        self.assertEqual(len(self.ids(text)), count)
        return text

    def long_text(self, minimum):
        words = minimum
        while len(self.ids(text_of(words))) <= minimum:
            words *= 2
        return text_of(words)

    def check(self, segments, max_len=MAX):
        """Chunk and check the invariants that every scenario must satisfy."""
        result = chunk_segments(segments, TOKENIZER, max_len)
        verify_coverage(result, max_len, bos_id=BOS, sep_id=EOS)
        direct = [tuple(self.ids(s)) if s.strip() else () for s in segments]
        self.assertEqual(list(result.canonical_tokens), direct)
        covered = []
        for chunk in result.chunks:
            self.assertLessEqual(len(chunk), max_len)
            self.assertEqual(chunk.attention_mask, (1,) * len(chunk))
            self.assertEqual(chunk.content_token_count, sum(chunk.pooling_mask))
            for token_id, keep, kind in zip(chunk.input_ids, chunk.pooling_mask, chunk.token_kinds):
                self.assertEqual(keep, int(kind is TokenKind.CONTENT))
                if keep:
                    self.assertNotIn(token_id, (BOS, PAD, EOS, MASK))
            for span in chunk.spans:
                piece = chunk.input_ids[span.chunk_start:span.chunk_end]
                self.assertEqual(piece, direct[span.segment_index][span.token_start:span.token_end])
                covered += list(piece)
        self.assertEqual(covered, [i for segment in direct for i in segment])
        return result

    def test_i01_local_loading(self):
        self.assertTrue(all((DIRECTORY / name).is_file() for name in REQUIRED_FILES))
        self.assertEqual(TOKENIZER.hf_tokenizer.__class__.__name__, "RobertaTokenizer")

    def test_i02_phase1_contract(self):
        output = TOKENIZER("hello world", add_special_tokens=False, truncation=False)
        self.assertIsInstance(output["input_ids"], list)
        self.assertTrue(all(type(i) is int and i >= 0 for i in output["input_ids"]))
        self.assertEqual(TOKENIZER.model_max_length, MAX)
        with self.assertRaises(ValueError):
            chunk_segments(["hello"], TOKENIZER, MAX + 1)

    def test_i03_special_token_ids(self):
        hf = TOKENIZER.hf_tokenizer
        self.assertEqual((hf.cls_token_id, hf.bos_token_id), (BOS, BOS))
        self.assertEqual((hf.sep_token_id, hf.eos_token_id), (EOS, EOS))
        self.assertEqual((hf.pad_token_id, hf.unk_token_id, hf.mask_token_id), (PAD, UNK, MASK))

    def test_i04_native_single_sequence_layout(self):
        text = "A synthetic sentence about gardening."
        native = TOKENIZER.hf_tokenizer(text)["input_ids"]
        chunk = chunk_segments([text], TOKENIZER, MAX).chunks[0]
        self.assertEqual(list(chunk.input_ids), native)

    def test_i05_maximum_length_includes_specials(self):
        first, second = self.text_with_length(300), self.text_with_length(209)
        result = self.check([first, second])  # 1 + 300 + 1 + 209 + 1 = 512
        self.assertEqual([len(c) for c in result.chunks], [512])
        result = self.check([first, self.text_with_length(210)])
        self.assertEqual([len(c) for c in result.chunks], [302, 212])

    def test_i06_exact_fit_and_one_over(self):
        self.assertEqual([len(c) for c in self.check([self.text_with_length(510)]).chunks], [512])
        over = self.check([self.text_with_length(511)])
        self.assertEqual([c.content_token_count for c in over.chunks], [510, 1])

    def test_i07_exact_canonical_reconstruction(self):
        self.check(["First synthetic note.", "", "Second one, slightly longer than the first.", "   "])

    def test_i08_long_segment(self):
        text = self.long_text(1500)
        self.assertGreater(len(self.ids(text)), 1500)
        result = self.check([text])
        self.assertGreaterEqual(len(result.chunks), 3)

    def test_i09_many_short_segments(self):
        result = self.check([f"note {i}" for i in range(600)])
        self.assertGreater(result.total_content_tokens, MAX - 2)
        self.assertGreater(len(result.chunks), 1)
        self.assertTrue(all(s.token_start == 0 for c in result.chunks for s in c.spans))

    def test_i10_mixed_long_and_short(self):
        long = self.long_text(700)
        result = self.check(["short opening", long, "short middle", long, "short end"])
        self.assertGreater(len(result.chunks), 2)

    def test_i11_unicode(self):
        samples = ["שלום עולם, זו הודעה סינתטית", "party \U0001F389\U0001F468\u200D\U0001F469\u200D\U0001F467 time",
                   "cafe\u0301 and caf\u00e9", "zero\u200bwidth", "\u200b", "漢字とカタカナ", "a\u00a0b"]
        self.check(samples)
        for text in samples:
            self.assertEqual(self.decode(self.ids(text)), text)

    def test_i12_punctuation_and_whitespace(self):
        samples = ["wait...what?!", "  leading spaces", "trailing spaces   ", "many     inner     spaces",
                   "line one\n\nline two\ttabbed", "!!!???", "\"quoted\" (and) [bracketed]"]
        self.check(samples)
        for text in samples:
            self.assertEqual(self.decode(self.ids(text)), text)

    def test_i13_social_media_text(self):
        samples = ["see https://example.com/a?b=1&c=2#frag now", "#MondayMood @synthetic_user u/fake r/test",
                   "**bold** _italic_ [link](http://example.org) > quote\n* item", "lol :) <3 &amp; &gt;"]
        self.check(samples)
        for text in samples:
            self.assertEqual(self.decode(self.ids(text)), text)

    def test_i14_literal_special_strings_are_content(self):
        for literal in LITERALS:
            for text in (literal, f"before {literal} after", f"x{literal}{literal}y"):
                with self.subTest(text=text):
                    ids = self.ids(text)
                    self.assertFalse({BOS, PAD, EOS, UNK, MASK}.intersection(ids))
                    self.assertGreater(len(ids), 1)
                    self.assertEqual(self.decode(ids), text)
                    self.check([text])

    def test_i14b_unsplit_specials_raise_typed_error(self):
        unsafe = load_roberta_tokenizer(DIRECTORY, split_special_tokens=False)
        for literal in ("<s>", "</s>", "<pad>", "<mask>"):
            with self.subTest(literal=literal), self.assertRaises(UnsafeEncodingError) as caught:
                chunk_segments([f"secretword {literal}"], unsafe, MAX)
            self.assertNotIn("secretword", str(caught.exception))

    def test_i15_add_prefix_space(self):
        spaced = load_roberta_tokenizer(DIRECTORY, add_prefix_space=True)
        text = "hello world"
        self.assertNotEqual(self.ids(text), self.ids(text, spaced))
        self.assertEqual(self.ids(text, spaced), self.ids(" " + text))
        self.assertEqual(self.ids(" " + text), self.ids(" " + text, spaced))
        self.assertEqual(self.decode(self.ids(text)), text)

    def test_i16_masks(self):
        chunk = chunk_segments(["one", "two"], TOKENIZER, MAX).chunks[0]
        n, m = len(self.ids("one")), len(self.ids("two"))
        self.assertEqual(chunk.attention_mask, (1,) * (n + m + 3))
        self.assertEqual(chunk.pooling_mask, (0,) + (1,) * n + (0,) + (1,) * m + (0,))

    def test_i17_counts_and_provenance(self):
        segments = [self.text_with_length(400), self.text_with_length(600), self.text_with_length(50)]
        result = self.check(segments)
        self.assertEqual(result.total_content_tokens, 1050)
        self.assertEqual(result.covered_content_tokens, 1050)
        spans = [(s.segment_index, s.token_start, s.token_end) for c in result.chunks for s in c.spans]
        self.assertEqual(spans, [(0, 0, 400), (1, 0, 510), (1, 510, 600), (2, 0, 50)])

    def test_i18_deterministic(self):
        segments = ["repeat me \U0001F501", self.long_text(600)]
        first = chunk_segments(segments, TOKENIZER, MAX)
        self.assertEqual(first, chunk_segments(segments, TOKENIZER, MAX))
        self.assertEqual(first, chunk_segments(segments, load_roberta_tokenizer(DIRECTORY), MAX))

    def test_i19_user_chunk_dataset(self):
        records = [UserRecord("synthetic_1", ["hello there", self.long_text(600)], [1, 2, 3, 4, 5]),
                   UserRecord("synthetic_2", ["<pad> literal"]),
                   UserRecord("synthetic_3", ["", "  "], [1, 2, 3, 4, 5])]
        data = UserChunkDataset(records, TOKENIZER, MAX)
        self.assertEqual(data.usable_indices, (0, 1))
        self.assertEqual(data.labeled_usable_indices, (0,))
        self.assertEqual(data[2].status, ChunkingStatus.NO_CONTENT)
        self.assertEqual([data[0].coverage, data[1].coverage], [1.0, 1.0])

    def test_i20_offline_and_no_weights(self):
        def refuse(*args, **kwargs):
            raise AssertionError("network access attempted")

        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "getaddrinfo", refuse):
            tokenizer = load_roberta_tokenizer(DIRECTORY)
            chunk_segments(["offline check"], tokenizer, MAX)
        weights = [p.name for p in DIRECTORY.rglob("*") if p.suffix in (".safetensors", ".bin", ".h5", ".msgpack", ".ot")]
        self.assertEqual(weights, [])


if __name__ == "__main__":
    unittest.main()
