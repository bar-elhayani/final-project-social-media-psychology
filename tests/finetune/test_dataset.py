"""Synthetic tests for src.finetune.dataset."""

import unittest

from src.finetune.chunking import ChunkingStatus
from src.finetune.dataset import TRAIT_ORDER, InvalidTargetError, UserChunkDataset, UserRecord, validate_target
from test_chunking import FakeTokenizer, flat, words


def build(*records, max_len=10):
    return UserChunkDataset(records, FakeTokenizer(), max_len)


class DatasetTests(unittest.TestCase):
    def test_t18_users_never_mixed(self):
        data = build(UserRecord("u1", [words(0, 3)]), UserRecord("u2", [words(50, 3)]))
        self.assertEqual(flat(data[0].chunking), [100, 101, 102])
        self.assertEqual(flat(data[1].chunking), [150, 151, 152])

    def test_t19_variable_chunk_counts(self):
        data = build(UserRecord("u1", [words(0, 3)]), UserRecord("u2", [words(0, 30)]))
        self.assertEqual([len(ex.chunking.chunks) for ex in data], [1, 4])

    def test_t20_target_optional(self):
        self.assertIsNone(build(UserRecord("u1", ["w1"]))[0].target)

    def test_target_order_is_ocean_and_unscaled(self):
        self.assertEqual(TRAIT_ORDER, ("O", "C", "E", "A", "N"))
        mapping = {"N": 50, "A": 40, "E": 30, "C": 20, "O": 10}
        self.assertEqual(validate_target(mapping), (10.0, 20.0, 30.0, 40.0, 50.0))
        self.assertEqual(validate_target([10, 20, 30, 40, 50]), (10.0, 20.0, 30.0, 40.0, 50.0))

    def test_t21_invalid_targets(self):
        nan, inf = float("nan"), float("inf")
        bad = [[1, 2, 3, 4], [1] * 6, [1, 2, 3, 4, nan], [1, 2, 3, 4, inf], [1, 2, 3, 4, None],
               [1, 2, 3, 4, "5"], [1, 2, 3, 4, True], {"O": 1}, {t: 1 for t in "OCEAX"}, "12345", {1, 2, 3, 4, 5}]
        for target in bad:
            with self.subTest(kind=type(target).__name__), self.assertRaises(InvalidTargetError):
                build(UserRecord("u1", ["w1"], target))

    def test_no_content_user_is_kept_but_not_usable(self):
        data = build(UserRecord("u1", []), UserRecord("u2", ["w1"]))
        self.assertEqual(data[0].status, ChunkingStatus.NO_CONTENT)
        self.assertEqual(data[0].chunking.chunks, ())
        self.assertIsNone(data[0].coverage)
        self.assertEqual(data.usable_indices, (1,))
        self.assertEqual(len(data), 2)

    def test_duplicate_or_empty_user_id(self):
        with self.assertRaises(ValueError):
            build(UserRecord("u1", ["w1"]), UserRecord("u1", ["w2"]))
        with self.assertRaises(ValueError):
            build(UserRecord("  ", ["w1"]))

    def test_single_string_segments_rejected(self):
        with self.assertRaises(TypeError):
            build(UserRecord("u1", "w1 w2"))

    def test_source_segments_copied_in_order(self):
        source = ["w1", "", "w2"]
        data = build(UserRecord("u1", source))
        source.append("w3")
        self.assertEqual(data[0].segments, ("w1", "", "w2"))

    def test_repr_hides_text_and_labels(self):
        example = build(UserRecord("u1", ["w98765"], [11, 22, 33, 44, 55]))[0]
        self.assertNotIn("98765", repr(example))
        self.assertNotIn("55.0", repr(example))
        self.assertNotIn("98865", repr(example))  # the token id

    def assert_readiness(self, segments, target, usable, labeled):
        data = build(UserRecord("u1", segments, target))
        self.assertEqual(data.usable_indices, usable)
        self.assertEqual(data.labeled_usable_indices, labeled)

    def test_readiness_content_and_target(self):
        self.assert_readiness(["w1"], [1, 2, 3, 4, 5], (0,), (0,))

    def test_readiness_content_without_target(self):
        self.assert_readiness(["w1"], None, (0,), ())

    def test_readiness_no_content_with_target(self):
        self.assert_readiness([""], [1, 2, 3, 4, 5], (), ())

    def test_readiness_no_content_without_target(self):
        self.assert_readiness([], None, (), ())


if __name__ == "__main__":
    unittest.main()
