"""Collator and position-ID tests. Synthetic data only."""

import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("torch is not installed")

from src.finetune.collator import (
    MissingTargetError,
    NoContentError,
    UserBatchCollator,
    create_position_ids,
)
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.roberta_tokenizer import UnsafeEncodingError
from test_chunking import FakeTokenizer, words

PAD = 1
TARGET = [10, 20, 30, 40, 50]


def examples(*users, max_len=10):
    """Each user is (segments, target)."""
    records = [UserRecord(f"synthetic_{i}", segments, target) for i, (segments, target) in enumerate(users)]
    data = UserChunkDataset(records, FakeTokenizer(), max_len)
    return [data[i] for i in range(len(data))]


def collate(*users, supervised=False):
    return UserBatchCollator(PAD, supervised=supervised)(examples(*users))


class CollatorTests(unittest.TestCase):
    def two_users(self, supervised=False):
        return collate(([words(0, 3)], TARGET), ([words(10, 12), words(30, 2)], [1, 2, 3, 4, 5]),
                       supervised=supervised)

    def test_c01_single_user_single_chunk(self):
        batch = collate(([words(0, 3)], None))
        self.assertEqual(batch.input_ids.tolist(), [[0, 100, 101, 102, 2]])
        self.assertEqual((batch.num_users, batch.user_ids), (1, ("synthetic_0",)))

    def test_c02_different_chunk_counts(self):
        batch = self.two_users()
        self.assertEqual(tuple(batch.input_ids.shape), (3, 10))
        self.assertEqual(batch.num_users, 2)

    def test_c03_right_padding(self):
        batch = self.two_users()
        self.assertEqual(batch.input_ids[0].tolist(), [0, 100, 101, 102, 2] + [PAD] * 5)
        self.assertEqual(batch.input_ids[2].tolist(), [0, 118, 119, 120, 121, 2, 130, 131, 2, PAD])

    def test_c04_attention_mask(self):
        batch = self.two_users()
        self.assertEqual(batch.attention_mask.sum(dim=1).tolist(), [5, 10, 9])
        self.assertEqual(batch.attention_mask[0].tolist(), [1] * 5 + [0] * 5)

    def test_c05_pooling_mask(self):
        batch = self.two_users()
        self.assertEqual(batch.pooling_mask[2].tolist(), [0, 1, 1, 1, 1, 0, 1, 1, 0, 0])

    def test_c06_mapping_and_order(self):
        batch = self.two_users()
        self.assertEqual(batch.chunk_to_user.tolist(), [0, 1, 1])
        content = batch.input_ids[batch.pooling_mask.bool()].tolist()
        self.assertEqual(content, [100, 101, 102] + list(range(110, 122)) + [130, 131])

    def test_c07_content_counts(self):
        batch = self.two_users()
        self.assertEqual(batch.content_token_count.tolist(), [3, 8, 6])
        self.assertTrue(torch.equal(batch.content_token_count, batch.pooling_mask.sum(dim=1)))

    def test_c08_ocean_targets_unscaled(self):
        mapping = {"N": 50, "A": 40, "E": 30, "C": 20, "O": 10}
        batch = collate(([words(0, 1)], mapping), supervised=True)
        self.assertEqual(batch.targets.tolist(), [TARGET])
        self.assertEqual(batch.targets.dtype, torch.float32)

    def test_c09_inference_has_no_targets(self):
        batch = collate(([words(0, 1)], None), ([words(1, 1)], TARGET))
        self.assertIsNone(batch.targets)
        self.assertNotIn("targets", batch.model_inputs())

    def test_c10_missing_target_in_supervised_mode(self):
        with self.assertRaisesRegex(MissingTargetError, r"\[1\]") as caught:
            collate(([words(0, 1)], TARGET), ([words(1, 1)], None), supervised=True)
        self.assertNotIn("synthetic_", str(caught.exception))

    def test_c11_invalid_users(self):
        for supervised in (False, True):
            with self.assertRaisesRegex(NoContentError, r"\[1\]"):
                collate(([words(0, 1)], TARGET), ([""], TARGET), supervised=supervised)
        with self.assertRaises(ValueError):
            UserBatchCollator(PAD, supervised=False)([])
        with self.assertRaises(ValueError):
            UserBatchCollator(None, supervised=False)

    def test_c11b_padding_id_in_content_is_rejected(self):
        with self.assertRaises(UnsafeEncodingError):
            UserBatchCollator(101, supervised=False)(examples(([words(0, 3)], None)))

    def test_c12_position_ids(self):
        batch = self.two_users()
        ids = create_position_ids(batch.attention_mask, PAD, 16)
        self.assertEqual(ids[0].tolist(), [2, 3, 4, 5, 6] + [PAD] * 5)
        self.assertEqual(ids[1].tolist(), list(range(2, 12)))
        self.assertEqual(ids[2].tolist(), list(range(2, 11)) + [PAD])

    def test_c12b_position_table_limit_and_bad_masks(self):
        full = torch.ones(1, 512, dtype=torch.long)
        self.assertEqual(int(create_position_ids(full, 1, 514).max()), 513)
        with self.assertRaises(ValueError):
            create_position_ids(full, 1, 513)
        for bad in ([[0, 1, 1]], [[1, 0, 1]], [[0, 0, 0]], [[2, 1, 0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                create_position_ids(torch.tensor(bad), 1, 16)

    def test_batch_repr_hides_ids_and_targets(self):
        batch = collate(([words(9000 - 100, 3)], [61, 62, 63, 64, 65]), supervised=True)
        for text in (repr(batch), str(batch), f"{batch}", repr([batch])):
            for secret in ("synthetic_", "9000", "9001", "61.", "65.", "tensor"):
                self.assertNotIn(secret, text)
            self.assertIn("num_users=1", text)
        self.assertEqual(batch.input_ids[0].tolist(), [0, 9000, 9001, 9002, 2])
        self.assertIn("input_ids", batch.model_inputs())


if __name__ == "__main__":
    unittest.main()
