"""Pooling tests with hand-calculated examples."""

import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("torch is not installed")

from src.finetune.pooling import masked_mean_pool, weighted_user_pool

# Positions: BOS, content, content, SEP, content, EOS, PAD
HIDDEN = torch.tensor([[[9.0, 9], [1, 2], [3, 4], [9, 9], [5, 12], [9, 9], [9, 9]]])
MASK = torch.tensor([[0, 1, 1, 0, 1, 0, 0]])


class PoolingTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=actual.dtype), rtol=0, atol=1e-6)

    def test_p01_masked_mean(self):
        self.assert_close(masked_mean_pool(HIDDEN, MASK), [[3.0, 6.0]])

    def test_p02_p03_excluded_positions_do_not_contribute(self):
        changed = HIDDEN.clone()
        changed[0, [0, 3, 5, 6]] = float("nan")
        self.assert_close(masked_mean_pool(changed, MASK), [[3.0, 6.0]])

    def test_p04_weighted_user_mean(self):
        chunks = torch.tensor([[1.0, 2], [5, 10]])
        result = weighted_user_pool(chunks, torch.tensor([0, 0]), torch.tensor([3, 1]), 1)
        self.assert_close(result, [[2.0, 4.0]])

    def test_p05_p06_unequal_counts_and_separation(self):
        chunks = torch.tensor([[1.0, 0], [4, 0], [7, 7], [0, 6]])
        owners, counts = torch.tensor([0, 0, 1, 0]), torch.tensor([1, 1, 5, 2])
        self.assert_close(weighted_user_pool(chunks, owners, counts, 2), [[1.25, 3.0], [7.0, 7.0]])
        changed = chunks.clone()
        changed[2] = -100
        self.assert_close(weighted_user_pool(changed, owners, counts, 2)[0], [1.25, 3.0])

    def test_p07_invalid_inputs(self):
        chunks, owners = torch.ones(2, 3), torch.tensor([0, 1])
        with self.assertRaises(ValueError):
            masked_mean_pool(HIDDEN, torch.zeros(1, 7, dtype=torch.long))
        with self.assertRaises(ValueError):
            masked_mean_pool(HIDDEN, MASK * 2)
        with self.assertRaises(ValueError):
            masked_mean_pool(HIDDEN, MASK[:, :3])
        for counts in ([1, 0], [1, -1], [1.0, float("nan")]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                weighted_user_pool(chunks, owners, torch.tensor(counts), 2)
        for bad_owners, users in (([0, 2], 2), ([-1, 0], 2), ([0, 0], 2), ([0, 1], 0)):
            with self.subTest(owners=bad_owners), self.assertRaises(ValueError):
                weighted_user_pool(chunks, torch.tensor(bad_owners), torch.tensor([1, 1]), users)

    def test_p08_gradients(self):
        hidden = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(0)).requires_grad_()
        mask = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0]])
        users = weighted_user_pool(masked_mean_pool(hidden, mask), torch.tensor([0, 0]), mask.sum(1), 1)
        users.sum().backward()
        # Every content token has weight 1/3; excluded positions have zero gradient.
        expected = (mask.float() / 3).unsqueeze(-1).expand(2, 4, 3)
        torch.testing.assert_close(hidden.grad, expected)

    def test_low_precision_is_accumulated_in_float32(self):
        hidden = torch.full((1, 3000, 2), 1.0, dtype=torch.float16)
        result = masked_mean_pool(hidden, torch.ones(1, 3000, dtype=torch.long))
        self.assertEqual(result.dtype, torch.float32)
        self.assert_close(result, [[1.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
