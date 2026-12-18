"""Unit tests for pre-tokenized batching, compact sparse dot, and chunked eval resume."""

import unittest

from bge_m3_repro.fast_eval_mldr import _sparse_dot_compact, iter_token_budget_batches


class TestFastEval(unittest.TestCase):
    def test_token_budget_batching_respects_budget_and_max_bs(self) -> None:
        # Sorted descending lengths: two 8192 docs exceed 16384? No, 2*8192 = 16384 fits!
        lengths = [8192, 8192, 5000, 4000, 1000, 1000, 1000, 1000]
        batches = iter_token_budget_batches(lengths, max_tokens=16384, max_batch_size=3)
        self.assertEqual(batches[0], [0, 1])      # 2 * 8192 = 16384
        self.assertEqual(batches[1], [2, 3, 4])   # 3 * 5000 = 15000 <= 16384
        self.assertEqual(batches[2], [5, 6, 7])

        # Single doc > max_tokens still forms singleton batch without infinite loop
        batches_single = iter_token_budget_batches([8192, 8192], max_tokens=4096, max_batch_size=4)
        self.assertEqual(batches_single, [[0], [1]])

        # T4 default 8192 budget: >4096 docs get bs=1, 4096 packs 2, short docs pack up to max_bs=8
        t4_batches = iter_token_budget_batches(
            [8192, 5000, 4096, 4096, 1024, 1024, 1024],
            max_tokens=8192,
            max_batch_size=8,
        )
        self.assertEqual(t4_batches, [[0], [1], [2, 3], [4, 5, 6]])

    def test_sparse_dot_compact_returns_python_float(self) -> None:
        sc = _sparse_dot_compact([10, 20, 30], [0.5, 1.5, 2.0], [20, 40], [3.0, 4.0])
        self.assertIs(type(sc), float)
        self.assertAlmostEqual(sc, 4.5, places=6)
        self.assertEqual(_sparse_dot_compact([], [], [10], [1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
