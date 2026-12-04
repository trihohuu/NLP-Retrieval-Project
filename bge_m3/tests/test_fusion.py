import unittest

from fusion import fuse


class FusionTests(unittest.TestCase):
    def test_combines_shared_hits_and_preserves_sparse_first_ties(self):
        hits = fuse(
            dense=[("A", 0.5), ("B", 1.0)],
            sparse=[("C", 2500), ("A", 5000)],
        )
        self.assertEqual([docid for docid, _ in hits], ["A", "C", "B"])
        for (_, score), expected in zip(hits, [0.5, 0.2, 0.2], strict=True):
            self.assertAlmostEqual(score, expected)

    def test_applies_input_and_output_cutoffs(self):
        dense = [(f"d{i}", 1.0) for i in range(1000)] + [("to_sparse", 1.0)]
        sparse = [("to_sparse", 1250)] + [(f"s{i}", 1250) for i in range(999)]
        sparse.append(("d0", 1250))

        hits = fuse(dense, sparse)
        self.assertEqual([docid for docid, _ in hits], [f"d{i}" for i in range(1000)])
        self.assertTrue(all(score == 0.2 for _, score in hits))

    def test_empty_run_and_zero_limit(self):
        self.assertEqual(fuse([], [("A", 2500)], k=1), [("A", 0.2)])
        self.assertEqual(fuse([("B", 1.0)], [], k=1), [("B", 0.2)])
        self.assertEqual(fuse([], []), [])
        self.assertEqual(fuse([("B", 1.0)], [("A", 2500)], k=0), [])

    def test_rejects_negative_limit(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            fuse([], [], k=-1)
