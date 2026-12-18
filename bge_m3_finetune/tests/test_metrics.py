"""Unit tests for nDCG@10, Recall@200, Sparse quantization, Hybrid fusion, and paired bootstrap."""

import math
import unittest

from bge_m3_repro.metrics import (
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_run_per_query,
    fuse_dense_and_sparse,
    fuse_hybrid_all,
    paired_stratified_bootstrap,
    quantize_sparse_weight,
)


class TestMetrics(unittest.TestCase):
    def test_ndcg_at_10_and_missing_queries(self) -> None:
        qrels = {
            "q1": {"d1": 1, "d2": 1},
            "q2": {"d3": 1},
        }
        # d2 at rank 2, d1 at rank 4 -> DCG = 1/log2(3) + 1/log2(5), IDCG = 1/log2(2) + 1/log2(3)
        run = {
            "q1": [("x1", 0.9), ("d2", 0.8), ("x2", 0.7), ("d1", 0.6), ("d1", 0.5)],
            # q2 missing -> 0.0
        }
        res = evaluate_run_per_query(run, qrels, expected_num_queries=2)
        dcg = 1.0 / math.log2(3.0) + 1.0 / math.log2(5.0)
        idcg = 1.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
        self.assertAlmostEqual(res["ndcg@10"]["q1"], dcg / idcg, places=10)
        self.assertEqual(res["ndcg@10"]["q2"], 0.0)
        self.assertEqual(compute_recall_at_k(["d2", "x1"], qrels["q1"], k=200), 0.5)

    def test_quantize_and_fusions(self) -> None:
        self.assertEqual(quantize_sparse_weight(0.0), 0)
        self.assertEqual(quantize_sparse_weight(0.001), 1)
        self.assertEqual(quantize_sparse_weight(0.254), 26)

        ds = fuse_dense_and_sparse({"d1": 0.5}, {"d1": 5000.0, "d2": 10000.0})
        ds_map = dict(ds)
        self.assertAlmostEqual(ds_map["d1"], 0.2 * 0.5 + 0.8 * 0.5)
        self.assertAlmostEqual(ds_map["d2"], 0.2 * 0.0 + 0.8 * 1.0)

        all_ranked = fuse_hybrid_all(
            {"d1": 0.4, "d2": 0.6},
            {"d1": 1.0, "d2": 0.0},
            {"d1": 0.8, "d2": 0.2},
            ["d1", "d2"],
        )
        self.assertEqual(all_ranked[0][0], "d1")
        self.assertAlmostEqual(all_ranked[0][1], 0.15 * 0.4 + 0.50 * 1.0 + 0.35 * 0.8)

    def test_paired_stratified_bootstrap(self) -> None:
        scores_a = {
            "hi": {f"q{i}": 0.40 for i in range(20)},
            "ko": {f"q{i}": 0.45 for i in range(20)},
            "fr": {f"q{i}": 0.70 for i in range(20)},
        }
        scores_b = {
            "hi": {f"q{i}": 0.45 for i in range(20)},
            "ko": {f"q{i}": 0.50 for i in range(20)},
            "fr": {f"q{i}": 0.75 for i in range(20)},
        }
        boot = paired_stratified_bootstrap(scores_a, scores_b, n_resamples=1000, seed=42)
        self.assertAlmostEqual(boot["observed_macro_delta"], 5.0, places=6)
        self.assertAlmostEqual(boot["ci95_low"], 5.0, places=6)
        self.assertAlmostEqual(boot["ci95_high"], 5.0, places=6)

    def test_eval_encode_backoff_helper(self) -> None:
        from bge_m3_repro.eval_mldr import _encode_with_backoff

        seen_bs = []

        class _MockModel:
            def encode(self, texts, batch_size, **_kwargs):
                seen_bs.append(batch_size)
                if batch_size > 1:
                    raise RuntimeError("CUDA out of memory.")
                return {"ok": len(texts)}

        res = _encode_with_backoff(
            _MockModel(),
            ["a", "b"],
            max_length=128,
            batch_size=4,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        self.assertEqual(res, {"ok": 2})
        self.assertEqual(seen_bs, [4, 2, 1])

    def test_json_serializable_runs_with_non_native_floats(self) -> None:
        import json
        from bge_m3_repro.eval_mldr import _sparse_dot_raw

        class _FakeFloat16:
            def __init__(self, v: float) -> None:
                self._v = float(v)

            def __float__(self) -> float:
                return self._v

            def __mul__(self, other):
                return _FakeFloat16(self._v * float(other))

            def __rmul__(self, other):
                return _FakeFloat16(float(other) * self._v)

            def __add__(self, other):
                return _FakeFloat16(self._v + float(other))

            def __radd__(self, other):
                return _FakeFloat16(float(other) + self._v)

        s_raw = _sparse_dot_raw({"t1": _FakeFloat16(0.5)}, {"t1": _FakeFloat16(2.0)})
        self.assertIs(type(s_raw), float)
        fused = fuse_hybrid_all(
            {"d1": _FakeFloat16(0.4)},
            {"d1": _FakeFloat16(s_raw)},
            {"d1": _FakeFloat16(0.8)},
            ["d1"],
        )
        self.assertIs(type(fused[0][1]), float)
        run_dict = {"q1": [[str(d), float(sc)] for d, sc in fused]}
        dumped = json.dumps(run_dict)
        self.assertIn("d1", dumped)


if __name__ == "__main__":
    unittest.main()
