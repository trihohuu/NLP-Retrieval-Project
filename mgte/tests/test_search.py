import numpy as np
import pytest

from mgte.search import dense_scores, hybrid_scores, select_w, top_k


def test_dense_scores_float32():
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    d = np.array([[0.5, 0.5], [0.0, 1.0]], dtype=np.float32)
    out = dense_scores(q, d)
    assert out.dtype == np.float32
    assert out.tolist() == [[0.5, 0.0]]


def test_hybrid_scores():
    assert hybrid_scores([[0.5]], [[10.0]], 0.01) == pytest.approx(np.array([[0.6]]))


def test_top_k_ties_stable_and_unique():
    run = top_k(np.array([[1.0, 1.0, 2.0]]), ["q"], ["d0", "d1", "d2"], k=3)
    assert [d for d, _ in run["q"]] == ["d2", "d0", "d1"]
    assert run["q"][0] == ("d2", 2.0)


def test_top_k_k_larger_than_docs():
    run = top_k(np.array([[0.1, 0.3]]), ["q"], ["d0", "d1"], k=100)
    assert [d for d, _ in run["q"]] == ["d1", "d0"]


def test_select_w_picks_best_and_flags_edge(tiny_data):
    qids = ["q-fr-0", "q-fr-1"]
    doc_ids = [f"doc-fr-{i}" for i in range(6)]
    dense = np.full((2, 6), -1.0, dtype=np.float32)
    sparse = np.zeros((2, 6), dtype=np.float32)
    for qi, distractor in ((0, 4), (1, 5)):  # doc liên quan của q-fr-i là doc-fr-i
        dense[qi, qi] = 0.0
        dense[qi, distractor] = 0.0095
        sparse[qi, qi] = 1.0
    grid = (0.001, 0.002, 0.003, 0.005, 0.007, 0.01)
    ext = (0.0003, 0.0005, 0.02, 0.03)
    res = select_w(dense, sparse, qids, doc_ids, "fr", tiny_data / "qrels", grid, ext, k=100)
    assert res["w"] == 0.01
    assert res["at_edge"] is True
    assert set(res["extended"]) == {"0.0003", "0.0005", "0.02", "0.03"}
    assert res["grid"]["0.01"] > res["grid"]["0.007"]
    assert set(res["grid"]) == {str(w) for w in grid}
