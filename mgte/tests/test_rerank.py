import json

import numpy as np
import pytest

from mgte.rerank import rerank_run


class LookupReranker:
    """Reranker giả: điểm = độ dài doc, đếm số cặp đã nhận."""

    def __init__(self):
        self.pairs_seen = 0
        self.calls = 0

    def score(self, pairs):
        self.calls += 1
        self.pairs_seen += len(pairs)
        return np.array([len(d) for _, d in pairs], dtype=np.float32)


class ShortReranker(LookupReranker):
    """Reranker lỗi: trả thiếu một điểm."""

    def score(self, pairs):
        return super().score(pairs)[:-1]


QUERIES = {"q1": "query 1", "q2": "query 2", "q3": "query 3"}
CORPUS = {"a": "xx", "b": "xxxx", "c": "xxx", "d": "xxxxxxxxxx"}


def test_rerank_reorders_top_k_only(tmp_path):
    first = {"q1": [("a", 9.0), ("b", 8.0), ("c", 7.0), ("d", 6.0)]}
    rr = LookupReranker()
    out = rerank_run(first, QUERIES, CORPUS, rr, tmp_path, chunk_queries=10, top_k=3)
    assert out == {"q1": [("b", 4.0), ("c", 3.0), ("a", 2.0)]}  # d nằm ngoài top_k nên bị loại
    assert rr.pairs_seen == 3
    assert rr.calls == 1


def test_rerank_resume(tmp_path):
    first = {q: [("a", 3.0), ("b", 2.0), ("c", 1.0)] for q in QUERIES}
    rr1 = LookupReranker()
    out1 = rerank_run(first, QUERIES, CORPUS, rr1, tmp_path, chunk_queries=2, top_k=3)
    assert rr1.pairs_seen == 9
    assert rr1.calls == 2  # mỗi chunk đúng một lần gọi score
    assert sorted(p.name for p in tmp_path.glob("chunk_*.json")) == [
        "chunk_00000.json",
        "chunk_00001.json",
    ]
    rr2 = LookupReranker()
    out2 = rerank_run(first, QUERIES, CORPUS, rr2, tmp_path, chunk_queries=2, top_k=3)
    assert rr2.pairs_seen == 0
    assert out2 == out1
    assert set(out2) == set(first)


def test_rerank_ties_keep_first_stage_order(tmp_path):
    corpus = {"a": "xx", "b": "yy", "c": "zzz", "d": "ww"}
    first = {"q1": [("a", 4.0), ("b", 3.0), ("c", 2.0), ("d", 1.0)]}
    out = rerank_run(first, QUERIES, corpus, LookupReranker(), tmp_path, chunk_queries=5, top_k=4)
    assert [d for d, _ in out["q1"]] == ["c", "a", "b", "d"]


def test_rerank_redoes_chunk_when_candidates_change(tmp_path):
    first = {q: [("a", 3.0), ("b", 2.0), ("c", 1.0)] for q in QUERIES}
    rerank_run(first, QUERIES, CORPUS, LookupReranker(), tmp_path, chunk_queries=2, top_k=3)
    # q3 (chunk 1) đổi tập ứng viên: c -> d; chunk 0 (q1, q2) giữ nguyên
    first2 = {**first, "q3": [("a", 3.0), ("b", 2.0), ("d", 1.0)]}
    rr = LookupReranker()
    out = rerank_run(first2, QUERIES, CORPUS, rr, tmp_path, chunk_queries=2, top_k=3)
    assert rr.pairs_seen == 3  # chỉ chunk 1 (q3) được chấm lại
    assert out["q3"] == [("d", 10.0), ("b", 4.0), ("a", 2.0)]
    assert out["q1"] == [("b", 4.0), ("c", 3.0), ("a", 2.0)]
    cached = json.loads((tmp_path / "chunk_00001.json").read_text(encoding="utf-8"))
    assert [d for d, _ in cached["q3"]] == ["d", "b", "a"]


def test_rerank_raises_when_score_count_mismatches(tmp_path):
    first = {"q1": [("a", 3.0), ("b", 2.0), ("c", 1.0)]}
    with pytest.raises(RuntimeError, match="2 scores for 3 pairs"):
        rerank_run(first, QUERIES, CORPUS, ShortReranker(), tmp_path, chunk_queries=10, top_k=3)
    assert not (tmp_path / "chunk_00000.json").exists()
