from pathlib import Path

import numpy as np

from mgte.evaluate import Run, evaluate_run


def dense_scores(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    return (q @ d.T).astype(np.float32)


def hybrid_scores(dense: np.ndarray, sparse: np.ndarray, w: float) -> np.ndarray:
    return np.asarray(dense) + w * np.asarray(sparse)


def top_k(scores: np.ndarray, query_ids: list[str], doc_ids: list[str], k: int) -> Run:
    run: Run = {}
    for qid, row in zip(query_ids, np.asarray(scores)):
        idx = np.argsort(-row, kind="stable")[:k]
        run[qid] = [(doc_ids[i], float(row[i])) for i in idx]
    return run


def select_w(dense, sparse, query_ids, doc_ids, lang: str, qrels_dir: Path, grid, extended_grid, k: int) -> dict:
    """Chọn w theo nDCG@10 trên DEV (cứng "dev", không bao giờ dùng test). Hòa thì lấy w nhỏ nhất."""

    def ndcg(w: float) -> float:
        run = top_k(hybrid_scores(dense, sparse, w), query_ids, doc_ids, k)
        return evaluate_run(run, lang, "dev", qrels_dir)["nDCG@10"]

    scores = {str(w): ndcg(w) for w in grid}
    best = None
    for w in grid:  # grid tăng dần; so sánh `>` chặt nên hòa giữ w nhỏ hơn
        if best is None or scores[str(w)] > scores[str(best)]:
            best = w
    at_edge = best == min(grid) or best == max(grid)
    extended = {str(w): ndcg(w) for w in extended_grid} if at_edge else None
    return {"w": best, "grid": scores, "at_edge": at_edge, "extended": extended}
