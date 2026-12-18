"""MLDR retrieval evaluation metrics, fusion rules, and paired bootstrap significance."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .config import HYBRID_WEIGHTS_DENSE_SPARSE, HYBRID_WEIGHTS_MLDR, LANGUAGES


def quantize_sparse_weight(weight: float) -> int:
    """Quantize non-negative sparse weight using FlagEmbedding MLDR rule ceil(100 * w)."""
    if weight <= 0.0:
        return 0
    return math.ceil(100.0 * weight)


def compute_ndcg_at_k(
    ranked_docids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 10,
) -> float:
    """Compute trec_eval-compatible ndcg_cut.k (linear gain rel / log2(rank + 1)) in [0, 1]."""
    if not qrels_for_query or not ranked_docids or k <= 0:
        return 0.0

    dcg = 0.0
    seen = set()
    for idx, docid in enumerate(ranked_docids[:k], start=1):
        if docid in seen:
            continue
        seen.add(docid)
        rel = qrels_for_query.get(docid, 0)
        if rel > 0:
            dcg += float(rel) / math.log2(idx + 1.0)

    ideal_rels = sorted((float(r) for r in qrels_for_query.values() if r > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum(rel / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def compute_recall_at_k(
    ranked_docids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 200,
) -> float:
    """Compute Recall@k over positive qrels."""
    positives = {docid for docid, rel in qrels_for_query.items() if rel > 0}
    if not positives:
        return 0.0
    hits = len(set(ranked_docids[:k]) & positives)
    return hits / len(positives)


def evaluate_run_per_query(
    run: Mapping[str, Sequence[Tuple[str, float]]],
    qrels: Mapping[str, Mapping[str, int]],
    expected_num_queries: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-query nDCG@10 and Recall@200; missing ranked queries score 0.0."""
    if expected_num_queries is not None and len(qrels) != expected_num_queries:
        raise ValueError(f"Expected {expected_num_queries} qrel queries, found {len(qrels)}")

    ndcg10: Dict[str, float] = {}
    recall200: Dict[str, float] = {}
    for qid, rels in qrels.items():
        items = sorted(run.get(qid, ()), key=lambda x: x[1], reverse=True)
        docids = [d for d, _ in items]
        ndcg10[qid] = compute_ndcg_at_k(docids, rels, k=10)
        recall200[qid] = compute_recall_at_k(docids, rels, k=200)

    return {"ndcg@10": ndcg10, "recall@200": recall200}


def fuse_dense_and_sparse(
    dense_scores: Mapping[str, float],
    sparse_quant_scores: Mapping[str, float],
    weights: Tuple[float, float] = HYBRID_WEIGHTS_DENSE_SPARSE,
    top_k: int = 1000,
) -> List[Tuple[str, float]]:
    """Fuse top-1000 Dense and Sparse runs using FlagEmbedding MLDR rule (0.2*D + 0.8*(S/10000))."""
    w_d, w_s = weights
    candidates = set(dense_scores.keys()) | set(sparse_quant_scores.keys())
    fused = [
        (
            str(docid),
            float(
                w_d * float(dense_scores.get(docid, 0.0))
                + w_s * (float(sparse_quant_scores.get(docid, 0.0)) / 10000.0)
            ),
        )
        for docid in candidates
    ]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def fuse_hybrid_all(
    dense_scores: Mapping[str, float],
    sparse_raw_scores: Mapping[str, float],
    colbert_scores: Mapping[str, float],
    candidate_docids: Sequence[str],
    weights: Tuple[float, float, float] = HYBRID_WEIGHTS_MLDR,
) -> List[Tuple[str, float]]:
    """Compute MLDR Hybrid All (0.15*D + 0.50*S + 0.35*M) over Dense top-200 candidates."""
    w_d, w_s, w_m = weights
    scored = [
        (
            str(docid),
            float(
                w_d * float(dense_scores.get(docid, 0.0))
                + w_s * float(sparse_raw_scores.get(docid, 0.0))
                + w_m * float(colbert_scores.get(docid, 0.0))
            ),
        )
        for docid in candidate_docids
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def paired_stratified_bootstrap(
    scores_a_by_lang: Mapping[str, Mapping[str, float]],
    scores_b_by_lang: Mapping[str, Mapping[str, float]],
    n_resamples: int = 10000,
    seed: int = 42,
    languages: Sequence[str] = LANGUAGES,
    scale_100: bool = True,
) -> Dict[str, object]:
    """Paired bootstrap resampling queries within each language for macro Delta = B - A."""
    rng = random.Random(seed)
    diffs_by_lang: Dict[str, List[float]] = {}
    observed_lang_deltas: Dict[str, float] = {}

    for lang in languages:
        qids = sorted(scores_a_by_lang[lang].keys())
        if sorted(scores_b_by_lang[lang].keys()) != qids:
            raise ValueError(f"Query mismatch between A and B for language {lang}")
        if not qids:
            raise ValueError(f"Empty query set for language {lang}")
        diffs = [scores_b_by_lang[lang][q] - scores_a_by_lang[lang][q] for q in qids]
        diffs_by_lang[lang] = diffs
        observed_lang_deltas[lang] = sum(diffs) / len(diffs)

    observed_macro = sum(observed_lang_deltas.values()) / len(languages)
    boot_macros: List[float] = []
    num_langs = len(languages)

    for _ in range(n_resamples):
        macro_sum = 0.0
        for lang in languages:
            diffs = diffs_by_lang[lang]
            n = len(diffs)
            sample_mean = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
            macro_sum += sample_mean
        boot_macros.append(macro_sum / num_langs)

    boot_macros.sort()
    lo_idx = int(math.floor(0.025 * (n_resamples - 1)))
    hi_idx = int(math.ceil(0.975 * (n_resamples - 1)))
    mult = 100.0 if scale_100 else 1.0

    return {
        "observed_macro_delta": observed_macro * mult,
        "ci95_low": boot_macros[lo_idx] * mult,
        "ci95_high": boot_macros[hi_idx] * mult,
        "per_lang_delta": {lang: d * mult for lang, d in observed_lang_deltas.items()},
        "n_resamples": n_resamples,
        "scale": 100 if scale_100 else 1,
    }
