"""SKD 24-hour dev split, CPU fusion selection, locking, and H1/H2/H3 bootstrap evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import (
    HYBRID_WEIGHTS_MLDR,
    LANGUAGES,
    SKD24_DEV_HI_PROBE_COUNT,
    SKD24_DEV_SELECT_PER_LANG,
    SKD24_FUSION_GRID,
    SKD24_SPLIT_SEED_PREFIX,
)
from .data_prep import LeakageError, normalize_query_key, read_jsonl_gz, read_qrels
from .eval_mldr import _find_qrels
from .metrics import evaluate_run_per_query, paired_stratified_bootstrap


def _split_sort_key(seed_prefix: str, lang: str, qid: str) -> Tuple[str, str]:
    digest = hashlib.sha256(f"{seed_prefix}|{lang}|{qid}".encode("utf-8")).hexdigest()
    return digest, qid


def build_dev_split(
    dev_rows_by_lang: Mapping[str, Sequence[Mapping[str, Any]]],
    select_per_lang: int = SKD24_DEV_SELECT_PER_LANG,
    hi_probe_count: int = SKD24_DEV_HI_PROBE_COUNT,
    seed_prefix: str = SKD24_SPLIT_SEED_PREFIX,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Deterministically split MLDR dev into locked selection (100/lang) and test (100/lang) halves.

    For Hindi (`hi`), the first `hi_probe_count` (20) dev queries used in Notebook 1's probe are
    pinned into the selection split so they can never appear in the test half.
    """
    if hi_probe_count < 0 or hi_probe_count > select_per_lang:
        raise ValueError(f"Invalid hi_probe_count={hi_probe_count} for select_per_lang={select_per_lang}")

    per_lang: Dict[str, Dict[str, Any]] = {}
    probe_qids_hi: List[str] = []

    for lang in languages:
        rows = list(dev_rows_by_lang[lang])
        if len(rows) <= select_per_lang:
            raise ValueError(
                f"[{lang}] Need > {select_per_lang} dev queries to form selection+test splits, got {len(rows)}"
            )

        seen_ids = set()
        id_to_norm_text: Dict[str, str] = {}
        ordered_qids: List[str] = []
        for row in rows:
            qid = str(row["query_id"])
            if qid in seen_ids:
                raise LeakageError(f"[{lang}] Duplicate query_id in dev: {qid}")
            seen_ids.add(qid)
            ordered_qids.append(qid)
            id_to_norm_text[qid] = normalize_query_key(str(row["query"]))

        pinned: List[str] = []
        if lang == "hi" and hi_probe_count > 0:
            pinned = ordered_qids[:hi_probe_count]
            probe_qids_hi = list(pinned)
        pinned_set = set(pinned)

        remaining = [qid for qid in ordered_qids if qid not in pinned_set]
        remaining.sort(key=lambda qid: _split_sort_key(seed_prefix, lang, qid))

        need_more = select_per_lang - len(pinned)
        selection_qids = pinned + remaining[:need_more]
        test_qids = remaining[need_more:]

        if not test_qids:
            raise ValueError(f"[{lang}] Empty test split after selecting {select_per_lang} queries")
        if set(selection_qids) & set(test_qids):
            raise LeakageError(f"[{lang}] Query ID overlap between selection and test splits")

        sel_texts = {id_to_norm_text[q] for q in selection_qids}
        test_texts = {id_to_norm_text[q] for q in test_qids}
        text_overlap = sel_texts & test_texts
        if text_overlap:
            raise LeakageError(
                f"[{lang}] Normalized query text overlap ({len(text_overlap)}) between selection and test"
            )
        if lang == "hi" and any(q in set(test_qids) for q in probe_qids_hi):
            raise LeakageError("[hi] Notebook 1 probe query leaked into test split")

        per_lang[lang] = {
            "selection_qids": selection_qids,
            "test_qids": test_qids,
            "selection_count": len(selection_qids),
            "test_count": len(test_qids),
        }

    canonical_per_lang = json.dumps(per_lang, sort_keys=True, separators=(",", ":")).encode("utf-8")
    split_sha256 = hashlib.sha256(canonical_per_lang).hexdigest()
    total_sel = sum(v["selection_count"] for v in per_lang.values())
    total_test = sum(v["test_count"] for v in per_lang.values())

    return {
        "version": seed_prefix,
        "sort_rule": f"sha256('{seed_prefix}|' + lang + '|' + qid)",
        "select_per_lang": select_per_lang,
        "hi_probe_count": hi_probe_count,
        "probe_qids_hi": probe_qids_hi,
        "total_selection_queries": total_sel,
        "total_test_queries": total_test,
        "per_lang": per_lang,
        "split_sha256": split_sha256,
    }


def load_dev_rows_and_qrels(
    mldr_dir: Path,
    languages: Sequence[str] = LANGUAGES,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Dict[str, int]]]]:
    """Load raw MLDR dev queries and dev qrels for all configured languages."""
    dev_rows: Dict[str, List[Dict[str, Any]]] = {}
    dev_qrels: Dict[str, Dict[str, Dict[str, int]]] = {}
    for lang in languages:
        lang_dir = mldr_dir / f"mldr-v1.0-{lang}"
        dev_rows[lang] = read_jsonl_gz(lang_dir / "dev.jsonl.gz")
        dev_qrels[lang] = read_qrels(_find_qrels(mldr_dir, lang, "dev"))
    return dev_rows, dev_qrels


def build_or_load_dev_split(
    mldr_dir: Path,
    manifest_path: Path,
    select_per_lang: int = SKD24_DEV_SELECT_PER_LANG,
    hi_probe_count: int = SKD24_DEV_HI_PROBE_COUNT,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Create and lock `dev_split_manifest.json` before eval, or verify existing manifest."""
    dev_rows, _ = load_dev_rows_and_qrels(mldr_dir, languages=languages)
    computed = build_dev_split(
        dev_rows_by_lang=dev_rows,
        select_per_lang=select_per_lang,
        hi_probe_count=hi_probe_count,
        languages=languages,
    )
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("split_sha256") != computed["split_sha256"]:
            raise ValueError(
                f"Existing dev split manifest hash mismatch: "
                f"{existing.get('split_sha256')} != {computed['split_sha256']}"
            )
        return existing
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(computed, indent=2, ensure_ascii=False), encoding="utf-8")
    return computed


def fuse_skd24_candidate_scores(
    dense_scores: Sequence[float],
    sparse_raw_scores: Sequence[float],
    colbert_scores: Sequence[float],
    candidate_docids: Sequence[str],
    s: float,
) -> List[Tuple[str, float]]:
    """Compute F(s) = (1 - s)(0.30*D + 0.70*M) + s*S on fixed Dense top-200 candidates."""
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"Fusion weight s must be in [0, 1], got {s}")
    w_dm = 1.0 - float(s)
    scored = [
        (
            str(docid),
            float(w_dm * (0.30 * float(d) + 0.70 * float(m)) + float(s) * float(sp)),
        )
        for docid, d, sp, m in zip(candidate_docids, dense_scores, sparse_raw_scores, colbert_scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def score_raw_candidates_at_s(
    raw_candidates_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    qrels_by_lang: Mapping[str, Mapping[str, Mapping[str, int]]],
    qids_by_lang: Mapping[str, Sequence[str]],
    s: float,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Evaluate F(s) over a specific query subset from cached top-200 raw candidate scores."""
    per_lang: Dict[str, Dict[str, float]] = {}
    per_query_ndcg10: Dict[str, Dict[str, float]] = {}
    per_query_recall200: Dict[str, Dict[str, float]] = {}

    for lang in languages:
        qids = list(qids_by_lang[lang])
        sub_qrels = {qid: qrels_by_lang[lang][qid] for qid in qids}
        run: Dict[str, List[Tuple[str, float]]] = {}
        for qid in qids:
            entry = raw_candidates_by_lang[lang][qid]
            run[qid] = fuse_skd24_candidate_scores(
                dense_scores=entry["dense"],
                sparse_raw_scores=entry["sparse_raw"],
                colbert_scores=entry["colbert"],
                candidate_docids=entry["docids"],
                s=s,
            )
        metrics = evaluate_run_per_query(run, sub_qrels, expected_num_queries=len(qids))
        per_query_ndcg10[lang] = metrics["ndcg@10"]
        per_query_recall200[lang] = metrics["recall@200"]
        per_lang[lang] = {
            "ndcg@10_x100": float(100.0 * sum(metrics["ndcg@10"].values()) / max(len(qids), 1)),
            "recall@200_x100": float(100.0 * sum(metrics["recall@200"].values()) / max(len(qids), 1)),
        }

    macro_ndcg = float(sum(per_lang[lang]["ndcg@10_x100"] for lang in languages) / len(languages))
    macro_recall = float(sum(per_lang[lang]["recall@200_x100"] for lang in languages) / len(languages))
    return {
        "s": float(s),
        "macro_ndcg10_x100": macro_ndcg,
        "macro_recall200_x100": macro_recall,
        "per_lang": per_lang,
        "per_query_ndcg10": per_query_ndcg10,
        "per_query_recall200": per_query_recall200,
    }


def _quantile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(vals[lo])
    frac = pos - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def compute_sparse_diagnostics_on_subset(
    raw_candidates_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    qids_by_lang: Mapping[str, Sequence[str]],
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Compute raw Sparse score quantiles and zero-rates on a query subset (e.g. selection split)."""
    all_vals: List[float] = []
    total_queries = 0
    all_zero_queries = 0
    per_lang: Dict[str, Any] = {}

    for lang in languages:
        lang_vals: List[float] = []
        lang_all_zero_q = 0
        qids = list(qids_by_lang[lang])
        for qid in qids:
            sp_list = [float(v) for v in raw_candidates_by_lang[lang][qid]["sparse_raw"]]
            lang_vals.extend(sp_list)
            if not sp_list or all(v == 0.0 for v in sp_list):
                lang_all_zero_q += 1
        total_queries += len(qids)
        all_zero_queries += lang_all_zero_q
        all_vals.extend(lang_vals)

        lang_sorted = sorted(lang_vals)
        n_pairs = len(lang_sorted)
        n_zero = sum(1 for v in lang_sorted if v == 0.0)
        per_lang[lang] = {
            "num_queries": len(qids),
            "num_pairs": n_pairs,
            "pair_zero_rate": float(n_zero / n_pairs) if n_pairs else 0.0,
            "query_all_zero_rate": float(lang_all_zero_q / len(qids)) if qids else 0.0,
            "quantiles": {
                k: _quantile_sorted(lang_sorted, q)
                for k, q in (
                    ("p0", 0.0),
                    ("p10", 0.10),
                    ("p25", 0.25),
                    ("p50", 0.50),
                    ("p75", 0.75),
                    ("p90", 0.90),
                    ("p95", 0.95),
                    ("p99", 0.99),
                    ("p100", 1.0),
                )
            },
        }

    all_sorted = sorted(all_vals)
    total_pairs = len(all_sorted)
    total_zero = sum(1 for v in all_sorted if v == 0.0)
    return {
        "overall": {
            "num_queries": total_queries,
            "num_pairs": total_pairs,
            "pair_zero_rate": float(total_zero / total_pairs) if total_pairs else 0.0,
            "query_all_zero_rate": float(all_zero_queries / total_queries) if total_queries else 0.0,
            "quantiles": {
                k: _quantile_sorted(all_sorted, q)
                for k, q in (
                    ("p0", 0.0),
                    ("p10", 0.10),
                    ("p25", 0.25),
                    ("p50", 0.50),
                    ("p75", 0.75),
                    ("p90", 0.90),
                    ("p95", 0.95),
                    ("p99", 0.99),
                    ("p100", 1.0),
                )
            },
        },
        "per_lang": per_lang,
    }


def select_and_lock_fusion_weight(
    raw_a_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    raw_b_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    qrels_by_lang: Mapping[str, Mapping[str, Mapping[str, int]]],
    selection_qids_by_lang: Mapping[str, Sequence[str]],
    s_grid: Sequence[float] = SKD24_FUSION_GRID,
    languages: Sequence[str] = LANGUAGES,
    branch_b_name: str = "branch_b25",
    tie_tol: float = 1e-12,
) -> Dict[str, Any]:
    """Select shared s maximizing average macro nDCG@10 of A and B strictly on selection split.

    Does NOT accept test-split IDs or test scores; ties break toward s closest to 0.50.
    """
    if not s_grid:
        raise ValueError("s_grid must be non-empty")

    table: List[Dict[str, Any]] = []
    for s in s_grid:
        res_a = score_raw_candidates_at_s(
            raw_a_by_lang, qrels_by_lang, selection_qids_by_lang, s=s, languages=languages
        )
        res_b = score_raw_candidates_at_s(
            raw_b_by_lang, qrels_by_lang, selection_qids_by_lang, s=s, languages=languages
        )
        macro_a = res_a["macro_ndcg10_x100"]
        macro_b = res_b["macro_ndcg10_x100"]
        mean_ab = 0.5 * (macro_a + macro_b)
        table.append(
            {
                "s": float(s),
                "macro_a": macro_a,
                "macro_b": macro_b,
                "mean_macro_ab": mean_ab,
                "per_lang_a": res_a["per_lang"],
                "per_lang_b": res_b["per_lang"],
            }
        )

    best_obj = max(row["mean_macro_ab"] for row in table)
    near_best = [row for row in table if (best_obj - row["mean_macro_ab"]) <= tie_tol]
    winner = min(near_best, key=lambda row: (abs(row["s"] - 0.50), -row["mean_macro_ab"]))

    sparse_diag = {
        "branch_a": compute_sparse_diagnostics_on_subset(
            raw_a_by_lang, selection_qids_by_lang, languages=languages
        ),
        branch_b_name: compute_sparse_diagnostics_on_subset(
            raw_b_by_lang, selection_qids_by_lang, languages=languages
        ),
    }

    return {
        "locked_s": float(winner["s"]),
        "winner_mean_macro_ab": float(winner["mean_macro_ab"]),
        "selection_criterion": "maximize 0.5 * (macro_nDCG@10(A) + macro_nDCG@10(B)) on selection split",
        "tie_break_rule": "prefer s closest to 0.50",
        "branch_b_name": branch_b_name,
        "s_grid": [float(x) for x in s_grid],
        "selection_table": table,
        "sparse_diagnostics": sparse_diag,
    }


def _bootstrap_macro_and_per_lang(
    scores_a_by_lang: Mapping[str, Mapping[str, float]],
    scores_b_by_lang: Mapping[str, Mapping[str, float]],
    n_resamples: int = 10000,
    seed: int = 42,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    macro = paired_stratified_bootstrap(
        scores_a_by_lang,
        scores_b_by_lang,
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
        scale_100=True,
    )
    per_lang_boot: Dict[str, Any] = {}
    for lang in languages:
        single = paired_stratified_bootstrap(
            scores_a_by_lang,
            scores_b_by_lang,
            n_resamples=n_resamples,
            seed=seed,
            languages=(lang,),
            scale_100=True,
        )
        qids = list(scores_a_by_lang[lang].keys())
        mean_a = 100.0 * sum(scores_a_by_lang[lang][q] for q in qids) / len(qids)
        mean_b = 100.0 * sum(scores_b_by_lang[lang][q] for q in qids) / len(qids)
        per_lang_boot[lang] = {
            "mean_a_x100": mean_a,
            "mean_b_x100": mean_b,
            "observed_delta": single["observed_macro_delta"],
            "ci95_low": single["ci95_low"],
            "ci95_high": single["ci95_high"],
        }
    mean_macro_a = sum(per_lang_boot[lang]["mean_a_x100"] for lang in languages) / len(languages)
    mean_macro_b = sum(per_lang_boot[lang]["mean_b_x100"] for lang in languages) / len(languages)
    return {
        "mean_macro_a_x100": mean_macro_a,
        "mean_macro_b_x100": mean_macro_b,
        **macro,
        "per_lang_bootstrap": per_lang_boot,
    }


def _subset_per_query_scores(
    per_query_full: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    method: str,
    metric: str,
    qids_by_lang: Mapping[str, Sequence[str]],
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Dict[str, float]]:
    return {
        lang: {qid: float(per_query_full[lang][method][metric][qid]) for qid in qids_by_lang[lang]}
        for lang in languages
    }


def evaluate_skd24_test_half(
    per_query_a_full: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    per_query_b_full: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    raw_a_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    raw_b_by_lang: Mapping[str, Mapping[str, Mapping[str, Any]]],
    qrels_by_lang: Mapping[str, Mapping[str, Mapping[str, int]]],
    dev_split_manifest: Mapping[str, Any],
    locked_s: float,
    n_resamples: int = 10000,
    seed: int = 42,
    languages: Sequence[str] = LANGUAGES,
    branch_b_name: str = "branch_b25",
    is_fallback: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run H1, H2, and locked-s H3 evaluations strictly on the dev test-half (300 queries)."""
    test_qids_by_lang = {
        lang: list(dev_split_manifest["per_lang"][lang]["test_qids"]) for lang in languages
    }

    # Standard methods on test-half (derived from the single full-dev evaluation pass)
    method_reports: Dict[str, Any] = {}
    recall200_reports: Dict[str, Any] = {}
    test_per_query: Dict[str, Any] = {"branch_a": {}, branch_b_name: {}}

    for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
        sa = _subset_per_query_scores(per_query_a_full, method, "ndcg@10", test_qids_by_lang, languages)
        sb = _subset_per_query_scores(per_query_b_full, method, "ndcg@10", test_qids_by_lang, languages)
        test_per_query["branch_a"][method] = sa
        test_per_query[branch_b_name][method] = sb
        method_reports[method] = _bootstrap_macro_and_per_lang(
            sa, sb, n_resamples=n_resamples, seed=seed, languages=languages
        )

        ra = _subset_per_query_scores(per_query_a_full, method, "recall@200", test_qids_by_lang, languages)
        rb = _subset_per_query_scores(per_query_b_full, method, "recall@200", test_qids_by_lang, languages)
        recall200_reports[method] = _bootstrap_macro_and_per_lang(
            ra, rb, n_resamples=n_resamples, seed=seed, languages=languages
        )

    # H1 primary: B - A on original Hybrid All (0.15/0.50/0.35)
    h1_report = dict(method_reports["hybrid_all"])
    h1_report["weights"] = list(HYBRID_WEIGHTS_MLDR)
    h1_report["supported"] = bool(h1_report["ci95_low"] > 0.0)

    # H2 secondary: (Sparse_B - Dense_B) - (Sparse_A - Dense_A) > 0
    sparse_minus_dense_a = {
        lang: {
            qid: (
                test_per_query["branch_a"]["sparse"][lang][qid]
                - test_per_query["branch_a"]["dense"][lang][qid]
            )
            for qid in test_qids_by_lang[lang]
        }
        for lang in languages
    }
    sparse_minus_dense_b = {
        lang: {
            qid: (
                test_per_query[branch_b_name]["sparse"][lang][qid]
                - test_per_query[branch_b_name]["dense"][lang][qid]
            )
            for qid in test_qids_by_lang[lang]
        }
        for lang in languages
    }
    h2_report = _bootstrap_macro_and_per_lang(
        sparse_minus_dense_a,
        sparse_minus_dense_b,
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
    )
    h2_report["supported"] = bool(h2_report["ci95_low"] > 0.0)

    # H3 exploratory: locked s* on test-half, plus comparison against s=0 (0.30 D + 0.70 M)
    res_a_s = score_raw_candidates_at_s(
        raw_a_by_lang, qrels_by_lang, test_qids_by_lang, s=locked_s, languages=languages
    )
    res_b_s = score_raw_candidates_at_s(
        raw_b_by_lang, qrels_by_lang, test_qids_by_lang, s=locked_s, languages=languages
    )
    res_a_0 = score_raw_candidates_at_s(
        raw_a_by_lang, qrels_by_lang, test_qids_by_lang, s=0.0, languages=languages
    )
    res_b_0 = score_raw_candidates_at_s(
        raw_b_by_lang, qrels_by_lang, test_qids_by_lang, s=0.0, languages=languages
    )

    test_per_query["branch_a"][f"fusion_s_{locked_s}"] = res_a_s["per_query_ndcg10"]
    test_per_query[branch_b_name][f"fusion_s_{locked_s}"] = res_b_s["per_query_ndcg10"]
    test_per_query["branch_a"]["fusion_s_0.0"] = res_a_0["per_query_ndcg10"]
    test_per_query[branch_b_name]["fusion_s_0.0"] = res_b_0["per_query_ndcg10"]

    h3_b_vs_a_at_locked_s = _bootstrap_macro_and_per_lang(
        res_a_s["per_query_ndcg10"],
        res_b_s["per_query_ndcg10"],
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
    )
    h3_b_vs_a_at_s0 = _bootstrap_macro_and_per_lang(
        res_a_0["per_query_ndcg10"],
        res_b_0["per_query_ndcg10"],
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
    )
    h3_a_gain_vs_s0 = _bootstrap_macro_and_per_lang(
        res_a_0["per_query_ndcg10"],
        res_a_s["per_query_ndcg10"],
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
    )
    h3_b_gain_vs_s0 = _bootstrap_macro_and_per_lang(
        res_b_0["per_query_ndcg10"],
        res_b_s["per_query_ndcg10"],
        n_resamples=n_resamples,
        seed=seed,
        languages=languages,
    )

    h3_report = {
        "locked_s": float(locked_s),
        "sparse_excluded_at_s0": bool(locked_s == 0.0),
        "b_minus_a_at_locked_s": {
            **h3_b_vs_a_at_locked_s,
            "supported": bool(h3_b_vs_a_at_locked_s["ci95_low"] > 0.0),
        },
        "b_minus_a_at_s0": h3_b_vs_a_at_s0,
        "a_locked_s_minus_s0": h3_a_gain_vs_s0,
        "b_locked_s_minus_s0": h3_b_gain_vs_s0,
    }

    report = {
        "branch_a": "branch_a",
        "branch_b": branch_b_name,
        "is_fallback_b50": bool(is_fallback),
        "dev_split_sha256": dev_split_manifest["split_sha256"],
        "test_queries_per_lang": {lang: len(test_qids_by_lang[lang]) for lang in languages},
        "n_resamples": n_resamples,
        "seed": seed,
        "H1_hybrid_all_primary": h1_report,
        "H2_sparse_minus_dense": h2_report,
        "H3_locked_fusion_exploratory": h3_report,
        "methods_ndcg10": method_reports,
        "methods_recall200": recall200_reports,
    }
    return report, test_per_query
