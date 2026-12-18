"""MLDR evaluation pipeline (Dense, Sparse, Dense+Sparse, Multi-vector, Hybrid All) + bootstrap."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import LANGUAGES, REFERENCE_MODEL_ID, REFERENCE_REVISION
from .data_prep import extract_passage_text, read_jsonl_gz, read_qrels
from .metrics import (
    evaluate_run_per_query,
    fuse_dense_and_sparse,
    fuse_hybrid_all,
    paired_stratified_bootstrap,
    quantize_sparse_weight,
)


def _load_m3_eval_model(
    model_path: str,
    revision: Optional[str] = None,
    use_fp16: bool = True,
) -> Any:
    """Load BGEM3FlagModel from FlagEmbedding for inference/scoring.

    If `model_path` points to a local checkpoint saved by `train_m3.py` (with `encoder/`
    plus `sparse_linear.pt` and `colbert_linear.pt`), prepares an inference-compatible
    directory view or loads directly if flat HF layout.
    """
    from FlagEmbedding import BGEM3FlagModel

    local_dir = Path(model_path)
    if local_dir.is_dir() and (local_dir / "encoder").is_dir():
        # Stage a clean flat FlagEmbedding-compatible symlinked directory
        flat_dir = local_dir / "_hf_infer_view"
        if flat_dir.exists():
            shutil.rmtree(flat_dir)
        flat_dir.mkdir(exist_ok=True)
        for p in (local_dir / "encoder").iterdir():
            dst = flat_dir / p.name
            dst.symlink_to(p.resolve())
        for head_name in ("sparse_linear.pt", "colbert_linear.pt"):
            src = local_dir / head_name
            dst = flat_dir / head_name
            if src.is_file():
                dst.symlink_to(src.resolve())
        return BGEM3FlagModel(str(flat_dir), use_fp16=use_fp16)

    if revision is not None:
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(repo_id=model_path, revision=revision)
        return BGEM3FlagModel(downloaded, use_fp16=use_fp16)
    return BGEM3FlagModel(model_path, use_fp16=use_fp16)


def _sparse_dot_raw(w_q: Mapping[str, float], w_d: Mapping[str, float]) -> float:
    if len(w_q) > len(w_d):
        w_q, w_d = w_d, w_q
    return float(sum(float(val) * float(w_d[tok]) for tok, val in w_q.items() if tok in w_d))


def _colbert_maxsim(q_vecs, d_vecs) -> float:
    """Compute BGE-M3 ColBERT MaxSim score between (Lq, D) and (Ld, D) arrays."""
    import numpy as np

    if q_vecs.size == 0 or d_vecs.size == 0:
        return 0.0
    sim = np.matmul(q_vecs.astype(np.float32), d_vecs.astype(np.float32).T)
    return float(sim.max(axis=1).sum() / max(q_vecs.shape[0], 1))


def _colbert_maxsim_batch_for_doc(q_vecs_list, query_indices: Sequence[int], d_vecs) -> List[float]:
    """Compute MaxSim for a single document against multiple queries (uses GPU if available)."""
    if not query_indices:
        return []
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            if len(d_vecs) == 0:
                return [0.0 for _ in query_indices]
            d_t = torch.as_tensor(d_vecs, dtype=torch.float16, device="cuda")
            scores: List[float] = []
            for qi in query_indices:
                q_t = q_vecs_list[qi]
                if q_t.numel() == 0:
                    scores.append(0.0)
                else:
                    sim = torch.matmul(q_t, d_t.T)
                    scores.append(float(sim.max(dim=1).values.float().mean().item()))
            return scores
    except ImportError:
        pass
    return [_colbert_maxsim(q_vecs_list[qi], d_vecs) for qi in query_indices]


def _encode_with_backoff(
    model: Any,
    texts: Sequence[str],
    max_length: int,
    batch_size: int,
    return_dense: bool,
    return_sparse: bool,
    return_colbert_vecs: bool,
) -> Dict[str, Any]:
    """Call `model.encode` with automatic CUDA OOM batch-size halving down to 1."""
    bs = max(1, batch_size)
    while True:
        try:
            return model.encode(
                list(texts),
                batch_size=bs,
                max_length=max_length,
                return_dense=return_dense,
                return_sparse=return_sparse,
                return_colbert_vecs=return_colbert_vecs,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1:
                bs = max(1, bs // 2)
                gc.collect()
                try:
                    import torch

                    if hasattr(torch, "cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                print(f"[eval] CUDA OOM at batch_size={bs * 2}; retrying with batch_size={bs}", flush=True)
            else:
                raise


def evaluate_language_mldr(
    model: Any,
    corpus_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    qrels: Mapping[str, Mapping[str, int]],
    query_max_len: int = 512,
    doc_max_len: int = 8192,
    encode_batch_size: int = 8,
    verify_parity_samples: int = 0,
) -> Dict[str, Any]:
    """Run all 5 MLDR retrieval evaluations for one language under matched protocol."""
    import numpy as np

    t_start = time.perf_counter()
    docids = [str(r["docid"]) for r in corpus_rows]
    doc_texts = [extract_passage_text(r) for r in corpus_rows]
    docid_to_idx = {d: i for i, d in enumerate(docids)}

    qids = [str(r["query_id"]) for r in eval_rows]
    q_texts = [str(r["query"]) for r in eval_rows]

    # Single corpus encode pass for Dense + Sparse
    t_enc0 = time.perf_counter()
    c_out = _encode_with_backoff(
        model,
        doc_texts,
        max_length=doc_max_len,
        batch_size=encode_batch_size,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    corpus_encode_sec = time.perf_counter() - t_enc0

    q_out = _encode_with_backoff(
        model,
        q_texts,
        max_length=query_max_len,
        batch_size=max(encode_batch_size, 8),
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=True,
    )

    c_dense = np.asarray(c_out["dense_vecs"], dtype=np.float32)
    q_dense = np.asarray(q_out["dense_vecs"], dtype=np.float32)
    c_lexical = c_out["lexical_weights"]
    q_lexical = q_out["lexical_weights"]
    q_colbert = q_out["colbert_vecs"]

    # 1. Dense top-1000
    dense_scores_all = np.matmul(q_dense, c_dense.T)
    dense_run: Dict[str, List[Tuple[str, float]]] = {}
    dense_top200_map: Dict[str, List[Tuple[str, float]]] = {}
    for qi, qid in enumerate(qids):
        scores = dense_scores_all[qi]
        top1000_idx = np.argpartition(scores, -min(1000, len(scores)))[-min(1000, len(scores)) :]
        top1000_idx = top1000_idx[np.argsort(scores[top1000_idx])[::-1]]
        dense_run[qid] = [(docids[di], float(scores[di])) for di in top1000_idx]
        dense_top200_map[qid] = dense_run[qid][:200]

    # 2. Sparse top-1000 using quantized ceil(100 * w) weights
    inv_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for di, lex in enumerate(c_lexical):
        for tok, w in lex.items():
            qw = quantize_sparse_weight(float(w))
            if qw > 0:
                inv_index[tok].append((di, qw))

    sparse_run: Dict[str, List[Tuple[str, float]]] = {}
    for qi, qid in enumerate(qids):
        q_lex = q_lexical[qi]
        acc: Dict[int, float] = defaultdict(float)
        for tok, w in q_lex.items():
            qw = quantize_sparse_weight(float(w))
            if qw <= 0:
                continue
            for di, d_qw in inv_index.get(tok, ()):
                acc[di] += float(qw * d_qw)
        ranked = sorted(acc.items(), key=lambda x: x[1], reverse=True)[:1000]
        sparse_run[qid] = [(docids[di], sc) for di, sc in ranked]

    # 3. Dense + Sparse (union of top-1000)
    dense_sparse_run: Dict[str, List[Tuple[str, float]]] = {}
    for qid in qids:
        dense_sparse_run[qid] = fuse_dense_and_sparse(
            dict(dense_run[qid]),
            dict(sparse_run[qid]),
            top_k=1000,
        )

    # 4 & 5. Multi-vector & Hybrid All reranking on Dense top-200 grouped by docid
    t_rerank0 = time.perf_counter()
    doc_to_queries: Dict[str, List[int]] = defaultdict(list)
    for qi, qid in enumerate(qids):
        for docid, _ in dense_top200_map[qid]:
            doc_to_queries[docid].append(qi)

    unique_cand_docids = list(doc_to_queries.keys())
    colbert_pair_scores: Dict[Tuple[int, str], float] = {}

    q_colbert_fast = q_colbert
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            q_colbert_fast = [torch.as_tensor(qv, dtype=torch.float16, device="cuda") for qv in q_colbert]
    except ImportError:
        pass

    rerank_outer_chunk = 256
    for start in range(0, len(unique_cand_docids), rerank_outer_chunk):
        chunk_docids = unique_cand_docids[start : start + rerank_outer_chunk]
        chunk_texts = [doc_texts[docid_to_idx[d]] for d in chunk_docids]
        chunk_out = _encode_with_backoff(
            model,
            chunk_texts,
            max_length=doc_max_len,
            batch_size=encode_batch_size,
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True,
        )
        for d_id, d_col in zip(chunk_docids, chunk_out["colbert_vecs"]):
            q_idxs = doc_to_queries[d_id]
            pair_scores = _colbert_maxsim_batch_for_doc(q_colbert_fast, q_idxs, d_col)
            for qi, sc in zip(q_idxs, pair_scores):
                colbert_pair_scores[(qi, d_id)] = sc

    rerank_sec = time.perf_counter() - t_rerank0

    if verify_parity_samples > 0:
        pairs_to_check = []
        our_vals = []
        for qi in range(min(verify_parity_samples, len(qids))):
            cand_d, d_sc = dense_top200_map[qids[qi]][0]
            di = docid_to_idx[cand_d]
            s_raw = _sparse_dot_raw(q_lexical[qi], c_lexical[di])
            c_sc = colbert_pair_scores[(qi, cand_d)]
            pairs_to_check.append((q_texts[qi], doc_texts[di]))
            our_vals.append((d_sc, s_raw, c_sc))
        import inspect

        cs_kwargs = {
            "max_query_length": query_max_len,
            "max_passage_length": doc_max_len,
        }
        if "batch_size" in inspect.signature(model.compute_score).parameters:
            cs_kwargs["batch_size"] = 1
        ref_scores = model.compute_score(pairs_to_check, **cs_kwargs)
        for idx, (d_sc, s_raw, c_sc) in enumerate(our_vals):
            d_ref = float(ref_scores["dense"][idx])
            s_ref = float(ref_scores["sparse"][idx])
            c_ref = float(ref_scores["colbert"][idx])
            if max(abs(d_sc - d_ref), abs(s_raw - s_ref), abs(c_sc - c_ref)) > 0.05:
                raise AssertionError(
                    f"compute_score parity check failed at sample {idx}: "
                    f"ours={(d_sc, s_raw, c_sc)} vs ref={(d_ref, s_ref, c_ref)}"
                )

    colbert_run: Dict[str, List[Tuple[str, float]]] = {}
    hybrid_all_run: Dict[str, List[Tuple[str, float]]] = {}
    for qi, qid in enumerate(qids):
        cands = [d for d, _ in dense_top200_map[qid]]
        d_map = dict(dense_top200_map[qid])
        s_raw_map = {
            d: _sparse_dot_raw(q_lexical[qi], c_lexical[docid_to_idx[d]]) for d in cands
        }
        m_map = {d: colbert_pair_scores[(qi, d)] for d in cands}

        colbert_run[qid] = sorted(m_map.items(), key=lambda x: x[1], reverse=True)
        hybrid_all_run[qid] = fuse_hybrid_all(d_map, s_raw_map, m_map, cands)

    runs = {
        "dense": dense_run,
        "sparse": sparse_run,
        "dense_sparse": dense_sparse_run,
        "colbert": colbert_run,
        "hybrid_all": hybrid_all_run,
    }
    metrics_per_query = {
        method: evaluate_run_per_query(run, qrels, expected_num_queries=len(qrels))
        for method, run in runs.items()
    }
    summary = {
        method: {
            "ndcg@10_x100": 100.0
            * sum(res["ndcg@10"].values())
            / max(len(res["ndcg@10"]), 1),
            "recall@200_x100": 100.0
            * sum(res["recall@200"].values())
            / max(len(res["recall@200"]), 1),
        }
        for method, res in metrics_per_query.items()
    }

    return {
        "summary": summary,
        "per_query": metrics_per_query,
        "runs": runs,
        "timing": {
            "num_corpus_docs": len(corpus_rows),
            "num_queries": len(eval_rows),
            "unique_rerank_docs": len(unique_cand_docids),
            "corpus_encode_sec": corpus_encode_sec,
            "rerank_sec": rerank_sec,
            "total_sec": time.perf_counter() - t_start,
        },
    }


def _find_qrels(mldr_dir: Path, lang: str, split: str) -> Path:
    matches = sorted((mldr_dir / "qrels").glob(f"*{lang}*{split}*"))
    if not matches:
        raise FileNotFoundError(f"Missing qrels for {lang} {split}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BGE-M3 checkpoints on MLDR or compare A vs B")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="Evaluate one checkpoint on MLDR dev or test")
    ev.add_argument("--model", type=str, required=True)
    ev.add_argument("--revision", type=str, default=None)
    ev.add_argument("--mldr-dir", type=Path, required=True)
    ev.add_argument("--split", choices=["dev", "test"], required=True)
    ev.add_argument("--output-dir", type=Path, required=True)
    ev.add_argument("--doc-max-len", type=int, default=8192)
    ev.add_argument("--query-max-len", type=int, default=512)
    ev.add_argument("--batch-size", type=int, default=8)
    ev.add_argument("--verify-parity-samples", type=int, default=0)
    ev.add_argument("--fp16", action="store_true", default=True)
    ev.add_argument("--drive-output-dir", type=Path, default=None)

    cmp_p = sub.add_parser("compare", help="Compare checkpoint A and B with 10k paired bootstrap")
    cmp_p.add_argument("--eval-a", type=Path, required=True)
    cmp_p.add_argument("--eval-b", type=Path, required=True)
    cmp_p.add_argument("--eval-ref", type=Path, default=None)
    cmp_p.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "eval":
        rev = args.revision
        if rev is None and args.model == REFERENCE_MODEL_ID:
            rev = REFERENCE_REVISION
        model = _load_m3_eval_model(args.model, revision=rev, use_fp16=args.fp16)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = args.output_dir / "lang_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if args.drive_output_dir is not None:
            args.drive_output_dir.mkdir(parents=True, exist_ok=True)
            drive_cache = args.drive_output_dir / "lang_cache"
            if drive_cache.is_dir():
                shutil.copytree(drive_cache, cache_dir, dirs_exist_ok=True)

        full_summary: Dict[str, Any] = {}
        per_query_all: Dict[str, Any] = {}
        timing_all: Dict[str, Any] = {}

        for lang in LANGUAGES:
            lang_cache_file = cache_dir / f"{lang}.json"
            if lang_cache_file.is_file():
                cached = json.loads(lang_cache_file.read_text(encoding="utf-8"))
                full_summary[lang] = cached["summary"]
                per_query_all[lang] = cached["per_query"]
                timing_all[lang] = cached["timing"]
                print(f"[eval] Loaded cached results for {lang} from {lang_cache_file}", flush=True)
                continue

            lang_dir = args.mldr_dir / f"mldr-v1.0-{lang}"
            corpus_rows = read_jsonl_gz(lang_dir / "corpus.jsonl.gz")
            eval_rows = read_jsonl_gz(lang_dir / f"{args.split}.jsonl.gz")
            qrels = read_qrels(_find_qrels(args.mldr_dir, lang, args.split))

            print(f"[eval] Evaluating {lang} ({len(corpus_rows)} docs, {len(eval_rows)} queries)...", flush=True)
            res = evaluate_language_mldr(
                model=model,
                corpus_rows=corpus_rows,
                eval_rows=eval_rows,
                qrels=qrels,
                query_max_len=args.query_max_len,
                doc_max_len=args.doc_max_len,
                encode_batch_size=args.batch_size,
                verify_parity_samples=args.verify_parity_samples,
            )
            print(
                f"[eval] {lang} done in {res['timing']['total_sec']:.1f}s "
                f"(encode={res['timing']['corpus_encode_sec']:.1f}s, "
                f"rerank={res['timing']['rerank_sec']:.1f}s, "
                f"hybrid_all={res['summary']['hybrid_all']['ndcg@10_x100']:.2f})",
                flush=True,
            )
            full_summary[lang] = res["summary"]
            per_query_all[lang] = res["per_query"]
            timing_all[lang] = res["timing"]

            runs_dir = args.output_dir / "runs" / lang
            runs_dir.mkdir(parents=True, exist_ok=True)
            for method, run in res["runs"].items():
                serializable_run = {
                    str(qid): [[str(docid), float(score)] for docid, score in items]
                    for qid, items in run.items()
                }
                (runs_dir / f"{method}.json").write_text(
                    json.dumps(serializable_run, ensure_ascii=False), encoding="utf-8"
                )
            lang_cache_file.write_text(
                json.dumps(
                    {
                        "summary": res["summary"],
                        "per_query": res["per_query"],
                        "timing": res["timing"],
                    }
                ),
                encoding="utf-8",
            )
            if args.drive_output_dir is not None:
                shutil.copytree(runs_dir, args.drive_output_dir / "runs" / lang, dirs_exist_ok=True)
                drive_cache_dir = args.drive_output_dir / "lang_cache"
                drive_cache_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lang_cache_file, drive_cache_dir / f"{lang}.json")
                print(f"[eval] Synced {lang} cache & runs to {args.drive_output_dir}", flush=True)

        macro_summary = {
            method: {
                "ndcg@10_x100": sum(
                    full_summary[lang][method]["ndcg@10_x100"] for lang in LANGUAGES
                )
                / len(LANGUAGES)
            }
            for method in full_summary[LANGUAGES[0]]
        }
        report = {
            "model": args.model,
            "revision": rev,
            "split": args.split,
            "query_max_len": args.query_max_len,
            "doc_max_len": args.doc_max_len,
            "per_lang": full_summary,
            "macro": macro_summary,
            "timing": timing_all,
        }
        (args.output_dir / "eval_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (args.output_dir / "per_query_scores.json").write_text(
            json.dumps(per_query_all), encoding="utf-8"
        )
        if args.drive_output_dir is not None:
            for fname in ("eval_summary.json", "per_query_scores.json"):
                for attempt in range(4):
                    try:
                        shutil.copyfile(args.output_dir / fname, args.drive_output_dir / fname)
                        break
                    except OSError:
                        if attempt == 3:
                            raise
                        time.sleep(3.0 * (2**attempt))
        print(json.dumps(report, indent=2))

    elif args.cmd == "compare":
        pq_a = json.loads(args.eval_a.read_text(encoding="utf-8"))
        pq_b = json.loads(args.eval_b.read_text(encoding="utf-8"))
        comparison: Dict[str, Any] = {}
        for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
            scores_a = {lang: pq_a[lang][method]["ndcg@10"] for lang in LANGUAGES}
            scores_b = {lang: pq_b[lang][method]["ndcg@10"] for lang in LANGUAGES}
            comparison[method] = paired_stratified_bootstrap(scores_a, scores_b)
        args.output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
