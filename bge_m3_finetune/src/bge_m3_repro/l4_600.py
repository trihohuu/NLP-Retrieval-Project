"""L4 600-step pilot benchmarking, budget gating, dev verification, and reporting helpers."""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import HYBRID_WEIGHTS_MLDR, LANGUAGES
from .data_prep import extract_passage_text, read_jsonl_gz
from .metrics import paired_stratified_bootstrap

VN_TZ = timezone(timedelta(hours=7))

L4_SCHEDULE_SPECS: Dict[int, Dict[str, Any]] = {
    600: {
        "total_updates": 600,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 48,
        "split_update": 210,
        "executed_updates": 990,
        "queries_per_lang": 1600,
        "b50_skd_forwards": 1560,
    },
    420: {
        "total_updates": 420,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 34,
        "split_update": 147,
        "executed_updates": 693,
        "queries_per_lang": 1120,
        "b50_skd_forwards": 1092,
    },
    300: {
        "total_updates": 300,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 24,
        "split_update": 105,
        "executed_updates": 495,
        "queries_per_lang": 800,
        "b50_skd_forwards": 780,
    },
}


def vietnam_now() -> datetime:
    """Return current wall-clock time in Vietnam timezone (UTC+7)."""
    return datetime.now(VN_TZ)


def hours_until_vn_deadline(
    now_vn: Optional[datetime] = None,
    target_hour: int = 22,
    target_minute: int = 30,
    target_date: Optional[date] = None,
) -> float:
    """Compute remaining hours from `now_vn` until the target VN wall-clock time."""
    cur = now_vn.astimezone(VN_TZ) if now_vn is not None else vietnam_now()
    d = target_date if target_date is not None else cur.date()
    deadline = datetime(d.year, d.month, d.day, target_hour, target_minute, 0, tzinfo=VN_TZ)
    return max(0.0, (deadline - cur).total_seconds() / 3600.0)


def sample_quartile_corpus_docs(
    corpus_rows: Sequence[Mapping[str, Any]],
    n_docs: int = 64,
) -> List[Dict[str, Any]]:
    """Deterministically sample >= n_docs across all 4 length quartiles, including the longest doc."""
    if not corpus_rows:
        raise ValueError("corpus_rows must be non-empty")
    ordered = sorted(
        (dict(r) for r in corpus_rows),
        key=lambda r: (len(extract_passage_text(r)), str(r["docid"])),
    )
    total = len(ordered)
    if total <= n_docs:
        return ordered

    selected_indices: List[int] = []
    seen = set()
    q_bounds = [
        (0, total // 4),
        (total // 4, total // 2),
        (total // 2, (3 * total) // 4),
        ((3 * total) // 4, total),
    ]
    base_per_q = max(1, n_docs // 4)
    rem = max(0, n_docs - base_per_q * 4)

    for q_idx, (lo, hi) in enumerate(q_bounds):
        span = max(1, hi - lo)
        take = base_per_q + (1 if q_idx < rem else 0)
        if take >= span:
            picks = list(range(lo, hi))
        elif take == 1:
            picks = [lo + span // 2]
        else:
            picks = [lo + round(k * (span - 1) / (take - 1)) for k in range(take)]
        for idx in picks:
            if idx not in seen:
                seen.add(idx)
                selected_indices.append(idx)

    # Always include the longest document in Q4
    longest_idx = total - 1
    if longest_idx not in seen:
        seen.add(longest_idx)
        selected_indices.append(longest_idx)

    selected_indices.sort()
    return [ordered[idx] for idx in selected_indices]


def evaluate_l4_schedule_budget(
    hours_until_target: float,
    worst_sec_per_update: float,
    eval_hours_by_doc_len: Mapping[int, float],
    remaining_cu: Optional[float] = None,
    cu_per_hour: Optional[float] = None,
    fixed_overhead_hours: float = 1.5,
    safety_factor: float = 1.20,
    candidate_doc_lens: Sequence[int] = (8192, 4096, 2048, 1024),
    requested_total_updates: int = 600,
    allow_fallback_step_reduction: bool = False,
) -> Dict[str, Any]:
    """Check F + 1.20 * ((2U - W) * t / 3600 + 2 * E) <= H without reading any scores."""
    if worst_sec_per_update <= 0.0:
        raise ValueError(f"worst_sec_per_update must be positive, got {worst_sec_per_update}")
    if requested_total_updates not in L4_SCHEDULE_SPECS:
        raise ValueError(
            f"requested_total_updates must be one of {sorted(L4_SCHEDULE_SPECS)}, got {requested_total_updates}"
        )

    cu_hours: Optional[float] = None
    if remaining_cu is not None and cu_per_hour is not None and cu_per_hour > 0.0:
        cu_hours = float(remaining_cu) / float(cu_per_hour)
    available_hours = min(float(hours_until_target), cu_hours) if cu_hours is not None else float(hours_until_target)
    f_hours = max(1.5, float(fixed_overhead_hours))

    projections: Dict[str, Any] = {}
    for u_val in (600, 420, 300):
        spec = L4_SCHEDULE_SPECS[u_val]
        exec_u = int(spec["executed_updates"])
        train_hours = exec_u * float(worst_sec_per_update) / 3600.0
        by_len: Dict[str, Any] = {}
        fitting_lens: List[int] = []
        for doc_len in candidate_doc_lens:
            if doc_len not in eval_hours_by_doc_len:
                continue
            e_hours = float(eval_hours_by_doc_len[doc_len])
            needed_hours = f_hours + float(safety_factor) * (train_hours + 2.0 * e_hours)
            fits = needed_hours <= available_hours
            if fits:
                fitting_lens.append(int(doc_len))
            by_len[str(doc_len)] = {
                "eval_hours_per_ckpt": e_hours,
                "train_hours_raw": train_hours,
                "needed_hours_total": needed_hours,
                "available_hours": available_hours,
                "margin_hours": available_hours - needed_hours,
                "fits": fits,
            }
        projections[str(u_val)] = {
            **spec,
            "best_fitting_doc_len": max(fitting_lens) if fitting_lens else None,
            "by_doc_len": by_len,
        }

    req_proj = projections[str(requested_total_updates)]
    selected_doc_len = req_proj["best_fitting_doc_len"]
    approved_to_train = False
    requires_user_approval = False
    reason = ""

    if requested_total_updates == 600:
        if selected_doc_len is not None:
            approved_to_train = True
            reason = f"U=600 fits H={available_hours:.2f}h at doc_max_len={selected_doc_len}."
        else:
            requires_user_approval = True
            reason = (
                f"U=600 does not fit H={available_hours:.2f}h for any measured doc_max_len. "
                "Explicit user approval is required before reducing to U=420 or U=300."
            )
    else:
        if not allow_fallback_step_reduction:
            requires_user_approval = True
            selected_doc_len = None
            reason = (
                f"Step reduction to U={requested_total_updates} requires ALLOW_FALLBACK_STEP_REDUCTION=True "
                "after explicit user approval."
            )
        elif selected_doc_len is not None:
            approved_to_train = True
            reason = (
                f"Approved fallback U={requested_total_updates} fits H={available_hours:.2f}h "
                f"at doc_max_len={selected_doc_len}."
            )
        else:
            reason = f"Even fallback U={requested_total_updates} exceeds H={available_hours:.2f}h."

    return {
        "hours_until_target_vn": float(hours_until_target),
        "cu_hours": cu_hours,
        "available_hours_H": available_hours,
        "fixed_overhead_hours_F": f_hours,
        "safety_factor": float(safety_factor),
        "worst_sec_per_update_t": float(worst_sec_per_update),
        "requested_total_updates": int(requested_total_updates),
        "selected_total_updates": int(requested_total_updates) if approved_to_train else None,
        "selected_doc_max_len": int(selected_doc_len) if approved_to_train and selected_doc_len is not None else None,
        "approved_to_train": approved_to_train,
        "requires_user_approval_for_fallback": requires_user_approval,
        "reason": reason,
        "projections": projections,
    }


def benchmark_eval_at_doc_len(
    flag_model: Any,
    raw_mldr_dir: Path,
    dev_split_manifest: Mapping[str, Any],
    doc_max_len: int,
    query_max_len: int = 512,
    max_tokens_per_batch: int = 8192,
    max_batch_size: int = 8,
    n_docs_per_lang: int = 64,
    maxsim_pairs_per_doc: int = 16,
    tmp_dir: Optional[Path] = None,
    languages: Sequence[str] = LANGUAGES,
    model_load_sec: float = 0.0,
) -> Dict[str, Any]:
    """Benchmark two-pass eval timing at `doc_max_len` using quartile corpus samples + selection queries only.

    Does NOT read qrels or compute retrieval accuracy metrics.
    """
    import numpy as np
    import torch

    from .fast_eval_mldr import (
        _calibrate_colbert_eos_trim,
        _configure_m3_for_eval,
        _extract_compact_sparse_from_outputs,
        _stream_pretokenized_batches,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    _configure_m3_for_eval(flag_model, device)
    eos_trim = _calibrate_colbert_eos_trim(flag_model, "calibrate colbert length check")
    _configure_m3_for_eval(flag_model, device)

    tok = flag_model.tokenizer
    pad_id = int(tok.pad_token_id)
    unused_ids = {
        int(x)
        for x in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id)
        if x is not None
    }

    per_lang: Dict[str, Any] = {}
    total_est_sec = float(model_load_sec)

    for lang in languages:
        lang_dir = raw_mldr_dir / f"mldr-v1.0-{lang}"
        corpus_rows = read_jsonl_gz(lang_dir / "corpus.jsonl.gz")
        n_corpus = len(corpus_rows)
        sample_docs = sample_quartile_corpus_docs(corpus_rows, n_docs=n_docs_per_lang)
        n_sample = len(sample_docs)

        sel_qids = set(dev_split_manifest["per_lang"][lang]["selection_qids"])
        dev_rows = [
            r for r in read_jsonl_gz(lang_dir / "dev.jsonl.gz") if str(r["query_id"]) in sel_qids
        ]
        if not dev_rows:
            raise ValueError(f"[{lang}] No selection dev queries matched")

        # 1. Tokenization timing on sample
        t_tok0 = time.perf_counter()
        sample_texts = [extract_passage_text(r) for r in sample_docs]
        doc_tokens = tok(
            sample_texts,
            truncation=True,
            max_length=doc_max_len,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
        query_texts = [str(r["query"]) for r in dev_rows]
        query_tokens = tok(
            query_texts,
            truncation=True,
            max_length=query_max_len,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
        if tmp_dir is not None:
            tmp_dir.mkdir(parents=True, exist_ok=True)
        tok_sample_sec = time.perf_counter() - t_tok0
        # Sort descending by length to match fast_eval_mldr dynamic batching
        order = sorted(range(n_sample), key=lambda i: len(doc_tokens[i]), reverse=True)
        doc_tokens_sorted = [doc_tokens[i] for i in order]

        # 2. Query encoding timing (scaled from selection queries to 200 full dev queries)
        t_q0 = time.perf_counter()
        q_colbert_gpu: List[Any] = [None] * len(query_tokens)
        q_dense_rows: List[Any] = [None] * len(query_tokens)
        q_sparse: List[Any] = [None] * len(query_tokens)

        def _on_q(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
            d_np = out["dense_vecs"].detach().float().cpu().numpy()
            sp_list = _extract_compact_sparse_from_outputs(
                out["sparse_vecs"], inp["input_ids"], inp["attention_mask"], unused_ids
            )
            col = out["colbert_vecs"].detach()
            for row_i, orig_idx in enumerate(b_idxs):
                q_dense_rows[orig_idx] = d_np[row_i]
                q_sparse[orig_idx] = sp_list[row_i]
                valid_len = max(0, len(query_tokens[orig_idx]) - 1 - eos_trim)
                q_colbert_gpu[orig_idx] = col[row_i, :valid_len].to(dtype=torch.float16, device=device).contiguous()

        _stream_pretokenized_batches(
            flag_model,
            query_tokens,
            pad_token_id=pad_id,
            max_tokens=min(max_tokens_per_batch, 8192),
            max_batch_size=min(max_batch_size, 16),
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=True,
            device=device,
            on_batch=_on_q,
        )
        if is_cuda:
            torch.cuda.synchronize()
        q_enc_sec = (time.perf_counter() - t_q0) * (200.0 / max(1, len(query_tokens)))
        q_dense = np.stack(q_dense_rows, axis=0).astype(np.float32)

        # 3. Pass 1: Dense + Sparse encode on sample + chunk write overhead
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_p1 = time.perf_counter()
        c_dense_buf = np.empty((n_sample, q_dense.shape[1]), dtype=np.float16)
        s_ids_buf: List[Any] = [None] * n_sample
        s_wts_buf: List[Any] = [None] * n_sample

        def _on_p1(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
            d_np = out["dense_vecs"].detach().cpu().numpy().astype(np.float16)
            sp_list = _extract_compact_sparse_from_outputs(
                out["sparse_vecs"], inp["input_ids"], inp["attention_mask"], unused_ids
            )
            for row_i, local_idx in enumerate(b_idxs):
                c_dense_buf[local_idx] = d_np[row_i]
                s_ids_buf[local_idx] = sp_list[row_i][0]
                s_wts_buf[local_idx] = sp_list[row_i][1]

        _stream_pretokenized_batches(
            flag_model,
            doc_tokens_sorted,
            pad_token_id=pad_id,
            max_tokens=max_tokens_per_batch,
            max_batch_size=max_batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
            device=device,
            on_batch=_on_p1,
        )
        if is_cuda:
            torch.cuda.synchronize()
        if tmp_dir is not None:
            torch.save({"dense": c_dense_buf, "s_ids": s_ids_buf, "s_wts": s_wts_buf}, tmp_dir / f"p1_{lang}.pt")
            (tmp_dir / f"p1_{lang}.pt").unlink(missing_ok=True)
        pass1_sec = time.perf_counter() - t_p1
        pass1_peak_vram_gib = torch.cuda.max_memory_reserved() / (1024**3) if is_cuda else 0.0

        # 4. Simulated CPU retrieval (Dense matmul + Sparse inverted index) scaled to N_corpus
        t_cpu0 = time.perf_counter()
        _ = np.matmul(q_dense, c_dense_buf.astype(np.float32).T)
        inv_idx: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for di in range(n_sample):
            for tid, wt in zip(s_ids_buf[di], s_wts_buf[di]):
                if float(wt) > 0.0:
                    inv_idx[int(tid)].append((di, int(math.ceil(100.0 * float(wt)))))
        for qi in range(len(q_sparse)):
            acc: Dict[int, float] = defaultdict(float)
            for tid, wt in zip(q_sparse[qi][0], q_sparse[qi][1]):
                if float(wt) <= 0.0:
                    continue
                q_w = int(math.ceil(100.0 * float(wt)))
                for di, d_w in inv_idx.get(int(tid), ()):
                    acc[di] += float(q_w * d_w)
        cpu_ret_sample_sec = time.perf_counter() - t_cpu0
        cpu_ret_est_sec = cpu_ret_sample_sec * (n_corpus / max(1, n_sample)) * (200.0 / max(1, len(query_tokens)))

        # 5. Pass 2: ColBERT encode and MaxSim rerank measured separately
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        colbert_enc_sec = 0.0
        maxsim_sec = 0.0
        n_pairs = 0
        k_q = min(maxsim_pairs_per_doc, len(q_colbert_gpu))

        def _on_p2(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
            nonlocal maxsim_sec, n_pairs
            if is_cuda:
                torch.cuda.synchronize()
            t_ms0 = time.perf_counter()
            col_vecs = out["colbert_vecs"]
            pair_scores: Dict[Tuple[int, int], float] = {}
            for row_i, local_idx in enumerate(b_idxs):
                valid_len = max(0, len(doc_tokens_sorted[local_idx]) - 1 - eos_trim)
                if valid_len == 0:
                    continue
                d_t = col_vecs[row_i, :valid_len].to(dtype=torch.float16, device=device)
                for qi in range(k_q):
                    q_t = q_colbert_gpu[qi]
                    if q_t.numel() > 0:
                        pair_scores[(qi, local_idx)] = float(
                            torch.matmul(q_t, d_t.T).max(dim=1).values.float().mean().item()
                        )
                    n_pairs += 1
                del d_t
            if is_cuda:
                torch.cuda.synchronize()
            maxsim_sec += time.perf_counter() - t_ms0

        t_p2_total = time.perf_counter()
        _stream_pretokenized_batches(
            flag_model,
            doc_tokens_sorted,
            pad_token_id=pad_id,
            max_tokens=max_tokens_per_batch,
            max_batch_size=max_batch_size,
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True,
            device=device,
            on_batch=_on_p2,
        )
        if is_cuda:
            torch.cuda.synchronize()
        p2_total_sec = time.perf_counter() - t_p2_total
        colbert_enc_sec = max(0.0, p2_total_sec - maxsim_sec)
        if tmp_dir is not None:
            t_wr0 = time.perf_counter()
            torch.save({"pairs": n_pairs}, tmp_dir / f"p2_{lang}.pt")
            (tmp_dir / f"p2_{lang}.pt").unlink(missing_ok=True)
            maxsim_sec += time.perf_counter() - t_wr0
        pass2_peak_vram_gib = torch.cuda.max_memory_reserved() / (1024**3) if is_cuda else 0.0

        pass1_per_doc = pass1_sec / max(1, n_sample)
        colbert_per_doc = colbert_enc_sec / max(1, n_sample)
        maxsim_per_pair = maxsim_sec / max(1, n_pairs)
        tok_est_sec = tok_sample_sec * (n_corpus / max(1, n_sample))
        overhead_sec = q_enc_sec + cpu_ret_est_sec + tok_est_sec

        # L4_600.md § Pilot item 5: N * pass1/doc + N * colbert_enc/doc + 40_000 * maxsim/pair + overhead
        est_lang_sec = (
            n_corpus * pass1_per_doc
            + n_corpus * colbert_per_doc
            + 40000.0 * maxsim_per_pair
            + overhead_sec
        )
        total_est_sec += est_lang_sec

        per_lang[lang] = {
            "n_corpus": n_corpus,
            "n_sample_docs": n_sample,
            "n_selection_queries": len(query_tokens),
            "n_maxsim_pairs_measured": n_pairs,
            "pass1_sec": pass1_sec,
            "pass1_sec_per_doc": pass1_per_doc,
            "colbert_enc_sec": colbert_enc_sec,
            "colbert_enc_sec_per_doc": colbert_per_doc,
            "maxsim_sec": maxsim_sec,
            "maxsim_sec_per_pair": maxsim_per_pair,
            "tok_est_sec": tok_est_sec,
            "q_encode_est_sec": q_enc_sec,
            "cpu_retrieval_est_sec": cpu_ret_est_sec,
            "est_lang_total_sec": est_lang_sec,
            "pass1_peak_vram_gib": pass1_peak_vram_gib,
            "pass2_peak_vram_gib": pass2_peak_vram_gib,
        }
        del q_colbert_gpu, c_dense_buf, s_ids_buf, s_wts_buf, corpus_rows, dev_rows
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    return {
        "doc_max_len": int(doc_max_len),
        "model_load_sec": float(model_load_sec),
        "est_total_hours": total_est_sec / 3600.0,
        "per_lang": per_lang,
    }


def verify_eval_artifacts_completeness(
    eval_dir: Path,
    qrels_by_lang: Mapping[str, Mapping[str, Mapping[str, int]]],
    expected_qids_by_lang: Mapping[str, Sequence[str]],
    expected_dense_top_k_by_lang: Optional[Mapping[str, int]] = None,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Verify 200 query IDs/lang, qrels match, no duplicates, top-200 Dense, and recomputed macro == summary."""
    summary_path = eval_dir / "eval_summary.json"
    pq_path = eval_dir / "per_query_scores.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing eval_summary.json in {eval_dir}")
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing per_query_scores.json in {eval_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    per_query = json.loads(pq_path.read_text(encoding="utf-8"))

    recomputed_per_lang: Dict[str, Dict[str, Dict[str, float]]] = {}
    for lang in languages:
        exp_qids = [str(q) for q in expected_qids_by_lang[lang]]
        if len(exp_qids) != len(set(exp_qids)):
            raise ValueError(f"[{lang}] Duplicate IDs in expected_qids")
        exp_set = set(exp_qids)
        if set(qrels_by_lang[lang].keys()) != exp_set:
            raise ValueError(f"[{lang}] qrels query IDs do not match expected IDs")

        raw_path = eval_dir / "raw_candidates" / f"{lang}.json"
        dense_run_path = eval_dir / "runs" / lang / "dense.json"
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing raw candidates file: {raw_path}")
        if not dense_run_path.is_file():
            raise FileNotFoundError(f"Missing dense run file: {dense_run_path}")

        raw_cand = json.loads(raw_path.read_text(encoding="utf-8"))
        dense_run = json.loads(dense_run_path.read_text(encoding="utf-8"))
        if set(raw_cand.keys()) != exp_set:
            raise ValueError(f"[{lang}] raw_candidates query IDs mismatch ({len(raw_cand)} != {len(exp_set)})")
        if set(dense_run.keys()) != exp_set:
            raise ValueError(f"[{lang}] dense_run query IDs mismatch ({len(dense_run)} != {len(exp_set)})")

        req_k = int(expected_dense_top_k_by_lang[lang]) if expected_dense_top_k_by_lang else 200
        for qid in exp_qids:
            cand_docs = raw_cand[qid]["docids"]
            if len(cand_docs) != req_k or len(set(cand_docs)) != req_k:
                raise ValueError(
                    f"[{lang}] Query {qid} top-k Dense candidates invalid: len={len(cand_docs)}, expected={req_k}"
                )
            if len(dense_run[qid]) < req_k:
                raise ValueError(
                    f"[{lang}] Query {qid} dense.json has {len(dense_run[qid])} < {req_k} docs"
                )

        recomputed_per_lang[lang] = {}
        for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
            ndcg_map = per_query[lang][method]["ndcg@10"]
            rec_map = per_query[lang][method]["recall@200"]
            if set(ndcg_map.keys()) != exp_set or set(rec_map.keys()) != exp_set:
                raise ValueError(f"[{lang}/{method}] per_query_scores IDs mismatch")
            re_ndcg = 100.0 * sum(float(ndcg_map[q]) for q in exp_qids) / len(exp_qids)
            re_rec = 100.0 * sum(float(rec_map[q]) for q in exp_qids) / len(exp_qids)
            rep_ndcg = float(summary["per_lang"][lang][method]["ndcg@10_x100"])
            rep_rec = float(summary["per_lang"][lang][method]["recall@200_x100"])
            if abs(re_ndcg - rep_ndcg) > 1e-5 or abs(re_rec - rep_rec) > 1e-5:
                raise ValueError(
                    f"[{lang}/{method}] Summary mismatch: recomputed=({re_ndcg}, {re_rec}) vs saved=({rep_ndcg}, {rep_rec})"
                )
            recomputed_per_lang[lang][method] = {"ndcg@10_x100": re_ndcg, "recall@200_x100": re_rec}

    for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
        re_macro = sum(recomputed_per_lang[lang][method]["ndcg@10_x100"] for lang in languages) / len(languages)
        rep_macro = float(summary["macro"][method]["ndcg@10_x100"])
        if abs(re_macro - rep_macro) > 1e-5:
            raise ValueError(f"[{method}] Macro mismatch: recomputed={re_macro} vs saved={rep_macro}")

    return {"verified": True, "macro": summary["macro"], "per_lang": recomputed_per_lang}


def _hybrid_verdict(ci_low: float, ci_high: float) -> str:
    if ci_low > 0.0:
        return "supports_improvement"
    if ci_high <= 0.0:
        return "does_not_support"
    return "inconclusive"


def _compute_subset_rows(
    subset_name: str,
    pq_a: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    pq_b: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    qids_by_lang: Mapping[str, Sequence[str]],
    languages: Sequence[str],
    n_resamples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    specs = [
        ("hybrid_all", "ndcg@10"),
        ("dense", "ndcg@10"),
        ("sparse", "ndcg@10"),
        ("colbert", "ndcg@10"),
        ("dense_sparse", "ndcg@10"),
        ("dense", "recall@200"),
    ]
    for method, metric in specs:
        scores_a = {
            lang: {qid: float(pq_a[lang][method][metric][qid]) for qid in qids_by_lang[lang]}
            for lang in languages
        }
        scores_b = {
            lang: {qid: float(pq_b[lang][method][metric][qid]) for qid in qids_by_lang[lang]}
            for lang in languages
        }
        lang_means_a: Dict[str, float] = {}
        lang_means_b: Dict[str, float] = {}
        for lang in languages:
            qids = list(qids_by_lang[lang])
            mean_a = 100.0 * sum(scores_a[lang][q] for q in qids) / len(qids)
            mean_b = 100.0 * sum(scores_b[lang][q] for q in qids) / len(qids)
            lang_means_a[lang] = mean_a
            lang_means_b[lang] = mean_b
            boot_lang = paired_stratified_bootstrap(
                scores_a,
                scores_b,
                n_resamples=n_resamples,
                seed=seed,
                languages=(lang,),
                scale_100=True,
            )
            rows.append(
                {
                    "subset": subset_name,
                    "method": method,
                    "metric": f"{metric}_x100",
                    "scope": lang,
                    "num_queries": len(qids),
                    "branch_a": mean_a,
                    "branch_b50": mean_b,
                    "delta_b_minus_a": float(boot_lang["observed_macro_delta"]),
                    "ci95_low": float(boot_lang["ci95_low"]),
                    "ci95_high": float(boot_lang["ci95_high"]),
                    "verdict": _hybrid_verdict(float(boot_lang["ci95_low"]), float(boot_lang["ci95_high"]))
                    if (method == "hybrid_all" and metric == "ndcg@10")
                    else "secondary",
                }
            )

        boot_macro = paired_stratified_bootstrap(
            scores_a,
            scores_b,
            n_resamples=n_resamples,
            seed=seed,
            languages=languages,
            scale_100=True,
        )
        macro_a = sum(lang_means_a.values()) / len(languages)
        macro_b = sum(lang_means_b.values()) / len(languages)
        rows.append(
            {
                "subset": subset_name,
                "method": method,
                "metric": f"{metric}_x100",
                "scope": "macro",
                "num_queries": sum(len(qids_by_lang[lang]) for lang in languages),
                "branch_a": macro_a,
                "branch_b50": macro_b,
                "delta_b_minus_a": float(boot_macro["observed_macro_delta"]),
                "ci95_low": float(boot_macro["ci95_low"]),
                "ci95_high": float(boot_macro["ci95_high"]),
                "verdict": _hybrid_verdict(float(boot_macro["ci95_low"]), float(boot_macro["ci95_high"]))
                if (method == "hybrid_all" and metric == "ndcg@10")
                else "secondary",
            }
        )
    return rows


def build_l4_comparison_report(
    pq_a: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    pq_b: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    dev_split_manifest: Mapping[str, Any],
    doc_max_len: int,
    languages: Sequence[str] = LANGUAGES,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap comparison for both 300 test-half (primary) and 600 all-dev (descriptive)."""
    test_qids = {lang: list(dev_split_manifest["per_lang"][lang]["test_qids"]) for lang in languages}
    all_qids = {
        lang: list(dev_split_manifest["per_lang"][lang]["selection_qids"])
        + list(dev_split_manifest["per_lang"][lang]["test_qids"])
        for lang in languages
    }
    rows_300 = _compute_subset_rows("dev_test_300", pq_a, pq_b, test_qids, languages, n_resamples, seed)
    rows_600 = _compute_subset_rows("dev_all_600", pq_a, pq_b, all_qids, languages, n_resamples, seed)

    primary_row = next(
        r for r in rows_300 if r["method"] == "hybrid_all" and r["metric"] == "ndcg@10_x100" and r["scope"] == "macro"
    )
    return {
        "protocol": "MLDR dev (0.15 D + 0.50 S_raw + 0.35 M on top-200 Dense)",
        "doc_max_len": int(doc_max_len),
        "hybrid_weights": list(HYBRID_WEIGHTS_MLDR),
        "dev_split_sha256": dev_split_manifest["split_sha256"],
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "primary_hybrid_all_300": primary_row,
        "rows_300_test": rows_300,
        "rows_600_all": rows_600,
    }


def format_l4_csv_tables(report: Mapping[str, Any]) -> Tuple[str, str]:
    """Format `rows_300_test` and `rows_600_all` into CSV strings."""
    fields = [
        "subset",
        "method",
        "metric",
        "scope",
        "num_queries",
        "branch_a",
        "branch_b50",
        "delta_b_minus_a",
        "ci95_low",
        "ci95_high",
        "verdict",
    ]

    def _dump(rows: Sequence[Mapping[str, Any]]) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})
        return buf.getvalue()

    return _dump(report["rows_300_test"]), _dump(report["rows_600_all"])


def format_l4_markdown_report(
    report: Mapping[str, Any],
    run_meta: Mapping[str, Any],
    pilot_summary: Mapping[str, Any],
    train_telemetry: Mapping[str, Any],
) -> str:
    """Render a complete Markdown report with tables, CI 95%, and resource/time logs."""
    doc_len = int(report["doc_max_len"])
    pri = report["primary_hybrid_all_300"]

    def _md_table(rows: Sequence[Mapping[str, Any]]) -> List[str]:
        lines = [
            "| Method | Metric | Scope | Queries | A | B50 | Δ (B50 - A) | 95% CI | Verdict |",
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['method']} | {r['metric']} | {r['scope']} | {r['num_queries']} "
                f"| {r['branch_a']:.2f} | {r['branch_b50']:.2f} | {r['delta_b_minus_a']:+.2f} "
                f"| [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['verdict']} |"
            )
        return lines

    lines = [
        f"# L4 MLDR Dev Report (doc_max_len={doc_len}, U={run_meta.get('total_updates')})",
        "",
        f"- **Run ID**: `{run_meta.get('run_id')}`",
        f"- **Manifest SHA-256**: `{run_meta.get('manifest_sha256')}`",
        f"- **Dev Split SHA-256**: `{report['dev_split_sha256']}`",
        f"- **Doc Max Len (locked before train)**: `{doc_len}`",
        f"- **Primary Result (300 test-half, Hybrid All macro nDCG@10 × 100)**: "
        f"A = `{pri['branch_a']:.2f}`, B50 = `{pri['branch_b50']:.2f}`, "
        f"Δ = `{pri['delta_b_minus_a']:+.2f}`, 95% CI = `[{pri['ci95_low']:+.2f}, {pri['ci95_high']:+.2f}]`, "
        f"verdict = `{pri['verdict']}`",
        "",
        f"## Primary Comparison: 300 Dev Test-Half Queries (doc_max_len={doc_len})",
        "",
        *_md_table(report["rows_300_test"]),
        "",
        f"## Descriptive Comparison: All 600 Dev Queries (doc_max_len={doc_len})",
        "",
        *_md_table(report["rows_600_all"]),
        "",
        "## Training & Pilot Telemetry",
        "",
        "```json",
        json.dumps(
            {
                "run_meta": run_meta,
                "pilot_summary": pilot_summary,
                "train_telemetry": train_telemetry,
            },
            indent=2,
            ensure_ascii=False,
        ),
        "```",
        "",
    ]
    return "\n".join(lines)
