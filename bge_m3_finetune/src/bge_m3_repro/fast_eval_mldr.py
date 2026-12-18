"""Fast, pre-tokenized, low-RAM, chunk-resumable MLDR evaluator optimized for Tesla T4."""

from __future__ import annotations

import collections
import contextlib
import gc
import hashlib
import inspect
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import LANGUAGES, REFERENCE_MODEL_ID, REFERENCE_REVISION
from .data_prep import extract_passage_text, read_jsonl_gz, read_qrels
from .eval_mldr import _find_qrels, _load_m3_eval_model
from .metrics import (
    evaluate_run_per_query,
    fuse_dense_and_sparse,
    fuse_hybrid_all,
    quantize_sparse_weight,
)
from .train_m3 import _copy_dir_resilient, _copy_file_resilient, _trim_host_memory


def iter_token_budget_batches(
    lengths: Sequence[int],
    max_tokens: int,
    max_batch_size: int,
) -> List[List[int]]:
    """Group sorted sequence positions `0..N-1` into batches under a token budget."""
    if max_tokens <= 0 or max_batch_size <= 0:
        raise ValueError("max_tokens and max_batch_size must be positive")
    batches: List[List[int]] = []
    cur_batch: List[int] = []
    cur_max_len = 0
    for idx, seq_len in enumerate(lengths):
        next_max = max(cur_max_len, int(seq_len))
        next_cost = (len(cur_batch) + 1) * next_max
        if cur_batch and (len(cur_batch) >= max_batch_size or next_cost > max_tokens):
            batches.append(cur_batch)
            cur_batch = [idx]
            cur_max_len = int(seq_len)
        else:
            cur_batch.append(idx)
            cur_max_len = next_max
    if cur_batch:
        batches.append(cur_batch)
    return batches


def collate_pretokenized_batch(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pad pre-tokenized input_id sequences into `input_ids` and `attention_mask` tensors."""
    import torch

    max_len = max(len(s) for s in sequences)
    bs = len(sequences)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    for row, seq in enumerate(sequences):
        n = len(seq)
        input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, :n] = 1
    if device is not None:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _hash_query_ids(qids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(str(q) for q in qids).encode("utf-8")).hexdigest()


def compute_eval_cache_fingerprint(
    model_identifier: str,
    split: str,
    query_ids_sha256: str,
    doc_max_len: int,
    query_max_len: int,
    colbert_eos_trim: int,
    max_tokens_per_batch: int,
    max_batch_size: int,
) -> str:
    """Compute a deterministic cache key isolating split, checkpoint, query IDs, and eval params."""
    payload = {
        "model_identifier": model_identifier,
        "split": split,
        "query_ids_sha256": query_ids_sha256,
        "doc_max_len": int(doc_max_len),
        "query_max_len": int(query_max_len),
        "colbert_eos_trim": int(colbert_eos_trim),
        "max_tokens_per_batch": int(max_tokens_per_batch),
        "max_batch_size": int(max_batch_size),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_checkpoint_identifier(model_path: str, revision: Optional[str] = None) -> str:
    """Return stable hash/identifier for a local checkpoint directory or HF model+revision."""
    p = Path(model_path)
    if p.is_dir():
        checksum_file = p / "checksums.json"
        if checksum_file.is_file():
            return "ckpt:" + hashlib.sha256(checksum_file.read_bytes()).hexdigest()
        trainer_file = p / "trainer_state.json"
        if trainer_file.is_file():
            return "trainer:" + hashlib.sha256(trainer_file.read_bytes()).hexdigest()
    return f"hf:{model_path}@{revision or 'default'}"


def prepare_tokenized_mldr(
    mldr_dir: Path,
    output_dir: Path,
    tokenizer: Any,
    drive_tokenized_dir: Optional[Path] = None,
    query_max_len: int = 512,
    doc_max_len: int = 8192,
    languages: Sequence[str] = LANGUAGES,
    split: str = "test",
    reuse_corpus_from_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Pre-tokenize MLDR corpus & split queries once per language and persist to Drive."""
    import torch

    if split not in {"dev", "test"}:
        raise ValueError(f"Unsupported split {split!r}; expected 'dev' or 'test'")

    output_dir.mkdir(parents=True, exist_ok=True)
    if drive_tokenized_dir is not None:
        drive_tokenized_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    for lang in languages:
        fname = f"{lang}_tokenized.pt" if split == "test" else f"{lang}_{split}_tokenized.pt"
        local_file = output_dir / fname
        drive_file = drive_tokenized_dir / fname if drive_tokenized_dir else None

        if not local_file.is_file() and drive_file is not None and drive_file.is_file():
            print(f"[tok] Restoring pre-tokenized {lang} ({split}) from {drive_file}...", flush=True)
            _copy_file_resilient(drive_file, local_file)

        if local_file.is_file():
            meta_check = torch.load(local_file, map_location="cpu", weights_only=False)
            cached_split = str(meta_check.get("split", "test"))
            cached_doc_len = int(meta_check["doc_max_len"])
            cached_q_len = int(meta_check["query_max_len"])
            del meta_check
            _trim_host_memory()
            if cached_split != split:
                raise ValueError(
                    f"Tokenized cache split mismatch at {local_file}: {cached_split!r} != {split!r}"
                )
            if cached_doc_len != doc_max_len or cached_q_len != query_max_len:
                raise ValueError(
                    f"Tokenized cache length mismatch at {local_file}: "
                    f"({cached_doc_len}, {cached_q_len}) != ({doc_max_len}, {query_max_len})"
                )
            paths[lang] = local_file
            print(f"[tok] Using cached pre-tokenized {lang} ({split}): {local_file}", flush=True)
            continue

        t0 = time.perf_counter()
        lang_dir = mldr_dir / f"mldr-v1.0-{lang}"
        corpus_rows = read_jsonl_gz(lang_dir / "corpus.jsonl.gz")
        eval_rows = read_jsonl_gz(lang_dir / f"{split}.jsonl.gz")
        qrels = read_qrels(_find_qrels(mldr_dir, lang, split))

        reused_corpus = False
        docids_sorted: List[str] = []
        doc_tokens_sorted: List[List[int]] = []
        doc_lens_sorted: List[int] = []
        if reuse_corpus_from_dir is not None:
            cand_corpus_pt = reuse_corpus_from_dir / f"{lang}_tokenized.pt"
            if cand_corpus_pt.is_file():
                prior = torch.load(cand_corpus_pt, map_location="cpu", weights_only=False)
                if (
                    int(prior.get("doc_max_len", -1)) == doc_max_len
                    and len(prior.get("docids", ())) == len(corpus_rows)
                    and set(prior["docids"]) == {str(r["docid"]) for r in corpus_rows}
                ):
                    docids_sorted = list(prior["docids"])
                    doc_tokens_sorted = list(prior["doc_tokens"])
                    doc_lens_sorted = list(prior["doc_lens"])
                    reused_corpus = True
                del prior
                _trim_host_memory()

        if not reused_corpus:
            raw_doc_ids = [str(r["docid"]) for r in corpus_rows]
            raw_doc_texts = [extract_passage_text(r) for r in corpus_rows]
            doc_tokens: List[List[int]] = []
            for start in range(0, len(raw_doc_texts), 512):
                enc = tokenizer(
                    raw_doc_texts[start : start + 512],
                    truncation=True,
                    max_length=doc_max_len,
                    add_special_tokens=True,
                    padding=False,
                )["input_ids"]
                doc_tokens.extend(enc)

            # Sort corpus descending by token length for tightest dynamic padding & early OOM guard
            order = sorted(range(len(raw_doc_ids)), key=lambda i: len(doc_tokens[i]), reverse=True)
            docids_sorted = [raw_doc_ids[i] for i in order]
            doc_tokens_sorted = [doc_tokens[i] for i in order]
            doc_lens_sorted = [len(t) for t in doc_tokens_sorted]
            del raw_doc_ids, raw_doc_texts, doc_tokens, order

        del corpus_rows
        eval_qids = [str(r["query_id"]) for r in eval_rows]
        eval_qtexts = [str(r["query"]) for r in eval_rows]
        del eval_rows
        query_tokens = tokenizer(
            eval_qtexts,
            truncation=True,
            max_length=query_max_len,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
        del eval_qtexts

        payload = {
            "lang": lang,
            "split": split,
            "doc_max_len": doc_max_len,
            "query_max_len": query_max_len,
            "query_ids_sha256": _hash_query_ids(eval_qids),
            "docids": docids_sorted,
            "doc_tokens": doc_tokens_sorted,
            "doc_lens": doc_lens_sorted,
            "eval_qids": eval_qids,
            "query_tokens": query_tokens,
            "qrels": qrels,
        }
        torch.save(payload, local_file)
        n_docs_tok = len(docids_sorted)
        n_q_tok = len(eval_qids)
        del payload, docids_sorted, doc_tokens_sorted, doc_lens_sorted, eval_qids, query_tokens, qrels
        _trim_host_memory()
        if drive_file is not None:
            _copy_file_resilient(local_file, drive_file)
        print(
            f"[tok] Tokenized {lang}/{split} ({n_docs_tok} docs, {n_q_tok} queries, "
            f"reused_corpus={reused_corpus}) in {time.perf_counter() - t0:.1f}s -> {local_file}",
            flush=True,
        )
        paths[lang] = local_file
    return paths


def _calibrate_colbert_eos_trim(flag_model: Any, sample_text: str) -> int:
    """Measure whether BGEM3FlagModel drops the trailing EOS token in colbert_vecs."""
    tok_ids = flag_model.tokenizer(sample_text, truncation=True, max_length=128)["input_ids"]
    enc_out = flag_model.encode(
        [sample_text],
        batch_size=1,
        max_length=128,
        return_dense=False,
        return_sparse=False,
        return_colbert_vecs=True,
    )
    actual_len = int(enc_out["colbert_vecs"][0].shape[0])
    # outputs["colbert_vecs"] drops CLS (index 0), so remaining non-pad length is len(tok_ids) - 1
    trim = max(0, (len(tok_ids) - 1) - actual_len)
    return trim


def _extract_compact_sparse_from_outputs(
    sparse_vecs: Any,
    input_ids: Any,
    attention_mask: Any,
    unused_ids_set: set[int],
) -> List[Tuple[Any, Any]]:
    """Convert GPU sparse model output into compact per-doc `(int32 token_ids, float16 weights)`."""
    import numpy as np
    import torch

    bs = input_ids.size(0)
    seq_len = input_ids.size(1)

    if sparse_vecs.dim() == 3 and sparse_vecs.size(-1) == 1:
        sparse_vecs = sparse_vecs.squeeze(-1)

    if sparse_vecs.dim() == 2 and sparse_vecs.size(1) == seq_len:
        # Token-aligned weights [B, L]: scatter-max per unique valid token ID
        ids_cpu = input_ids.detach().cpu().numpy()
        mask_cpu = attention_mask.detach().cpu().numpy()
        wts_cpu = sparse_vecs.detach().float().cpu().numpy()
        results: List[Tuple[Any, Any]] = []
        for b in range(bs):
            row_ids = ids_cpu[b]
            row_mask = mask_cpu[b]
            row_wts = wts_cpu[b]
            best: Dict[int, float] = {}
            for j in range(seq_len):
                if row_mask[j] == 0:
                    continue
                tid = int(row_ids[j])
                if tid in unused_ids_set:
                    continue
                w = float(row_wts[j])
                if w > 0.0:
                    prev = best.get(tid)
                    if prev is None or w > prev:
                        best[tid] = w
            if best:
                t_arr = np.fromiter(best.keys(), dtype=np.int32)
                w_arr = np.fromiter(best.values(), dtype=np.float16)
            else:
                t_arr = np.empty((0,), dtype=np.int32)
                w_arr = np.empty((0,), dtype=np.float16)
            results.append((t_arr, w_arr))
        return results

    # Fallback if model returned full-vocab [B, V]
    results = []
    for b in range(bs):
        row = sparse_vecs[b]
        nz = torch.nonzero(row > 0, as_tuple=False).squeeze(-1)
        if unused_ids_set:
            keep = [int(t) for t in nz.tolist() if int(t) not in unused_ids_set]
            if keep:
                idx_t = torch.tensor(keep, device=row.device, dtype=torch.long)
                t_arr = idx_t.cpu().numpy().astype(np.int32)
                w_arr = row[idx_t].detach().cpu().numpy().astype(np.float16)
            else:
                t_arr = np.empty((0,), dtype=np.int32)
                w_arr = np.empty((0,), dtype=np.float16)
        else:
            t_arr = nz.cpu().numpy().astype(np.int32)
            w_arr = row[nz].detach().cpu().numpy().astype(np.float16)
        results.append((t_arr, w_arr))
    return results


def _read_matching_passages(jsonl_gz_path: Path, target_ids: set[str]) -> Dict[str, str]:
    """Stream `corpus.jsonl.gz` and retain only requested docids to save RAM."""
    out: Dict[str, str] = {}
    if not target_ids:
        return out
    for row in read_jsonl_gz(jsonl_gz_path):
        did = str(row["docid"])
        if did in target_ids:
            out[did] = extract_passage_text(row)
            if len(out) == len(target_ids):
                break
    return out


def _read_matching_queries(jsonl_gz_path: Path, target_ids: set[str]) -> Dict[str, str]:
    """Stream `test.jsonl.gz` and retain only requested query_ids to save RAM."""
    out: Dict[str, str] = {}
    if not target_ids:
        return out
    for row in read_jsonl_gz(jsonl_gz_path):
        qid = str(row["query_id"])
        if qid in target_ids:
            out[qid] = str(row["query"])
            if len(out) == len(target_ids):
                break
    return out


def _configure_m3_for_eval(flag_model: Any, device: Any) -> Tuple[str, str]:
    """Move model to device, enable FP16 on CUDA, and prefer SDPA attention if available."""
    import torch

    flag_model.model.to(device)
    flag_model.model.eval()
    if getattr(device, "type", "") == "cuda" and hasattr(flag_model.model, "half"):
        flag_model.model.half()

    backbone = getattr(flag_model.model, "model", None)
    if backbone is not None and hasattr(backbone, "set_attn_implementation"):
        try:
            backbone.set_attn_implementation("sdpa")
        except Exception:
            pass

    attn_impl = str(getattr(getattr(backbone, "config", None), "_attn_implementation", "unknown"))
    dtype_str = "unknown"
    try:
        dtype_str = str(next(flag_model.model.parameters()).dtype)
    except StopIteration:
        pass
    return attn_impl, dtype_str


def _forward_one_batch(
    flag_model: Any,
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
    return_dense: bool,
    return_sparse: bool,
    return_colbert_vecs: bool,
    device: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one inference forward pass in FP16 autocast (when on CUDA) under inference_mode."""
    import torch

    is_cuda = getattr(device, "type", "") == "cuda"
    if is_cuda:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
            else torch.cuda.amp.autocast(dtype=torch.float16)
        )
    else:
        amp_ctx = contextlib.nullcontext()

    inp = collate_pretokenized_batch(sequences, pad_token_id=pad_token_id, device=device)
    with torch.inference_mode(), amp_ctx:
        out = flag_model.model(
            inp,
            return_dense=return_dense,
            return_sparse=return_sparse,
            return_colbert_vecs=return_colbert_vecs,
        )
    return inp, out


def _stream_pretokenized_batches(
    flag_model: Any,
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
    max_tokens: int,
    max_batch_size: int,
    return_dense: bool,
    return_sparse: bool,
    return_colbert_vecs: bool,
    device: Any,
    on_batch: Callable[[Sequence[int], Dict[str, Any], Dict[str, Any]], None],
) -> Tuple[int, int]:
    """Stream batches over GPU without retaining previous batch outputs in VRAM.

    On CUDA OOM for a multi-sequence batch, splits ONLY the failing batch in half and
    persists a tighter `cur_tokens` cap so already-processed batches are never discarded.
    """
    import torch

    if not sequences:
        return max_tokens, max_batch_size

    cur_tokens = max_tokens
    cur_bs = max_batch_size
    lengths = [len(s) for s in sequences]
    pending = collections.deque(
        iter_token_budget_batches(lengths, max_tokens=cur_tokens, max_batch_size=cur_bs)
    )
    is_cuda = getattr(device, "type", "") == "cuda"

    while pending:
        b_idxs = pending.popleft()
        batch_seqs = [sequences[i] for i in b_idxs]
        inp = None
        out = None
        try:
            inp, out = _forward_one_batch(
                flag_model=flag_model,
                sequences=batch_seqs,
                pad_token_id=pad_token_id,
                return_dense=return_dense,
                return_sparse=return_sparse,
                return_colbert_vecs=return_colbert_vecs,
                device=device,
            )
            on_batch(b_idxs, inp, out)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                del inp, out
                inp = None
                out = None
                gc.collect()
                if is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(b_idxs) > 1:
                    mid = len(b_idxs) // 2
                    pending.appendleft(b_idxs[mid:])
                    pending.appendleft(b_idxs[:mid])
                    batch_max_len = max(len(sequences[i]) for i in b_idxs)
                    cur_tokens = max(batch_max_len, min(cur_tokens, mid * batch_max_len))
                    cur_bs = max(1, min(cur_bs, mid if batch_max_len >= cur_tokens else cur_bs))
                    print(
                        f"[fast-eval] CUDA OOM on batch(bs={len(b_idxs)}, max_len={batch_max_len}); "
                        f"retrying split bs={mid}/{len(b_idxs)-mid}, sticky max_tokens={cur_tokens}",
                        flush=True,
                    )
                    continue
                seq_len = len(batch_seqs[0])
                vram_msg = ""
                if is_cuda and torch.cuda.is_available():
                    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    vram_msg = f" (alloc={alloc_gb:.2f} GiB, peak={peak_gb:.2f} GiB)"
                raise RuntimeError(
                    f"CUDA OOM even at bs=1 for seq_len={seq_len}{vram_msg}"
                ) from exc
            raise
        finally:
            del inp, out

    return cur_tokens, cur_bs


def _sparse_dot_compact(q_ids, q_wts, d_ids, d_wts) -> float:
    """Exact raw float dot product between two compact sparse representations."""
    if len(q_ids) == 0 or len(d_ids) == 0:
        return 0.0
    if len(q_ids) > len(d_ids):
        q_ids, d_ids = d_ids, q_ids
        q_wts, d_wts = d_wts, q_wts
    d_map = {int(tid): float(w) for tid, w in zip(d_ids, d_wts)}
    return float(sum(float(w) * d_map[int(tid)] for tid, w in zip(q_ids, q_wts) if int(tid) in d_map))


def verify_fast_eval_parity(
    flag_model: Any,
    tokenized_path: Path,
    raw_mldr_dir: Path,
    colbert_eos_trim: int,
    num_samples: int = 3,
) -> float:
    """Verify fast pre-tokenized forward matches `flag_model.compute_score` at bs=1."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _configure_m3_for_eval(flag_model, device)
    tok = flag_model.tokenizer
    pad_id = int(tok.pad_token_id)
    unused_ids = {
        int(x)
        for x in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id)
        if x is not None
    }

    data = torch.load(tokenized_path, map_location="cpu", weights_only=False)
    lang = str(data["lang"])
    split = str(data.get("split", "test"))
    docids = data["docids"]
    doc_tokens = data["doc_tokens"]
    qids = data["eval_qids"]
    query_tokens = data["query_tokens"]

    # Pick up to `num_samples` pairs including the longest corpus doc (index 0)
    sample_doc_idxs = [0, min(len(docids) // 2, len(docids) - 1), len(docids) - 1][:num_samples]
    lang_dir = raw_mldr_dir / f"mldr-v1.0-{lang}"
    raw_corpus_map = _read_matching_passages(
        lang_dir / "corpus.jsonl.gz", {docids[di] for di in sample_doc_idxs}
    )
    raw_eval_map = _read_matching_queries(
        lang_dir / f"{split}.jsonl.gz", {qids[i] for i in range(len(sample_doc_idxs))}
    )
    pairs = [(raw_eval_map[qids[i]], raw_corpus_map[docids[di]]) for i, di in enumerate(sample_doc_idxs)]

    ours: List[Tuple[float, float, float]] = []
    for i, di in enumerate(sample_doc_idxs):
        q_seq = query_tokens[i]
        d_seq = doc_tokens[di]
        q_inp, q_out = _forward_one_batch(
            flag_model, [q_seq], pad_id, True, True, True, device
        )
        q_dense_v = q_out["dense_vecs"][0].detach().float().cpu()
        q_sp_v = _extract_compact_sparse_from_outputs(
            q_out["sparse_vecs"], q_inp["input_ids"], q_inp["attention_mask"], unused_ids
        )[0]
        ql = max(0, len(q_seq) - 1 - colbert_eos_trim)
        q_col_t = q_out["colbert_vecs"][0, :ql].detach().to(dtype=torch.float16, device=device).contiguous()
        del q_inp, q_out

        d_inp, d_out = _forward_one_batch(
            flag_model, [d_seq], pad_id, True, True, True, device
        )
        d_dense_v = d_out["dense_vecs"][0].detach().float().cpu()
        d_sp_v = _extract_compact_sparse_from_outputs(
            d_out["sparse_vecs"], d_inp["input_ids"], d_inp["attention_mask"], unused_ids
        )[0]
        dl = max(0, len(d_seq) - 1 - colbert_eos_trim)
        d_col_t = d_out["colbert_vecs"][0, :dl].detach().to(dtype=torch.float16, device=device)

        d_sc = float(torch.dot(q_dense_v, d_dense_v).item())
        s_sc = _sparse_dot_compact(q_sp_v[0], q_sp_v[1], d_sp_v[0], d_sp_v[1])
        c_sc = (
            float(torch.matmul(q_col_t, d_col_t.T).max(dim=1).values.float().mean().item())
            if ql and dl
            else 0.0
        )
        ours.append((d_sc, s_sc, c_sc))
        del d_inp, d_out, q_col_t, d_col_t

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cs_kwargs = {"max_query_length": int(data["query_max_len"]), "max_passage_length": int(data["doc_max_len"])}
    if "batch_size" in inspect.signature(flag_model.compute_score).parameters:
        cs_kwargs["batch_size"] = 1
    refs = flag_model.compute_score(pairs, **cs_kwargs)
    max_diff = 0.0
    for idx, (d_sc, s_sc, c_sc) in enumerate(ours):
        diff = max(
            abs(d_sc - float(refs["dense"][idx])),
            abs(s_sc - float(refs["sparse"][idx])),
            abs(c_sc - float(refs["colbert"][idx])),
        )
        max_diff = max(max_diff, diff)
        if diff > 0.05:
            raise AssertionError(
                f"Upfront parity gate failed at sample {idx}: ours={(d_sc, s_sc, c_sc)} "
                f"vs ref={(refs['dense'][idx], refs['sparse'][idx], refs['colbert'][idx])}"
            )
    return max_diff


def evaluate_language_fast(
    flag_model: Any,
    tokenized_path: Path,
    raw_mldr_dir: Path,
    ckpt_dir: Path,
    drive_ckpt_dir: Optional[Path] = None,
    colbert_eos_trim: int = 1,
    max_tokens_per_batch: int = 8192,
    max_batch_size: int = 8,
    chunk_docs: int = 500,
    rerank_chunk_docs: Optional[int] = None,
    verify_parity_samples: int = 5,
    expected_split: Optional[str] = None,
    cache_fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate one language from pre-tokenized cache with streaming GPU eval & chunk checkpoints."""
    import numpy as np
    import torch

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = getattr(device, "type", "") == "cuda"
    _configure_m3_for_eval(flag_model, device)
    tok = flag_model.tokenizer
    pad_id = int(tok.pad_token_id)
    unused_ids = {
        int(x)
        for x in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id)
        if x is not None
    }
    if rerank_chunk_docs is None:
        rerank_chunk_docs = chunk_docs

    data = torch.load(tokenized_path, map_location="cpu", weights_only=False)
    lang = str(data["lang"])
    split = str(data.get("split", "test"))
    if expected_split is not None and split != expected_split:
        raise ValueError(f"Tokenized split mismatch for {tokenized_path}: {split!r} != {expected_split!r}")
    docids: List[str] = data["docids"]
    doc_tokens: List[List[int]] = data["doc_tokens"]
    doc_lens: List[int] = data["doc_lens"]
    qids: List[str] = data["eval_qids"]
    query_tokens: List[List[int]] = data["query_tokens"]
    qrels: Dict[str, Dict[str, int]] = data["qrels"]
    docid_to_idx = {d: i for i, d in enumerate(docids)}
    num_docs = len(docids)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if drive_ckpt_dir is not None:
        drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for p in drive_ckpt_dir.glob("pass*_chunk_*.pt"):
            local_p = ckpt_dir / p.name
            if not local_p.is_file():
                _copy_file_resilient(p, local_p)

    # 0. Encode queries once via streaming batches and keep ColBERT query tensors on GPU (~15-30 MB)
    q_dense_rows: List[Any] = [None] * len(query_tokens)
    q_sparse: List[Any] = [None] * len(query_tokens)
    q_colbert_gpu: List[Any] = [None] * len(query_tokens)

    def _on_query_batch(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
        d_np = out["dense_vecs"].detach().float().cpu().numpy()
        sp_list = _extract_compact_sparse_from_outputs(
            out["sparse_vecs"], inp["input_ids"], inp["attention_mask"], unused_ids
        )
        col = out["colbert_vecs"].detach()
        for row_i, orig_idx in enumerate(b_idxs):
            q_dense_rows[orig_idx] = d_np[row_i]
            q_sparse[orig_idx] = sp_list[row_i]
            valid_len = max(0, len(query_tokens[orig_idx]) - 1 - colbert_eos_trim)
            q_colbert_gpu[orig_idx] = (
                col[row_i, :valid_len].to(dtype=torch.float16, device=device).contiguous()
            )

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
        on_batch=_on_query_batch,
    )
    q_dense = np.stack(q_dense_rows, axis=0).astype(np.float32)

    # 1. Pass 1: Streaming Corpus Dense + Sparse in chunks (auto-resumable)
    t_enc0 = time.perf_counter()
    c_dense = np.empty((num_docs, q_dense.shape[1]), dtype=np.float32)
    c_sparse_ids: List[Any] = [None] * num_docs
    c_sparse_wts: List[Any] = [None] * num_docs

    sticky_tokens = max_tokens_per_batch
    sticky_bs = max_batch_size
    num_chunks = (num_docs + chunk_docs - 1) // chunk_docs
    for c_idx in range(num_chunks):
        start = c_idx * chunk_docs
        end = min(num_docs, start + chunk_docs)
        chunk_file = ckpt_dir / f"pass1_chunk_{c_idx:04d}.pt"

        loaded = False
        if chunk_file.is_file():
            try:
                saved = torch.load(chunk_file, map_location="cpu", weights_only=False)
                fp_ok = cache_fingerprint is None or saved.get("cache_fingerprint") == cache_fingerprint
                if fp_ok and len(saved["dense"]) == (end - start):
                    c_dense[start:end] = saved["dense"].astype(np.float32)
                    for offset, (t_arr, w_arr) in enumerate(zip(saved["s_ids"], saved["s_wts"])):
                        c_sparse_ids[start + offset] = t_arr
                        c_sparse_wts[start + offset] = w_arr
                    loaded = True
            except Exception:
                loaded = False

        if not loaded:
            t_c0 = time.perf_counter()
            if is_cuda and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            sub_seqs = doc_tokens[start:end]
            dense_buf = np.empty((end - start, q_dense.shape[1]), dtype=np.float16)
            s_ids_buf: List[Any] = [None] * (end - start)
            s_wts_buf: List[Any] = [None] * (end - start)

            def _on_pass1_batch(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
                d_np = out["dense_vecs"].detach().cpu().numpy().astype(np.float16)
                sp_list = _extract_compact_sparse_from_outputs(
                    out["sparse_vecs"], inp["input_ids"], inp["attention_mask"], unused_ids
                )
                for row_i, local_idx in enumerate(b_idxs):
                    dense_buf[local_idx] = d_np[row_i]
                    s_ids_buf[local_idx] = sp_list[row_i][0]
                    s_wts_buf[local_idx] = sp_list[row_i][1]

            sticky_tokens, sticky_bs = _stream_pretokenized_batches(
                flag_model,
                sub_seqs,
                pad_token_id=pad_id,
                max_tokens=sticky_tokens,
                max_batch_size=sticky_bs,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
                device=device,
                on_batch=_on_pass1_batch,
            )

            c_dense[start:end] = dense_buf.astype(np.float32)
            for offset in range(end - start):
                c_sparse_ids[start + offset] = s_ids_buf[offset]
                c_sparse_wts[start + offset] = s_wts_buf[offset]

            torch.save(
                {
                    "dense": dense_buf,
                    "s_ids": s_ids_buf,
                    "s_wts": s_wts_buf,
                    "cache_fingerprint": cache_fingerprint,
                },
                chunk_file,
            )
            if drive_ckpt_dir is not None:
                _copy_file_resilient(chunk_file, drive_ckpt_dir / chunk_file.name)
            peak_str = (
                f", peak_vram={torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
                if is_cuda and torch.cuda.is_available()
                else ""
            )
            print(
                f"[fast-eval:{lang}] Pass 1 chunk {c_idx + 1}/{num_chunks} "
                f"({end}/{num_docs} docs, max_tok={sticky_tokens}, bs={sticky_bs}, "
                f"dt={time.perf_counter() - t_c0:.1f}s{peak_str})",
                flush=True,
            )

    corpus_encode_sec = time.perf_counter() - t_enc0
    gc.collect()
    if is_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Dense top-1000 & top-200
    dense_scores_all = np.matmul(q_dense, c_dense.T)
    dense_run: Dict[str, List[Tuple[str, float]]] = {}
    dense_top200_map: Dict[str, List[Tuple[str, float]]] = {}
    k_1000 = min(1000, num_docs)
    for qi, qid in enumerate(qids):
        scores = dense_scores_all[qi]
        top_idx = np.argpartition(scores, -k_1000)[-k_1000:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        dense_run[qid] = [(docids[di], float(scores[di])) for di in top_idx]
        dense_top200_map[qid] = dense_run[qid][:200]

    # 3. Sparse top-1000 (quantized ceil(100 * w))
    inv_index: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for di in range(num_docs):
        for tid, w in zip(c_sparse_ids[di], c_sparse_wts[di]):
            qw = quantize_sparse_weight(float(w))
            if qw > 0:
                inv_index[int(tid)].append((di, qw))

    sparse_run: Dict[str, List[Tuple[str, float]]] = {}
    for qi, qid in enumerate(qids):
        acc: Dict[int, float] = defaultdict(float)
        for tid, w in zip(q_sparse[qi][0], q_sparse[qi][1]):
            qw = quantize_sparse_weight(float(w))
            if qw <= 0:
                continue
            for di, d_qw in inv_index.get(int(tid), ()):
                acc[di] += float(qw * d_qw)
        ranked = sorted(acc.items(), key=lambda x: x[1], reverse=True)[:1000]
        sparse_run[qid] = [(docids[di], float(sc)) for di, sc in ranked]
    del inv_index

    # 4. Dense + Sparse
    dense_sparse_run: Dict[str, List[Tuple[str, float]]] = {
        qid: fuse_dense_and_sparse(dict(dense_run[qid]), dict(sparse_run[qid]), top_k=1000)
        for qid in qids
    }

    # 5. Pass 2: ColBERT Rerank on Dense top-200 (streamed batch-by-batch on GPU)
    t_rerank0 = time.perf_counter()
    doc_to_queries: Dict[str, List[int]] = defaultdict(list)
    for qi, qid in enumerate(qids):
        for docid, _ in dense_top200_map[qid]:
            doc_to_queries[docid].append(qi)

    # Sort unique candidate docs descending by token length
    unique_cand_docids = sorted(
        doc_to_queries.keys(),
        key=lambda d: doc_lens[docid_to_idx[d]],
        reverse=True,
    )
    colbert_pair_scores: Dict[Tuple[int, str], float] = {}
    sticky_r_tokens = max_tokens_per_batch
    sticky_r_bs = max_batch_size
    num_r_chunks = (len(unique_cand_docids) + rerank_chunk_docs - 1) // rerank_chunk_docs

    for c_idx in range(num_r_chunks):
        start = c_idx * rerank_chunk_docs
        end = min(len(unique_cand_docids), start + rerank_chunk_docs)
        chunk_docids = unique_cand_docids[start:end]
        chunk_file = ckpt_dir / f"pass2_chunk_{c_idx:04d}.pt"

        loaded = False
        if chunk_file.is_file():
            try:
                saved = torch.load(chunk_file, map_location="cpu", weights_only=False)
                fp_ok = cache_fingerprint is None or saved.get("cache_fingerprint") == cache_fingerprint
                if fp_ok and saved.get("num_docs") == len(chunk_docids):
                    colbert_pair_scores.update(saved["scores"])
                    loaded = True
            except Exception:
                loaded = False

        if not loaded:
            t_c0 = time.perf_counter()
            if is_cuda and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            sub_seqs = [doc_tokens[docid_to_idx[d]] for d in chunk_docids]
            chunk_scores: Dict[Tuple[int, str], float] = {}

            def _on_pass2_batch(b_idxs: Sequence[int], inp: Dict[str, Any], out: Dict[str, Any]) -> None:
                col_vecs = out["colbert_vecs"]
                for row_i, local_idx in enumerate(b_idxs):
                    d_id = chunk_docids[local_idx]
                    valid_len = max(0, len(sub_seqs[local_idx]) - 1 - colbert_eos_trim)
                    if valid_len == 0:
                        for qi in doc_to_queries[d_id]:
                            chunk_scores[(qi, d_id)] = 0.0
                        continue
                    d_t = col_vecs[row_i, :valid_len].to(dtype=torch.float16, device=device)
                    for qi in doc_to_queries[d_id]:
                        q_t = q_colbert_gpu[qi]
                        if q_t.numel() == 0:
                            sc = 0.0
                        else:
                            sc = float(torch.matmul(q_t, d_t.T).max(dim=1).values.float().mean().item())
                        chunk_scores[(qi, d_id)] = sc
                    del d_t

            sticky_r_tokens, sticky_r_bs = _stream_pretokenized_batches(
                flag_model,
                sub_seqs,
                pad_token_id=pad_id,
                max_tokens=sticky_r_tokens,
                max_batch_size=sticky_r_bs,
                return_dense=False,
                return_sparse=False,
                return_colbert_vecs=True,
                device=device,
                on_batch=_on_pass2_batch,
            )

            colbert_pair_scores.update(chunk_scores)
            torch.save(
                {
                    "num_docs": len(chunk_docids),
                    "scores": chunk_scores,
                    "cache_fingerprint": cache_fingerprint,
                },
                chunk_file,
            )
            if drive_ckpt_dir is not None:
                _copy_file_resilient(chunk_file, drive_ckpt_dir / chunk_file.name)
            peak_str = (
                f", peak_vram={torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
                if is_cuda and torch.cuda.is_available()
                else ""
            )
            print(
                f"[fast-eval:{lang}] Pass 2 rerank chunk {c_idx + 1}/{num_r_chunks} "
                f"({end}/{len(unique_cand_docids)} cand docs, max_tok={sticky_r_tokens}, "
                f"dt={time.perf_counter() - t_c0:.1f}s{peak_str})",
                flush=True,
            )

    rerank_sec = time.perf_counter() - t_rerank0
    del q_colbert_gpu
    gc.collect()
    if is_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if verify_parity_samples > 0:
        lang_dir = raw_mldr_dir / f"mldr-v1.0-{lang}"
        sample_count = min(verify_parity_samples, len(qids))
        needed_qids = {qids[qi] for qi in range(sample_count)}
        needed_docids = {dense_top200_map[qids[qi]][0][0] for qi in range(sample_count)}
        raw_corpus_map = _read_matching_passages(lang_dir / "corpus.jsonl.gz", needed_docids)
        raw_eval_map = _read_matching_queries(lang_dir / f"{split}.jsonl.gz", needed_qids)
        pairs_to_check = []
        our_vals = []
        for qi in range(sample_count):
            cand_d, d_sc = dense_top200_map[qids[qi]][0]
            di = docid_to_idx[cand_d]
            s_raw = _sparse_dot_compact(q_sparse[qi][0], q_sparse[qi][1], c_sparse_ids[di], c_sparse_wts[di])
            c_sc = colbert_pair_scores[(qi, cand_d)]
            pairs_to_check.append((raw_eval_map[qids[qi]], raw_corpus_map[cand_d]))
            our_vals.append((d_sc, s_raw, c_sc))

        cs_kwargs = {"max_query_length": int(data["query_max_len"]), "max_passage_length": int(data["doc_max_len"])}
        if "batch_size" in inspect.signature(flag_model.compute_score).parameters:
            cs_kwargs["batch_size"] = 1
        ref_scores = flag_model.compute_score(pairs_to_check, **cs_kwargs)
        for idx, (d_sc, s_raw, c_sc) in enumerate(our_vals):
            d_ref = float(ref_scores["dense"][idx])
            s_ref = float(ref_scores["sparse"][idx])
            c_ref = float(ref_scores["colbert"][idx])
            if max(abs(d_sc - d_ref), abs(s_raw - s_ref), abs(c_sc - c_ref)) > 0.05:
                raise AssertionError(
                    f"Fast-eval parity check failed at sample {idx}: "
                    f"ours={(d_sc, s_raw, c_sc)} vs ref={(d_ref, s_ref, c_ref)}"
                )

    colbert_run: Dict[str, List[Tuple[str, float]]] = {}
    hybrid_all_run: Dict[str, List[Tuple[str, float]]] = {}
    raw_candidates: Dict[str, Dict[str, Any]] = {}
    for qi, qid in enumerate(qids):
        cands = [d for d, _ in dense_top200_map[qid]]
        d_map = dict(dense_top200_map[qid])
        s_raw_map = {
            d: _sparse_dot_compact(
                q_sparse[qi][0], q_sparse[qi][1], c_sparse_ids[docid_to_idx[d]], c_sparse_wts[docid_to_idx[d]]
            )
            for d in cands
        }
        m_map = {d: float(colbert_pair_scores[(qi, d)]) for d in cands}
        colbert_run[qid] = sorted(m_map.items(), key=lambda x: x[1], reverse=True)
        hybrid_all_run[qid] = fuse_hybrid_all(d_map, s_raw_map, m_map, cands)
        raw_candidates[qid] = {
            "docids": list(cands),
            "dense": [float(d_map[d]) for d in cands],
            "sparse_raw": [float(s_raw_map[d]) for d in cands],
            "colbert": [float(m_map[d]) for d in cands],
        }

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
            "ndcg@10_x100": float(
                100.0 * sum(res["ndcg@10"].values()) / max(len(res["ndcg@10"]), 1)
            ),
            "recall@200_x100": float(
                100.0 * sum(res["recall@200"].values()) / max(len(res["recall@200"]), 1)
            ),
        }
        for method, res in metrics_per_query.items()
    }

    return {
        "summary": summary,
        "per_query": metrics_per_query,
        "runs": runs,
        "raw_candidates": raw_candidates,
        "timing": {
            "num_corpus_docs": num_docs,
            "num_queries": len(qids),
            "unique_rerank_docs": len(unique_cand_docids),
            "corpus_encode_sec": corpus_encode_sec,
            "rerank_sec": rerank_sec,
            "total_sec": time.perf_counter() - t_start,
        },
    }


def run_fast_model_eval(
    model_name: str,
    model_path: str,
    tokenized_paths: Mapping[str, Path],
    raw_mldr_dir: Path,
    local_out_dir: Path,
    drive_out_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    max_tokens_per_batch: int = 8192,
    max_batch_size: int = 8,
    chunk_docs: int = 500,
    rerank_chunk_docs: Optional[int] = 250,
    verify_parity_samples: int = 5,
    split: str = "test",
    checkpoint_identifier: Optional[str] = None,
    save_raw_candidates: bool = True,
    budget_guard_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Evaluate one model across all 3 MLDR languages with streaming VRAM & chunk resume."""
    import torch

    if revision is None and model_path == REFERENCE_MODEL_ID:
        revision = REFERENCE_REVISION

    model_id_key = checkpoint_identifier or resolve_checkpoint_identifier(model_path, revision=revision)
    lang_fingerprints: Dict[str, str] = {}
    for lang in LANGUAGES:
        pt_meta = torch.load(tokenized_paths[lang], map_location="cpu", weights_only=False)
        pt_split = str(pt_meta.get("split", "test"))
        if pt_split != split:
            raise ValueError(f"Tokenized split mismatch for {lang}: {pt_split!r} != {split!r}")
        qids_sha = str(pt_meta.get("query_ids_sha256") or _hash_query_ids(pt_meta["eval_qids"]))
        lang_fingerprints[lang] = compute_eval_cache_fingerprint(
            model_identifier=model_id_key,
            split=split,
            query_ids_sha256=qids_sha,
            doc_max_len=int(pt_meta["doc_max_len"]),
            query_max_len=int(pt_meta["query_max_len"]),
            colbert_eos_trim=-1,
            max_tokens_per_batch=max_tokens_per_batch,
            max_batch_size=max_batch_size,
        )
        del pt_meta
    _trim_host_memory()
    overall_fingerprint = hashlib.sha256(
        json.dumps(lang_fingerprints, sort_keys=True).encode("utf-8")
    ).hexdigest()

    local_out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = local_out_dir / "lang_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_cand_local_dir = local_out_dir / "raw_candidates"
    raw_cand_local_dir.mkdir(parents=True, exist_ok=True)

    if drive_out_dir is not None:
        drive_out_dir.mkdir(parents=True, exist_ok=True)
        if (drive_out_dir / "eval_summary.json").is_file() and (drive_out_dir / "per_query_scores.json").is_file():
            existing_summary = json.loads((drive_out_dir / "eval_summary.json").read_text(encoding="utf-8"))
            summary_fp_ok = (
                existing_summary.get("split", "test") == split
                and (
                    existing_summary.get("cache_fingerprint") is None
                    or existing_summary.get("cache_fingerprint") == overall_fingerprint
                )
            )
            raw_cand_ok = (not save_raw_candidates) or all(
                (drive_out_dir / "raw_candidates" / f"{lang}.json").is_file() for lang in LANGUAGES
            )
            if summary_fp_ok and raw_cand_ok:
                _copy_file_resilient(drive_out_dir / "eval_summary.json", local_out_dir / "eval_summary.json")
                _copy_file_resilient(drive_out_dir / "per_query_scores.json", local_out_dir / "per_query_scores.json")
                if save_raw_candidates:
                    for lang in LANGUAGES:
                        _copy_file_resilient(
                            drive_out_dir / "raw_candidates" / f"{lang}.json",
                            raw_cand_local_dir / f"{lang}.json",
                        )
                print(f"[fast-eval] {model_name} ({split}) already completed on Drive, skipping.", flush=True)
                return json.loads((local_out_dir / "eval_summary.json").read_text(encoding="utf-8"))
        drive_cache = drive_out_dir / "lang_cache"
        if drive_cache.is_dir():
            _copy_dir_resilient(drive_cache, cache_dir)
        drive_raw_cand = drive_out_dir / "raw_candidates"
        if save_raw_candidates and drive_raw_cand.is_dir():
            _copy_dir_resilient(drive_raw_cand, raw_cand_local_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flag_model = _load_m3_eval_model(model_path, revision=revision, use_fp16=True)
    attn_impl, dtype_str = _configure_m3_for_eval(flag_model, device)
    eos_trim = _calibrate_colbert_eos_trim(flag_model, "calibrate colbert length check")
    attn_impl, dtype_str = _configure_m3_for_eval(flag_model, device)
    vram_str = (
        f", model_vram={torch.cuda.memory_allocated() / (1024**3):.2f} GiB"
        if torch.cuda.is_available()
        else ""
    )
    print(
        f"[fast-eval] Loaded {model_name} (split={split}, colbert_eos_trim={eos_trim}, "
        f"dtype={dtype_str}, attn={attn_impl}{vram_str})",
        flush=True,
    )
    if verify_parity_samples > 0:
        first_lang = LANGUAGES[0]
        max_diff = verify_fast_eval_parity(
            flag_model=flag_model,
            tokenized_path=tokenized_paths[first_lang],
            raw_mldr_dir=raw_mldr_dir,
            colbert_eos_trim=eos_trim,
            num_samples=min(3, verify_parity_samples),
        )
        print(f"[fast-eval] Upfront parity gate passed (max_diff={max_diff:.5f} <= 0.05)", flush=True)

    full_summary: Dict[str, Any] = {}
    per_query_all: Dict[str, Any] = {}
    timing_all: Dict[str, Any] = {}

    try:
        for lang in LANGUAGES:
            lang_fp = lang_fingerprints[lang]
            lang_cache_file = cache_dir / f"{lang}.json"
            raw_cand_file = raw_cand_local_dir / f"{lang}.json"
            if lang_cache_file.is_file():
                cached = json.loads(lang_cache_file.read_text(encoding="utf-8"))
                cache_fp_ok = (
                    cached.get("split", "test") == split
                    and (cached.get("cache_fingerprint") in (None, lang_fp))
                )
                raw_ok = (not save_raw_candidates) or raw_cand_file.is_file()
                if cache_fp_ok and raw_ok:
                    full_summary[lang] = cached["summary"]
                    per_query_all[lang] = cached["per_query"]
                    timing_all[lang] = cached["timing"]
                    print(f"[fast-eval] Loaded cached {model_name}/{lang} ({split}) from {lang_cache_file}", flush=True)
                    continue

            if budget_guard_fn is not None:
                budget_guard_fn(lang)

            print(f"[fast-eval] Starting {model_name}/{lang} ({split})...", flush=True)
            res = evaluate_language_fast(
                flag_model=flag_model,
                tokenized_path=tokenized_paths[lang],
                raw_mldr_dir=raw_mldr_dir,
                ckpt_dir=local_out_dir / f"ckpt_{lang}",
                drive_ckpt_dir=(drive_out_dir / f"ckpt_{lang}") if drive_out_dir else None,
                colbert_eos_trim=eos_trim,
                max_tokens_per_batch=max_tokens_per_batch,
                max_batch_size=max_batch_size,
                chunk_docs=chunk_docs,
                rerank_chunk_docs=rerank_chunk_docs,
                verify_parity_samples=verify_parity_samples,
                expected_split=split,
                cache_fingerprint=lang_fp,
            )
            print(
                f"[fast-eval] {model_name}/{lang} ({split}) done in {res['timing']['total_sec']:.1f}s "
                f"(encode={res['timing']['corpus_encode_sec']:.1f}s, "
                f"rerank={res['timing']['rerank_sec']:.1f}s, "
                f"hybrid_all={res['summary']['hybrid_all']['ndcg@10_x100']:.2f})",
                flush=True,
            )
            full_summary[lang] = res["summary"]
            per_query_all[lang] = res["per_query"]
            timing_all[lang] = res["timing"]

            runs_dir = local_out_dir / "runs" / lang
            runs_dir.mkdir(parents=True, exist_ok=True)
            for method, run in res["runs"].items():
                serializable_run = {
                    str(qid): [[str(docid), float(score)] for docid, score in items]
                    for qid, items in run.items()
                }
                (runs_dir / f"{method}.json").write_text(
                    json.dumps(serializable_run, ensure_ascii=False), encoding="utf-8"
                )

            if save_raw_candidates:
                raw_cand_file.write_text(
                    json.dumps(res["raw_candidates"], ensure_ascii=False), encoding="utf-8"
                )

            lang_cache_file.write_text(
                json.dumps(
                    {
                        "split": split,
                        "cache_fingerprint": lang_fp,
                        "summary": res["summary"],
                        "per_query": res["per_query"],
                        "timing": res["timing"],
                    }
                ),
                encoding="utf-8",
            )
            if drive_out_dir is not None:
                _copy_dir_resilient(runs_dir, drive_out_dir / "runs" / lang)
                if save_raw_candidates:
                    drive_raw_dir = drive_out_dir / "raw_candidates"
                    drive_raw_dir.mkdir(parents=True, exist_ok=True)
                    _copy_file_resilient(raw_cand_file, drive_raw_dir / f"{lang}.json")
                drive_cache_dir = drive_out_dir / "lang_cache"
                drive_cache_dir.mkdir(parents=True, exist_ok=True)
                _copy_file_resilient(lang_cache_file, drive_cache_dir / f"{lang}.json")
                print(f"[fast-eval] Synced {model_name}/{lang} ({split}) to {drive_out_dir}", flush=True)
            shutil.rmtree(local_out_dir / f"ckpt_{lang}", ignore_errors=True)
            del res
            _trim_host_memory()

        macro_summary = {
            method: {
                "ndcg@10_x100": float(
                    sum(full_summary[lang][method]["ndcg@10_x100"] for lang in LANGUAGES) / len(LANGUAGES)
                )
            }
            for method in full_summary[LANGUAGES[0]]
        }
        report = {
            "model": model_path,
            "revision": revision,
            "split": split,
            "cache_fingerprint": overall_fingerprint,
            "per_lang": full_summary,
            "macro": macro_summary,
            "timing": timing_all,
        }
        (local_out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (local_out_dir / "per_query_scores.json").write_text(json.dumps(per_query_all), encoding="utf-8")
        if drive_out_dir is not None:
            _copy_file_resilient(local_out_dir / "eval_summary.json", drive_out_dir / "eval_summary.json")
            _copy_file_resilient(local_out_dir / "per_query_scores.json", drive_out_dir / "per_query_scores.json")
        return report
    finally:
        del flag_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
