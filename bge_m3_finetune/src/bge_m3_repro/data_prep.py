"""Dataset verification, leakage isolation, BM25 fallback, and deterministic manifest builder."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .config import LANGUAGES


class LeakageError(ValueError):
    """Raised when an unresolvable split overlap (e.g. dev/test) is detected."""


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse runs of whitespace."""
    nfc = unicodedata.normalize("NFC", text or "")
    return " ".join(nfc.split())


def normalize_query_key(text: str) -> str:
    """Canonical case-folded NFC + collapsed-whitespace key for duplicate/leakage matching."""
    return normalize_text(text).casefold()


def sha256_text(text: str) -> str:
    """Return SHA-256 hex digest of normalized UTF-8 text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_passage_text(passage: Dict[str, object]) -> str:
    """Extract passage text, prepending title if non-empty and not already duplicated."""
    text = str(passage.get("text", "") or "")
    title = str(passage.get("title", "") or "").strip()
    if title and not text.startswith(title):
        return f"{title}\n{text}" if text else title
    return text


def read_jsonl_gz(path: Path) -> List[Dict[str, object]]:
    """Read a gzip-compressed or plain JSONL file into a list of dicts."""
    opener = gzip.open if path.suffix == ".gz" else open
    rows: List[Dict[str, object]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    """Read TREC-style or 3-column TSV qrels into {qid: {docid: rel}}."""
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with path.open("rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            if idx == 0 and parts[0].lower() in {"query-id", "qid", "query_id"}:
                continue
            if len(parts) >= 4:
                qid, _, docid, rel_str = parts[0], parts[1], parts[2], parts[3]
            elif len(parts) == 3:
                qid, docid, rel_str = parts[0], parts[1], parts[2]
            else:
                raise ValueError(f"Invalid qrels line {idx + 1} in {path}: {line!r}")
            rel = int(float(rel_str))
            if rel > 0:
                qrels[qid][docid] = rel
    return dict(qrels)


@dataclass
class LeakageReport:
    """Summary of split integrity checks and train exclusions."""

    lang: str
    dev_test_query_id_overlap: int
    dev_test_query_text_overlap: int
    raw_train_queries: int
    dropped_train_duplicate_queries: int
    dropped_train_leaked_queries: int
    dropped_train_no_positive: int
    removed_train_positives: int
    removed_train_negatives: int
    clean_train_queries: int
    missing_dev_qrel_docs: int
    missing_test_qrel_docs: int
    missing_train_pos_docs_in_corpus: int


def check_leakage_and_clean_train(
    lang: str,
    train_rows: Sequence[Dict[str, object]],
    dev_rows: Sequence[Dict[str, object]],
    test_rows: Sequence[Dict[str, object]],
    dev_qrels: Optional[Dict[str, Dict[str, int]]] = None,
    test_qrels: Optional[Dict[str, Dict[str, int]]] = None,
    corpus_docids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, object]], Set[str], Set[str], LeakageReport]:
    """Verify dev/test separation and remove leaked/duplicate items from train rows.

    Does not mutate corpus or dev/test data. Raises LeakageError if dev and test
    share any query ID or normalized query text.
    """
    dev_qids = {str(r["query_id"]) for r in dev_rows}
    test_qids = {str(r["query_id"]) for r in test_rows}
    dev_qtexts = {normalize_query_key(str(r["query"])) for r in dev_rows}
    test_qtexts = {normalize_query_key(str(r["query"])) for r in test_rows}

    id_overlap = dev_qids & test_qids
    text_overlap = dev_qtexts & test_qtexts
    if id_overlap or text_overlap:
        raise LeakageError(
            f"[{lang}] Dev/test overlap detected: "
            f"id_overlap={len(id_overlap)}, text_overlap={len(text_overlap)}"
        )

    forbidden_qids = dev_qids | test_qids
    forbidden_qtexts = dev_qtexts | test_qtexts
    forbidden_docids: Set[str] = set()
    forbidden_doc_hashes: Set[str] = set()

    for qrels in (dev_qrels or {}, test_qrels or {}):
        for doc_map in qrels.values():
            forbidden_docids.update(doc_map.keys())

    for row in list(dev_rows) + list(test_rows):
        for p in row.get("positive_passages", []) or []:
            docid = str(p["docid"])
            text = extract_passage_text(p)
            forbidden_docids.add(docid)
            if text:
                forbidden_doc_hashes.add(sha256_text(text))

    missing_dev = 0
    missing_test = 0
    if corpus_docids is not None:
        for qrels_map, counter_name in ((dev_qrels or {}, "dev"), (test_qrels or {}, "test")):
            missing = sum(
                1 for docs in qrels_map.values() for docid in docs if docid not in corpus_docids
            )
            if counter_name == "dev":
                missing_dev = missing
            else:
                missing_test = missing

    seen_train_qids: Set[str] = set()
    seen_train_qtexts: Set[str] = set()
    clean_rows: List[Dict[str, object]] = []

    dropped_dup = 0
    dropped_leak = 0
    dropped_no_pos = 0
    removed_pos = 0
    removed_neg = 0
    missing_train_pos = 0

    for row in train_rows:
        qid = str(row["query_id"])
        qtext_raw = str(row["query"])
        qtext_norm = normalize_query_key(qtext_raw)

        if qid in forbidden_qids or qtext_norm in forbidden_qtexts:
            dropped_leak += 1
            continue
        if qid in seen_train_qids or qtext_norm in seen_train_qtexts:
            dropped_dup += 1
            continue
        seen_train_qids.add(qid)
        seen_train_qtexts.add(qtext_norm)

        clean_pos: List[Dict[str, object]] = []
        for p in row.get("positive_passages", []) or []:
            docid = str(p["docid"])
            text = extract_passage_text(p)
            thash = sha256_text(text)
            if docid in forbidden_docids or thash in forbidden_doc_hashes:
                removed_pos += 1
                continue
            if corpus_docids is not None and docid not in corpus_docids:
                missing_train_pos += 1
            clean_pos.append({"docid": docid, "text": text, "text_hash": thash})

        if not clean_pos:
            dropped_no_pos += 1
            continue

        clean_neg: List[Dict[str, object]] = []
        for p in row.get("negative_passages", []) or []:
            docid = str(p["docid"])
            text = extract_passage_text(p)
            thash = sha256_text(text)
            if docid in forbidden_docids or thash in forbidden_doc_hashes:
                removed_neg += 1
                continue
            clean_neg.append({"docid": docid, "text": text, "text_hash": thash})

        clean_rows.append(
            {
                "query_id": qid,
                "query": qtext_raw,
                "positive_passages": clean_pos,
                "negative_passages": clean_neg,
            }
        )

    report = LeakageReport(
        lang=lang,
        dev_test_query_id_overlap=len(id_overlap),
        dev_test_query_text_overlap=len(text_overlap),
        raw_train_queries=len(train_rows),
        dropped_train_duplicate_queries=dropped_dup,
        dropped_train_leaked_queries=dropped_leak,
        dropped_train_no_positive=dropped_no_pos,
        removed_train_positives=removed_pos,
        removed_train_negatives=removed_neg,
        clean_train_queries=len(clean_rows),
        missing_dev_qrel_docs=missing_dev,
        missing_test_qrel_docs=missing_test,
        missing_train_pos_docs_in_corpus=missing_train_pos,
    )
    return clean_rows, forbidden_docids, forbidden_doc_hashes, report


class BM25Index:
    """Lightweight Okapi BM25 fallback index over eligible same-language corpus passages."""

    def __init__(
        self,
        documents: Sequence[Dict[str, object]],
        tokenize_fn: Callable[[str], List[str]],
        forbidden_docids: Optional[Set[str]] = None,
        forbidden_hashes: Optional[Set[str]] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.tokenize_fn = tokenize_fn
        self.k1 = k1
        self.b = b
        self.docs: List[Dict[str, str]] = []
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        df: Counter[str] = Counter()
        seen_ids = set(forbidden_docids or set())
        seen_hashes = set(forbidden_hashes or set())

        for doc in documents:
            docid = str(doc["docid"])
            text = extract_passage_text(doc)
            thash = sha256_text(text)
            if docid in seen_ids or thash in seen_hashes or not text.strip():
                continue
            seen_ids.add(docid)
            seen_hashes.add(thash)
            tokens = tokenize_fn(text)
            if not tokens:
                continue
            tf = Counter(tokens)
            self.docs.append({"docid": docid, "text": text, "text_hash": thash})
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for tok in tf:
                df[tok] += 1

        self.num_docs = len(self.docs)
        self.avg_dl = sum(self.doc_lens) / self.num_docs if self.num_docs else 1.0
        self.idf: Dict[str, float] = {
            tok: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self.inverted: Dict[str, List[int]] = defaultdict(list)
        for idx, tf in enumerate(self.doc_freqs):
            for tok in tf:
                self.inverted[tok].append(idx)

    def search(
        self,
        query: str,
        top_k: int,
        exclude_docids: Optional[Set[str]] = None,
        exclude_hashes: Optional[Set[str]] = None,
    ) -> List[Dict[str, str]]:
        if self.num_docs == 0 or top_k <= 0:
            return []
        ex_ids = exclude_docids or set()
        ex_hashes = exclude_hashes or set()
        q_tokens = self.tokenize_fn(query)
        scores: Dict[int, float] = defaultdict(float)

        for tok in q_tokens:
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for doc_idx in self.inverted.get(tok, ()):
                tf = self.doc_freqs[doc_idx][tok]
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results: List[Dict[str, str]] = []
        for doc_idx, _ in ranked:
            doc = self.docs[doc_idx]
            if doc["docid"] in ex_ids or doc["text_hash"] in ex_hashes:
                continue
            results.append(doc)
            if len(results) >= top_k:
                break
        return results


def select_passages_for_query(
    row: Dict[str, object],
    num_negatives: int = 7,
    bm25_index: Optional[BM25Index] = None,
) -> Optional[Dict[str, object]]:
    """Select 1 positive and `num_negatives` distinct valid negatives for a train query."""
    positives = row.get("positive_passages", []) or []
    if not positives:
        return None

    chosen_pos = positives[0]
    all_pos_docids = {str(p["docid"]) for p in positives}
    all_pos_hashes = {str(p.get("text_hash") or sha256_text(str(p["text"]))) for p in positives}

    chosen_negs: List[Dict[str, str]] = []
    seen_neg_docids: Set[str] = set(all_pos_docids)
    seen_neg_hashes: Set[str] = set(all_pos_hashes)

    for neg in row.get("negative_passages", []) or []:
        docid = str(neg["docid"])
        text = str(neg["text"])
        thash = str(neg.get("text_hash") or sha256_text(text))
        if not text.strip() or docid in seen_neg_docids or thash in seen_neg_hashes:
            continue
        seen_neg_docids.add(docid)
        seen_neg_hashes.add(thash)
        chosen_negs.append({"docid": docid, "text": text, "text_hash": thash, "source": "original"})
        if len(chosen_negs) == num_negatives:
            break

    if len(chosen_negs) < num_negatives and bm25_index is not None:
        needed = num_negatives - len(chosen_negs)
        fallback = bm25_index.search(
            str(row["query"]),
            top_k=needed + 10,
            exclude_docids=seen_neg_docids,
            exclude_hashes=seen_neg_hashes,
        )
        for cand in fallback:
            if cand["docid"] in seen_neg_docids or cand["text_hash"] in seen_neg_hashes:
                continue
            seen_neg_docids.add(cand["docid"])
            seen_neg_hashes.add(cand["text_hash"])
            chosen_negs.append(
                {
                    "docid": cand["docid"],
                    "text": cand["text"],
                    "text_hash": cand["text_hash"],
                    "source": "bm25",
                }
            )
            if len(chosen_negs) == num_negatives:
                break

    if len(chosen_negs) < num_negatives:
        return None

    return {
        "query_id": str(row["query_id"]),
        "query": str(row["query"]),
        "pos": {
            "docid": str(chosen_pos["docid"]),
            "text": str(chosen_pos["text"]),
            "text_hash": str(chosen_pos.get("text_hash") or sha256_text(str(chosen_pos["text"]))),
        },
        "negs": chosen_negs,
        "all_pos_docids": sorted(all_pos_docids),
        "all_pos_hashes": sorted(all_pos_hashes),
    }


def _batches_collide(item_a: Dict[str, object], item_b: Dict[str, object]) -> bool:
    """Return True if positive of one item appears as positive or negative of the other."""
    a_pos_ids = set(item_a["all_pos_docids"])
    a_pos_hashes = set(item_a["all_pos_hashes"])
    b_pos_ids = set(item_b["all_pos_docids"])
    b_pos_hashes = set(item_b["all_pos_hashes"])

    a_neg_ids = {n["docid"] for n in item_a["negs"]}
    a_neg_hashes = {n["text_hash"] for n in item_a["negs"]}
    b_neg_ids = {n["docid"] for n in item_b["negs"]}
    b_neg_hashes = {n["text_hash"] for n in item_b["negs"]}

    return bool(
        (a_pos_ids & (b_pos_ids | b_neg_ids))
        or (a_pos_hashes & (b_pos_hashes | b_neg_hashes))
        or (b_pos_ids & (a_pos_ids | a_neg_ids))
        or (b_pos_hashes & (a_pos_hashes | a_neg_hashes))
    )


def _pair_language_batches(
    items: List[Dict[str, object]],
    batch_size: int,
    target_queries: int,
) -> List[List[Dict[str, object]]]:
    """Form collision-free homogeneous batches of `batch_size` items for one language."""
    if target_queries % batch_size != 0:
        raise ValueError(f"target_queries ({target_queries}) must divide batch_size ({batch_size})")
    needed_batches = target_queries // batch_size
    pool = list(items)
    batches: List[List[Dict[str, object]]] = []

    while len(batches) < needed_batches and len(pool) >= batch_size:
        batch = [pool.pop(0)]
        while len(batch) < batch_size:
            found_idx: Optional[int] = None
            for idx, cand in enumerate(pool):
                if not any(_batches_collide(existing, cand) for existing in batch):
                    found_idx = idx
                    break
            if found_idx is None:
                raise RuntimeError(
                    f"Unable to form collision-free batch of size {batch_size} "
                    f"with {len(pool)} remaining candidates."
                )
            batch.append(pool.pop(found_idx))
        batches.append(batch)

    if len(batches) < needed_batches:
        raise RuntimeError(
            f"Insufficient clean queries: needed {target_queries}, built {len(batches) * batch_size}"
        )
    return batches


def build_training_manifest(
    clean_items_by_lang: Dict[str, List[Dict[str, object]]],
    queries_per_lang: int,
    batch_size: int = 2,
    seed: int = 42,
    languages: Sequence[str] = LANGUAGES,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Build deterministic language-balanced interleaved manifest with collision-free batches."""
    rng = random.Random(seed)
    batches_by_lang: Dict[str, List[List[Dict[str, object]]]] = {}

    for lang in languages:
        pool = list(clean_items_by_lang[lang])
        rng.shuffle(pool)
        batches_by_lang[lang] = _pair_language_batches(
            pool, batch_size=batch_size, target_queries=queries_per_lang
        )

    num_batches_per_lang = queries_per_lang // batch_size
    manifest_rows: List[Dict[str, object]] = []
    bm25_neg_count = 0
    original_neg_count = 0
    global_batch_idx = 0

    for b_idx in range(num_batches_per_lang):
        for lang in languages:
            batch = batches_by_lang[lang][b_idx]
            for item in batch:
                for neg in item["negs"]:
                    if neg["source"] == "bm25":
                        bm25_neg_count += 1
                    else:
                        original_neg_count += 1
                manifest_rows.append(
                    {
                        "batch_idx": global_batch_idx,
                        "lang": lang,
                        "query_id": item["query_id"],
                        "query": item["query"],
                        "pos": item["pos"],
                        "negs": item["negs"],
                    }
                )
            global_batch_idx += 1

    meta = {
        "seed": seed,
        "languages": list(languages),
        "queries_per_lang": queries_per_lang,
        "total_queries": len(manifest_rows),
        "batch_size": batch_size,
        "total_batches": global_batch_idx,
        "original_negatives": original_neg_count,
        "bm25_negatives": bm25_neg_count,
    }
    return manifest_rows, meta


def write_manifest(
    manifest_rows: Sequence[Dict[str, object]],
    meta: Dict[str, object],
    output_dir: Path,
    leakage_reports: Optional[Sequence[LeakageReport]] = None,
) -> Tuple[Path, Path]:
    """Write manifest JSONL and metadata JSON with SHA-256 verification."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "train_manifest.jsonl"
    meta_path = output_dir / "manifest_meta.json"

    with manifest_path.open("wt", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    full_meta = dict(meta)
    full_meta["manifest_sha256"] = sha256_file(manifest_path)
    if leakage_reports is not None:
        full_meta["leakage_reports"] = [asdict(r) for r in leakage_reports]

    with meta_path.open("wt", encoding="utf-8") as f:
        json.dump(full_meta, f, ensure_ascii=False, indent=2)

    return manifest_path, meta_path


def percentile(sorted_vals: Sequence[int], q: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted integer sequence."""
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_length_and_coverage_stats(
    items: Sequence[Dict[str, object]],
    tokenize_fn: Callable[[str], Sequence[object]],
    cutoffs: Sequence[int] = (512, 1024, 2048, 8192),
) -> Dict[str, object]:
    """Compute query/passage token length percentiles, truncation rates, and head-cut query coverage risk."""
    q_lens: List[int] = []
    p_lens: List[int] = []
    coverage_lost_rates: Dict[int, List[float]] = {c: [] for c in cutoffs}
    passage_cache: Dict[str, Tuple[int, set, Dict[int, set]]] = {}

    for item in items:
        q_toks = tokenize_fn(str(item["query"]))
        q_set = set(q_toks)
        q_lens.append(len(q_toks))

        passages = [item["pos"]] + list(item["negs"])
        for p in passages:
            cache_key = str(p.get("text_hash") or p.get("docid") or sha256_text(str(p["text"])))
            cached = passage_cache.get(cache_key)
            if cached is None:
                p_toks = tokenize_fn(str(p["text"]))
                p_len = len(p_toks)
                full_set = set(p_toks)
                head_sets = {c: (full_set if p_len <= c else set(p_toks[:c])) for c in cutoffs}
                cached = (p_len, full_set, head_sets)
                passage_cache[cache_key] = cached

            p_len, full_set, head_sets = cached
            p_lens.append(p_len)
            if q_set:
                full_hits = q_set & full_set
                if full_hits:
                    for c in cutoffs:
                        head_hits = q_set & head_sets[c]
                        lost = len(full_hits - head_hits) / len(full_hits)
                        coverage_lost_rates[c].append(lost)

    q_sorted = sorted(q_lens)
    p_sorted = sorted(p_lens)
    return {
        "num_queries": len(q_lens),
        "num_passages": len(p_lens),
        "query_len": {
            "p50": percentile(q_sorted, 0.50),
            "p90": percentile(q_sorted, 0.90),
            "p95": percentile(q_sorted, 0.95),
            "p99": percentile(q_sorted, 0.99),
            "trunc_rate_512": sum(1 for x in q_lens if x > 512) / max(len(q_lens), 1),
        },
        "passage_len": {
            "p50": percentile(p_sorted, 0.50),
            "p90": percentile(p_sorted, 0.90),
            "p95": percentile(p_sorted, 0.95),
            "p99": percentile(p_sorted, 0.99),
            "trunc_rates": {
                str(c): sum(1 for x in p_lens if x > c) / max(len(p_lens), 1)
                for c in cutoffs
            },
        },
        "mean_query_overlap_lost_by_cutoff": {
            str(c): (
                sum(coverage_lost_rates[c]) / len(coverage_lost_rates[c])
                if coverage_lost_rates[c]
                else 0.0
            )
            for c in cutoffs
        },
    }
