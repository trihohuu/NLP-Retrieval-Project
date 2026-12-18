"""CLI to download pinned MLDR data, verify zero leakage, log token stats, and build manifests."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from .config import (
    LANGUAGES,
    MLDR_DATASET_ID,
    MLDR_REVISION,
    SCALE_TIERS,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
)
from .data_prep import (
    BM25Index,
    build_training_manifest,
    check_leakage_and_clean_train,
    compute_length_and_coverage_stats,
    extract_passage_text,
    read_jsonl_gz,
    read_qrels,
    select_passages_for_query,
    write_manifest,
)


def download_mldr_files(cache_dir: Path) -> Path:
    """Download compressed MLDR files and qrels at the pinned dataset revision."""
    from huggingface_hub import snapshot_download

    allow_patterns = []
    for lang in LANGUAGES:
        allow_patterns.extend(
            [
                f"mldr-v1.0-{lang}/train.jsonl.gz",
                f"mldr-v1.0-{lang}/dev.jsonl.gz",
                f"mldr-v1.0-{lang}/test.jsonl.gz",
                f"mldr-v1.0-{lang}/corpus.jsonl.gz",
                f"qrels/*{lang}*",
            ]
        )
    local_dir = snapshot_download(
        repo_id=MLDR_DATASET_ID,
        repo_type="dataset",
        revision=MLDR_REVISION,
        local_dir=str(cache_dir),
        allow_patterns=allow_patterns,
    )
    return Path(local_dir)


def _find_qrels_file(mldr_dir: Path, lang: str, split: str) -> Path:
    qrels_dir = mldr_dir / "qrels"
    candidates = sorted(qrels_dir.glob(f"*{lang}*{split}*"))
    if not candidates:
        raise FileNotFoundError(f"Could not find qrels for lang={lang}, split={split} in {qrels_dir}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean MLDR manifests for BGE-M3 reproduction")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mldr_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-negatives", type=int, default=7)
    parser.add_argument(
        "--queries-per-lang",
        type=int,
        default=1600,
        help="Target queries per language (build 1600 max; smaller tiers slice cleanly or rebuild).",
    )
    args = parser.parse_args()

    if not args.skip_download:
        mldr_dir = download_mldr_files(args.data_dir)
    else:
        mldr_dir = args.data_dir

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(UNSUPERVISED_MODEL_ID, revision=UNSUPERVISED_REVISION)
    token_cache: Dict[str, List[int]] = {}

    def xlmr_tokenize_ids(text: str) -> List[int]:
        cached = token_cache.get(text)
        if cached is not None:
            return cached
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        token_cache[text] = ids
        return ids

    def prewarm_token_cache(texts: List[str], batch_size: int = 128) -> None:
        missing = [t for t in dict.fromkeys(texts) if t not in token_cache]
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            enc = tokenizer(batch, add_special_tokens=False, truncation=False)["input_ids"]
            for t, ids in zip(batch, enc):
                token_cache[t] = ids

    clean_items_by_lang: Dict[str, List[Dict[str, object]]] = {}
    leakage_reports = []
    stats_by_lang: Dict[str, object] = {}

    for lang in LANGUAGES:
        print(f"[{lang}] Reading raw MLDR files...", flush=True)
        lang_dir = mldr_dir / f"mldr-v1.0-{lang}"
        train_rows = read_jsonl_gz(lang_dir / "train.jsonl.gz")
        dev_rows = read_jsonl_gz(lang_dir / "dev.jsonl.gz")
        test_rows = read_jsonl_gz(lang_dir / "test.jsonl.gz")
        corpus_rows = read_jsonl_gz(lang_dir / "corpus.jsonl.gz")
        dev_qrels = read_qrels(_find_qrels_file(mldr_dir, lang, "dev"))
        test_qrels = read_qrels(_find_qrels_file(mldr_dir, lang, "test"))
        corpus_docids = {str(r["docid"]) for r in corpus_rows}

        clean_rows, forbidden_docids, forbidden_hashes, report = check_leakage_and_clean_train(
            lang=lang,
            train_rows=train_rows,
            dev_rows=dev_rows,
            test_rows=test_rows,
            dev_qrels=dev_qrels,
            test_qrels=test_qrels,
            corpus_docids=corpus_docids,
        )
        leakage_reports.append(report)
        print(f"[{lang}] Leakage check done: clean_rows={len(clean_rows)}", flush=True)

        # Build BM25 index lazily only if any query has < num_negatives valid negatives
        bm25: BM25Index | None = None
        selected: List[Dict[str, object]] = []
        dropped_insufficient_negs = 0

        for row in clean_rows:
            item = select_passages_for_query(row, num_negatives=args.num_negatives, bm25_index=None)
            if item is None:
                if bm25 is None:
                    print(f"[{lang}] Building BM25 fallback index over {len(corpus_rows)} docs...", flush=True)
                    prewarm_token_cache([extract_passage_text(r) for r in corpus_rows])
                    bm25 = BM25Index(
                        documents=corpus_rows,
                        tokenize_fn=xlmr_tokenize_ids,
                        forbidden_docids=forbidden_docids,
                        forbidden_hashes=forbidden_hashes,
                    )
                item = select_passages_for_query(row, num_negatives=args.num_negatives, bm25_index=bm25)
            if item is None:
                dropped_insufficient_negs += 1
            else:
                selected.append(item)

        clean_items_by_lang[lang] = selected
        texts_to_cache = [str(it["query"]) for it in selected]
        for it in selected:
            texts_to_cache.append(str(it["pos"]["text"]))
            for neg in it["negs"]:
                texts_to_cache.append(str(neg["text"]))
        print(f"[{lang}] Batched tokenizing {len(set(texts_to_cache))} unique texts...", flush=True)
        prewarm_token_cache(texts_to_cache)
        len_stats = compute_length_and_coverage_stats(selected, tokenize_fn=xlmr_tokenize_ids)
        token_cache.clear()
        stats_by_lang[lang] = {
            "leakage": asdict(report),
            "dropped_insufficient_negs": dropped_insufficient_negs,
            "usable_clean_queries": len(selected),
            "length_and_coverage": len_stats,
        }
        print(
            f"[{lang}] raw={report.raw_train_queries} usable={len(selected)} "
            f"dropped_negs={dropped_insufficient_negs} "
            f"p90_doc_toks={len_stats['passage_len']['p90']:.1f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "mldr_prep_stats.json"
    stats_path.write_text(json.dumps(stats_by_lang, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build manifests for every feasible tier (1600, 800, 400) up to args.queries_per_lang
    min_usable = min(len(clean_items_by_lang[lang]) for lang in LANGUAGES)
    for tier in SCALE_TIERS:
        if tier.queries_per_lang > args.queries_per_lang:
            continue
        if min_usable < tier.queries_per_lang:
            print(
                f"Skipping tier {tier.name} ({tier.queries_per_lang}/lang): "
                f"min usable across languages is {min_usable}"
            )
            continue
        tier_dir = args.output_dir / f"tier_{tier.name}"
        manifest_rows, meta = build_training_manifest(
            clean_items_by_lang=clean_items_by_lang,
            queries_per_lang=tier.queries_per_lang,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        meta["tier"] = asdict(tier)
        manifest_path, meta_path = write_manifest(
            manifest_rows=manifest_rows,
            meta=meta,
            output_dir=tier_dir,
            leakage_reports=leakage_reports,
        )
        print(f"Wrote {tier.name} manifest -> {manifest_path} (sha256={json.loads(meta_path.read_text())['manifest_sha256'][:12]}...)")


if __name__ == "__main__":
    main()
