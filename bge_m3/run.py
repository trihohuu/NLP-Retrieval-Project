"""Run BGE-M3 retrieval on MLDR or MuPLeR and export rankings and metrics."""

import argparse
import gzip
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

import encode
from data import LANGUAGES, MUPLER_LANGUAGES, SPLITS, SUPPORTED_LANGUAGES, iter_docs, queries, validate
from evaluate import PAPER_NDCG, evaluate, macro_average, read_qrels
from fusion import fuse
from search import search_dense, search_sparse

MODES = ("dense", "sparse", "hybrid")
LANGUAGE_NAMES = {"hi": "Hindi", "ko": "Korean", "fr": "French"}


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rankings(path: Path, dense: dict, sparse: dict, k: int = 1000) -> dict:
    """Write rankings for the notebook and scored hits for error analysis."""
    if dense.keys() != sparse.keys():
        raise ValueError("Dense and sparse results must cover the same queries")
    path.mkdir(parents=True, exist_ok=True)
    rankings = {mode: {} for mode in MODES}
    for mode in MODES:
        with gzip.open(path / f"{mode}.scores.jsonl.gz", "wt", encoding="utf-8") as output:
            for qid, dense_run in dense.items():
                sparse_run = sparse[qid]
                dense_scores = dict(dense_run[:k])
                sparse_impacts = dict(sparse_run[:k])
                if mode == "dense":
                    hits = dense_run[:k]
                elif mode == "sparse":
                    hits = sparse_run[:k]
                else:
                    hits = fuse(dense_run, sparse_run, k)
                rankings[mode][qid] = [docid for docid, _ in hits]
                for rank, (docid, score) in enumerate(hits, 1):
                    impact = sparse_impacts.get(docid)
                    output.write(json.dumps({
                        "query_id": qid, "docid": docid, "rank": rank, "score": score,
                        "dense_score": dense_scores.get(docid), "sparse_impact": impact,
                        "sparse_score": None if impact is None else impact / 10_000,
                    }) + "\n")
        _write_json(path / f"{mode}.json", rankings[mode])
    return rankings


def _lengths(data: Path, lang: str, checkpoint: Path) -> dict[str, int]:
    from itertools import islice
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    docs = iter_docs(data, lang)
    sizes = {}
    while batch := list(islice(docs, 16)):
        tokens = tokenizer(
            [text for _, text in batch], truncation=False, return_length=True, verbose=False
        )["length"]
        sizes.update((docid, length) for (docid, _), length in zip(batch, tokens, strict=True))
    return sizes


def make_fixture(
    data: Path, out: Path, lang: str, splits: list[str], *,
    lengths: dict[str, int] | None = None,
) -> list[str]:
    """Select four judged queries per split and a corpus containing their judgments."""
    out.mkdir(parents=True, exist_ok=True)
    qrels_dir = out / "qrels"
    qrels_dir.mkdir(exist_ok=True)
    required = set()
    for split in splits:
        texts = queries(data, lang, split)
        judgments = read_qrels(data / "qrels", lang, split)
        selected = list(judgments)[:4]
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for qid in selected:
                output.write(json.dumps({"query_id": qid, "query": texts[qid]}) + "\n")
        with (qrels_dir / f"qrels.mldr-v1.0-{lang}-{split}.tsv").open("w", encoding="utf-8") as output:
            for qid in selected:
                for docid, grade in judgments[qid].items():
                    required.add(docid)
                    output.write(f"{qid}\tQ0\t{docid}\t{grade}\n")

    if lengths is None:
        candidates = []
        for docid, _ in iter_docs(data, lang):
            if docid not in required:
                candidates.append(docid)
            if len(candidates) >= max(0, 24 - len(required)):
                break
        selected_ids = required | set(candidates[:max(0, 24 - len(required))])
    else:
        if len(lengths) < 150:
            raise ValueError("Pilot requires at least 150 documents")
        ordered = sorted(lengths, key=lambda docid: (lengths[docid], docid))
        required.add(ordered[-1])
        selected_ids = set()
        for bucket in np.array_split(ordered, 3):
            group = required.intersection(bucket)
            if len(group) > 50:
                raise ValueError("Pilot judgments exceed the 50-document budget in one length group")
            others = [docid for docid in bucket if docid not in group]
            needed = 50 - len(group)
            group.update(others[index] for index in np.linspace(0, len(others) - 1, needed, dtype=int))
            selected_ids.update(group)
    ids = []
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as output:
        for docid, text in iter_docs(data, lang):
            if docid in selected_ids:
                ids.append(docid)
                output.write(json.dumps({"docid": docid, "text": text}) + "\n")
    if set(ids) != selected_ids:
        raise ValueError("Fixture references documents outside the corpus")
    return ids


def _reports(run_dir: Path, manifest: dict) -> None:
    records = manifest["metrics"]
    dataset = manifest.get("dataset", "mldr")
    languages = MUPLER_LANGUAGES if dataset == "mupler" else LANGUAGES
    macro = {}
    for split in SPLITS:
        by_lang = records.get(split, {})
        if set(by_lang) == set(languages):
            macro[split] = {
                mode: macro_average({lang: by_lang[lang][mode] for lang in languages})
                for mode in MODES
            }
    _write_json(run_dir / "metrics.json", {"by_split": records, "macro": macro})
    if dataset != "mldr" or manifest["kind"] != "full" or manifest["document_max_length"] != 8192:
        return
    report = [
        "# MLDR test nDCG@10", "",
        "Delta = Our Result − Paper Result. Scores use the 0–100 scale.", "",
        "| Language | Mode | Paper Result | Our Result | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for lang in ("hi", "ko", "fr"):
        for mode in MODES:
            paper = PAPER_NDCG[lang][mode]
            result = records.get("test", {}).get(lang, {}).get(mode)
            ours = "—" if result is None else f"{result['nDCG@10']:.2f}"
            delta = "—" if result is None else f"{result['nDCG@10'] - paper:+.2f}"
            report.append(f"| {LANGUAGE_NAMES[lang]} | {mode.title()} | {paper:.1f} | {ours} | {delta} |")
    report.extend([
        "", "Corpus counts and dataset SHA-256 values are in manifest.json.",
        "[Paper v5, Table 3](https://arxiv.org/html/2402.03216v5#S4.T3)", "",
    ])
    (run_dir / "paper-comparison.md").write_text("\n".join(report), encoding="utf-8")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mldr", "mupler"), default="mldr")
    parser.add_argument("--data", type=Path, default=Path("../clean_data"))
    parser.add_argument("--languages", choices=sorted(SUPPORTED_LANGUAGES), nargs="+")
    parser.add_argument("--splits", choices=SPLITS, nargs="+")
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/cache"))
    parser.add_argument("--checkpoint-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--document-batch-size", type=int, default=1)
    parser.add_argument("--document-max-length", type=int, choices=[512, 2048, 8192], default=8192)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.dataset_languages = MUPLER_LANGUAGES if args.dataset == "mupler" else LANGUAGES
    args.dataset_splits = ("test",) if args.dataset == "mupler" else SPLITS
    args.languages = args.languages or (list(MUPLER_LANGUAGES) if args.dataset == "mupler" else ["hi"])
    args.splits = args.splits or list(args.dataset_splits)
    if set(args.languages) - set(args.dataset_languages) or set(args.splits) - set(args.dataset_splits):
        parser.error(f"Invalid languages or splits for {args.dataset}")
    if min(args.query_batch_size, args.document_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if args.pilot and (args.languages != ["hi"] or args.splits != ["dev"]):
        parser.error("Use --pilot with --languages hi --splits dev")
    return args


def main() -> None:
    args = _parse_args()
    counts = validate(args.data, languages=args.dataset_languages, splits=args.dataset_splits)
    checkpoint = encode.download_checkpoint(args.checkpoint_cache)
    device = encode._device()
    if args.pilot and not device.startswith("cuda"):
        raise RuntimeError("The pilot requires a CUDA GPU")
    java = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True)
    kind = "smoke" if args.smoke else "pilot" if args.pilot else "full"
    run_id = f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True)
    print(f"Run output: {run_dir.resolve()}", flush=True)
    manifest = {
        "kind": kind, "status": "partial", "revision": checkpoint.name, "dataset": args.dataset,
        "versions": encode._versions(), "python": platform.python_version(),
        "java": (java.stderr or java.stdout).strip(), "device": device,
        "document_max_length": args.document_max_length, "query_max_length": encode.QUERY_MAX_LENGTH,
        "query_batch_size": args.query_batch_size, "document_batch_size": args.document_batch_size,
        "dense_query_precision": "fp32",
        "corpus_and_sparse_query_precision": "fp16" if device.startswith("cuda") else "fp32",
        "counts": counts, "metrics": {}, "caches": {}, "languages": args.languages, "splits": args.splits,
        "dataset_sha256": {
            path.relative_to(args.data).as_posix(): encode._file_hash(path)
            for path in [args.data / "corpus.jsonl"]
            + [args.data / f"{split}.jsonl" for split in args.splits]
            + [args.data / "qrels" / f"qrels.mldr-v1.0-{lang}-{split}.tsv"
               for lang in args.languages for split in args.splits]
        },
    }
    source_path = args.data / "source.json"
    if args.dataset == "mupler" and source_path.is_file():
        manifest["dataset_source"] = json.loads(source_path.read_text(encoding="utf-8"))
    manifest_path = run_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    if args.smoke:
        manifest["dense_query_parity"] = encode.check_dense_query_parity(checkpoint)
        manifest["sparse_score_parity"] = encode.check_sparse_score_parity(checkpoint)
        _write_json(manifest_path, manifest)
    for lang in dict.fromkeys(args.languages):
        start = perf_counter()
        lengths = _lengths(args.data, lang, checkpoint) if args.pilot else None
        root = args.data
        cache_root = args.cache_dir
        ids = []
        profile = {} if args.pilot else None
        if kind != "full":
            root = run_dir / "fixtures" / lang
            cache_root = run_dir / "cache"
            ids = make_fixture(args.data, root, lang, list(dict.fromkeys(args.splits)), lengths=lengths)
            _write_json(root / "selected-docids.json", ids)
        cache = encode.build_cache(
            root, lang, checkpoint, cache_root, document_batch_size=args.document_batch_size,
            document_max_length=args.document_max_length, profile=profile,
        )
        manifest["caches"][lang] = str(cache)
        matrix = np.load(cache / "dense.npy", mmap_mode="r", allow_pickle=False)
        docids = json.loads((cache / "docids.json").read_text(encoding="utf-8"))
        for split in dict.fromkeys(args.splits):
            print(f"Searching {lang}/{split} ({len(docids)} documents)", flush=True)
            encoded = list(encode.encode_queries(
                queries(root, lang, split).items(), checkpoint=checkpoint,
                query_batch_size=args.query_batch_size,
            ))
            dense = {qid: search_dense(matrix, docids, vector, 1000) for qid, vector, _ in encoded}
            sparse = search_sparse(cache, {qid: weights for qid, _, weights in encoded}, 1000)
            rankings = write_rankings(run_dir / split / lang, dense, sparse)
            manifest["metrics"].setdefault(split, {})[lang] = {
                mode: evaluate(ranking, lang, split, root / "qrels")
                for mode, ranking in rankings.items()
            }
            _write_json(manifest_path, manifest)
            _reports(run_dir, manifest)
        if profile is not None:
            seconds = profile["encode_seconds"]
            tokens = sum(min(lengths[docid], args.document_max_length) for docid in ids)
            profile.update(
                tokens=tokens, documents_per_second=len(ids) / seconds, tokens_per_second=tokens / seconds,
                pipeline_seconds=perf_counter() - start,
                cache_bytes=sum(path.stat().st_size for path in cache.rglob("*") if path.is_file()),
                output_bytes=sum(path.stat().st_size for path in run_dir.glob("*/*/*.json*")),
            )
            _write_json(run_dir / "pilot.json", profile)
    manifest["status"] = "complete"
    _write_json(manifest_path, manifest)
    _reports(run_dir, manifest)
    print(f"Finished: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
