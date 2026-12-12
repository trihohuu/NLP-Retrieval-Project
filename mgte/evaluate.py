import csv
import json
import os

from mgte.config import PAPER_NDCG10

# Chép nguyên văn từ loadDF_and_gradeYpred.ipynb (cell "# grade"), ngày 2026-12-04, không sửa logic.
from collections import defaultdict
from math import log2
from pathlib import Path


def evaluate_document_rankings(
    ranked_document_identifiers_by_query,
    language_code,
    query_split,
    relevance_judgment_files_directory="./clean_data/qrels",
):
    def discounted_cumulative_gain_at_10(relevance_grades):
        return sum(
            grade / log2(rank + 1)
            for rank, grade in enumerate(relevance_grades[:10], start=1)
        )

    relevance_judgment_file = (
        Path(relevance_judgment_files_directory)
        / f"qrels.mldr-v1.0-{language_code}-{query_split}.tsv"
    )

    relevance_by_query = defaultdict(dict)
    with relevance_judgment_file.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                query_id, _, document_id, relevance = line.split()
                relevance_by_query[query_id][document_id] = max(0, int(relevance))

    if not relevance_by_query:
        raise ValueError(f"Tệp qrels không có dữ liệu: {relevance_judgment_file}")

    unknown_queries = ranked_document_identifiers_by_query.keys() - relevance_by_query.keys()
    if unknown_queries:
        example = min(unknown_queries)
        raise ValueError(f"Query {example} không có trong {relevance_judgment_file.name}.")

    totals = {"nDCG@10": 0.0, "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0}

    for query_id, relevance_by_document in relevance_by_query.items():
        ranking = ranked_document_identifiers_by_query.get(query_id, [])
        if len(ranking) != len(set(ranking)):
            raise ValueError(f"Query {query_id} có ID bài viết bị lặp.")

        retrieved_grades = [
            relevance_by_document.get(document_id, 0)
            for document_id in ranking[:100]
        ]
        ideal_grades = sorted(relevance_by_document.values(), reverse=True)
        ideal_discounted_gain = discounted_cumulative_gain_at_10(ideal_grades)
        relevant_document_count = sum(grade > 0 for grade in ideal_grades)

        if relevant_document_count:
            totals["nDCG@10"] += (
                discounted_cumulative_gain_at_10(retrieved_grades) / ideal_discounted_gain
            )
            totals["Recall@10"] += sum(
                grade > 0 for grade in retrieved_grades[:10]
            ) / relevant_document_count
            totals["Recall@100"] += sum(
                grade > 0 for grade in retrieved_grades
            ) / relevant_document_count

        totals["MRR@10"] += next(
            (1 / rank for rank, grade in enumerate(retrieved_grades[:10], start=1) if grade > 0),
            0.0,
        )

    return {
        metric: 100 * total / len(relevance_by_query)
        for metric, total in totals.items()
    }


Run = dict[str, list[tuple[str, float]]]  # qid -> [(docid, score)], sắp giảm dần theo score.


def evaluate_run(run: Run, lang: str, split: str, qrels_dir: Path) -> dict[str, float]:
    rankings = {qid: [docid for docid, _ in ranked] for qid, ranked in run.items()}
    return evaluate_document_rankings(rankings, lang, split, qrels_dir)


def save_run(path: Path, run: Run, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "run": {qid: [[docid, float(s)] for docid, s in ranked] for qid, ranked in run.items()},
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_run(path: Path) -> Run:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return {qid: [(docid, float(s)) for docid, s in ranked] for qid, ranked in payload["run"].items()}


_CSV_COLUMNS = ["variant", "split", "lang", "nDCG@10", "Recall@10", "Recall@100", "MRR@10"]
_VARIANTS = ("dense", "sparse", "hybrid", "sparse_q", "hybrid_q", "sparse_id", "hybrid_id", "rerank", "rerank_id")
_LANGS = ("fr", "hi", "ko")


def write_results(rows: list[dict], out_dir: Path, meta: dict, compare_paper: bool = True) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in _CSV_COLUMNS})

    test = {(r["variant"], r["lang"]): r["nDCG@10"] for r in rows if r["split"] == "test"}
    present = {l for _, l in test}
    # fr/hi/ko trước, các ngôn ngữ khác xếp alphabet
    langs = [l for l in _LANGS if l in present] + sorted(present - set(_LANGS))
    lines = [
        "| variant | " + " | ".join(langs) + " |",
        "|---|" + "---|" * len(langs),
    ]
    for variant in _VARIANTS:
        cells = []
        for lang in langs:
            v = test.get((variant, lang))
            if v is None:
                cells.append("—")
            elif compare_paper and lang in PAPER_NDCG10[variant]:
                p = PAPER_NDCG10[variant][lang]
                cells.append(f"{v:.1f} (paper {p:.1f}, {v - p:+.1f})")
            else:
                cells.append(f"{v:.1f}")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    lines += ["", "## Meta", ""] + [f"- {k}: {v}" for k, v in meta.items()]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
