"""Score MLDR rankings with the same metric definitions as the team notebook."""

from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean

METRICS = ("nDCG@10", "Recall@10", "Recall@100", "MRR@10")
PAPER_NDCG = {
    "hi": {"dense": 40.7, "sparse": 49.6, "hybrid": 52.3},
    "ko": {"dense": 42.9, "sparse": 47.9, "hybrid": 53.1},
    "fr": {"dense": 73.8, "sparse": 82.7, "hybrid": 84.2},
}


def read_qrels(qrels_dir: Path, lang: str, split: str) -> dict[str, dict[str, int]]:
    result = defaultdict(dict)
    path = qrels_dir / f"qrels.mldr-v1.0-{lang}-{split}.tsv"
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                qid, _, docid, grade = line.split()
                result[qid][docid] = max(0, int(grade))
    if not result:
        raise ValueError(f"No judgments in {path}")
    return dict(result)


def _dcg(grades: list[int]) -> float:
    return sum(grade / log2(rank + 1) for rank, grade in enumerate(grades[:10], start=1))


def evaluate(rankings: dict[str, list[str]], lang: str, split: str, qrels_dir: Path) -> dict[str, float]:
    qrels = read_qrels(qrels_dir, lang, split)
    unknown = rankings.keys() - qrels.keys()
    if unknown:
        raise ValueError(f"Unknown query in ranking: {min(unknown)}")
    totals = dict.fromkeys(METRICS, 0.0)
    for qid, judgments in qrels.items():
        ranking = rankings.get(qid, [])
        if len(ranking) != len(set(ranking)):
            raise ValueError(f"Duplicate document in ranking for {qid}")
        grades = [judgments.get(docid, 0) for docid in ranking[:100]]
        ideal = sorted(judgments.values(), reverse=True)
        relevant = sum(grade > 0 for grade in ideal)
        if relevant:
            totals["nDCG@10"] += _dcg(grades) / _dcg(ideal)
            totals["Recall@10"] += sum(grade > 0 for grade in grades[:10]) / relevant
            totals["Recall@100"] += sum(grade > 0 for grade in grades) / relevant
        totals["MRR@10"] += next(
            (1 / rank for rank, grade in enumerate(grades[:10], start=1) if grade > 0), 0.0
        )
    return {metric: 100 * total / len(qrels) for metric, total in totals.items()}


def macro_average(by_language: dict[str, dict[str, float]]) -> dict[str, float]:
    metrics = next(iter(by_language.values()))
    return {metric: mean(scores[metric] for scores in by_language.values()) for metric in metrics}
