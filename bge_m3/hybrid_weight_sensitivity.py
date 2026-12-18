"""Evaluate French test rankings over hybrid weights using saved BGE-M3 hits."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from evaluate import evaluate, read_qrels
from fusion import fuse


ROOT = Path(__file__).resolve().parent
ALPHAS = tuple(i / 10 for i in range(1, 10))
K = 1000
LANG = "fr"
SPLIT = "test"
QRELS_NAME = f"qrels.mldr-v1.0-{LANG}-{SPLIT}.tsv"


def load_hits(run_path: Path, mode: str) -> dict[str, list[tuple[str, float]]]:
    """Load raw dense scores or raw integer sparse impacts in saved rank order."""
    rankings = json.loads((run_path / f"{mode}.json").read_text(encoding="utf-8"))
    hits = {qid: [] for qid in rankings}
    with gzip.open(run_path / f"{mode}.scores.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            qid, docid, score = row["query_id"], row["docid"], row["score"]
            query_hits = hits[qid]
            if row["rank"] != len(query_hits) + 1 or not math.isfinite(score):
                raise ValueError(f"Invalid {mode} score row for {qid}")
            query_hits.append((docid, score))
    for qid, query_hits in hits.items():
        docids = [docid for docid, _ in query_hits]
        if docids != rankings[qid] or len(docids) > K or len(docids) != len(set(docids)):
            raise ValueError(f"Incomplete or invalid {mode} hits for {qid}")
        if mode == "dense" and len(docids) != K:
            raise ValueError(f"Expected {K} dense hits for {qid}")
    return hits


def analyze(dataset: str, run_dir: Path, qrels_dir: Path) -> list[dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["kind"] != "full":
        raise ValueError(f"Expected a complete full run: {run_dir}")
    if manifest.get("dataset", "mldr") != dataset.lower():
        raise ValueError(f"Wrong dataset in {run_dir}")
    qrels_path = qrels_dir / QRELS_NAME
    expected_hash = manifest["dataset_sha256"][f"qrels/{QRELS_NAME}"]
    if hashlib.sha256(qrels_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Qrels differ from the original run: {qrels_path}")

    run_path = run_dir / SPLIT / LANG
    dense = load_hits(run_path, "dense")
    sparse = load_hits(run_path, "sparse")
    qrels = read_qrels(qrels_dir, LANG, SPLIT)
    if dense.keys() != sparse.keys() or dense.keys() != qrels.keys():
        raise ValueError(f"Query coverage differs in {dataset}")
    if len(qrels) != manifest["counts"]["queries"][SPLIT][LANG]:
        raise ValueError(f"Query count differs from the original {dataset} run")

    original = manifest["metrics"][SPLIT][LANG]["hybrid"]
    original_rankings = json.loads((run_path / "hybrid.json").read_text(encoding="utf-8"))
    rows = []
    for alpha in ALPHAS:
        rankings = {
            qid: [docid for docid, _ in fuse(dense[qid], sparse[qid], K, alpha=alpha)]
            for qid in dense
        }
        metrics = evaluate(rankings, LANG, SPLIT, qrels_dir)
        if alpha == 0.2:
            if rankings != original_rankings or any(
                not math.isclose(value, original[metric], rel_tol=0, abs_tol=1e-9)
                for metric, value in metrics.items()
            ):
                raise ValueError(f"Baseline alpha=0.2 does not reproduce {dataset}")
            print(f"{dataset}: alpha=0.2 matches all original rankings and metrics")
        rows.append({"dataset": dataset, "language": LANG, "split": SPLIT,
                     "alpha": alpha, "sparse_weight": round(1 - alpha, 1),
                     "nDCG@10": metrics["nDCG@10"]})
    return rows


def save_results(rows: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    with (output / "sensitivity.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8.5, 5.1), layout="constrained")
    for dataset, color, marker in (("MLDR", "#1665A7", "o"), ("MuPLeR", "#B85427", "s")):
        series = [row for row in rows if row["dataset"] == dataset]
        ax.plot([row["alpha"] for row in series], [row["nDCG@10"] for row in series],
                marker=marker, linewidth=2, color=color, label=dataset)
    ax.axvline(0.2, color="#777777", linestyle="--", linewidth=1.2, label="Original α = 0.2")
    ax.set(title="BGE-M3 hybrid weight sensitivity — French test queries",
           xlabel="Dense weight α (sparse weight = 1 − α)", ylabel="nDCG@10 (0–100)",
           xticks=ALPHAS)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(output / "sensitivity.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mldr-run", type=Path, default=ROOT / "artifacts/french/runs/full-20261204T084947-5f9de3cc")
    parser.add_argument("--mupler-run", type=Path, default=ROOT / "artifacts/mupler/runs/full-20261213T100400-f64fd49b")
    parser.add_argument("--mldr-qrels", type=Path, default=ROOT.parent / "clean_data/qrels")
    parser.add_argument("--mupler-qrels", type=Path, default=ROOT / "artifacts/mupler/qrels")
    parser.add_argument("--output", type=Path, default=ROOT / "results_hybrid_sensitivity")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output directory.")
    try:
        rows = analyze("MLDR", args.mldr_run, args.mldr_qrels)
        rows.extend(analyze("MuPLeR", args.mupler_run, args.mupler_qrels))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(f"Saved run scores or qrels are missing or invalid: {exc}")
    save_results(rows, args.output)
    for row in rows:
        print(f"{row['dataset']:6}  alpha={row['alpha']:.1f}  nDCG@10={row['nDCG@10']:.4f}")


if __name__ == "__main__":
    main()
