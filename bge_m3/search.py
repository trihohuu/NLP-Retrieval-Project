"""Dense dot-product search and MLDR-compatible sparse impact search."""

import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from filelock import FileLock

from encode import _file_hash

Hit = tuple[str, float]


def sparse_score(
    query: Mapping[str, float | int], document: Mapping[str, float | int]
) -> float | int:
    """Sum weight products for shared token IDs in the input's score units."""
    return sum(weight * document[token] for token, weight in query.items() if token in document)


def quantize(weights: Mapping[str, float]) -> dict[str, int]:
    """Convert BGE-M3 lexical weights to the integer impacts used by MLDR."""
    return {token: math.ceil(weight * 100) for token, weight in weights.items()}


def search_dense(
    matrix: np.ndarray, docids: Sequence[str], qvec: np.ndarray, k: int
) -> list[Hit]:
    """Return the top k dense hits, breaking ties in corpus order."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    query = np.asarray(qvec, dtype=np.float32)
    if query.ndim != 1 or matrix.shape != (len(docids), query.size):
        raise ValueError("Dense matrix must align with docids and the query vector")
    if not k:
        return []
    scores = matrix @ query
    order = np.argsort(-scores, kind="stable")[:k]
    return [(docids[i], float(scores[i])) for i in order]


def _run_pyserini(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def _get_impact_index(cache: Path, language: str) -> Path:
    lexical = cache / "lexical.jsonl"
    index_root = cache / "impact-index-v1"
    index_root.mkdir(exist_ok=True)
    index = index_root / _file_hash(lexical)
    if index.is_dir():
        return index

    with tempfile.TemporaryDirectory(dir=index_root) as temp:
        stage = Path(temp)
        corpus = stage / "corpus"
        corpus.mkdir()
        with lexical.open(encoding="utf-8") as source, (corpus / "corpus.jsonl").open(
            "w", encoding="utf-8"
        ) as output:
            for line in source:
                row = json.loads(line)
                impact_doc = {
                    "id": row["docid"],
                    "contents": "",
                    "vector": quantize(row["lexical_weights"]),
                }
                output.write(json.dumps(impact_doc) + "\n")
        staged_index = stage / "index"
        _run_pyserini(
            "pyserini.index.lucene",
            "--language", language,
            "--collection", "JsonVectorCollection",
            "--input", str(corpus),
            "--index", str(staged_index),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", "1",
            "--impact", "--pretokenized", "--optimize",
        )
        if not any(staged_index.glob("segments_*")):
            raise RuntimeError("Pyserini did not write a committed Lucene index")
        staged_index.rename(index)
    return index


def search_sparse(
    cache: Path, queries_by_id: Mapping[str, Mapping[str, float]], k: int
) -> dict[str, list[Hit]]:
    """Return ranked sparse hits with raw impact scores, including empty query results."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    results: dict[str, list[Hit]] = {qid: [] for qid in queries_by_id}
    if not results or not k:
        return results

    with FileLock(cache / "build.lock"):
        manifest_path = cache / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Corpus cache is incomplete: {cache}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index = _get_impact_index(cache, manifest["config"]["language"])
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            topics = Path(temp) / "topics.tsv"
            run = Path(temp) / "run.trec"
            with topics.open("w", encoding="utf-8", newline="\n") as output:
                for qid, weights in queries_by_id.items():
                    if not qid or any(char.isspace() for char in qid):
                        raise ValueError(f"Invalid TREC query ID: {qid!r}")
                    tokens = [
                        token for token, impact in quantize(weights).items() for _ in range(impact)
                    ]
                    topic = " ".join(tokens) or "0"
                    output.write(f"{qid}\t{topic}\n")
            _run_pyserini(
                "pyserini.search.lucene",
                "--index", str(index),
                "--topics", str(topics),
                "--output", str(run),
                "--output-format", "trec",
                "--batch", "32",
                "--threads", "1",
                "--hits", str(min(k, manifest["documents"])),
                "--impact",
            )
            with run.open(encoding="utf-8") as source:
                for line in source:
                    qid, _, docid, _, score, _ = line.split()
                    results[qid].append((docid, float(score)))
    return results
