import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from mgte.evaluate import Run


class Reranker(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """pairs = [(query_text, doc_text)]; trả về điểm theo đúng thứ tự đầu vào."""
        ...


def _chunk_path(out_dir: Path, i: int) -> Path:
    return out_dir / f"chunk_{i:05d}.json"


def _load_chunk(path: Path, expected: dict[str, list[str]]) -> Run | None:
    """Run của chunk nếu cache khớp (qid và tập docid từng qid); file hỏng/sai cấu trúc -> None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if set(data) != set(expected):
            return None
        if any(set(d for d, _ in data[q]) != set(docs) for q, docs in expected.items()):
            return None
        return {q: [(d, float(s)) for d, s in data[q]] for q in expected}
    except (OSError, ValueError, TypeError):  # ValueError gồm JSONDecodeError/UnicodeDecodeError
        return None


def _write_chunk(path: Path, run: Run) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({q: [[d, s] for d, s in r] for q, r in run.items()}), encoding="utf-8")
    os.replace(tmp, path)


def rerank_run(
    first_stage: Run,
    queries: dict[str, str],
    corpus: dict[str, str],
    reranker: Reranker,
    out_dir: Path,
    chunk_queries: int,
    top_k: int,
) -> Run:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qids = sorted(first_stage)
    n_chunks = (len(qids) + chunk_queries - 1) // chunk_queries
    merged: Run = {}
    for i in range(n_chunks):
        chunk_qids = qids[i * chunk_queries : (i + 1) * chunk_queries]
        cands = {q: [d for d, _ in first_stage[q][:top_k]] for q in chunk_qids}
        path = _chunk_path(out_dir, i)
        run = _load_chunk(path, cands)
        if run is None:
            pairs = [(queries[q], corpus[d]) for q in chunk_qids for d in cands[q]]
            # một lần score cho cả chunk: reranker tự gom batch theo độ dài
            scores = reranker.score(pairs).tolist() if pairs else []
            if len(scores) != len(pairs):  # thiếu/thừa điểm sẽ gán lệch điểm cho doc
                raise RuntimeError(f"reranker returned {len(scores)} scores for {len(pairs)} pairs")
            run, k = {}, 0
            for q in chunk_qids:
                sc = scores[k : k + len(cands[q])]
                k += len(cands[q])
                # sorted ổn định: hòa điểm giữ thứ tự của first stage
                run[q] = sorted(zip(cands[q], sc), key=lambda t: -t[1])
            _write_chunk(path, run)
            print(f"{datetime.now().isoformat(timespec='seconds')} {out_dir} chunk {i + 1}/{n_chunks}: {len(pairs)} pairs", flush=True)
        merged.update(run)
    # chunk cũ từ lần chạy với chunk_queries khác sẽ làm lệch cache
    for p in out_dir.glob("chunk_[0-9]*.json"):
        m = re.fullmatch(r"chunk_(\d+)\.json", p.name)
        if m and int(m.group(1)) >= n_chunks:
            p.unlink()
    return merged
