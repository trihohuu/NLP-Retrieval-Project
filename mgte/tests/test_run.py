import json
import zlib

import numpy as np
import pytest

import mgte.run
from mgte.config import Config
from mgte.run import main, stage_encode, stage_rerank, stage_search
from mgte.tests.test_rerank import LookupReranker


class BagOfWordsEncoder:
    """Encoder giả: dense = đếm từ theo crc32 % 16 (xác định, không dùng hash() có salt), sparse = {từ: 1.0}."""

    def encode(self, texts):
        dense = np.zeros((len(texts), 16), dtype=np.float32)
        sparse = []
        for i, text in enumerate(texts):
            words = text.split()
            for w in words:
                dense[i, zlib.crc32(w.encode("utf-8")) % 16] += 1.0
            norm = np.linalg.norm(dense[i])
            if norm > 0:
                dense[i] /= norm
            sparse.append({w: 1.0 for w in words})
        return dense, sparse


def _cfg(tiny_data, tmp_path):
    return Config(
        data_dir=tiny_data,
        work_dir=tmp_path / "w",
        languages=("fr", "hi"),
        top_k=5,
        encode_chunk_size=2,
        rerank_chunk_queries=1,
    )


def _run_all(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    stage_rerank(cfg, reranker=LookupReranker())
    return cfg


def test_end_to_end_tiny(tiny_data, tmp_path):
    cfg = _run_all(tiny_data, tmp_path)
    runs = cfg.work_dir / "runs"
    names = sorted(p.name for p in runs.glob("*.json"))
    expected = [
        f"{v}.{lang}.{split}.json"
        for v in ("dense", "sparse", "hybrid")
        for lang in ("fr", "hi")
        for split in ("dev", "test")
    ] + [f"rerank.{lang}.test.json" for lang in ("fr", "hi")]
    assert names == sorted(expected)
    assert len(names) == 14

    results = cfg.work_dir / "results"
    rows = json.loads((results / "rows.json").read_text(encoding="utf-8"))
    assert len(rows) == 14
    assert set(json.loads((results / "w_selection.json").read_text(encoding="utf-8"))) == {"fr", "hi"}
    sparse_fr = next(r for r in rows if (r["variant"], r["split"], r["lang"]) == ("sparse", "test", "fr"))
    assert sparse_fr["nDCG@10"] == pytest.approx(100.0)
    for name in ("results.csv", "results.md", "meta.json"):
        assert (results / name).exists()

    for p in runs.glob("*.json"):
        meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
        assert meta["base_revision"] == cfg.base_revision
        if not p.name.startswith("rerank."):  # điểm dense/sparse/hybrid sinh từ phiên encode
            assert meta["encode_meta"]["base_revision"] == cfg.base_revision
    results_meta = json.loads((results / "meta.json").read_text(encoding="utf-8"))
    assert set(results_meta["encode_meta"]) == {"fr", "hi"}


def test_stage_search_keeps_languages_separate(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    run = json.loads((cfg.work_dir / "runs" / "hybrid.fr.test.json").read_text(encoding="utf-8"))["run"]
    assert run and all(q.startswith("q-fr-") for q in run)
    assert all(d.startswith("doc-fr-") for ranked in run.values() for d, _ in ranked)


def test_stage_search_rejects_stale_cache(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    corpus = tiny_data / "corpus.jsonl"
    lines = corpus.read_text(encoding="utf-8").splitlines()
    corpus.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")  # bỏ doc-fr-5, doc-hi-5
    with pytest.raises(RuntimeError, match="ids"):
        stage_search(cfg)


def test_stage_search_rejects_encode_meta_mismatch(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    meta_path = cfg.work_dir / "encode" / "fr" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["base_revision"] = "other"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="other"):
        stage_search(cfg)
    meta_path.unlink()
    with pytest.raises(RuntimeError, match="missing encode meta"):
        stage_search(cfg)


def test_main_resume_from_copies(tmp_path, monkeypatch):
    src, work = tmp_path / "src", tmp_path / "work"
    (src / "encode" / "fr" / "corpus").mkdir(parents=True)
    (src / "encode" / "fr" / "corpus" / "chunk_00000.npz").write_bytes(b"new")
    (src / "keep.txt").write_bytes(b"from-src")
    work.mkdir()
    (work / "keep.txt").write_bytes(b"existing")
    called = []
    monkeypatch.setattr(mgte.run, "stage_sanity", lambda cfg: called.append(cfg))
    main(["--stage", "sanity", "--data-dir", str(tmp_path), "--work-dir", str(work),
          "--resume-from", str(src), "--langs", "fr", "--legacy-remote-code"])
    assert (work / "encode" / "fr" / "corpus" / "chunk_00000.npz").read_bytes() == b"new"
    assert (work / "keep.txt").read_bytes() == b"existing"
    assert len(called) == 1
    assert called[0].languages == ("fr",) and called[0].legacy_remote_code is True
