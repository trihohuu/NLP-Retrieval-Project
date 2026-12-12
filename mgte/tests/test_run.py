import json
import zlib
from pathlib import Path

import numpy as np
import pytest

import mgte.run
from mgte.config import MLDR_HYBRID_ID_W, Config
from mgte.run import main, stage_encode, stage_rerank, stage_search
from mgte.tests.test_rerank import LookupReranker


class BagOfWordsEncoder:
    """Encoder giả: dense = đếm từ theo crc32 % 16 (xác định, không dùng hash() có salt), sparse = {từ: 1.0}."""

    def encode(self, texts):
        dense = np.zeros((len(texts), 16), dtype=np.float32)
        sparse, sparse_id = [], []
        for i, text in enumerate(texts):
            words = text.split()
            for w in words:
                dense[i, zlib.crc32(w.encode("utf-8")) % 16] += 1.0
            norm = np.linalg.norm(dense[i])
            if norm > 0:
                dense[i] /= norm
            sparse.append({w: 1.0 for w in words})
            sparse_id.append({f"id:{w}": 2.0 for w in words})
        return dense, sparse, sparse_id


def _cfg(tiny_data, tmp_path, no_dev=False):
    return Config(
        data_dir=tiny_data,
        work_dir=tmp_path / "w",
        languages=("fr", "hi"),
        top_k=5,
        encode_chunk_size=2,
        rerank_chunk_queries=1,
        no_dev=no_dev,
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
        for v in ("dense", "sparse", "hybrid", "sparse_q", "hybrid_q", "sparse_id", "hybrid_id")
        for lang in ("fr", "hi")
        for split in ("dev", "test")
    ] + [f"rerank.{lang}.test.json" for lang in ("fr", "hi")]
    assert names == sorted(expected)
    assert len(names) == 30

    results = cfg.work_dir / "results"
    rows = json.loads((results / "rows.json").read_text(encoding="utf-8"))
    assert len(rows) == 30
    w_sel = json.loads((results / "w_selection.json").read_text(encoding="utf-8"))
    w_sel_q = json.loads((results / "w_selection_q.json").read_text(encoding="utf-8"))
    assert set(w_sel) == set(w_sel_q) == {"fr", "hi"}
    assert set(w_sel_q["fr"]) == {"w", "grid", "at_edge", "extended"}
    assert w_sel_q["fr"]["w"] in cfg.w_grid
    hq = json.loads((runs / "hybrid_q.fr.test.json").read_text(encoding="utf-8"))["meta"]
    assert hq["w"] == w_sel_q["fr"]["w"]
    w_sel_id = json.loads((results / "w_selection_id.json").read_text(encoding="utf-8"))
    assert set(w_sel_id) == {"fr", "hi"}
    assert set(w_sel_id["fr"]) == {"w", "grid", "at_edge", "extended"}
    hid = json.loads((runs / "hybrid_id.fr.test.json").read_text(encoding="utf-8"))["meta"]
    assert hid["w"] == w_sel_id["fr"]["w"]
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


def test_stage_search_sparse_q_scores_are_quantized(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())  # sparse = {từ: 1.0} -> lượng tử hóa thành 100.0
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    s = json.loads((runs / "sparse.fr.test.json").read_text(encoding="utf-8"))["run"]
    sq = json.loads((runs / "sparse_q.fr.test.json").read_text(encoding="utf-8"))["run"]
    for qid in s:
        assert [d for d, _ in sq[qid]] == [d for d, _ in s[qid]]
        for (_, a), (_, b) in zip(s[qid], sq[qid]):
            assert b == pytest.approx(a * 10_000)


def test_stage_search_sparse_id_uses_id_vectors(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())  # sparse 1.0 -> 100 ; sparse_id 2.0 -> 200
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    sq = json.loads((runs / "sparse_q.fr.test.json").read_text(encoding="utf-8"))["run"]
    sid = json.loads((runs / "sparse_id.fr.test.json").read_text(encoding="utf-8"))["run"]
    for qid in sq:
        assert [d for d, _ in sid[qid]] == [d for d, _ in sq[qid]]
        for (_, a), (_, b) in zip(sq[qid], sid[qid]):
            assert b == pytest.approx(a * 4)


def test_stage_search_hybrid_id_is_dense_plus_w_sparse_id(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    load = lambda name: json.loads((runs / name).read_text(encoding="utf-8"))["run"]
    dense, sid, hid = load("dense.fr.test.json"), load("sparse_id.fr.test.json"), load("hybrid_id.fr.test.json")
    w_id = json.loads((cfg.work_dir / "results" / "w_selection_id.json").read_text(encoding="utf-8"))["fr"]["w"]
    checked = 0
    for qid, ranked in hid.items():
        d, s = dict(dense[qid]), dict(sid[qid])
        for doc, score in ranked:
            if doc in d and doc in s:  # chỉ doc có mặt cả ba top-k
                assert score == pytest.approx(d[doc] + w_id * s[doc], rel=1e-4, abs=1e-6)
                checked += 1
    assert checked > 0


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


def test_stage_rerank_hybrid_id_source(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    stage_rerank(cfg, reranker=LookupReranker(), source="hybrid_id")
    runs = cfg.work_dir / "runs"
    assert not list(runs.glob("rerank.*"))
    assert not (cfg.work_dir / "rerank_cache").exists()
    assert (cfg.work_dir / "rerank_cache_id" / "fr").is_dir()
    for lang in ("fr", "hi"):
        hid = json.loads((runs / f"hybrid_id.{lang}.test.json").read_text(encoding="utf-8"))["run"]
        rid = json.loads((runs / f"rerank_id.{lang}.test.json").read_text(encoding="utf-8"))["run"]
        assert set(rid) == set(hid)
        for q in hid:
            assert {d for d, _ in rid[q]} == {d for d, _ in hid[q][: cfg.top_k]}
    rows = json.loads((cfg.work_dir / "results" / "rows.json").read_text(encoding="utf-8"))
    assert {r["lang"] for r in rows if r["variant"] == "rerank_id"} == {"fr", "hi"}


def test_stage_rerank_rejects_unknown_source(tiny_data, tmp_path):
    with pytest.raises(ValueError):
        stage_rerank(_cfg(tiny_data, tmp_path), reranker=LookupReranker(), source="sparse")


def test_stage_rerank_missing_hybrid_id_run(tiny_data, tmp_path):
    with pytest.raises(FileNotFoundError, match="hybrid_id"):
        stage_rerank(_cfg(tiny_data, tmp_path), reranker=LookupReranker(), source="hybrid_id")


def test_main_rerank_source_passed_to_stage(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(mgte.run, "stage_rerank", lambda cfg, source="hybrid": called.append(source))
    base = ["--stage", "rerank", "--data-dir", str(tmp_path), "--work-dir", str(tmp_path / "w")]
    main(base + ["--rerank-source", "hybrid_id"])
    main(base)
    assert called == ["hybrid_id", "hybrid"]
    with pytest.raises(SystemExit):
        main(base + ["--rerank-source", "bogus"])


def _no_dev_data(tiny_data):
    """Bỏ dev.jsonl và qrels dev của fixture: giống layout MuPLeR (chỉ có test)."""
    (tiny_data / "dev.jsonl").unlink()
    for p in (tiny_data / "qrels").glob("*-dev.tsv"):
        p.unlink()
    return tiny_data


def test_no_dev_end_to_end(tiny_data, tmp_path):
    cfg = _cfg(_no_dev_data(tiny_data), tmp_path, no_dev=True)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    stage_rerank(cfg, reranker=LookupReranker(), source="hybrid_id")
    runs = cfg.work_dir / "runs"
    expected = [
        f"{v}.{lang}.test.json" for v in ("dense", "sparse_id", "hybrid_id", "rerank_id") for lang in ("fr", "hi")
    ]
    assert sorted(p.name for p in runs.glob("*.json")) == sorted(expected)
    assert len(expected) == 8
    assert not list((cfg.work_dir / "encode").glob("*/dev"))
    results = cfg.work_dir / "results"
    w_sel_id = json.loads((results / "w_selection_id.json").read_text(encoding="utf-8"))
    assert w_sel_id["fr"] == {"w": 0.001, "fixed": True, "source": "MLDR dev (mgte/results/w_selection_id.json)"}
    assert set(w_sel_id) == {"fr", "hi"}
    assert not (results / "w_selection.json").exists()
    assert not (results / "w_selection_q.json").exists()
    rows = json.loads((results / "rows.json").read_text(encoding="utf-8"))
    assert len(rows) == 8 and {r["split"] for r in rows} == {"test"}
    assert "paper" not in (results / "results.md").read_text(encoding="utf-8")
    assert "paper" not in (results / "results.csv").read_text(encoding="utf-8")


def test_no_dev_hybrid_id_uses_fixed_w(tiny_data, tmp_path):
    cfg = _cfg(_no_dev_data(tiny_data), tmp_path, no_dev=True)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    load = lambda name: json.loads((runs / name).read_text(encoding="utf-8"))
    assert load("hybrid_id.fr.test.json")["meta"]["w"] == 0.001
    dense, sid, hid = (load(f"{v}.fr.test.json")["run"] for v in ("dense", "sparse_id", "hybrid_id"))
    checked = 0
    for qid, ranked in hid.items():
        d, s = dict(dense[qid]), dict(sid[qid])
        for doc, score in ranked:
            if doc in d and doc in s:  # chỉ doc có mặt cả ba top-k
                assert score == pytest.approx(d[doc] + 0.001 * s[doc], rel=1e-4, abs=1e-6)
                checked += 1
    assert checked > 0


def test_dev_mode_mismatch_raises(tiny_data, tmp_path):
    # data có dev nhưng bật --no-dev
    with pytest.raises(ValueError, match="--no-dev"):
        stage_encode(_cfg(tiny_data, tmp_path, no_dev=True), encoder=BagOfWordsEncoder())
    # data không có dev nhưng quên --no-dev
    cfg = _cfg(_no_dev_data(tiny_data), tmp_path)
    with pytest.raises(ValueError, match="--no-dev"):
        stage_encode(cfg, encoder=BagOfWordsEncoder())
    with pytest.raises(ValueError, match="--no-dev"):
        stage_search(cfg)
    with pytest.raises(ValueError, match="--no-dev"):
        stage_rerank(cfg, reranker=LookupReranker(), source="hybrid_id")


def test_mldr_hybrid_id_w_matches_results():
    path = Path(mgte.__file__).parent / "results" / "w_selection_id.json"
    w_sel = json.loads(path.read_text(encoding="utf-8"))
    for lang in ("fr", "hi", "ko"):
        assert w_sel[lang]["w"] == MLDR_HYBRID_ID_W


def test_main_no_dev_flag(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(mgte.run, "stage_encode", lambda cfg: got.append(cfg.no_dev))
    base = ["--stage", "encode", "--data-dir", str(tmp_path), "--work-dir", str(tmp_path / "w")]
    main(base + ["--no-dev"])
    main(base)
    assert got == [True, False]
