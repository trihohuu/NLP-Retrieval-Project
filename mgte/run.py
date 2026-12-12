"""CLI theo giai đoạn: sanity -> encode -> search -> rerank. Không import torch ở module level."""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from mgte.config import MLDR_HYBRID_ID_W, Config
from mgte.data import load_corpus, load_queries
from mgte.encode import encode_collection, load_encoded
from mgte.evaluate import evaluate_run, load_run, save_run, write_results
from mgte.meta import env_meta
from mgte.rerank import rerank_run
from mgte.search import dense_scores, hybrid_scores, select_w, top_k
from mgte.sparse import quantize, sparse_scores

STAGES = ("sanity", "encode", "search", "rerank")
_METRICS = ("nDCG@10", "Recall@10", "Recall@100", "MRR@10")


def _write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _record(cfg: Config, run, variant: str, lang: str, split: str, extra_meta: dict, rows: list[dict]) -> None:
    """Lưu run kèm meta, chấm điểm và thêm row (thay row cùng variant/split/lang nếu đã có)."""
    meta = {**env_meta(cfg), "variant": variant, "lang": lang, "split": split, **extra_meta}
    save_run(cfg.work_dir / "runs" / f"{variant}.{lang}.{split}.json", run, meta)
    scores = evaluate_run(run, lang, split, cfg.qrels_dir)
    rows[:] = [r for r in rows if (r["variant"], r["split"], r["lang"]) != (variant, split, lang)]
    rows.append({"variant": variant, "split": split, "lang": lang, **{m: scores[m] for m in _METRICS}})


def _encode_metas(cfg: Config) -> dict[str, dict]:
    """lang -> meta của phiên encode (đọc từ encode/{lang}/meta.json), chỉ các lang đã có."""
    metas = {}
    for p in sorted((cfg.work_dir / "encode").glob("*/meta.json")):
        metas[p.parent.name] = _read_json(p, {})
    return metas


def _save_rows(cfg: Config, rows: list[dict]) -> None:
    results = cfg.work_dir / "results"
    _write_json(results / "rows.json", rows)
    write_results(rows, results, {**env_meta(cfg), "encode_meta": _encode_metas(cfg)}, compare_paper=not cfg.no_dev)


def _check_dev_mode(cfg: Config) -> None:
    """Cờ --no-dev phải khớp với data-dir: có dev.jsonl thì không --no-dev, không có thì bắt buộc --no-dev."""
    has_dev = (cfg.data_dir / "dev.jsonl").exists()
    if cfg.no_dev and has_dev:
        raise ValueError(f"--no-dev but {cfg.data_dir} has dev.jsonl: drop --no-dev (MLDR run) or use data without dev")
    if not cfg.no_dev and not has_dev:
        raise ValueError(f"missing {cfg.data_dir / 'dev.jsonl'}: data without dev split (MuPLeR) needs --no-dev")


def stage_sanity(cfg: Config) -> None:
    from mgte.sanity_check import run_sanity  # lazy: cần torch

    result = run_sanity(cfg)
    _write_json(cfg.work_dir / "sanity.json", result)
    if not result["passed"]:
        raise SystemExit(1)


def stage_encode(cfg: Config, encoder=None) -> None:
    _check_dev_mode(cfg)
    splits = ("test",) if cfg.no_dev else ("dev", "test")
    corpus = load_corpus(cfg.data_dir, cfg.languages)
    queries = {split: load_queries(cfg.data_dir, split, cfg.languages) for split in splits}
    for lang in cfg.languages:  # data-dir sai thì thiếu doc/query: báo ngay, trước khi load model
        if not corpus[lang]:
            raise ValueError(f"no docs for lang {lang!r} in {cfg.data_dir}")
        for split in splits:
            if not queries[split][lang]:
                raise ValueError(f"no {split} queries for lang {lang!r} in {cfg.data_dir}")
    if encoder is None:
        from mgte.model import TRMEncoder  # lazy: cần torch

        encoder = TRMEncoder(cfg)
    for lang in cfg.languages:
        collections = {"corpus": corpus[lang], **{split: queries[split][lang] for split in splits}}
        for name, items in collections.items():
            encode_collection(
                list(items), list(items.values()), encoder,
                cfg.work_dir / "encode" / lang / name, cfg.encode_chunk_size,
            )
        _write_json(cfg.work_dir / "encode" / lang / "meta.json", env_meta(cfg))


def _load_split(cfg: Config, lang: str, name: str, expected_ids: list[str]):
    ids, dense, sparse, sparse_id = load_encoded(cfg.work_dir / "encode" / lang / name)
    if ids != expected_ids:  # cache cũ/lạ (ví dụ từ --resume-from) không khớp data-dir
        raise RuntimeError(f"cached ids for {lang}/{name} do not match data in {cfg.data_dir}")
    return dense.astype(np.float32), sparse, sparse_id


_ENCODE_KEYS = ("base_model", "base_revision", "legacy_remote_code")


def _check_encode_meta(cfg: Config, lang: str) -> dict:
    """Meta phiên encode của lang; thiếu hoặc khác model/revision/stack hiện tại thì raise."""
    path = cfg.work_dir / "encode" / lang / "meta.json"
    meta = _read_json(path, None)
    if meta is None:
        raise RuntimeError(f"missing encode meta {path}: run --stage encode first")
    now = env_meta(cfg)
    for key in _ENCODE_KEYS:
        if meta.get(key) != now[key]:
            raise RuntimeError(f"encode meta mismatch for {lang}: {key} encoded with {meta.get(key)!r}, now {now[key]!r}")
    return meta


def _search_no_dev(cfg: Config) -> None:
    """MuPLeR (không có dev): chỉ test; hybrid_id dùng w cố định của MLDR, không chọn w."""
    corpus = load_corpus(cfg.data_dir, cfg.languages)
    queries = load_queries(cfg.data_dir, "test", cfg.languages)
    results = cfg.work_dir / "results"
    rows = _read_json(results / "rows.json", [])
    for lang in cfg.languages:
        encode_meta = _check_encode_meta(cfg, lang)
        doc_ids = list(corpus[lang])
        qids = list(queries[lang])
        d_dense, _, d_sparse_id = _load_split(cfg, lang, "corpus", doc_ids)
        q_dense, _, q_sparse_id = _load_split(cfg, lang, "test", qids)
        dense = dense_scores(q_dense, d_dense)
        sparse_id = sparse_scores(quantize(q_sparse_id), quantize(d_sparse_id))  # như nhánh MLDR: quantize cả q lẫn d
        scores = {
            "dense": dense,
            "sparse_id": sparse_id,
            "hybrid_id": hybrid_scores(dense, sparse_id, MLDR_HYBRID_ID_W),
        }
        for variant, s in scores.items():
            extra = {"encode_meta": encode_meta}
            if variant == "hybrid_id":
                extra["w"] = MLDR_HYBRID_ID_W
            _record(cfg, top_k(s, qids, doc_ids, cfg.top_k), variant, lang, "test", extra, rows)
        w_sel_id = _read_json(results / "w_selection_id.json", {})
        w_sel_id[lang] = {"w": MLDR_HYBRID_ID_W, "fixed": True, "source": "MLDR dev (mgte/results/w_selection_id.json)"}
        _write_json(results / "w_selection_id.json", w_sel_id)
        _save_rows(cfg, rows)


def stage_search(cfg: Config) -> None:
    _check_dev_mode(cfg)
    if cfg.no_dev:
        return _search_no_dev(cfg)
    corpus = load_corpus(cfg.data_dir, cfg.languages)
    queries = {split: load_queries(cfg.data_dir, split, cfg.languages) for split in ("dev", "test")}
    results = cfg.work_dir / "results"
    rows = _read_json(results / "rows.json", [])
    for lang in cfg.languages:
        encode_meta = _check_encode_meta(cfg, lang)
        doc_ids = list(corpus[lang])
        d_dense, d_sparse, d_sparse_id = _load_split(cfg, lang, "corpus", doc_ids)
        d_sparse_q = quantize(d_sparse)  # lượng tử hóa doc đúng một lần cho mỗi lang (spec 5.6b)
        d_sparse_id_q = quantize(d_sparse_id)  # tương tự cho sparse_id (spec 5.6c)
        qids, dense, sparse, sparse_q, sparse_id = {}, {}, {}, {}, {}
        for split in ("dev", "test"):
            qids[split] = list(queries[split][lang])
            q_dense, q_sparse, q_sparse_id = _load_split(cfg, lang, split, qids[split])
            dense[split] = dense_scores(q_dense, d_dense)
            sparse[split] = sparse_scores(q_sparse, d_sparse)  # đúng một lần cho mỗi lang x split
            sparse_q[split] = sparse_scores(quantize(q_sparse), d_sparse_q)
            sparse_id[split] = sparse_scores(quantize(q_sparse_id), d_sparse_id_q)
        sel = select_w(
            dense["dev"], sparse["dev"], qids["dev"], doc_ids, lang,
            cfg.qrels_dir, cfg.w_grid, cfg.w_grid_extended, cfg.top_k,
        )
        w = sel["w"]
        sel_q = select_w(  # chỉ chọn trên dev, cùng lưới w như hybrid
            dense["dev"], sparse_q["dev"], qids["dev"], doc_ids, lang,
            cfg.qrels_dir, cfg.w_grid, cfg.w_grid_extended, cfg.top_k,
        )
        w_q = sel_q["w"]
        sel_id = select_w(  # chỉ chọn trên dev, cùng lưới w như hybrid
            dense["dev"], sparse_id["dev"], qids["dev"], doc_ids, lang,
            cfg.qrels_dir, cfg.w_grid, cfg.w_grid_extended, cfg.top_k,
        )
        w_id = sel_id["w"]
        for split in ("dev", "test"):
            scores = {
                "dense": dense[split],
                "sparse": sparse[split],
                "hybrid": hybrid_scores(dense[split], sparse[split], w),
                "sparse_q": sparse_q[split],
                "hybrid_q": hybrid_scores(dense[split], sparse_q[split], w_q),
                "sparse_id": sparse_id[split],
                "hybrid_id": hybrid_scores(dense[split], sparse_id[split], w_id),
            }
            for variant, s in scores.items():
                run = top_k(s, qids[split], doc_ids, cfg.top_k)
                extra = {"encode_meta": encode_meta}
                if variant == "hybrid":
                    extra["w"] = w
                elif variant == "hybrid_q":
                    extra["w"] = w_q
                elif variant == "hybrid_id":
                    extra["w"] = w_id
                _record(cfg, run, variant, lang, split, extra, rows)
        w_sel = _read_json(results / "w_selection.json", {})
        w_sel[lang] = sel
        _write_json(results / "w_selection.json", w_sel)
        w_sel_q = _read_json(results / "w_selection_q.json", {})
        w_sel_q[lang] = sel_q
        _write_json(results / "w_selection_q.json", w_sel_q)
        w_sel_id = _read_json(results / "w_selection_id.json", {})
        w_sel_id[lang] = sel_id
        _write_json(results / "w_selection_id.json", w_sel_id)
        _save_rows(cfg, rows)


# nguồn ứng viên -> (variant ghi ra, thư mục cache); spec 5.7b
_RERANK_SOURCES = {
    "hybrid": ("rerank", "rerank_cache"),
    "hybrid_id": ("rerank_id", "rerank_cache_id"),
}


def stage_rerank(cfg: Config, reranker=None, source: str = "hybrid") -> None:
    _check_dev_mode(cfg)
    if source not in _RERANK_SOURCES:
        raise ValueError(f"unknown rerank source {source!r}, expected one of {sorted(_RERANK_SOURCES)}")
    variant, cache_name = _RERANK_SOURCES[source]
    runs_dir = cfg.work_dir / "runs"
    first_stage = {}
    for lang in cfg.languages:
        path = runs_dir / f"{source}.{lang}.test.json"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}: run --stage search before --stage rerank")
        first_stage[lang] = load_run(path)
    if reranker is None:
        from mgte.model import CrossEncoderReranker  # lazy: cần torch

        reranker = CrossEncoderReranker(cfg)
    corpus = load_corpus(cfg.data_dir, cfg.languages)
    queries = load_queries(cfg.data_dir, "test", cfg.languages)  # rerank chỉ trên TEST
    rows = _read_json(cfg.work_dir / "results" / "rows.json", [])
    for lang in cfg.languages:
        run = rerank_run(
            first_stage[lang], queries[lang], corpus[lang], reranker,
            cfg.work_dir / cache_name / lang, cfg.rerank_chunk_queries, cfg.top_k,
        )
        _record(cfg, run, variant, lang, "test", {}, rows)
        _save_rows(cfg, rows)


def _copy_tree_no_overwrite(src: Path, dst: Path) -> None:
    for root, _, files in os.walk(src):
        target_dir = dst / Path(root).relative_to(src)
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            target = target_dir / name
            if not target.exists():
                shutil.copy2(Path(root) / name, target)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m mgte.run")
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--langs", nargs="+", default=["fr", "hi", "ko"])
    ap.add_argument("--resume-from", type=Path)
    ap.add_argument("--legacy-remote-code", action="store_true")
    ap.add_argument("--no-dev", action="store_true", help="data không có dev.jsonl (MuPLeR): chỉ test, hybrid_id dùng w cố định")
    ap.add_argument("--rerank-source", choices=sorted(_RERANK_SOURCES), default="hybrid")
    args = ap.parse_args(argv)
    cfg = Config(
        data_dir=args.data_dir,
        work_dir=args.work_dir,
        languages=tuple(args.langs),
        legacy_remote_code=args.legacy_remote_code,
        no_dev=args.no_dev,
    )
    if args.resume_from is not None:
        _copy_tree_no_overwrite(args.resume_from, cfg.work_dir)
    if args.stage == "rerank":
        stage_rerank(cfg, source=args.rerank_source)
    else:
        globals()[f"stage_{args.stage}"](cfg)


if __name__ == "__main__":
    main()
