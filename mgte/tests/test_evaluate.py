import json

import pytest

from mgte.evaluate import evaluate_run, load_run, save_run, write_results


def test_evaluate_run_perfect(tiny_data):
    run = {
        "q-fr-0": [("doc-fr-0", 2.0), ("doc-fr-1", 1.0)],
        "q-fr-1": [("doc-fr-1", 2.0), ("doc-fr-2", 1.0)],
    }
    m = evaluate_run(run, "fr", "dev", tiny_data / "qrels")
    assert m["nDCG@10"] == pytest.approx(100.0)
    assert m["MRR@10"] == pytest.approx(100.0)


def test_save_load_roundtrip(tmp_path):
    run = {"q1": [("d1", 0.5), ("d2", 0.25)], "q2": [("d3", 1.0)]}
    path = tmp_path / "sub" / "run.json"
    save_run(path, run, {"model": "x"})
    assert load_run(path) == run
    assert "meta" in json.loads(path.read_text(encoding="utf-8"))
    assert not path.with_name("run.json.tmp").exists()


def test_write_results_md_has_paper_column(tmp_path):
    rows = [{"variant": "hybrid", "split": "test", "lang": "fr", "nDCG@10": 90.0,
             "Recall@10": 95.0, "Recall@100": 99.0, "MRR@10": 88.0}]
    meta = {"base_revision": "abc", "torch": "2.x"}
    write_results(rows, tmp_path, meta)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "90.0 (paper 88.6, +1.4)" in md
    assert "- base_revision: abc" in md
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == meta
    assert "—" in md  # các ô chưa có (dense, sparse, rerank) hiển thị "—", không lỗi
    assert (tmp_path / "results.csv").read_text(encoding="utf-8").splitlines()[0] == (
        "variant,split,lang,nDCG@10,Recall@10,Recall@100,MRR@10"
    )


def test_write_results_quantized_rows(tmp_path):
    rows = [
        {"variant": v, "split": "test", "lang": "fr",
         "nDCG@10": 88.0, "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0}
        for v in ("sparse", "sparse_q", "hybrid_q")
    ]
    write_results(rows, tmp_path, {})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| sparse_q | 88.0 (paper 88.4, -0.4) |" in md
    assert "| hybrid_q | 88.0 (paper 88.6, -0.6) |" in md
    names = [line.split("|")[1].strip() for line in md.splitlines()[2:7]]
    assert names == ["dense", "sparse", "hybrid", "sparse_q", "hybrid_q"]


def test_write_results_id_rows(tmp_path):
    rows = [{"variant": v, "split": "test", "lang": "fr", "nDCG@10": 88.0,
             "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0} for v in ("sparse_id", "hybrid_id")]
    write_results(rows, tmp_path, {})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| sparse_id | 88.0 (paper 88.4, -0.4) |" in md
    assert "| hybrid_id | 88.0 (paper 88.6, -0.6) |" in md


def test_write_results_rerank_id_row(tmp_path):
    rows = [{"variant": "rerank_id", "split": "test", "lang": "fr", "nDCG@10": 90.0,
             "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0}]
    write_results(rows, tmp_path, {})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| rerank_id | 90.0 (paper 89.6, +0.4) |" in md


def _row(variant, lang, v):
    return {"variant": variant, "split": "test", "lang": lang, "nDCG@10": v,
            "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0}


def test_write_results_no_paper_mode(tmp_path):
    rows = [_row("dense", "fr", 80.0), _row("hybrid_id", "el", 70.0)]
    write_results(rows, tmp_path, {}, compare_paper=False)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| variant | fr | el |" in md
    assert "| dense | 80.0 | — |" in md
    assert "| hybrid_id | — | 70.0 |" in md
    assert "paper" not in md


def test_write_results_extra_langs_order(tmp_path):
    rows = [_row("dense", lang, 50.0) for lang in ("sv", "en", "fr", "ko")]
    write_results(rows, tmp_path, {}, compare_paper=True)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| variant | fr | ko | en | sv |" in md
    dense = next(l for l in md.splitlines() if l.startswith("| dense |"))
    fr, ko, en, sv = [c.strip() for c in dense.strip("|").split("|")[1:]]
    assert "(paper" in fr and "(paper" in ko
    assert "(paper" not in en and "(paper" not in sv
    assert en == "50.0" and sv == "50.0"
