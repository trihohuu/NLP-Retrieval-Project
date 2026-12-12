import copy
import json

import pytest

from mgte import mupler
from mgte.data import load_corpus, load_queries
from mgte.evaluate import evaluate_run

_UUID = {
    "fr": ["aaaaaaaa-0000-0000-0000-000000000001", "aaaaaaaa-0000-0000-0000-000000000002"],
    "el": ["bbbbbbbb-0000-0000-0000-000000000001", "bbbbbbbb-0000-0000-0000-000000000002"],
}
_TEXT = {"fr": ["chat jardin", "livre auteur", "pomme fromage"], "el": ["σπίτι κήπος", "βιβλίο συγγραφέας", "μήλο τυρί"]}


def _rows(lang):
    """Row giống parquet MuPLeR: 3 doc, 2 query, mỗi query 1 qrel (query i -> doc i+1)."""
    corpus = [{"id": str(i + 1), "text": _TEXT[lang][i], "title": ""} for i in range(3)]
    queries = [{"id": _UUID[lang][i], "text": f"query {lang} {i}"} for i in range(2)]
    qrels = [{"query-id": _UUID[lang][i], "corpus-id": str(i + 1), "score": 1} for i in range(2)]
    return corpus, queries, qrels


@pytest.fixture
def converted():
    return {lang: mupler.convert_lang(lang, *_rows(lang)) for lang in ("fr", "el")}


def test_convert_lang_ids_and_qrels():
    corpus_rows, test_rows, qrels_lines = mupler.convert_lang("fr", *_rows("fr"))
    assert corpus_rows[0] == {"docid": "doc-fr-1", "text": "chat jardin"}
    assert [r["docid"] for r in corpus_rows] == ["doc-fr-1", "doc-fr-2", "doc-fr-3"]
    assert test_rows[0] == {"query_id": f"q-fr-{_UUID['fr'][0]}", "query": "query fr 0"}
    assert qrels_lines[0] == f"q-fr-{_UUID['fr'][0]}\tQ0\tdoc-fr-1\t1"
    assert len(test_rows) == 2 and len(qrels_lines) == 2


def _bad_qrels_doc(c, q, r):
    r[0]["corpus-id"] = "999"


def _bad_qrels_query(c, q, r):
    r[0]["query-id"] = "ffffffff-0000-0000-0000-000000000009"


def _query_without_qrels(c, q, r):
    q.append({"id": "cccccccc-0000-0000-0000-000000000003", "text": "orphan"})


def _dup_doc(c, q, r):
    c.append(dict(c[0]))


def _dup_query(c, q, r):
    q.append(dict(q[0]))


def _title(c, q, r):
    c[1]["title"] = "Tiêu đề"


@pytest.mark.parametrize(
    "mutate",
    [_bad_qrels_doc, _bad_qrels_query, _query_without_qrels, _dup_doc, _dup_query, _title],
)
def test_convert_lang_rejects_bad_data(mutate):
    c, q, r = copy.deepcopy(_rows("fr"))
    mutate(c, q, r)
    with pytest.raises(ValueError):
        mupler.convert_lang("fr", c, q, r)


def test_write_data_dir_loads_with_pipeline(tmp_path, converted):
    out = tmp_path / "data"
    mupler.write_data_dir(out, converted, {"repo": mupler.REPO, "revision": mupler.REVISION})
    langs = ["fr", "el"]
    corpus = load_corpus(out, langs)
    queries = load_queries(out, "test", langs)
    assert {l: len(corpus[l]) for l in langs} == {"fr": 3, "el": 3}
    assert {l: len(queries[l]) for l in langs} == {"fr": 2, "el": 2}
    assert corpus["el"]["doc-el-1"] == "σπίτι κήπος"  # ensure_ascii=False, UTF-8
    assert not (out / "dev.jsonl").exists()
    assert b"\r" not in (out / "corpus.jsonl").read_bytes()  # newline="\n" trên Windows

    # run hoàn hảo: mỗi query xếp doc đúng lên đầu
    run = {qid: [(f"doc-fr-{i + 1}", 1.0), ("doc-fr-3", 0.5)] for i, qid in enumerate(queries["fr"])}
    scores = evaluate_run(run, "fr", "test", out / "qrels")
    assert scores["nDCG@10"] == 100.0

    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["revision"] == mupler.REVISION


def test_write_data_dir_refuses_overwrite(tmp_path, converted):
    out = tmp_path / "data"
    mupler.write_data_dir(out, converted, {})
    with pytest.raises(FileExistsError):
        mupler.write_data_dir(out, converted, {})


def _write_parquet_src(src):
    import pandas as pd

    for lang in ("fr", "el"):
        c, q, r = _rows(lang)
        for name, rows in (("corpus", c), ("queries", q), ("qrels", r)):
            d = src / f"{lang}-{name}"
            d.mkdir(parents=True)
            pd.DataFrame(rows).to_parquet(d / "test-00000-of-00001.parquet")


def test_main_end_to_end_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    src, out = tmp_path / "src", tmp_path / "out"
    _write_parquet_src(src)
    mupler.main(["--src", str(src), "--out", str(out), "--langs", "fr", "el"], expected=(3, 2))
    assert (out / "corpus.jsonl").exists() and (out / "test.jsonl").exists()
    assert not (out / "dev.jsonl").exists()
    assert (out / "qrels" / "qrels.mldr-v1.0-fr-test.tsv").exists()
    assert (out / "qrels" / "qrels.mldr-v1.0-el-test.tsv").exists()
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source == {
        "repo": mupler.REPO,
        "revision": mupler.REVISION,
        "langs": {"fr": {"docs": 3, "queries": 2, "qrels": 2}, "el": {"docs": 3, "queries": 2, "qrels": 2}},
    }
    # số doc/query khác expected mặc định (10000, 200) thì dừng, không ghi gì
    with pytest.raises(ValueError):
        mupler.main(["--src", str(src), "--out", str(tmp_path / "out2"), "--langs", "fr", "el"])
    assert not (tmp_path / "out2").exists()


def test_mupler_is_self_contained():
    from pathlib import Path

    code = Path(mupler.__file__).read_text(encoding="utf-8")
    assert "import mgte" not in code and "from mgte" not in code
