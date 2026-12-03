import pytest

from mgte.data import lang_of, load_corpus, load_queries


def test_lang_of():
    assert lang_of("doc-fr-12") == "fr"
    assert lang_of("q-ko-3") == "ko"
    with pytest.raises(ValueError):
        lang_of("doc12")


def test_load_corpus_splits_by_lang(tiny_data):
    corpus = load_corpus(tiny_data, ["fr", "hi"])
    assert set(corpus) == {"fr", "hi"}
    for lang in ("fr", "hi"):
        assert len(corpus[lang]) == 6
        assert all(d.startswith(f"doc-{lang}-") for d in corpus[lang])


def test_load_queries_filters_langs(tiny_data):
    queries = load_queries(tiny_data, "dev", ["fr"])
    assert set(queries) == {"fr"}
    assert len(queries["fr"]) == 2
