import json

import pytest

# Mỗi ngôn ngữ: 6 doc, từ vựng không trùng nhau giữa các doc (kể cả giữa các ngôn ngữ).
# Query q-{lang}-i (i=0..3) chia sẻ từ CHỈ với doc-{lang}-i; doc 4, 5 là nhiễu.
_DOCS = {
    "fr": [
        "chat tapis maison jardin",
        "livre bibliotheque roman auteur",
        "pomme cerise fromage boulangerie",
        "train gare voyage billet",
        "montagne riviere foret nuage",
        "ecole classe tableau crayon",
    ],
    "hi": [
        "naav samudra machhli lehar",
        "roti chawal dal sabzi",
        "ghar angan darwaza chhat",
        "bazaar dukaan sikka vyapari",
        "pahad nadi jungle badal",
        "vidyalaya kaksha takhta kalam",
    ],
}
_QUERIES = {
    "fr": ["chat jardin", "livre auteur", "pomme fromage", "train billet"],
    "hi": ["naav lehar", "roti dal", "ghar chhat", "bazaar sikka"],
}
_SPLIT_IDX = {"dev": (0, 1), "test": (2, 3)}


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@pytest.fixture
def tiny_data(tmp_path):
    """data_dir nhỏ (fr, hi) cùng layout với clean_data/: corpus gộp xen kẽ, dev/test, qrels TSV."""
    corpus = []
    for i in range(6):
        for lang in ("fr", "hi"):  # xen kẽ fr/hi
            corpus.append({"docid": f"doc-{lang}-{i}", "text": _DOCS[lang][i]})
    _write_jsonl(tmp_path / "corpus.jsonl", corpus)

    qrels_dir = tmp_path / "qrels"
    qrels_dir.mkdir()
    for split, idxs in _SPLIT_IDX.items():
        rows = []
        for i in idxs:
            for lang in ("fr", "hi"):
                rel = {"docid": f"doc-{lang}-{i}", "text": _DOCS[lang][i]}
                rows.append({
                    "query_id": f"q-{lang}-{i}",
                    "query": _QUERIES[lang][i],
                    "positive_passages": [rel],
                    "negative_passages": [],
                })
        _write_jsonl(tmp_path / f"{split}.jsonl", rows)
        for lang in ("fr", "hi"):
            with open(qrels_dir / f"qrels.mldr-v1.0-{lang}-{split}.tsv", "w", encoding="utf-8") as f:
                for i in idxs:
                    f.write(f"q-{lang}-{i}\tQ0\tdoc-{lang}-{i}\t1\n")
    return tmp_path
