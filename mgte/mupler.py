"""Chuyển eherra/MuPLeR-retrieval (parquet, chỉ split test) sang layout clean_data của pipeline mGTE.

Script tự chứa: chỉ stdlib + pandas, không import package mgte vì chạy bằng `python -I mgte/mupler.py`
(-I bao gồm -P nên `-m mgte.mupler` không tìm thấy package).
"""
import argparse
import json
from pathlib import Path

REPO = "eherra/MuPLeR-retrieval"
REVISION = "5b011e904f56d91e6ee8855000f4496bacf0d0b5"
LANGS = ("el", "en", "es", "fi", "fr", "it", "lt", "lv", "nl", "pl", "pt", "sk", "sl", "sv")


def _unique_ids(ids: list[str], what: str, lang: str) -> set[str]:
    s = set(ids)
    if len(s) != len(ids):
        raise ValueError(f"[{lang}] {what} id bị trùng ({len(ids) - len(s)} dòng)")
    return s


def convert_lang(lang: str, corpus: list[dict], queries: list[dict], qrels: list[dict]):
    """Row parquet -> (corpus_rows, test_rows, qrels_lines). Giữ thứ tự row, dữ liệu sai thì ValueError."""
    for r in corpus:
        if r.get("title") not in (None, ""):
            raise ValueError(f"[{lang}] doc {r['id']!r} có title khác rỗng: spec giả định title rỗng, cần hỏi lại cách ghép")
    doc_ids = [str(r["id"]) for r in corpus]
    query_ids = [str(r["id"]) for r in queries]
    docs = _unique_ids(doc_ids, "doc", lang)
    qs = _unique_ids(query_ids, "query", lang)

    qrels_qs = {str(r["query-id"]) for r in qrels}
    if qrels_qs != qs:
        raise ValueError(
            f"[{lang}] tập query và tập qrels lệch: {len(qs - qrels_qs)} query không có qrels, "
            f"{len(qrels_qs - qs)} qrels trỏ tới query không có"
        )
    missing = {str(r["corpus-id"]) for r in qrels} - docs
    if missing:
        raise ValueError(f"[{lang}] qrels trỏ tới {len(missing)} doc không có trong corpus, ví dụ {sorted(missing)[:3]}")

    corpus_rows = [{"docid": f"doc-{lang}-{i}", "text": r["text"]} for i, r in zip(doc_ids, corpus)]
    test_rows = [{"query_id": f"q-{lang}-{i}", "query": r["text"]} for i, r in zip(query_ids, queries)]
    qrels_lines = [
        f"q-{lang}-{r['query-id']}\tQ0\tdoc-{lang}-{r['corpus-id']}\t{int(r['score'])}" for r in qrels
    ]
    return corpus_rows, test_rows, qrels_lines


def read_rows(src: Path, config: str) -> list[dict]:
    """Đọc src/{config}/test-*.parquet thành list row."""
    import pandas as pd

    files = sorted((Path(src) / config).glob("test-*.parquet"))
    if not files:
        raise FileNotFoundError(f"không có test-*.parquet trong {Path(src) / config}")
    return [row for f in files for row in pd.read_parquet(f).to_dict("records")]


def _write_text(path: Path, lines) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")


def write_data_dir(out: Path, converted: dict, source: dict) -> None:
    """Ghi corpus.jsonl, test.jsonl (gộp theo thứ tự key), qrels/*.tsv, source.json. Không ghi dev.jsonl."""
    out = Path(out)
    if (out / "corpus.jsonl").exists():
        raise FileExistsError(f"{out / 'corpus.jsonl'} đã tồn tại, không ghi đè")
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    dump = lambda row: json.dumps(row, ensure_ascii=False)
    _write_text(out / "corpus.jsonl", (dump(r) for c, _, _ in converted.values() for r in c))
    _write_text(out / "test.jsonl", (dump(r) for _, t, _ in converted.values() for r in t))
    for lang, (_, _, qrels_lines) in converted.items():
        _write_text(out / "qrels" / f"qrels.mldr-v1.0-{lang}-test.tsv", qrels_lines)
    _write_text(out / "source.json", [json.dumps(source, ensure_ascii=False, indent=2)])


def main(argv: list[str] | None = None, expected: tuple[int, int] = (10000, 200)) -> None:
    ap = argparse.ArgumentParser(description="MuPLeR parquet -> clean_data layout (test split only)")
    ap.add_argument("--src", type=Path, required=True, help="HF snapshot dir of MuPLeR-retrieval")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    args = ap.parse_args(argv)

    converted, stats = {}, {}
    for lang in args.langs:
        corpus, queries, qrels = (read_rows(args.src, f"{lang}-{n}") for n in ("corpus", "queries", "qrels"))
        converted[lang] = convert_lang(lang, corpus, queries, qrels)
        stats[lang] = {"docs": len(corpus), "queries": len(queries), "qrels": len(qrels)}
        if (stats[lang]["docs"], stats[lang]["queries"]) != tuple(expected):
            raise ValueError(f"[{lang}] số doc/query {stats[lang]['docs']}/{stats[lang]['queries']} khác kỳ vọng {expected}")
    write_data_dir(args.out, converted, {"repo": REPO, "revision": REVISION, "langs": stats})


if __name__ == "__main__":
    main()
