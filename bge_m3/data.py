"""Load a local retrieval corpus and check its query and qrels coverage."""

import json
from collections.abc import Iterator
from pathlib import Path

LANGUAGES = ("fr", "hi", "ko")
MUPLER_LANGUAGES = ("el", "en", "es", "fi", "fr", "it", "lt", "lv", "nl", "pl", "pt", "sk", "sl", "sv")
SUPPORTED_LANGUAGES = set(LANGUAGES) | set(MUPLER_LANGUAGES)
SPLITS = ("dev", "test")


def _records(
    path: Path, id_field: str, text_field: str, prefix: str, languages=SUPPORTED_LANGUAGES
) -> Iterator[tuple[str, str, str]]:
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            location = f"{path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{location}: expected a JSON object")

            record_id = record.get(id_field)
            text = record.get(text_field)
            parts = record_id.split("-", 2) if isinstance(record_id, str) else []
            if (
                len(parts) != 3
                or parts[0] != prefix
                or parts[1] not in languages
                or not parts[2]
                or any(char.isspace() for char in record_id)
            ):
                raise ValueError(f"{location}: invalid {id_field} {record_id!r}")
            if not isinstance(text, str):
                raise ValueError(f"{location}: {record_id} requires a string {text_field}")
            if record_id in seen:
                raise ValueError(f"{location}: duplicate {id_field} {record_id}")
            seen.add(record_id)
            yield parts[1], record_id, text


def iter_docs(root: Path, lang: str) -> Iterator[tuple[str, str]]:
    """Stream document IDs and text for one language in corpus order."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {lang}")
    for row_lang, docid, text in _records(root / "corpus.jsonl", "docid", "text", "doc"):
        if row_lang == lang:
            yield docid, text


def queries(root: Path, lang: str, split: str) -> dict[str, str]:
    """Load query text for one language and split."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {lang}")
    if split not in SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    return {
        qid: text
        for row_lang, qid, text in _records(root / f"{split}.jsonl", "query_id", "query", "q")
        if row_lang == lang
    }


def _check_qrels(path: Path, query_ids: set[str], doc_ids: set[str]) -> None:
    covered = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                qid, _, docid, relevance = line.split()
                int(relevance)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid qrels row {line.strip()!r}") from exc
            if qid not in query_ids:
                raise ValueError(f"{location}: query {qid} is outside this language/split")
            if docid not in doc_ids:
                raise ValueError(f"{location}: document {docid} is outside this language/corpus")
            covered.add(qid)

    missing = query_ids - covered
    if missing:
        raise ValueError(f"{path}: missing qrels for {min(missing)} ({len(missing)} queries)")
    if not covered:
        raise ValueError(f"{path}: no judgments")


def validate(root: Path, *, languages=LANGUAGES, splits=SPLITS) -> dict:
    """Check the dataset's qrels files and return corpus and query counts."""
    doc_ids = {lang: set() for lang in languages}
    for lang, docid, _ in _records(root / "corpus.jsonl", "docid", "text", "doc", doc_ids):
        doc_ids[lang].add(docid)

    query_counts = {}
    for split in splits:
        query_ids = {lang: set() for lang in languages}
        for lang, qid, _ in _records(root / f"{split}.jsonl", "query_id", "query", "q", query_ids):
            query_ids[lang].add(qid)
        for lang in languages:
            path = root / "qrels" / f"qrels.mldr-v1.0-{lang}-{split}.tsv"
            _check_qrels(path, query_ids[lang], doc_ids[lang])
        query_counts[split] = {lang: len(ids) for lang, ids in query_ids.items()}

    return {
        "corpus": {lang: len(ids) for lang, ids in doc_ids.items()},
        "queries": query_counts,
    }
