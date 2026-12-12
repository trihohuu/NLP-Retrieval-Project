import json
import re
from pathlib import Path
from typing import Sequence

_ID_RE = re.compile(r"^(?:doc|q)-([^-]+)-.+$")


def lang_of(identifier: str) -> str:
    """'doc-fr-12' -> 'fr', 'q-ko-3' -> 'ko'. Sai dạng thì ValueError."""
    m = _ID_RE.match(identifier)
    if m is None:
        raise ValueError(f"malformed id: {identifier!r}")
    return m.group(1)


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_corpus(data_dir: Path, langs: Sequence[str]) -> dict[str, dict[str, str]]:
    """lang -> {docid: text}, giữ thứ tự dòng trong corpus.jsonl."""
    out: dict[str, dict[str, str]] = {lang: {} for lang in langs}
    for row in _read_jsonl(Path(data_dir) / "corpus.jsonl"):
        lang = lang_of(row["docid"])
        if lang in out:
            out[lang][row["docid"]] = row["text"]
    return out


def load_queries(data_dir: Path, split: str, langs: Sequence[str]) -> dict[str, dict[str, str]]:
    """lang -> {query_id: query} của split ('dev' hoặc 'test')."""
    out: dict[str, dict[str, str]] = {lang: {} for lang in langs}
    for row in _read_jsonl(Path(data_dir) / f"{split}.jsonl"):
        lang = lang_of(row["query_id"])
        if lang in out:
            out[lang][row["query_id"]] = row["query"]
    return out
