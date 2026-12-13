import json
import re
import tempfile
import unittest
from pathlib import Path

from data import iter_docs, queries, validate


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "qrels").mkdir()
        self.docs = [
            {"docid": "doc-fr-0", "text": "bonjour"},
            {"docid": "doc-hi-0", "text": "नमस्ते"},
            {"docid": "doc-ko-0", "text": "안녕하세요"},
        ]
        self.write_jsonl("corpus.jsonl", self.docs)
        self.query_rows = [
            {"query_id": f"q-{lang}-0", "query": text, "positive_passages": []}
            for lang, text in [("fr", "où"), ("hi", "कहाँ"), ("ko", "어디")]
        ]
        for split in ("dev", "test"):
            self.write_jsonl(f"{split}.jsonl", self.query_rows)
            for lang in ("fr", "hi", "ko"):
                self.write_qrels(f"q-{lang}-0", f"doc-{lang}-0", lang, split)

    def write_jsonl(self, name, rows):
        (self.root / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def write_qrels(self, qid, docid, lang="fr", split="test"):
        path = self.root / "qrels" / f"qrels.mldr-v1.0-{lang}-{split}.tsv"
        path.write_text(f"{qid}\tQ0\t{docid}\t1\n", encoding="utf-8")

    def test_loads_selected_language_and_preserves_text(self):
        self.assertEqual(list(iter_docs(self.root, "fr")), [("doc-fr-0", "bonjour")])
        self.assertEqual(queries(self.root, "hi", "dev"), {"q-hi-0": "कहाँ"})
        self.assertEqual(
            validate(self.root),
            {
                "corpus": {"fr": 1, "hi": 1, "ko": 1},
                "queries": {
                    "dev": {"fr": 1, "hi": 1, "ko": 1},
                    "test": {"fr": 1, "hi": 1, "ko": 1},
                },
            },
        )

    def test_rejects_duplicate_document(self):
        self.write_jsonl("corpus.jsonl", self.docs + self.docs[:1])
        with self.assertRaisesRegex(ValueError, "doc-fr-0"):
            validate(self.root)

    def test_accepts_mupler_with_only_a_test_split(self):
        root = self.root / "mupler"
        (root / "qrels").mkdir(parents=True)
        (root / "corpus.jsonl").write_text('{"docid":"doc-en-1","text":"text"}\n', encoding="utf-8")
        (root / "test.jsonl").write_text('{"query_id":"q-en-1","query":"query"}\n', encoding="utf-8")
        (root / "qrels/qrels.mldr-v1.0-en-test.tsv").write_text(
            "q-en-1\tQ0\tdoc-en-1\t1\n", encoding="utf-8"
        )
        self.assertEqual(list(iter_docs(root, "en")), [("doc-en-1", "text")])
        self.assertEqual(queries(root, "en", "test"), {"q-en-1": "query"})
        self.assertEqual(
            validate(root, languages=("en",), splits=("test",)),
            {"corpus": {"en": 1}, "queries": {"test": {"en": 1}}},
        )

    def test_rejects_duplicate_query_within_split(self):
        self.write_jsonl("dev.jsonl", self.query_rows + self.query_rows[:1])
        with self.assertRaisesRegex(ValueError, "q-fr-0"):
            queries(self.root, "fr", "dev")

    def test_rejects_unknown_or_cross_language_qrel_ids(self):
        for qid, docid, bad_id in [
            ("q-fr-0", "doc-hi-0", "doc-hi-0"),
            ("q-fr-0", "doc-fr-99", "doc-fr-99"),
            ("q-fr-99", "doc-fr-0", "q-fr-99"),
            ("q-hi-0", "doc-fr-0", "q-hi-0"),
        ]:
            with self.subTest(bad_id=bad_id):
                self.write_qrels(qid, docid)
                with self.assertRaisesRegex(ValueError, re.escape(bad_id)):
                    validate(self.root)

    def test_rejects_query_without_qrels(self):
        self.write_jsonl(
            "test.jsonl", self.query_rows + [{"query_id": "q-fr-1", "query": "quoi"}]
        )
        with self.assertRaisesRegex(ValueError, "q-fr-1"):
            validate(self.root)
