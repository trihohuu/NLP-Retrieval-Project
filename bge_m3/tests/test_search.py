import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import search
import numpy as np


class SearchTests(unittest.TestCase):
    def test_sparse_score(self):
        query = {"7": 0.023, "8": 0.2}
        document = {"7": 0.041, "9": 0.5}
        self.assertAlmostEqual(search.sparse_score(query, document), 0.000943)
        self.assertEqual(search.quantize(query), {"7": 3, "8": 20})
        self.assertEqual(search.sparse_score(search.quantize(query), search.quantize(document)), 15)
        self.assertEqual(search.sparse_score({"7": 3, "8": 2}, {"7": 5, "8": 6}), 27)
        self.assertEqual(search.sparse_score(query, {"9": 0.5}), 0)
        self.assertEqual(search.sparse_score({}, document), 0)

    def test_dense_scores_order_and_cutoff(self):
        matrix = np.eye(2, dtype=np.float32)
        ids = ["first", "second"]
        self.assertEqual(search.search_dense(matrix, ids, [0, 1], 1), [("second", 1.0)])
        self.assertEqual(
            search.search_dense(matrix, ids, [0, 1], 9), [("second", 1.0), ("first", 0.0)]
        )
        self.assertEqual(search.search_dense(matrix, ids, [0, 0], 1), [("first", 0.0)])
        self.assertEqual(search.search_dense(matrix, ids, [0, 1], 0), [])

    def test_sparse_run_adapter_and_index_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = make_cache(Path(tmp))
            queries = {"q-hi-0": {"7": 0.023}, "q-hi-1": {"99": 1}, "q-hi-2": {}}
            indexed = []

            def run(module, *args):
                def value(flag):
                    return Path(args[args.index(flag) + 1])

                if module == "pyserini.index.lucene":
                    self.assertTrue({"--impact", "--pretokenized", "--optimize"} <= set(args))
                    self.assertEqual(args[args.index("--language") + 1], "hi")
                    indexed.append((value("--input") / "corpus.jsonl").read_text())
                    value("--index").mkdir()
                    (value("--index") / "segments_1").touch()
                else:
                    self.assertEqual(module, "pyserini.search.lucene")
                    self.assertIn("--impact", args)
                    self.assertEqual(
                        value("--topics").read_text(), "q-hi-0\t7 7 7\nq-hi-1\t" +
                        " ".join(["99"] * 100) + "\nq-hi-2\t0\n"
                    )
                    value("--output").write_text(
                        "q-hi-0 Q0 doc-hi-1 1 15.000000 Anserini\n"
                        "q-hi-0 Q0 doc-hi-0 2 9.000000 Anserini\n"
                    )

            with patch.object(search, "_run_pyserini", side_effect=run):
                expected = {"q-hi-0": [("doc-hi-1", 15.0), ("doc-hi-0", 9.0)],
                            "q-hi-1": [], "q-hi-2": []}
                self.assertEqual(search.search_sparse(cache, queries, 10), expected)
                self.assertEqual(search.search_sparse(cache, queries, 10), expected)
            self.assertEqual(len(indexed), 1)
            self.assertEqual(
                [json.loads(line) for line in indexed[0].splitlines()],
                [
                    {"id": "doc-hi-0", "contents": "", "vector": {"7": 3}},
                    {"id": "doc-hi-1", "contents": "", "vector": {"7": 5}},
                    {"id": "doc-hi-2", "contents": "", "vector": {"11": 3}},
                ],
            )

    @unittest.skipUnless(os.environ.get("BGE_M3_TEST_PYSERINI") == "1", "requires Java and Pyserini")
    def test_real_pyserini_impact(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = search.search_sparse(
                make_cache(Path(tmp)), {"q-hi-0": {"7": 0.023}, "q-hi-1": {"99": 1}, "q-hi-2": {}}, 10
            )
        self.assertEqual(results["q-hi-0"], [("doc-hi-1", 15.0), ("doc-hi-0", 9.0)])
        self.assertEqual(results["q-hi-1"], [])
        self.assertEqual(results["q-hi-2"], [])


def make_cache(cache):
    # Pyserini keeps terms with log(N / df) > 0. The distractor makes df(7) < N.
    (cache / "lexical.jsonl").write_text(
        '{"docid":"doc-hi-0","lexical_weights":{"7":0.023}}\n'
        '{"docid":"doc-hi-1","lexical_weights":{"7":0.041}}\n'
        '{"docid":"doc-hi-2","lexical_weights":{"11":0.023}}\n',
        encoding="utf-8",
    )
    (cache / "manifest.json").write_text(
        json.dumps({"config": {"language": "hi"}, "documents": 3}), encoding="utf-8"
    )
    return cache
