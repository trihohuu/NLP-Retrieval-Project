import ast
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluate import evaluate, macro_average
import run


class EvaluateTests(unittest.TestCase):
    def test_missing_ranking_and_notebook_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qrels.mldr-v1.0-hi-dev.tsv").write_text(
                "q-hi-0 Q0 doc-hi-0 2\nq-hi-1 Q0 doc-hi-1 1\n", encoding="utf-8"
            )
            for second in ({}, {"q-hi-1": []}):
                rankings = {"q-hi-0": ["doc-hi-0"], **second}
                metrics = evaluate(rankings, "hi", "dev", root)
                self.assertEqual(set(metrics.values()), {50.0})
                self.assertEqual(metrics, notebook_evaluator()(rankings, "hi", "dev", root))
            graded = {"q-hi-0": ["doc-hi-1", "doc-hi-0"], "q-hi-1": ["doc-hi-1"]}
            self.assertEqual(evaluate(graded, "hi", "dev", root),
                             notebook_evaluator()(graded, "hi", "dev", root))

    def test_macro_gives_each_language_equal_weight(self):
        self.assertEqual(
            macro_average({"hi": {"nDCG@10": 5}, "ko": {"nDCG@10": 10}, "fr": {"nDCG@10": 90}}),
            {"nDCG@10": 35.0},
        )

    def test_ranking_and_component_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            run.write_rankings(path, {"q": [("A", 0.5), ("B", 1.0)]},
                               {"q": [("C", 2500), ("A", 5000)]})
            self.assertEqual(json.loads((path / "hybrid.json").read_text()), {"q": ["A", "C", "B"]})
            with gzip.open(path / "hybrid.scores.jsonl.gz", "rt", encoding="utf-8") as source:
                rows = [json.loads(line) for line in source]
            self.assertEqual([row["rank"] for row in rows], [1, 2, 3])
            self.assertEqual([row["docid"] for row in rows], ["A", "C", "B"])
            self.assertIsNone(rows[1]["dense_score"])
            self.assertIsNone(rows[2]["sparse_score"])
            for row in rows:
                self.assertAlmostEqual(
                    row["score"], 0.2 * (row["dense_score"] or 0) + 0.8 * (row["sparse_score"] or 0)
                )

    def test_cli_exports_full_test_report_with_fake_model_and_sparse_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            (data / "qrels").mkdir(parents=True)
            langs = ("fr", "hi", "ko")
            (data / "corpus.jsonl").write_text("".join(
                json.dumps({"docid": f"doc-{lang}-0", "text": lang}) + "\n" for lang in langs
            ), encoding="utf-8")
            for split in ("dev", "test"):
                (data / f"{split}.jsonl").write_text("".join(
                    json.dumps({"query_id": f"q-{lang}-0", "query": lang}) + "\n" for lang in langs
                ), encoding="utf-8")
                for lang in langs:
                    (data / "qrels" / f"qrels.mldr-v1.0-{lang}-{split}.tsv").write_text(
                        f"q-{lang}-0\tQ0\tdoc-{lang}-0\t1\n", encoding="utf-8"
                    )
            cache = root / "cache"
            cache.mkdir()
            np.save(cache / "dense.npy", np.array([[1, 0]], dtype=np.float32))
            (cache / "docids.json").write_text('["doc-hi-0"]', encoding="utf-8")
            runs = root / "runs"
            argv = ["run.py", "--data", str(data), "--languages", "hi", "--splits", "test",
                    "--runs-dir", str(runs)]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run.encode, "download_checkpoint", return_value=Path("a" * 40)),
                patch.object(run.encode, "_device", return_value="cpu"),
                patch.object(run.encode, "_versions", return_value={"torch": "fake"}),
                patch.object(run.subprocess, "run", return_value=SimpleNamespace(stderr="Java 21")),
                patch.object(run.encode, "build_cache", return_value=cache),
                patch.object(run.encode, "encode_queries", return_value=[("q-hi-0", [1, 0], {})]),
                patch.object(run, "search_sparse", return_value={"q-hi-0": [("doc-hi-0", 2500)]}),
            ):
                run.main()
            output = next(runs.iterdir())
            self.assertIn("| Hindi | Hybrid | 52.3 | 100.00 | +47.70 |",
                          (output / "paper-comparison.md").read_text(encoding="utf-8"))
            self.assertIn("| Korean | Dense | 42.9 | — | — |",
                          (output / "paper-comparison.md").read_text(encoding="utf-8"))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["metrics"]["test"]["hi"]["hybrid"]["nDCG@10"], 100.0)
            self.assertTrue((output / "test/hi/hybrid.scores.jsonl.gz").is_file())


def notebook_evaluator():
    notebook = Path(__file__).resolve().parents[2] / "loadDF_and_gradeYpred.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(cell["source"]) for cell in cells
                  if "def evaluate_document_rankings(" in "".join(cell["source"]))
    module = ast.parse(source)
    module.body = [node for node in module.body if isinstance(node, (ast.ImportFrom, ast.FunctionDef))]
    namespace = {}
    exec(compile(module, str(notebook), "exec"), namespace)
    return namespace["evaluate_document_rankings"]
