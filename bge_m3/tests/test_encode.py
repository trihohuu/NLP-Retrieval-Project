import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import encode
import numpy as np


class RecordingModel:
    def __init__(self, fp16, calls, fail_on=None):
        self.fp16 = fp16
        self.calls = calls
        self.fail_on = fail_on

    def encode(self, texts, **opts):
        self.calls.append((self.fp16, list(texts), opts))
        if self.fail_on in texts:
            raise RuntimeError("interrupted")
        return {
            "dense_vecs": [[0.6, 0.8] for _ in texts] if opts["return_dense"] else None,
            "lexical_weights": [{"7": np.float16(0.25)} for _ in texts] if opts["return_sparse"] else None,
        }


class EncodeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.out = self.root / "cache"
        self.checkpoint = self.root / ("a" * 40)
        self.calls = []
        self.fail_on = None
        stack.enter_context(patch.object(encode, "_device", return_value="cuda:0"))
        stack.enter_context(patch.object(encode, "_versions", return_value={"torch": "fake"}))
        stack.enter_context(patch.object(encode, "_load_model", side_effect=self.load_model))
        with (self.root / "corpus.jsonl").open("w", encoding="utf-8") as corpus:
            for n in range(5):
                corpus.write(json.dumps({"docid": f"doc-hi-{n}", "text": str(n)}) + "\n")

    def load_model(self, checkpoint, *, device, fp16):
        return RecordingModel(fp16, self.calls, self.fail_on)

    def build(self, batch=1):
        return encode.build_cache(
            self.root, "hi", self.checkpoint, self.out,
            document_batch_size=batch, shard_size=2,
        )

    def test_query_batches_and_precision(self):
        rows = ((str(n), str(n)) for n in range(5))
        results = list(encode.encode_queries(rows, checkpoint=self.checkpoint, query_batch_size=4))
        self.assertEqual([qid for qid, _, _ in results], list("01234"))
        self.assertEqual([len(texts) for _, texts, _ in self.calls], [4, 1, 4, 1])
        for i, (fp16, _, opts) in enumerate(self.calls):
            self.assertEqual(fp16, i >= 2)
            self.assertEqual(opts["return_dense"], i < 2)
            self.assertEqual(opts["return_sparse"], i >= 2)
            self.assertFalse(opts["return_colbert_vecs"])
            self.assertEqual((opts["max_length"], opts["batch_size"]), (512, 4))
        np.testing.assert_allclose(np.linalg.norm(results[-1][1]), 1)
        self.assertEqual(results[-1][2], {"7": 0.25})

    def test_resume_reuses_valid_shards_and_rebuilds_only_corruption(self):
        self.fail_on = "2"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.build()
        cache = next(self.out.iterdir())
        (cache / "shards" / "000001.tmp").write_bytes(b"incomplete")
        self.assertFalse((cache / "manifest.json").exists())

        self.fail_on = None
        self.calls.clear()
        self.assertEqual(self.build(batch=2), cache)
        self.assertEqual([texts for _, texts, _ in self.calls], [["2", "3"], ["4"]])
        for fp16, _, opts in self.calls:
            self.assertTrue(fp16 and opts["return_dense"] and opts["return_sparse"])
            self.assertFalse(opts["return_colbert_vecs"])
            self.assertEqual((opts["max_length"], opts["batch_size"]), (8192, 2))
        dense = np.load(cache / "dense.npy")
        ids = json.loads((cache / "docids.json").read_text())
        self.assertEqual(ids, [f"doc-hi-{n}" for n in range(5)])

        self.out = self.root / "clean-cache"
        clean = self.build()
        np.testing.assert_array_equal(dense, np.load(clean / "dense.npy"))
        self.assertEqual((cache / "lexical.jsonl").read_bytes(), (clean / "lexical.jsonl").read_bytes())
        self.out = cache.parent

        (cache / "manifest.json").unlink()
        self.calls.clear()
        self.build()
        self.assertEqual(self.calls, [])
        (cache / "shards" / "000001.zip").write_bytes(b"corrupt")
        self.build(batch=2)
        self.assertEqual([texts for _, texts, _ in self.calls], [["2", "3"]])

    def test_cache_key_changes_with_revision_device_length_and_data(self):
        first = self.build()
        self.checkpoint = self.root / ("b" * 40)
        self.assertNotEqual(self.build(), first)
        self.checkpoint = self.root / ("a" * 40)
        with patch.object(encode, "_device", return_value="cpu"):
            self.calls.clear()
            self.assertNotEqual(self.build(), first)
            self.assertTrue(self.calls)
            self.assertTrue(all(not fp16 for fp16, _, _ in self.calls))
        with patch.object(encode, "DOCUMENT_MAX_LENGTH", 2048):
            self.assertNotEqual(self.build(), first)
        with (self.root / "corpus.jsonl").open("a", encoding="utf-8") as corpus:
            corpus.write('{"docid":"doc-hi-5","text":"5"}\n')
        self.assertNotEqual(self.build(), first)
