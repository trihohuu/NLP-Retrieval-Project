"""Opt-in Dense, Sparse and Hybrid comparison with the pinned upstream checkout."""

import json
import os
import runpy
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import encode
from data import LANGUAGES, iter_docs, queries
from fusion import fuse
from run import make_fixture
from search import quantize, search_dense, search_sparse

FLAG_COMMIT = "d04f7989eeec2c6db4ead7c77ddef656f9c9d3aa"


def write_trec(path, runs):
    with path.open("w", encoding="utf-8") as output:
        for qid, hits in runs.items():
            for rank, (docid, score) in enumerate(hits, 1):
                output.write(f"{qid} Q0 {docid} {rank} {score:.6f} fixture\n")


@unittest.skipUnless(os.environ.get("BGE_M3_OFFICIAL_ROOT"), "requires pinned FlagEmbedding checkout")
class OfficialParityTests(unittest.TestCase):
    def test_mldr_ranking_parity(self):
        from datasets import Dataset
        from pyserini.encode import AutoQueryEncoder
        from pyserini.search import faiss as pyserini_faiss
        import torch

        language = os.environ.get("BGE_M3_PARITY_LANGUAGE", "hi")
        self.assertIn(language, LANGUAGES)
        self.assertTrue(torch.cuda.is_available(), "Run official parity on a CUDA GPU")
        self.assertEqual(torch.cuda.device_count(), 1, "Select one GPU with CUDA_VISIBLE_DEVICES")
        checkout = Path(os.environ["BGE_M3_OFFICIAL_ROOT"]).resolve()
        self.assertEqual(subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(), FLAG_COMMIT)
        scripts = checkout / "research/C_MTEB/MLDR"
        dense_index = runpy.run_path(str(scripts / "dense_retrieval/step0-generate_embedding.py"))
        # The official script imports the encoder from the legacy FAISS namespace.
        with patch.object(pyserini_faiss, "AutoQueryEncoder", AutoQueryEncoder, create=True):
            dense_search = runpy.run_path(str(scripts / "dense_retrieval/step1-search_results.py"))
        sparse_encode = runpy.run_path(str(scripts / "sparse_retrieval/step0-encode_query-and-corpus.py"))
        sparse_search = runpy.run_path(str(scripts / "sparse_retrieval/step1-search_results.py"))
        hybrid = runpy.run_path(str(scripts / "hybrid_retrieval/step0-hybrid_search_results.py"))

        output_root = Path("artifacts/parity").resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"{language}-", dir=output_root))
        print(f"Parity artifacts: {out}", flush=True)
        fixture = out / "fixture"
        data = Path(os.environ.get("BGE_M3_DATA", "../clean_data"))
        make_fixture(data, fixture, language, ["dev"])
        docs = list(iter_docs(fixture, language))
        query_text = queries(fixture, language, "dev")
        checkpoint = encode.download_checkpoint(Path("artifacts/models"))
        self.assertEqual(encode._versions().get("FlagEmbedding_commit"), FLAG_COMMIT)

        cache = encode.build_cache(fixture, language, checkpoint, out / "cache", document_batch_size=1)
        encoded = list(encode.encode_queries(query_text.items(), checkpoint=checkpoint, query_batch_size=1))
        ids = json.loads((cache / "docids.json").read_text(encoding="utf-8"))
        matrix = np.load(cache / "dense.npy", allow_pickle=False)
        q_weights = {qid: weights for qid, _, weights in encoded}
        k = 3
        our_dense = {qid: search_dense(matrix, ids, vec, k) for qid, vec, _ in encoded}
        our_sparse = search_sparse(cache, q_weights, k)
        write_trec(out / "our-dense.trec", our_dense)
        write_trec(out / "our-sparse.trec", our_sparse)

        corpus = Dataset.from_dict({"id": [x[0] for x in docs], "content": [x[1] for x in docs]})
        q_dataset = Dataset.from_dict({"id": list(query_text), "content": list(query_text.values())})
        model = dense_index["get_model"](dense_index["ModelArgs"](encoder=str(checkpoint), fp16=True))
        index, ref_ids = dense_index["generate_index"](model, corpus, max_passage_length=8192, batch_size=1)
        del model
        model = dense_search["get_query_encoder"](dense_search["ModelArgs"](encoder=str(checkpoint)))
        ref_dense = {}
        for qid, text in query_text.items():
            vector = np.asarray(model.encode(text), dtype=np.float32).reshape(1, -1)
            scores, positions = index.search(vector, k)
            ref_dense[qid] = [(ref_ids[i], float(score)) for i, score in zip(positions[0], scores[0])]
        del model
        write_trec(out / "official-dense.trec", ref_dense)

        model = sparse_encode["get_model"](sparse_encode["ModelArgs"](encoder=str(checkpoint), fp16=True))
        ref_docs = sparse_encode["encode_corpus"](model, corpus, corpus_batch_size=1)
        ref_topics = sparse_encode["encode_queries"](model, q_dataset, batch_size=1)
        del model
        sparse_encode["save_result"](ref_topics, ref_docs, str(out / "official-sparse-input"))
        reference_dir = out / "official-sparse-input"

        def checked_command(command):
            _, *args = shlex.split(command)
            return subprocess.run([sys.executable, *args], check=True).returncode

        with patch("os.system", side_effect=checked_command):
            sparse_search["generate_index"](
                language, reference_dir / "corpus", reference_dir / "index", threads=1,
            )
            sparse_search["search_and_save_results"](
                reference_dir / "index", reference_dir / "query_embd.tsv",
                out / "official-sparse.trec", threads=1, hits=k,
            )
        read_run = hybrid["get_search_result_dict"]
        ref_dense_run = read_run(str(out / "official-dense.trec"), top_k=k)
        ref_sparse_run = read_run(str(out / "official-sparse.trec"), top_k=k)
        hybrid["save_hybrid_results"](
            ref_sparse_run, ref_dense_run, str(out / "official-hybrid.trec"),
            top_k=k, dense_weight=0.2, sparse_weight=0.8,
        )
        ref_hybrid = read_run(str(out / "official-hybrid.trec"), top_k=k)
        ours_hybrid = {qid: fuse(our_dense[qid], our_sparse[qid], k) for qid in query_text}
        write_trec(out / "our-hybrid.trec", ours_hybrid)

        with (cache / "lexical.jsonl").open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        self.assertEqual(
            {row["docid"]: quantize(row["lexical_weights"]) for row in rows},
            {row["id"]: row["vector"] for row in ref_docs},
        )
        for topic in ref_topics:
            qid, tokens = topic.rstrip("\n").split("\t")
            actual = {token: count for token, count in quantize(q_weights[qid]).items() if count}
            self.assertCountEqual(tokens.split(), [
                token for token, count in actual.items() for _ in range(count)
            ] or ["0"])
        for qid in query_text:
            with self.subTest(qid=qid, artifacts=out):
                self.assert_hits(our_dense[qid], ref_dense[qid])
                self.assertEqual(our_sparse[qid], ref_sparse_run.get(qid, []))
                self.assert_hits(ours_hybrid[qid], ref_hybrid.get(qid, []))
                self.assert_hits(
                    fuse(ref_dense_run[qid], ref_sparse_run.get(qid, []), k),
                    ref_hybrid.get(qid, []), atol=1e-6, rtol=0,
                )

        # Hand-built runs exercise exact ties and contributions from only one branch.
        dense, sparse = {"q": [("A", 0.5), ("B", 1.0)]}, {"q": [("C", 2500), ("A", 5000)]}
        tied = out / "official-tie.trec"
        hybrid["save_hybrid_results"](sparse, dense, str(tied), top_k=k)
        self.assert_hits(fuse(dense["q"], sparse["q"], k), read_run(str(tied))["q"], atol=1e-6, rtol=0)

    def assert_hits(self, actual, expected, atol=1e-4, rtol=1e-4):
        self.assertEqual([docid for docid, _ in actual], [docid for docid, _ in expected])
        np.testing.assert_allclose(
            [score for _, score in actual], [score for _, score in expected], atol=atol, rtol=rtol,
        )
