"""Unit tests for leakage checks, Unicode NFC dedup, BM25 fallback, and collision-free manifests."""

import unittest

from bge_m3_repro.data_prep import (
    BM25Index,
    LeakageError,
    build_training_manifest,
    check_leakage_and_clean_train,
    compute_length_and_coverage_stats,
    normalize_text,
    select_passages_for_query,
)


def _ws_tokenize(text: str):
    return normalize_text(text).lower().split()


class TestDataPrep(unittest.TestCase):
    def test_unicode_nfc_and_whitespace_normalization(self) -> None:
        nfd = "e\u0301cole   de\n  Paris"
        nfc = "\u00e9cole de Paris"
        self.assertEqual(normalize_text(nfd), nfc)

    def test_dev_test_overlap_raises(self) -> None:
        dev = [{"query_id": "q1", "query": "bonjour", "positive_passages": []}]
        test = [{"query_id": "q2", "query": "bonjour  ", "positive_passages": []}]
        with self.assertRaises(LeakageError):
            check_leakage_and_clean_train("fr", [], dev, test)

    def test_leakage_isolation_and_bm25_fallback(self) -> None:
        dev = [
            {
                "query_id": "dev_1",
                "query": "dev question",
                "positive_passages": [{"docid": "d_dev_pos", "text": "forbidden dev document"}],
            }
        ]
        test = [
            {
                "query_id": "test_1",
                "query": "test question",
                "positive_passages": [{"docid": "d_test_pos", "text": "forbidden test document"}],
            }
        ]
        train = [
            # Leaked query text
            {
                "query_id": "tr_leak",
                "query": "DEV   question",
                "positive_passages": [{"docid": "d_ok1", "text": "clean doc"}],
                "negative_passages": [],
            },
            # Clean query with leaked negative & duplicate negative & only 1 valid original negative -> needs BM25
            {
                "query_id": "tr_1",
                "query": "alpha beta gamma",
                "positive_passages": [{"docid": "d_pos1", "text": "alpha beta positive doc"}],
                "negative_passages": [
                    {"docid": "d_test_pos", "text": "forbidden test document"},
                    {"docid": "d_dev_copy", "text": "forbidden   dev document"},  # hash match
                    {"docid": "d_pos1", "text": "alpha beta positive doc"},  # same as pos
                    {"docid": "d_neg1", "text": "alpha hard negative one"},
                    {"docid": "d_neg1_dup", "text": "alpha hard negative one"},  # hash dup
                ],
            },
        ]
        corpus = [
            {"docid": "d_dev_pos", "text": "forbidden dev document"},
            {"docid": "d_pos1", "text": "alpha beta positive doc"},
            {"docid": "d_neg1", "text": "alpha hard negative one"},
        ] + [
            {"docid": f"c_{i}", "text": f"alpha gamma corpus document number {i}"}
            for i in range(10)
        ]

        clean_rows, f_ids, f_hashes, report = check_leakage_and_clean_train(
            lang="fr",
            train_rows=train,
            dev_rows=dev,
            test_rows=test,
            dev_qrels={"dev_1": {"d_dev_pos": 1}},
            test_qrels={"test_1": {"d_test_pos": 1}},
            corpus_docids={d["docid"] for d in corpus},
        )
        self.assertEqual(report.dropped_train_leaked_queries, 1)
        self.assertEqual(report.removed_train_negatives, 2)
        self.assertEqual(len(clean_rows), 1)

        bm25 = BM25Index(corpus, tokenize_fn=_ws_tokenize, forbidden_docids=f_ids, forbidden_hashes=f_hashes)
        selected = select_passages_for_query(clean_rows[0], num_negatives=7, bm25_index=bm25)
        self.assertIsNotNone(selected)
        neg_ids = [n["docid"] for n in selected["negs"]]
        self.assertEqual(len(neg_ids), 7)
        self.assertEqual(len(set(neg_ids)), 7)
        self.assertNotIn("d_pos1", neg_ids)
        self.assertNotIn("d_dev_pos", neg_ids)
        self.assertNotIn("d_test_pos", neg_ids)
        self.assertEqual(selected["negs"][0]["source"], "original")
        self.assertTrue(all(n["source"] == "bm25" for n in selected["negs"][1:]))

    def test_manifest_interleaving_and_collision_guard(self) -> None:
        def make_item(lang: str, idx: int, pos_id: str, neg_ids):
            return {
                "query_id": f"{lang}_{idx}",
                "query": f"query {lang} {idx}",
                "pos": {"docid": pos_id, "text": f"text {pos_id}", "text_hash": f"h_{pos_id}"},
                "negs": [
                    {
                        "docid": nid,
                        "text": f"text {nid}",
                        "text_hash": f"h_{nid}",
                        "source": "original",
                    }
                    for nid in neg_ids
                ],
                "all_pos_docids": [pos_id],
                "all_pos_hashes": [f"h_{pos_id}"],
            }

        # Craft hi_0 and hi_1 that collide if paired together, plus hi_2 and hi_3 that don't
        hi_items = [
            make_item("hi", 0, "p_collide", [f"n_0_{j}" for j in range(7)]),
            make_item("hi", 1, "p_hi1", ["p_collide"] + [f"n_1_{j}" for j in range(6)]),
            make_item("hi", 2, "p_hi2", [f"n_2_{j}" for j in range(7)]),
            make_item("hi", 3, "p_hi3", [f"n_3_{j}" for j in range(7)]),
        ]
        ko_items = [make_item("ko", i, f"p_ko_{i}", [f"n_ko_{i}_{j}" for j in range(7)]) for i in range(4)]
        fr_items = [make_item("fr", i, f"p_fr_{i}", [f"n_fr_{i}_{j}" for j in range(7)]) for i in range(4)]

        rows1, meta1 = build_training_manifest(
            {"hi": hi_items, "ko": ko_items, "fr": fr_items},
            queries_per_lang=4,
            batch_size=2,
            seed=42,
        )
        rows2, _ = build_training_manifest(
            {"hi": hi_items, "ko": ko_items, "fr": fr_items},
            queries_per_lang=4,
            batch_size=2,
            seed=42,
        )
        self.assertEqual(rows1, rows2)
        self.assertEqual(meta1["total_batches"], 6)
        # Verify hi -> ko -> fr interleaving
        batch_langs = [rows1[i * 2]["lang"] for i in range(6)]
        self.assertEqual(batch_langs, ["hi", "ko", "fr", "hi", "ko", "fr"])

        # Verify zero in-batch positive/negative collisions
        for b in range(6):
            pair = rows1[b * 2 : b * 2 + 2]
            pos0 = pair[0]["pos"]["docid"]
            pos1 = pair[1]["pos"]["docid"]
            negs0 = {n["docid"] for n in pair[0]["negs"]}
            negs1 = {n["docid"] for n in pair[1]["negs"]}
            self.assertNotIn(pos0, negs1)
            self.assertNotIn(pos1, negs0)

    def test_length_and_coverage_stats(self) -> None:
        items = [
            {
                "query": "alpha omega",
                "pos": {"text": "alpha " + "pad " * 10 + "omega"},
                "negs": [{"text": "alpha " + "pad " * 10}],
            }
        ]
        stats = compute_length_and_coverage_stats(items, tokenize_fn=_ws_tokenize, cutoffs=(4, 20))
        self.assertEqual(stats["num_queries"], 1)
        self.assertEqual(stats["num_passages"], 2)
        # At cutoff 4, 'omega' is lost in pos (1/2 = 0.5), 0 lost in neg -> mean 0.25
        self.assertAlmostEqual(stats["mean_query_overlap_lost_by_cutoff"]["4"], 0.25)
        self.assertAlmostEqual(stats["mean_query_overlap_lost_by_cutoff"]["20"], 0.0)


if __name__ == "__main__":
    unittest.main()
