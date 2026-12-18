"""CPU smoke and unit tests for SKD 24h round: B25 config/loss, dev split, fusion locking, and budget guards."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from bge_m3_repro.budget_tracker import (
    BudgetGuardExceeded,
    assess_round_feasibility,
    check_stage_budget_guard,
    load_or_init_budget_state,
    verify_round_completeness,
)
from bge_m3_repro.checkpoint_utils import write_checksums
from bge_m3_repro.config import LANGUAGES, TrainingConfig
from bge_m3_repro.data_prep import LeakageError
from bge_m3_repro.fast_eval_mldr import compute_eval_cache_fingerprint
from bge_m3_repro.losses import compute_m3_loss_reference
from bge_m3_repro.metrics import fuse_hybrid_all
from bge_m3_repro.skd24_eval import (
    build_dev_split,
    build_or_load_dev_split,
    compute_sparse_diagnostics_on_subset,
    evaluate_skd24_test_half,
    fuse_skd24_candidate_scores,
    select_and_lock_fusion_weight,
)
from bge_m3_repro.train_m3 import (
    verify_baseline_pair_compatibility,
    verify_compatible_checkpoint_config,
)


def _make_dummy_ckpt(
    ckpt_dir: Path,
    phase: str,
    global_step: int,
    cfg: TrainingConfig,
    manifest_sha: str,
    skd_active_forwards: int = 0,
    skd_alpha: float = 0.0,
) -> Path:
    (ckpt_dir / "encoder").mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "encoder" / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "sparse_linear.pt").write_bytes(b"sp")
    (ckpt_dir / "colbert_linear.pt").write_bytes(b"cb")
    (ckpt_dir / "training_state.pt").write_bytes(b"ts")
    meta = {
        "phase": phase,
        "global_step": global_step,
        "batch_cursor": global_step * cfg.gradient_accumulation_steps,
        "forward_step": global_step * cfg.gradient_accumulation_steps,
        "use_self_distill": skd_alpha > 0.0,
        "self_distill_start_step": -1 if skd_alpha > 0.0 else 0,
        "skd_alpha": skd_alpha,
        "skd_active_forwards": skd_active_forwards,
        "manifest_sha256": manifest_sha,
        "config": cfg.to_dict(),
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_checksums(ckpt_dir)
    return ckpt_dir


class TestSKD24(unittest.TestCase):
    def test_reference_loss_alpha_0_25_50(self) -> None:
        dense = [[2.0, 0.5, -1.0], [0.4, 1.3, -0.2]]
        sparse = [[1.0, 0.0, -0.5], [-0.1, 0.7, 0.2]]
        colbert = [[1.5, 0.2, 0.0], [0.5, 0.9, -0.3]]
        targets = [0, 1]

        res0 = compute_m3_loss_reference(dense, sparse, colbert, targets, use_self_distill=False)
        res50 = compute_m3_loss_reference(dense, sparse, colbert, targets, use_self_distill=True, skd_alpha=0.5)
        res25 = compute_m3_loss_reference(dense, sparse, colbert, targets, use_self_distill=True, skd_alpha=0.25)

        self.assertAlmostEqual(res25["l0"], res0["l0"], places=12)
        self.assertAlmostEqual(res25["l1"], res50["l1"], places=12)
        self.assertAlmostEqual(res25["loss"], 0.75 * res25["l0"] + 0.25 * res25["l1"], places=12)
        self.assertAlmostEqual(res25["loss"], 0.5 * (res0["loss"] + res50["loss"]), places=12)

    def test_checkpoint_compatibility_verification(self) -> None:
        cfg = TrainingConfig(total_updates=300, passage_max_len=512, per_device_train_batch_size=2, gradient_accumulation_steps=8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = _make_dummy_ckpt(root / "shared_30", "shared", 30, cfg, "sha_ok", 0, 0.0)
            br_a = _make_dummy_ckpt(root / "a_300", "branch_a", 300, cfg, "sha_ok", 0, 0.0)
            res = verify_baseline_pair_compatibility(shared, br_a, cfg, "sha_ok")
            self.assertEqual(res["shared"]["global_step"], 30)
            self.assertEqual(res["branch_a"]["global_step"], 300)

            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(shared, cfg, "sha_other")

            bad_cfg = TrainingConfig(total_updates=300, passage_max_len=1024, per_device_train_batch_size=2, gradient_accumulation_steps=8)
            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(shared, bad_cfg, "sha_ok")

    def test_dev_split_300_plus_300_and_probe_pinning(self) -> None:
        dev_rows = {
            lang: [{"query_id": f"q-{lang}-{i}", "query": f"query text {lang} {i}"} for i in range(200)]
            for lang in LANGUAGES
        }
        split = build_dev_split(dev_rows)
        self.assertEqual(split["total_selection_queries"], 300)
        self.assertEqual(split["total_test_queries"], 300)
        self.assertEqual(len(split["probe_qids_hi"]), 20)

        hi_sel = set(split["per_lang"]["hi"]["selection_qids"])
        hi_test = set(split["per_lang"]["hi"]["test_qids"])
        for probe_id in [f"q-hi-{i}" for i in range(20)]:
            self.assertIn(probe_id, hi_sel)
            self.assertNotIn(probe_id, hi_test)

        for lang in LANGUAGES:
            sel = set(split["per_lang"][lang]["selection_qids"])
            tst = set(split["per_lang"][lang]["test_qids"])
            self.assertEqual(len(sel), 100)
            self.assertEqual(len(tst), 100)
            self.assertEqual(sel & tst, set())

        # Deterministic reload & tamper detection
        split2 = build_dev_split(dev_rows)
        self.assertEqual(split["split_sha256"], split2["split_sha256"])

        # Duplicate query text across selection and test halves must raise LeakageError
        dup_rows = copy.deepcopy(dev_rows)
        sel_id = split["per_lang"]["ko"]["selection_qids"][0]
        tst_id = split["per_lang"]["ko"]["test_qids"][0]
        sel_row = next(r for r in dup_rows["ko"] if r["query_id"] == sel_id)
        tst_row = next(r for r in dup_rows["ko"] if r["query_id"] == tst_id)
        tst_row["query"] = "  " + sel_row["query"].upper() + "  "
        with self.assertRaises(LeakageError):
            build_dev_split(dup_rows)

    def test_cache_fingerprint_isolation(self) -> None:
        fp_a_dev = compute_eval_cache_fingerprint("ckpt:aaa", "dev", "qsha1", 8192, 512, 1, 8192, 8)
        fp_b_dev = compute_eval_cache_fingerprint("ckpt:bbb", "dev", "qsha1", 8192, 512, 1, 8192, 8)
        fp_a_test = compute_eval_cache_fingerprint("ckpt:aaa", "test", "qsha1", 8192, 512, 1, 8192, 8)
        fp_a_q2 = compute_eval_cache_fingerprint("ckpt:aaa", "dev", "qsha2", 8192, 512, 1, 8192, 8)
        self.assertEqual(len({fp_a_dev, fp_b_dev, fp_a_test, fp_a_q2}), 4)

    def test_fusion_equivalence_tiebreak_and_test_label_invariance(self) -> None:
        cands = ["d1", "d2", "d3"]
        d_sc = [0.80, 0.70, 0.60]
        s_sc = [0.10, 0.90, 0.20]
        m_sc = [0.50, 0.60, 0.95]

        # F(0.50) must match fuse_hybrid_all (0.15 D + 0.50 S + 0.35 M)
        f50 = fuse_skd24_candidate_scores(d_sc, s_sc, m_sc, cands, s=0.50)
        orig = fuse_hybrid_all(
            dict(zip(cands, d_sc)),
            dict(zip(cands, s_sc)),
            dict(zip(cands, m_sc)),
            cands,
        )
        self.assertEqual([x[0] for x in f50], [x[0] for x in orig])
        for (_, v1), (_, v2) in zip(f50, orig):
            self.assertAlmostEqual(v1, v2, places=12)

        # F(0.0) must preserve ranking order of 0.15 D + 0.35 M
        f0 = fuse_skd24_candidate_scores(d_sc, s_sc, m_sc, cands, s=0.0)
        dm_half = sorted(
            [(c, 0.15 * d + 0.35 * m) for c, d, m in zip(cands, d_sc, m_sc)],
            key=lambda x: x[1],
            reverse=True,
        )
        self.assertEqual([x[0] for x in f0], [x[0] for x in dm_half])

        # Tie-breaking & invariance to test-half label changes
        sel_qids = {lang: [f"{lang}_sel_{i}" for i in range(4)] for lang in LANGUAGES}
        raw_a = {lang: {} for lang in LANGUAGES}
        raw_b = {lang: {} for lang in LANGUAGES}
        qrels_1 = {lang: {} for lang in LANGUAGES}
        for lang in LANGUAGES:
            for qid in sel_qids[lang]:
                # Sparse scores identical across candidates -> every s produces identical ranking (exact tie!)
                raw_a[lang][qid] = {"docids": ["p", "n"], "dense": [0.9, 0.2], "sparse_raw": [0.0, 0.0], "colbert": [0.8, 0.3]}
                raw_b[lang][qid] = {"docids": ["p", "n"], "dense": [0.8, 0.2], "sparse_raw": [0.5, 0.5], "colbert": [0.7, 0.3]}
                qrels_1[lang][qid] = {"p": 1}
            # Test-half labels (should never influence selection!)
            qrels_1[lang][f"{lang}_test_0"] = {"p": 1}

        sel_res1 = select_and_lock_fusion_weight(raw_a, raw_b, qrels_1, sel_qids)
        # All s tie -> must pick s=0.50 (closest to 0.50)
        self.assertEqual(sel_res1["locked_s"], 0.50)

        # Mutate test-half qrels completely -> locked_s and selection_table remain identical
        qrels_2 = copy.deepcopy(qrels_1)
        for lang in LANGUAGES:
            qrels_2[lang][f"{lang}_test_0"] = {"n": 1}
        sel_res2 = select_and_lock_fusion_weight(raw_a, raw_b, qrels_2, sel_qids)
        self.assertEqual(sel_res1["locked_s"], sel_res2["locked_s"])
        self.assertEqual(sel_res1["selection_table"], sel_res2["selection_table"])

        # Partial tie between s=0.05 and s=0.20 (both outscore others) -> s=0.20 wins over s=0.05
        raw_tie = {
            lang: {
                qid: {
                    "docids": ["d_good", "d_bad"],
                    "dense": [0.0, 1.0],
                    "sparse_raw": [1.0, 0.0],
                    "colbert": [0.0, 0.0],
                }
                for qid in sel_qids[lang]
            }
            for lang in LANGUAGES
        }
        # For d_good vs d_bad: F(s) = (1-s)*(0.3*0) + s*1 vs (1-s)*(0.3*1) + s*0 => d_good wins iff s > 0.3*(1-s) => s > 0.2307
        # So let's use dense [0.0, 0.1] and colbert [0.0, 0.0]: d_good wins iff s > 0.03*(1-s) => s > 0.0291
        # Wait: then s=0.05, 0.10, 0.20, 0.50 all tie -> 0.50 wins.
        # To tie ONLY {0.05, 0.20} vs 0.50 losing: make 0.50 fail (e.g. a second doc wins at s=0.50) and 0.0 fail!
        raw_partial = {
            lang: {
                qid: {
                    "docids": ["d_target", "d_low_s", "d_high_s"],
                    # d_target: 0.3D+0.7M = 0.5, S = 0.5 -> F(s) = 0.5 for all s
                    # d_low_s:  0.3D+0.7M = 0.6, S = 0.0 -> F(s) = 0.6*(1-s) > 0.5 iff s < 0.1667 (beats target at s=0, 0.05, 0.10)
                    # Wait: we want target to beat d_low_s at s=0.05? Let's just verify tie-break on [0.05, 0.20]:
                    # Make d_low_s beat target at s=0.0; d_high_s beat target at s=0.50:
                    # d_target: DM=0.5, S=0.5 => F(s)=0.5
                    # d_low_s:  DM=0.52, S=0.0 => F(0)=0.52>0.5, F(0.05)=0.494<0.5
                    # d_high_s: DM=0.35, S=0.75 => F(0.20)=0.28+0.15=0.43<0.5, F(0.50)=0.175+0.375=0.55>0.5
                    "dense": [0.5 / 0.3, 0.52 / 0.3, 0.35 / 0.3],
                    "sparse_raw": [0.5, 0.0, 0.75],
                    "colbert": [0.0, 0.0, 0.0],
                }
                for qid in sel_qids[lang]
            }
            for lang in LANGUAGES
        }
        qrels_partial = {lang: {qid: {"d_target": 1} for qid in sel_qids[lang]} for lang in LANGUAGES}
        sel_partial = select_and_lock_fusion_weight(raw_partial, raw_partial, qrels_partial, sel_qids)
        self.assertEqual(sel_partial["locked_s"], 0.20)

        diag = compute_sparse_diagnostics_on_subset(raw_a, sel_qids)
        self.assertEqual(diag["overall"]["pair_zero_rate"], 1.0)
        self.assertEqual(diag["overall"]["query_all_zero_rate"], 1.0)

    def test_h1_h2_h3_test_half_evaluation(self) -> None:
        dev_rows = {
            lang: [{"query_id": f"q-{lang}-{i}", "query": f"query {lang} {i}"} for i in range(10)]
            for lang in LANGUAGES
        }
        manifest = build_dev_split(dev_rows, select_per_lang=5, hi_probe_count=2)
        test_qids = {lang: manifest["per_lang"][lang]["test_qids"] for lang in LANGUAGES}

        pq_a = {lang: {} for lang in LANGUAGES}
        pq_b = {lang: {} for lang in LANGUAGES}
        raw_a = {lang: {} for lang in LANGUAGES}
        raw_b = {lang: {} for lang in LANGUAGES}
        qrels = {lang: {} for lang in LANGUAGES}

        for lang in LANGUAGES:
            for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
                pq_a[lang][method] = {"ndcg@10": {}, "recall@200": {}}
                pq_b[lang][method] = {"ndcg@10": {}, "recall@200": {}}
            for qid in test_qids[lang]:
                qrels[lang][qid] = {"d1": 1}
                pq_a[lang]["hybrid_all"]["ndcg@10"][qid] = 0.40
                pq_b[lang]["hybrid_all"]["ndcg@10"][qid] = 0.50
                pq_a[lang]["dense"]["ndcg@10"][qid] = 0.50
                pq_b[lang]["dense"]["ndcg@10"][qid] = 0.48
                pq_a[lang]["sparse"]["ndcg@10"][qid] = 0.00
                pq_b[lang]["sparse"]["ndcg@10"][qid] = 0.12
                pq_a[lang]["colbert"]["ndcg@10"][qid] = 0.45
                pq_b[lang]["colbert"]["ndcg@10"][qid] = 0.47
                pq_a[lang]["dense_sparse"]["ndcg@10"][qid] = 0.42
                pq_b[lang]["dense_sparse"]["ndcg@10"][qid] = 0.44
                for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
                    pq_a[lang][method]["recall@200"][qid] = 1.0
                    pq_b[lang][method]["recall@200"][qid] = 1.0
                raw_a[lang][qid] = {"docids": ["d1", "d2"], "dense": [0.9, 0.2], "sparse_raw": [0.0, 0.0], "colbert": [0.8, 0.2]}
                raw_b[lang][qid] = {"docids": ["d1", "d2"], "dense": [0.8, 0.2], "sparse_raw": [0.5, 0.1], "colbert": [0.7, 0.2]}

        report, _ = evaluate_skd24_test_half(
            pq_a, pq_b, raw_a, raw_b, qrels, manifest, locked_s=0.10, n_resamples=200, seed=42
        )
        self.assertAlmostEqual(report["H1_hybrid_all_primary"]["observed_macro_delta"], 10.0, places=6)
        self.assertTrue(report["H1_hybrid_all_primary"]["supported"])
        # H2: (0.12 - 0.48) - (0.00 - 0.50) = +0.14 => +14.0
        self.assertAlmostEqual(report["H2_sparse_minus_dense"]["observed_macro_delta"], 14.0, places=6)
        self.assertTrue(report["H2_sparse_minus_dense"]["supported"])
        self.assertEqual(report["H3_locked_fusion_exploratory"]["locked_s"], 0.10)

    def test_budget_guards_missing_ckpt_fallback_and_completeness(self) -> None:
        cfg = TrainingConfig(total_updates=300, passage_max_len=512, per_device_train_batch_size=2, gradient_accumulation_steps=8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bpath = root / "budget_state.json"

            # 1. Start epoch preserved across resumes
            st1 = load_or_init_budget_state(bpath, now_epoch=1000.0, deadline_hours=24.0, remaining_cu=100.0, cu_per_hour=5.0)
            st2 = load_or_init_budget_state(bpath, now_epoch=5000.0, deadline_hours=24.0, remaining_cu=90.0, cu_per_hour=5.0)
            self.assertEqual(st1["round_start_epoch"], 1000.0)
            self.assertEqual(st2["round_start_epoch"], 1000.0)

            shared = _make_dummy_ckpt(root / "shared_30", "shared", 30, cfg, "sha", 0, 0.0)
            br_a = _make_dummy_ckpt(root / "a_300", "branch_a", 300, cfg, "sha", 0, 0.0)
            br_b50 = _make_dummy_ckpt(root / "b50_300", "branch_b", 300, cfg, "sha", 2160, 0.5)

            # 2. Insufficient CU for B25 (16h < 18h) -> fallback to A vs B50 dev (15.5h)
            st_low_cu = load_or_init_budget_state(root / "b_low.json", now_epoch=1000.0, remaining_cu=80.0, cu_per_hour=5.0)
            feas_fb = assess_round_feasibility(st_low_cu, shared, br_a, root / "missing_b25", br_b50, now_epoch=1000.0)
            self.assertEqual(feas_fb["action"], "FALLBACK_A_VS_B50_DEV")

            # 3. Severely insufficient CU (10h) -> FEASIBILITY_STOP
            st_tiny_cu = load_or_init_budget_state(root / "b_tiny.json", now_epoch=1000.0, remaining_cu=50.0, cu_per_hour=5.0)
            feas_stop = assess_round_feasibility(st_tiny_cu, shared, br_a, root / "missing_b25", br_b50, now_epoch=1000.0)
            self.assertEqual(feas_stop["action"], "FEASIBILITY_STOP")

            # 4. Missing shared checkpoint with enough budget (22h) -> needs_retrain_pair=True
            st_ok = load_or_init_budget_state(root / "b_ok.json", now_epoch=1000.0, remaining_cu=115.0, cu_per_hour=5.0)
            feas_retrain = assess_round_feasibility(st_ok, root / "missing_shared", br_a, root / "missing_b25", br_b50, now_epoch=1000.0)
            self.assertEqual(feas_retrain["action"], "PROCEED_B25")
            self.assertTrue(feas_retrain["needs_retrain_pair"])

            # 5. Resume near 24h deadline triggers BudgetGuardExceeded
            with self.assertRaises(BudgetGuardExceeded):
                check_stage_budget_guard(st2, "eval_branch_a_fr", estimated_stage_hours=3.8, reserve_hours=0.25, now_epoch=1000.0 + 21.0 * 3600.0)

            # 6. Completeness guard rejects incomplete artifacts and passes when all exist
            round_dir = root / "round"
            eval_a_dir = round_dir / "eval_a"
            eval_b_dir = round_dir / "eval_b25"
            b25_ckpt = _make_dummy_ckpt(root / "b25_300", "branch_b25", 300, cfg, "sha", 2160, 0.25)
            b25_log = root / "b25_train_log.jsonl"
            b25_log.write_text("{}\n", encoding="utf-8")

            comp0 = verify_round_completeness(round_dir, eval_a_dir, eval_b_dir, b25_ckpt, b25_log)
            self.assertFalse(comp0["complete"])
            self.assertGreater(len(comp0["missing"]), 0)

            round_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                "dev_split_manifest.json",
                "locked_s.json",
                "dev_selection_table.json",
                "h1_h2_h3_report.json",
                "test_per_query_scores.json",
                "budget_state.json",
            ):
                (round_dir / fname).write_text("{}", encoding="utf-8")
            for ev_dir in (eval_a_dir, eval_b_dir):
                (ev_dir / "raw_candidates").mkdir(parents=True, exist_ok=True)
                (ev_dir / "eval_summary.json").write_text("{}", encoding="utf-8")
                (ev_dir / "per_query_scores.json").write_text("{}", encoding="utf-8")
                for lang in LANGUAGES:
                    (ev_dir / "raw_candidates" / f"{lang}.json").write_text("{}", encoding="utf-8")

            comp1 = verify_round_completeness(round_dir, eval_a_dir, eval_b_dir, b25_ckpt, b25_log)
            self.assertTrue(comp1["complete"])
            self.assertEqual(comp1["missing"], [])


if __name__ == "__main__":
    unittest.main()
