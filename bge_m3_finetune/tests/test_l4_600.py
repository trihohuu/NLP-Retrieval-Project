"""CPU unit tests for L4 600-step scheduling, quartile sampling, auto-resume checks, and reporting."""

import json
import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from bge_m3_repro.checkpoint_utils import linear_warmup_decay_multiplier, write_checksums
from bge_m3_repro.config import LANGUAGES, TrainingConfig
from bge_m3_repro.l4_600 import (
    VN_TZ,
    build_l4_comparison_report,
    evaluate_l4_schedule_budget,
    format_l4_csv_tables,
    format_l4_markdown_report,
    hours_until_vn_deadline,
    sample_quartile_corpus_docs,
    verify_eval_artifacts_completeness,
)
from bge_m3_repro.skd24_eval import build_dev_split
from bge_m3_repro.train_m3 import (
    find_latest_valid_checkpoint,
    verify_compatible_checkpoint_config,
)


def _make_ckpt(
    ckpt_dir: Path,
    phase: str,
    global_step: int,
    cfg: TrainingConfig,
    manifest_sha: str,
    skd_alpha: float = 0.0,
    skd_active_forwards: int = 0,
    precision: str = "bf16",
    batch_cursor: int = None,
) -> Path:
    (ckpt_dir / "encoder").mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "encoder" / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "sparse_linear.pt").write_bytes(b"sp")
    (ckpt_dir / "colbert_linear.pt").write_bytes(b"cb")
    (ckpt_dir / "training_state.pt").write_bytes(b"ts")
    cur = global_step * cfg.gradient_accumulation_steps if batch_cursor is None else batch_cursor
    meta = {
        "phase": phase,
        "global_step": global_step,
        "batch_cursor": cur,
        "forward_step": cur,
        "use_self_distill": skd_alpha > 0.0,
        "self_distill_start_step": -1 if skd_alpha > 0.0 else 0,
        "skd_alpha": skd_alpha,
        "skd_active_forwards": skd_active_forwards,
        "precision": precision,
        "manifest_sha256": manifest_sha,
        "config": cfg.to_dict(),
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_checksums(ckpt_dir)
    return ckpt_dir


class TestL4600(unittest.TestCase):
    def test_l4_schedule_and_lr_values(self) -> None:
        cfg = TrainingConfig(
            total_updates=600,
            warmup_ratio=0.08,
            split_ratio=0.35,
            learning_rate=1e-5,
            passage_max_len=512,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            checkpoint_interval=150,
            knowledge_distillation=True,
            skd_alpha=0.5,
        )
        warmup = math.ceil(cfg.warmup_ratio * cfg.total_updates)
        self.assertEqual(warmup, 48)
        self.assertEqual(cfg.split_update, 210)
        self.assertEqual(cfg.queries_per_update, 8)
        self.assertAlmostEqual(1e-5 * linear_warmup_decay_multiplier(48, 48, 600), 1e-5, places=12)
        self.assertAlmostEqual(1e-5 * linear_warmup_decay_multiplier(210, 48, 600), 7.0652173913e-6, places=12)
        self.assertAlmostEqual(1e-5 * linear_warmup_decay_multiplier(600, 48, 600), 0.0, places=12)

    def test_vn_deadline_and_quartile_sampling(self) -> None:
        now = datetime(2026, 12, 18, 13, 0, 0, tzinfo=VN_TZ)
        self.assertAlmostEqual(hours_until_vn_deadline(now, 22, 30), 9.5, places=6)

        corpus = [{"docid": f"d{i}", "text": "x" * (i + 1)} for i in range(400)]
        sampled = sample_quartile_corpus_docs(corpus, n_docs=64)
        self.assertGreaterEqual(len(sampled), 64)
        sampled_ids = [r["docid"] for r in sampled]
        self.assertIn("d399", sampled_ids)  # longest document always included
        self.assertEqual(len(sampled_ids), len(set(sampled_ids)))

    def test_budget_gate_selects_largest_fitting_doc_len_and_blocks_unapproved_fallback(self) -> None:
        # With H = 9.5h, F = 1.5h, t = 12s, E(8192)=1.5h -> 1.5 + 1.2*(3.3 + 3.0) = 9.06h <= 9.5h
        dec_8k = evaluate_l4_schedule_budget(
            hours_until_target=9.5,
            worst_sec_per_update=12.0,
            eval_hours_by_doc_len={2048: 0.7, 8192: 1.5},
        )
        self.assertTrue(dec_8k["approved_to_train"])
        self.assertEqual(dec_8k["selected_total_updates"], 600)
        self.assertEqual(dec_8k["selected_doc_max_len"], 8192)

        # If 8192 is too slow (E=2.5h), selects 2048
        dec_2k = evaluate_l4_schedule_budget(
            hours_until_target=9.5,
            worst_sec_per_update=12.0,
            eval_hours_by_doc_len={2048: 0.8, 4096: 1.9, 8192: 2.5},
        )
        self.assertTrue(dec_2k["approved_to_train"])
        self.assertEqual(dec_2k["selected_doc_max_len"], 2048)

        # CU cap overrides wall-clock when CU is tighter; blocks 600 without auto-reducing to 420
        dec_blocked = evaluate_l4_schedule_budget(
            hours_until_target=9.5,
            remaining_cu=30.0,
            cu_per_hour=5.0,  # H = 6.0h
            worst_sec_per_update=12.0,
            eval_hours_by_doc_len={1024: 0.5, 2048: 0.8},
        )
        self.assertFalse(dec_blocked["approved_to_train"])
        self.assertTrue(dec_blocked["requires_user_approval_for_fallback"])
        self.assertEqual(dec_blocked["projections"]["420"]["best_fitting_doc_len"], 1024)

        # Only proceeds at U=420 when explicitly approved
        dec_fb = evaluate_l4_schedule_budget(
            hours_until_target=9.5,
            remaining_cu=30.0,
            cu_per_hour=5.0,
            worst_sec_per_update=12.0,
            eval_hours_by_doc_len={1024: 0.5, 2048: 0.8},
            requested_total_updates=420,
            allow_fallback_step_reduction=True,
        )
        self.assertTrue(dec_fb["approved_to_train"])
        self.assertEqual(dec_fb["selected_total_updates"], 420)
        self.assertEqual(dec_fb["selected_doc_max_len"], 1024)

    def test_checkpoint_verification_and_corrupt_fallback(self) -> None:
        cfg = TrainingConfig(
            total_updates=600,
            warmup_ratio=0.08,
            split_ratio=0.35,
            passage_max_len=512,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            checkpoint_interval=150,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_dir = root / "local_b"
            drive_dir = root / "drive_b"
            _make_ckpt(local_dir / "step_0300", "branch_b", 300, cfg, "sha1", skd_alpha=0.5, skd_active_forwards=360)
            bad_450 = _make_ckpt(drive_dir / "step_0450", "branch_b", 450, cfg, "sha1", skd_alpha=0.5, skd_active_forwards=960)
            # Corrupt step_0450 on Drive -> finder must fall back cleanly to valid step_0300
            (bad_450 / "sparse_linear.pt").write_bytes(b"corrupt")

            found = find_latest_valid_checkpoint(
                [local_dir, drive_dir],
                expected_cfg=cfg,
                manifest_sha256="sha1",
                expected_phases=("branch_b",),
                expected_skd_alpha=0.5,
                expected_precision="bf16",
            )
            self.assertEqual(found, local_dir / "step_0300")

            # Phase, alpha, precision, and cursor mismatches must raise
            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(
                    local_dir / "step_0300", cfg, "sha1", expected_phases=("branch_a",)
                )
            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(
                    local_dir / "step_0300", cfg, "sha1", expected_skd_alpha=0.25
                )
            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(
                    local_dir / "step_0300", cfg, "sha1", expected_precision="fp16"
                )
            bad_cur = _make_ckpt(
                root / "bad_cur",
                "shared",
                150,
                cfg,
                "sha1",
                batch_cursor=999,
            )
            with self.assertRaises(ValueError):
                verify_compatible_checkpoint_config(bad_cur, cfg, "sha1", expected_phases=("shared",))

    def test_eval_completeness_and_report_outputs(self) -> None:
        dev_rows = {
            lang: [{"query_id": f"q-{lang}-{i}", "query": f"query {lang} {i}"} for i in range(200)]
            for lang in LANGUAGES
        }
        manifest = build_dev_split(dev_rows)
        qrels = {lang: {f"q-{lang}-{i}": {"d0": 1} for i in range(200)} for lang in LANGUAGES}
        expected_qids = {lang: [f"q-{lang}-{i}" for i in range(200)] for lang in LANGUAGES}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_a = root / "eval_a"
            eval_b = root / "eval_b"
            for ev_dir, base_sc in ((eval_a, 0.40), (eval_b, 0.50)):
                pq = {}
                per_lang_sum = {}
                for lang in LANGUAGES:
                    (ev_dir / "runs" / lang).mkdir(parents=True, exist_ok=True)
                    (ev_dir / "raw_candidates").mkdir(parents=True, exist_ok=True)
                    dense_run = {qid: [[f"d{j}", 1.0 - 0.01 * j] for j in range(10)] for qid in expected_qids[lang]}
                    raw_cand = {
                        qid: {"docids": [f"d{j}" for j in range(10)], "dense": [0.5] * 10, "sparse_raw": [0.1] * 10, "colbert": [0.4] * 10}
                        for qid in expected_qids[lang]
                    }
                    (ev_dir / "runs" / lang / "dense.json").write_text(json.dumps(dense_run), encoding="utf-8")
                    (ev_dir / "raw_candidates" / f"{lang}.json").write_text(json.dumps(raw_cand), encoding="utf-8")
                    pq[lang] = {
                        m: {
                            "ndcg@10": {qid: base_sc for qid in expected_qids[lang]},
                            "recall@200": {qid: 0.90 for qid in expected_qids[lang]},
                        }
                        for m in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse")
                    }
                    per_lang_sum[lang] = {
                        m: {"ndcg@10_x100": base_sc * 100.0, "recall@200_x100": 90.0}
                        for m in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse")
                    }
                macro = {m: {"ndcg@10_x100": base_sc * 100.0} for m in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse")}
                (ev_dir / "eval_summary.json").write_text(json.dumps({"per_lang": per_lang_sum, "macro": macro}), encoding="utf-8")
                (ev_dir / "per_query_scores.json").write_text(json.dumps(pq), encoding="utf-8")

            comp = verify_eval_artifacts_completeness(
                eval_a, qrels, expected_qids, expected_dense_top_k_by_lang={l: 10 for l in LANGUAGES}
            )
            self.assertTrue(comp["verified"])

            pq_a = json.loads((eval_a / "per_query_scores.json").read_text(encoding="utf-8"))
            pq_b = json.loads((eval_b / "per_query_scores.json").read_text(encoding="utf-8"))
            report = build_l4_comparison_report(pq_a, pq_b, manifest, doc_max_len=8192, n_resamples=200, seed=42)
            self.assertAlmostEqual(report["primary_hybrid_all_300"]["delta_b_minus_a"], 10.0, places=6)
            self.assertEqual(report["primary_hybrid_all_300"]["verdict"], "supports_improvement")
            csv300, csv600 = format_l4_csv_tables(report)
            self.assertIn("dev_test_300,hybrid_all,ndcg@10_x100,macro,300", csv300)
            self.assertIn("dev_all_600,hybrid_all,ndcg@10_x100,macro,600", csv600)
            md = format_l4_markdown_report(
                report,
                {"run_id": "test_run", "total_updates": 600, "manifest_sha256": "abc"},
                {"available_hours_H": 9.5},
                {"shared": {"end_step": 210}},
            )
            self.assertIn("doc_max_len=8192", md)
            self.assertIn("supports_improvement", md)


if __name__ == "__main__":
    unittest.main()
