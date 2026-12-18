"""Standalone end-to-end CLI reproduction script for the L4 600-step MLDR experiment."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bge_m3_repro import prepare_mldr_cli
from bge_m3_repro.checkpoint_utils import sha256_file, verify_checksums, write_checksums
from bge_m3_repro.config import (
    LANGUAGES,
    TrainingConfig,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
)
from bge_m3_repro.fast_eval_mldr import (
    prepare_tokenized_mldr,
    resolve_checkpoint_identifier,
    run_fast_model_eval,
)
from bge_m3_repro.l4_600 import (
    build_l4_comparison_report,
    format_l4_csv_tables,
    format_l4_markdown_report,
    verify_eval_artifacts_completeness,
    vietnam_now,
)
from bge_m3_repro.skd24_eval import build_or_load_dev_split, load_dev_rows_and_qrels
from bge_m3_repro.train_m3 import (
    _copy_dir_resilient,
    run_training_phase,
    verify_compatible_checkpoint_config,
)


def build_locked_configs(
    total_updates: int = 600,
    sub_batch_size: int = 2,
    passage_max_len: int = 512,
    batch_size: int = 2,
    grad_accum: int = 4,
    skd_alpha: float = 0.50,
) -> tuple[TrainingConfig, TrainingConfig, TrainingConfig]:
    """Return locked (shared, branch_a, branch_b) TrainingConfig objects for L4 600-step run."""
    base_kwargs = {
        "model_name_or_path": UNSUPERVISED_MODEL_ID,
        "model_revision": UNSUPERVISED_REVISION,
        "seed": 42,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "temperature": 0.02,
        "warmup_ratio": 0.08,
        "query_max_len": 512,
        "passage_max_len": passage_max_len,
        "per_device_train_batch_size": batch_size,
        "train_group_size": 8,
        "gradient_accumulation_steps": grad_accum,
        "sub_batch_size": sub_batch_size,
        "total_updates": total_updates,
        "split_ratio": 0.35,
        "checkpoint_interval": 150,
    }
    cfg_shared = TrainingConfig(**base_kwargs, knowledge_distillation=False, skd_alpha=0.0)
    cfg_a = TrainingConfig(**base_kwargs, knowledge_distillation=False, skd_alpha=0.0)
    cfg_b = TrainingConfig(**base_kwargs, knowledge_distillation=True, skd_alpha=skd_alpha)
    return cfg_shared, cfg_a, cfg_b


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce BGE-M3 L4 600-step A vs B50 on MLDR dev")
    parser.add_argument("--work-dir", type=Path, default=Path("runs/l4_600_repro"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mldr_raw"))
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--total-updates", type=int, default=600)
    parser.add_argument("--sub-batch-size", type=int, default=2)
    parser.add_argument("--doc-max-len", type=int, default=8192)
    parser.add_argument("--skip-data-prep", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Force FP16 instead of auto BF16 on sm_80+")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit")
    args = parser.parse_args()

    cfg_shared, cfg_a, cfg_b = build_locked_configs(
        total_updates=args.total_updates,
        sub_batch_size=args.sub_batch_size,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "shared": cfg_shared.to_dict(),
                    "branch_a": cfg_a.to_dict(),
                    "branch_b": cfg_b.to_dict(),
                    "doc_max_len": args.doc_max_len,
                },
                indent=2,
            )
        )
        return

    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training and evaluation.")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.prepared_dir / "tier_target" / "train_manifest.jsonl"

    if not args.skip_data_prep or not manifest_path.is_file():
        sys.argv = [
            "prepare_mldr_cli",
            "--data-dir",
            str(args.data_dir),
            "--output-dir",
            str(args.prepared_dir),
            "--queries-per-lang",
            "1600",
        ]
        prepare_mldr_cli.main()
        write_checksums(args.prepared_dir)
    assert not verify_checksums(args.prepared_dir), "Prepared dataset checksum verification failed!"
    manifest_sha = sha256_file(manifest_path)

    dev_split_manifest = build_or_load_dev_split(args.data_dir, args.work_dir / "dev_split_manifest.json")
    started_vn = vietnam_now().isoformat()

    train_out = args.work_dir / "checkpoints"
    telemetry = {}
    t_tr0 = time.perf_counter()
    if not args.skip_train:
        telemetry["shared"] = run_training_phase(
            phase="shared",
            manifest_path=manifest_path,
            output_dir=train_out,
            cfg=cfg_shared,
            use_fp16=args.fp16,
        )
        shared_ckpt = train_out / "shared" / f"step_{cfg_shared.split_update:04d}"
        stage_dir = train_out / "_shared_split_stage" / shared_ckpt.name
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        _copy_dir_resilient(shared_ckpt, stage_dir)

        telemetry["branch_a"] = run_training_phase(
            phase="branch_a",
            manifest_path=manifest_path,
            output_dir=train_out,
            cfg=cfg_a,
            resume_dir=stage_dir,
            use_fp16=args.fp16,
        )
        telemetry["branch_b"] = run_training_phase(
            phase="branch_b",
            manifest_path=manifest_path,
            output_dir=train_out,
            cfg=cfg_b,
            resume_dir=stage_dir,
            use_fp16=args.fp16,
        )
        shutil.rmtree(train_out / "_shared_split_stage", ignore_errors=True)
    telemetry["total_train_wall_sec"] = time.perf_counter() - t_tr0

    ckpt_a = train_out / "branch_a" / f"step_{args.total_updates:04d}"
    ckpt_b = train_out / "branch_b" / f"step_{args.total_updates:04d}"
    meta_a = verify_compatible_checkpoint_config(ckpt_a, cfg_a, manifest_sha, expected_phases=("branch_a",), expected_skd_alpha=0.0)
    meta_b = verify_compatible_checkpoint_config(ckpt_b, cfg_b, manifest_sha, expected_phases=("branch_b",), expected_skd_alpha=0.5)
    assert int(meta_a["skd_active_forwards"]) == 0
    assert int(meta_b["skd_active_forwards"]) == (args.total_updates - cfg_b.split_update) * cfg_b.gradient_accumulation_steps

    tok = AutoTokenizer.from_pretrained(UNSUPERVISED_MODEL_ID, revision=UNSUPERVISED_REVISION)
    tokenized_dev = prepare_tokenized_mldr(
        mldr_dir=args.data_dir,
        output_dir=args.work_dir / f"tokenized_dev_{args.doc_max_len}",
        tokenizer=tok,
        query_max_len=512,
        doc_max_len=args.doc_max_len,
        languages=LANGUAGES,
        split="dev",
    )
    del tok

    eval_timings = {}
    for br_name, ckpt_dir in (("branch_a", ckpt_a), ("branch_b", ckpt_b)):
        t_ev0 = time.perf_counter()
        run_fast_model_eval(
            model_name=br_name,
            model_path=str(ckpt_dir),
            tokenized_paths=tokenized_dev,
            raw_mldr_dir=args.data_dir,
            local_out_dir=args.work_dir / "eval" / br_name,
            max_tokens_per_batch=8192,
            max_batch_size=8,
            chunk_docs=500,
            rerank_chunk_docs=250,
            verify_parity_samples=5,
            split="dev",
            checkpoint_identifier=resolve_checkpoint_identifier(str(ckpt_dir)),
            save_raw_candidates=True,
        )
        eval_timings[br_name] = time.perf_counter() - t_ev0

    _, dev_qrels = load_dev_rows_and_qrels(args.data_dir, languages=LANGUAGES)
    expected_qids = {
        lang: list(dev_split_manifest["per_lang"][lang]["selection_qids"])
        + list(dev_split_manifest["per_lang"][lang]["test_qids"])
        for lang in LANGUAGES
    }
    for br_name in ("branch_a", "branch_b"):
        verify_eval_artifacts_completeness(args.work_dir / "eval" / br_name, dev_qrels, expected_qids)

    pq_a = json.loads((args.work_dir / "eval" / "branch_a" / "per_query_scores.json").read_text(encoding="utf-8"))
    pq_b = json.loads((args.work_dir / "eval" / "branch_b" / "per_query_scores.json").read_text(encoding="utf-8"))
    comp_report = build_l4_comparison_report(
        pq_a=pq_a,
        pq_b=pq_b,
        dev_split_manifest=dev_split_manifest,
        doc_max_len=args.doc_max_len,
        languages=LANGUAGES,
        n_resamples=10000,
        seed=42,
    )
    csv_300, csv_600 = format_l4_csv_tables(comp_report)
    md_report = format_l4_markdown_report(
        report=comp_report,
        run_meta={
            "run_id": args.work_dir.name,
            "started_at_vn": started_vn,
            "completed_at_vn": vietnam_now().isoformat(),
            "manifest_sha256": manifest_sha,
            "total_updates": args.total_updates,
            "eval_timings_sec": eval_timings,
        },
        pilot_summary={"note": "CLI reproduction run"},
        train_telemetry=telemetry,
    )
    (args.work_dir / "comparison_report.json").write_text(json.dumps(comp_report, indent=2), encoding="utf-8")
    (args.work_dir / "comparison_300_test.csv").write_text(csv_300, encoding="utf-8")
    (args.work_dir / "comparison_600_all.csv").write_text(csv_600, encoding="utf-8")
    (args.work_dir / "report.md").write_text(md_report, encoding="utf-8")
    print(md_report)


if __name__ == "__main__":
    main()
