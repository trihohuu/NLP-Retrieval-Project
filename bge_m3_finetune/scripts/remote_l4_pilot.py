"""Remote Colab L4 pilot script: verifies GPU tests, restores Drive data, benchmarks A/B & dev eval."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path("/content/bge-m3-repro")
os.chdir(WORK_DIR)
sys.path.insert(0, str(WORK_DIR / "src"))


def main() -> None:
    import torch
    import transformers

    from bge_m3_repro.config import REFERENCE_MODEL_ID, REFERENCE_REVISION, TrainingConfig
    from bge_m3_repro.data_prep import read_jsonl_gz, read_qrels
    from bge_m3_repro.drive_sync import pull_directory, push_file
    from bge_m3_repro.eval_mldr import _load_m3_eval_model, evaluate_language_mldr
    from bge_m3_repro.train_m3 import run_training_phase

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available on this Colab runtime.")

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    mem_info = Path("/proc/meminfo").read_text()
    mem_lines = [ln for ln in mem_info.splitlines() if ln.startswith(("MemTotal:", "MemAvailable:"))]
    df_out = subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout.strip()
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gib:.2f} GiB | "
        f"bf16={torch.cuda.is_bf16_supported()} | torch={torch.__version__} | "
        f"transformers={transformers.__version__}",
        flush=True,
    )
    print("Host RAM:", " | ".join(mem_lines), flush=True)
    print("Disk:\n" + df_out, flush=True)

    # 1. Pre-pilot PyTorch + FlagEmbedding verification tests
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR / "src")
    t_res = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_torch_m3.py", "-v"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    print(t_res.stdout, flush=True)
    if t_res.stderr:
        print(t_res.stderr, flush=True)
    if t_res.returncode != 0:
        raise RuntimeError(f"test_torch_m3 failed with code {t_res.returncode}")

    # 2. Restore prepared manifest + dev/test/corpus from Drive
    prep_dir = Path("/content/data/prepared")
    pull_directory("datasets/prepared", prep_dir, verify_local_checksums=True)
    raw_dir = Path("/content/data/mldr_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rclone",
            "copy",
            "gdrive:BGE-M3/datasets/mldr_raw",
            str(raw_dir),
            "--exclude",
            "*train.jsonl.gz*",
            "--exclude",
            ".cache/**",
            "--transfers=8",
        ],
        check=True,
    )
    print("Restored prepared manifests + dev/test/corpus from Drive.", flush=True)

    # 3. Training pilot (1024 -> fallback 512 if needed -> optional 2048 probe)
    manifest = prep_dir / "tier_target" / "train_manifest.jsonl"
    out_dir = Path("/content/pilot_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_all = {}

    for p_len, bs, ga in ((1024, 2, 8), (512, 2, 8), (512, 1, 16)):
        cfg = TrainingConfig(
            passage_max_len=p_len,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
        )
        label = f"len{p_len}_bs{bs}_ga{ga}"
        print(f"=== Running training pilot: {label} ===", flush=True)
        try:
            res = run_training_phase(
                phase="pilot",
                manifest_path=manifest,
                output_dir=out_dir / label,
                cfg=cfg,
                rclone_logs_subdir=f"logs/pilot_{label}",
                pilot_warmup_updates=1,
                pilot_measure_updates=3,
            )
            pilot_all[label] = res
            print(f"Pilot {label} result:\n{json.dumps(res, indent=2)}", flush=True)
            max_pct = max(
                res["branch_a"]["reserved_vram_pct"],
                res["branch_b"]["reserved_vram_pct"],
            )
            if max_pct <= 90.0:
                break
            print(f"VRAM reserved {max_pct:.1f}% > 90%, trying fallback...", flush=True)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"OOM on {label}: {exc}", flush=True)
                pilot_all[label] = {"error": "OOM"}
                torch.cuda.empty_cache()
            else:
                raise

    if "len1024_bs2_ga8" in pilot_all and "branch_b" in pilot_all["len1024_bs2_ga8"]:
        max_pct_1024 = max(
            pilot_all["len1024_bs2_ga8"]["branch_a"]["reserved_vram_pct"],
            pilot_all["len1024_bs2_ga8"]["branch_b"]["reserved_vram_pct"],
        )
        if max_pct_1024 <= 75.0:
            print("=== Probing passage_max_len=2048 ===", flush=True)
            try:
                cfg2k = TrainingConfig(
                    passage_max_len=2048,
                    per_device_train_batch_size=2,
                    gradient_accumulation_steps=8,
                )
                res2k = run_training_phase(
                    phase="pilot",
                    manifest_path=manifest,
                    output_dir=out_dir / "len2048_bs2_ga8",
                    cfg=cfg2k,
                    rclone_logs_subdir="logs/pilot_len2048_bs2_ga8",
                    pilot_warmup_updates=1,
                    pilot_measure_updates=2,
                )
                pilot_all["len2048_bs2_ga8"] = res2k
                print(f"Pilot len2048_bs2_ga8 result:\n{json.dumps(res2k, indent=2)}", flush=True)
            except RuntimeError as exc:
                print(f"2048 probe failed: {exc}", flush=True)
                pilot_all["len2048_bs2_ga8"] = {"error": str(exc)[:300]}
                torch.cuda.empty_cache()

    # Save & push training pilot before eval probe
    train_summary_path = out_dir / "pilot_train_summary.json"
    train_summary_path.write_text(json.dumps(pilot_all, indent=2), encoding="utf-8")
    push_file(train_summary_path, "logs")

    # 4. Dev eval timing & compute_score parity probe on hi dev (100 docs + 20 queries @ 8192)
    print("=== Running dev eval timing & parity probe (BAAI/bge-m3 @ 8192) ===", flush=True)
    hi_corpus = read_jsonl_gz(raw_dir / "mldr-v1.0-hi" / "corpus.jsonl.gz")
    hi_dev = read_jsonl_gz(raw_dir / "mldr-v1.0-hi" / "dev.jsonl.gz")
    hi_qrels = read_qrels(raw_dir / "qrels" / "qrels.mldr-v1.0-hi-dev.tsv")

    sample_dev = hi_dev[:20]
    sample_qids = {str(r["query_id"]) for r in sample_dev}
    sample_qrels = {qid: hi_qrels[qid] for qid in sample_qids if qid in hi_qrels}
    needed_docids = {d for rels in sample_qrels.values() for d in rels}
    corpus_by_len = sorted(hi_corpus, key=lambda r: len(str(r.get("text", ""))), reverse=True)
    sample_docs = [r for r in hi_corpus if str(r["docid"]) in needed_docids]
    for r in corpus_by_len:
        if len(sample_docs) >= 100:
            break
        if str(r["docid"]) not in needed_docids:
            sample_docs.append(r)

    eval_model = _load_m3_eval_model(REFERENCE_MODEL_ID, revision=REFERENCE_REVISION, use_fp16=True)
    eval_probe = evaluate_language_mldr(
        model=eval_model,
        corpus_rows=sample_docs,
        eval_rows=sample_dev,
        qrels=sample_qrels,
        query_max_len=512,
        doc_max_len=8192,
        encode_batch_size=4,
        verify_parity_samples=5,
    )
    probe_summary = {
        "summary": eval_probe["summary"],
        "timing": eval_probe["timing"],
        "parity_verified": True,
    }
    print(f"Eval probe:\n{json.dumps(probe_summary, indent=2)}", flush=True)

    summary_bundle = {"train_pilot": pilot_all, "eval_probe": probe_summary}
    summary_path = out_dir / "pilot_summary_all.json"
    summary_path.write_text(json.dumps(summary_bundle, indent=2), encoding="utf-8")
    push_file(summary_path, "logs")
    print("Pushed pilot_summary_all.json to gdrive:BGE-M3/logs/", flush=True)


if __name__ == "__main__":
    main()
