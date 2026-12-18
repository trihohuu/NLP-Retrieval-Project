"""Generate self-contained T4-ready Colab notebooks in `notebooks/`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _md_cell(text: str) -> Dict[str, object]:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str) -> Dict[str, object]:
    lines = [ln + "\n" for ln in code.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _notebook(cells: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_pilot_notebook() -> Dict[str, object]:
    cells = [
        _md_cell(
            """
# BGE-M3 Pilot (Colab T4 / Compatible GPU · ≤ 8 CU)

Self-contained pilot notebook for `PROJECT.md` / `research/TRAIN_PLAN.md`:
- Mounts Google Drive (`gdrive:BGE-M3/` -> `/content/drive/MyDrive/BGE-M3`)
- Installs pinned `FlagEmbedding@897baa67` without replacing Colab's CUDA PyTorch
- Runs pre-pilot unit & integration tests (`21/21`)
- Restores verified MLDR manifests & raw `dev/test/corpus/qrels` from Drive
- Benchmarks Branch A (`SKD=False`) & Branch B (`SKD=True`) VRAM, latency, and checkpoint save/reload (using `fp16 + GradScaler` on T4 `sm_75`, or `bf16` on L4/A100 `sm_80+`)
- Runs a `BAAI/bge-m3` dev evaluation timing + `compute_score` parity probe (`8,192 -> 4,096 -> 2,048` fallback if OOM)
- Saves `pilot_train_summary.json` and `pilot_summary_all.json` to `MyDrive/BGE-M3/logs/`
            """
        ),
        _code_cell(
            """
# 1. Mount Google Drive and inspect GPU / RAM / Disk
from pathlib import Path
import subprocess
import torch
from google.colab import drive

drive.mount("/content/drive")

DRIVE_ROOT = Path("/content/drive/MyDrive/BGE-M3")
for sub in ("datasets", "checkpoints", "logs", "results", "notebooks", "repo"):
    (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "CUDA GPU is required. Set Runtime -> Change runtime type -> T4 GPU (or L4)."
cc = torch.cuda.get_device_capability(0)
vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
mem_lines = [ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith(("MemTotal:", "MemAvailable:"))]
print(f"GPU: {torch.cuda.get_device_name(0)} | CC={cc} | VRAM: {vram_gib:.2f} GiB | native_bf16={cc[0] >= 8 and torch.cuda.is_bf16_supported()}")
print("Host RAM:", " | ".join(mem_lines))
print(subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout.strip())
print("DRIVE_ROOT:", DRIVE_ROOT)
            """
        ),
        _code_cell(
            """
# 2. Copy repo from Drive to local SSD and install pinned FlagEmbedding (--no-deps)
import os
import shutil
import subprocess
import sys

WORK_DIR = Path("/content/bge-m3-repro")
REPO_DRIVE_DIR = DRIVE_ROOT / "repo"
assert (REPO_DRIVE_DIR / "src" / "bge_m3_repro").is_dir(), f"Missing repo in {REPO_DRIVE_DIR}"

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
shutil.copytree(REPO_DRIVE_DIR, WORK_DIR)
if not (WORK_DIR / "notebooks").is_dir() and (DRIVE_ROOT / "notebooks").is_dir():
    shutil.copytree(DRIVE_ROOT / "notebooks", WORK_DIR / "notebooks")
os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)], check=True)

import transformers, datasets, huggingface_hub, FlagEmbedding  # noqa: E402
print(
    f"torch={torch.__version__} | transformers={transformers.__version__} | "
    f"datasets={datasets.__version__} | hf_hub={huggingface_hub.__version__}"
)
            """
        ),
        _code_cell(
            """
# 3. Pre-pilot unit & PyTorch/FlagEmbedding integration tests
env = os.environ.copy()
env["PYTHONPATH"] = str(WORK_DIR / "src")
t_res = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    env=env,
    capture_output=True,
    text=True,
    check=False,
)
print(t_res.stdout)
if t_res.stderr:
    print(t_res.stderr)
assert t_res.returncode == 0, f"Pre-pilot tests failed with code {t_res.returncode}"
            """
        ),
        _code_cell(
            """
# 4. Restore prepared MLDR manifests + raw dev/test/corpus/qrels to local SSD
from bge_m3_repro.checkpoint_utils import verify_checksums, write_checksums
from bge_m3_repro import prepare_mldr_cli

PREP_LOCAL = Path("/content/data/prepared")
RAW_LOCAL = Path("/content/data/mldr_raw")
PREP_DRIVE = DRIVE_ROOT / "datasets" / "prepared"
RAW_DRIVE = DRIVE_ROOT / "datasets" / "mldr_raw"

if (PREP_DRIVE / "checksums.json").is_file():
    if PREP_LOCAL.exists():
        shutil.rmtree(PREP_LOCAL)
    shutil.copytree(PREP_DRIVE, PREP_LOCAL)
    errs = verify_checksums(PREP_LOCAL)
    assert not errs, f"Prepared dataset checksum errors: {errs}"
    print("Restored prepared manifests from Drive with verified checksums.")
else:
    print("Prepared manifests not found on Drive; running prepare_mldr_cli...")
    sys.argv = ["prepare_mldr_cli", "--data-dir", str(RAW_LOCAL), "--output-dir", str(PREP_LOCAL)]
    prepare_mldr_cli.main()
    write_checksums(PREP_LOCAL)
    shutil.copytree(PREP_LOCAL, PREP_DRIVE, dirs_exist_ok=True)

if RAW_DRIVE.is_dir() and not RAW_LOCAL.exists():
    RAW_LOCAL.mkdir(parents=True, exist_ok=True)
    for lang in ("hi", "ko", "fr"):
        src_lang = RAW_DRIVE / f"mldr-v1.0-{lang}"
        dst_lang = RAW_LOCAL / f"mldr-v1.0-{lang}"
        dst_lang.mkdir(parents=True, exist_ok=True)
        for fname in ("dev.jsonl.gz", "test.jsonl.gz", "corpus.jsonl.gz"):
            src_f = src_lang / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_lang / fname)
    if (RAW_DRIVE / "qrels").is_dir():
        shutil.copytree(RAW_DRIVE / "qrels", RAW_LOCAL / "qrels", dirs_exist_ok=True)
    print("Restored MLDR dev/test/corpus/qrels from Drive.")
            """
        ),
        _code_cell(
            """
# 5. Run Training Pilot (Branch A vs Branch B) + Save Summary to Drive
import gc
import json
from bge_m3_repro.config import TrainingConfig
from bge_m3_repro.train_m3 import run_training_phase

MANIFEST = PREP_LOCAL / "tier_target" / "train_manifest.jsonl"
PILOT_OUT = Path("/content/pilot_out")
PILOT_OUT.mkdir(parents=True, exist_ok=True)
DRIVE_LOGS = DRIVE_ROOT / "logs"

pilot_all = {}
for p_len, bs, ga in ((1024, 2, 8), (512, 2, 8), (512, 1, 16)):
    cfg = TrainingConfig(
        passage_max_len=p_len,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
    )
    label = f"len{p_len}_bs{bs}_ga{ga}"
    print(f"=== Running training pilot: {label} ===")
    try:
        res = run_training_phase(
            phase="pilot",
            manifest_path=MANIFEST,
            output_dir=PILOT_OUT / label,
            cfg=cfg,
            drive_logs_dir=DRIVE_LOGS / f"pilot_{label}",
            pilot_warmup_updates=1,
            pilot_measure_updates=3,
        )
        pilot_all[label] = res
        print(json.dumps(res, indent=2))
        max_pct = max(res["branch_a"]["reserved_vram_pct"], res["branch_b"]["reserved_vram_pct"])
        if max_pct <= 90.0:
            break
        print(f"VRAM reserved {max_pct:.1f}% > 90%, trying fallback...")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(f"OOM on {label}: {exc}")
            pilot_all[label] = {"error": "OOM"}
            gc.collect()
            torch.cuda.empty_cache()
        else:
            raise

if "len1024_bs2_ga8" in pilot_all and "branch_b" in pilot_all["len1024_bs2_ga8"]:
    max_pct_1024 = max(
        pilot_all["len1024_bs2_ga8"]["branch_a"]["reserved_vram_pct"],
        pilot_all["len1024_bs2_ga8"]["branch_b"]["reserved_vram_pct"],
    )
    if max_pct_1024 <= 75.0:
        print("=== Probing passage_max_len=2048 ===")
        try:
            cfg2k = TrainingConfig(
                passage_max_len=2048,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=8,
            )
            res2k = run_training_phase(
                phase="pilot",
                manifest_path=MANIFEST,
                output_dir=PILOT_OUT / "len2048_bs2_ga8",
                cfg=cfg2k,
                drive_logs_dir=DRIVE_LOGS / "pilot_len2048_bs2_ga8",
                pilot_warmup_updates=1,
                pilot_measure_updates=2,
            )
            pilot_all["len2048_bs2_ga8"] = res2k
            print(json.dumps(res2k, indent=2))
        except RuntimeError as exc:
            print(f"2048 probe failed: {exc}")
            pilot_all["len2048_bs2_ga8"] = {"error": str(exc)[:300]}
            gc.collect()
            torch.cuda.empty_cache()

(DRIVE_LOGS / "pilot_train_summary.json").write_text(json.dumps(pilot_all, indent=2), encoding="utf-8")
print("Saved pilot_train_summary.json to", DRIVE_LOGS / "pilot_train_summary.json")
            """
        ),
        _code_cell(
            """
# 6. Dev Eval Timing & compute_score Parity Probe (BAAI/bge-m3) + Scale Tier Recommendation
from bge_m3_repro.config import REFERENCE_MODEL_ID, REFERENCE_REVISION, select_scale_tier, estimate_total_hours
from bge_m3_repro.data_prep import read_jsonl_gz, read_qrels
from bge_m3_repro.eval_mldr import _load_m3_eval_model, evaluate_language_mldr

hi_corpus = read_jsonl_gz(RAW_LOCAL / "mldr-v1.0-hi" / "corpus.jsonl.gz")
hi_dev = read_jsonl_gz(RAW_LOCAL / "mldr-v1.0-hi" / "dev.jsonl.gz")
hi_qrels = read_qrels(RAW_LOCAL / "qrels" / "qrels.mldr-v1.0-hi-dev.tsv")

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
probe_summary = None
for eval_doc_len in (8192, 4096, 2048):
    try:
        print(f"=== Probing dev eval at doc_max_len={eval_doc_len} (batch_size=1) ===")
        eval_probe = evaluate_language_mldr(
            model=eval_model,
            corpus_rows=sample_docs,
            eval_rows=sample_dev,
            qrels=sample_qrels,
            query_max_len=512,
            doc_max_len=eval_doc_len,
            encode_batch_size=1,
            verify_parity_samples=5,
        )
        probe_summary = {
            "doc_max_len": eval_doc_len,
            "summary": eval_probe["summary"],
            "timing": eval_probe["timing"],
            "parity_verified": True,
        }
        break
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(f"Eval probe OOM at doc_max_len={eval_doc_len}, trying shorter...")
            gc.collect()
            torch.cuda.empty_cache()
        else:
            raise

del eval_model
gc.collect()
torch.cuda.empty_cache()

# Recommend ScaleTier from measured worst_sec_per_update
clean_counts = {"hi": 1618, "ko": 2198, "fr": 1608}
recommendations = {}
for cfg_label, res in pilot_all.items():
    if "branch_a" not in res or "branch_b" not in res:
        continue
    worst_t = max(res["branch_a"]["measured_max_sec"], res["branch_b"]["measured_max_sec"])
    tiers_by_rate = {}
    for cu_hr in (1.2, 2.0, 2.73, 5.0):
        tier = select_scale_tier(clean_counts, cu_per_hour=cu_hr, worst_sec_per_update=worst_t)
        tiers_by_rate[str(cu_hr)] = (
            {
                "tier": tier.name,
                "U": tier.total_updates,
                "W": tier.split_update,
                "est_hours": round(estimate_total_hours(tier.total_updates, tier.split_update, worst_t), 2),
            }
            if tier
            else None
        )
    recommendations[cfg_label] = {"worst_sec_per_update": round(worst_t, 2), "by_cu_per_hr": tiers_by_rate}

summary_bundle = {
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": list(cc),
    "vram_gib": round(vram_gib, 2),
    "train_pilot": pilot_all,
    "eval_probe": probe_summary,
    "scale_recommendations": recommendations,
}
(DRIVE_LOGS / "pilot_summary_all.json").write_text(json.dumps(summary_bundle, indent=2), encoding="utf-8")
print("=== Scale Recommendations ===")
print(json.dumps(recommendations, indent=2))
print("=== Eval Probe Timing ===")
print(json.dumps(probe_summary["timing"] if probe_summary else None, indent=2))
            """
        ),
        _code_cell(
            """
# 7. Verify Drive Artifacts & Reminder
for fname in ("pilot_train_summary.json", "pilot_summary_all.json"):
    p = DRIVE_LOGS / fname
    assert p.is_file(), f"Missing expected Drive artifact: {p}"
    _ = json.loads(p.read_text(encoding="utf-8"))
    print("Verified Drive artifact:", p)

print("\\nPILOT COMPLETE. Please disconnect & delete this Colab runtime now (Runtime -> Disconnect and delete runtime) to save CU!")
            """
        ),
    ]
    return _notebook(cells)


def build_train_eval_notebook() -> Dict[str, object]:
    cells = [
        _md_cell(
            """
# BGE-M3 Unified Fine-tuning & T4-Optimized Fast MLDR Evaluation

Designed specifically for Google Colab **Tesla T4 (14.56 GiB VRAM, 12.7 GB RAM)**:
- **Optional Training Gate** (`RUN_TRAINING_IF_NEEDED = False` by default since `branch_a` & `branch_b` are already trained to `step_0300`).
- **One-Time Pre-Tokenization** (`MyDrive/BGE-M3/datasets/mldr_tokenized_8192/`): tokenizes `hi`, `ko`, `fr` corpus & `test` queries ONCE and reuses across resumes and across all 3 models (**no repeated `pre tokenize`**).
- **Zero-Subprocess, Low-RAM, Streaming GPU Eval**: avoids `SIGKILL (-9)` RAM spikes and CUDA OOM by keeping `outputs_list` strictly off GPU (streaming 1 batch at a time in FP16 + SDPA), packing length-sorted batches dynamically under an `8,192`-token budget (`bs=1` for `>4096` docs, up to `bs=8` for short docs), and staging only model/head weights (skipping 4.54 GB `training_state.pt`).
- **Resumable Chunk Checkpointing + Per-Language Cache**: checkpoints Pass 1 every 500 docs (reusing existing `pass1_chunk_*.pt`) and Pass 2 ColBERT every 250 docs directly to Drive so interrupted sessions resume cleanly.
            """
        ),
        _code_cell(
            """
# 1. T4-Optimized Run Configuration
RUN_TRAINING_IF_NEEDED = False   # False -> skip straight to Eval (A & B already at step_0300)
EVAL_MODELS = ["branch_a", "branch_b", "official_bge_m3"]

TIER = "target"                  # U=300, W=30 (4,800 queries/branch)
PASSAGE_MAX_LEN = 512
BATCH_SIZE = 2
GRAD_ACCUM = 8

DOC_MAX_LEN_EVAL = 8192          # Preserves full MLDR test protocol
QUERY_MAX_LEN_EVAL = 512
MAX_TOKENS_PER_BATCH = 8192      # Long docs (>4096) run at bs=1 directly; short docs pack up to bs=8
MAX_EVAL_BATCH_SIZE = 8          # Caps peak activation VRAM well below T4 14.56 GiB limit
CHUNK_DOCS = 500                 # Pass 1 checkpoint interval (preserves existing Drive chunks)
RERANK_CHUNK_DOCS = 250          # Pass 2 ColBERT checkpoint interval (~2x more frequent saves)
VERIFY_PARITY_SAMPLES = 5        # Upfront (bs=1) + per-language parity check vs compute_score
            """
        ),
        _code_cell(
            """
# 2. Mount Drive, Sync Repo, Install FlagEmbedding (--no-deps), Run Tests & Stage MLDR Test Data
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
from google.colab import drive

drive.mount("/content/drive")
DRIVE_ROOT = Path("/content/drive/MyDrive/BGE-M3")
WORK_DIR = Path("/content/bge-m3-repro")

assert torch.cuda.is_available(), "CUDA GPU required."
cc = torch.cuda.get_device_capability(0)
print(
    f"GPU: {torch.cuda.get_device_name(0)} | CC={cc} | "
    f"VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GiB | "
    f"native_bf16={cc[0] >= 8 and torch.cuda.is_bf16_supported()}"
)

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
if (DRIVE_ROOT / "repo" / "src" / "bge_m3_repro").is_dir():
    for _attempt in range(4):
        try:
            shutil.copytree(DRIVE_ROOT / "repo", WORK_DIR)
            break
        except OSError:
            if _attempt == 3:
                raise
            shutil.rmtree(WORK_DIR, ignore_errors=True)
            time.sleep(3 * (2**_attempt))
else:
    CLONE_DIR = Path("/content/NLP-Retrieval-Project")
    if CLONE_DIR.exists():
        shutil.rmtree(CLONE_DIR)
    print(f"Drive repo not found; cloning {GITHUB_REPO_URL}...")
    subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(CLONE_DIR)], check=True)
    WORK_DIR = CLONE_DIR / "bge_m3_finetune" if (CLONE_DIR / "bge_m3_finetune").is_dir() else CLONE_DIR

if not (WORK_DIR / "notebooks").is_dir() and (DRIVE_ROOT / "notebooks").is_dir():
    shutil.copytree(DRIVE_ROOT / "notebooks", WORK_DIR / "notebooks")
os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)], check=True)

env = os.environ.copy()
env["PYTHONPATH"] = str(WORK_DIR / "src")
t_res = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    env=env,
    capture_output=True,
    text=True,
)
print(t_res.stdout)
assert t_res.returncode == 0, t_res.stderr

from bge_m3_repro.checkpoint_utils import sha256_file, verify_checksums
from bge_m3_repro.config import (
    LANGUAGES,
    REFERENCE_MODEL_ID,
    REFERENCE_REVISION,
    SCALE_TIERS,
    TrainingConfig,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
)
from bge_m3_repro.train_m3 import _copy_dir_resilient, _copy_file_resilient, _verify_checksums_resilient

RAW_LOCAL = Path("/content/data/mldr_raw")
RAW_LOCAL.mkdir(parents=True, exist_ok=True)
for lang in LANGUAGES:
    dst_lang = RAW_LOCAL / f"mldr-v1.0-{lang}"
    dst_lang.mkdir(parents=True, exist_ok=True)
    for fname in ("test.jsonl.gz", "corpus.jsonl.gz"):
        if not (dst_lang / fname).is_file():
            _copy_file_resilient(
                DRIVE_ROOT / "datasets" / "mldr_raw" / f"mldr-v1.0-{lang}" / fname,
                dst_lang / fname,
            )
_copy_dir_resilient(DRIVE_ROOT / "datasets" / "mldr_raw" / "qrels", RAW_LOCAL / "qrels")

DRIVE_CKPTS = DRIVE_ROOT / "checkpoints"
DRIVE_LOGS = DRIVE_ROOT / "logs"
DRIVE_RESULTS = DRIVE_ROOT / "results"
DRIVE_TOKENIZED = DRIVE_ROOT / f"datasets/mldr_tokenized_{DOC_MAX_LEN_EVAL}"
tier_obj = next(t for t in SCALE_TIERS if t.name == TIER)
cfg = TrainingConfig(
    total_updates=tier_obj.total_updates,
    passage_max_len=PASSAGE_MAX_LEN,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
)
print(f"Staged MLDR test data & repo OK. Target checkpoints: step_{cfg.total_updates:04d}")
            """
        ),
        _code_cell(
            """
# 3. Verify Existing Trained Checkpoints (Optional Training Gate)
for br in ("branch_a", "branch_b"):
    meta_path = DRIVE_CKPTS / br / f"step_{cfg.total_updates:04d}" / "trainer_state.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[train-check] {br}/step_{cfg.total_updates:04d}: "
            f"global_step={meta['global_step']}, skd_fwds={meta['skd_active_forwards']}"
        )

if RUN_TRAINING_IF_NEEDED:
    from bge_m3_repro.train_m3 import run_training_phase

    PREP_LOCAL = Path("/content/data/prepared")
    if PREP_LOCAL.exists():
        shutil.rmtree(PREP_LOCAL)
    _copy_dir_resilient(DRIVE_ROOT / "datasets" / "prepared", PREP_LOCAL)
    assert not verify_checksums(PREP_LOCAL), "Prepared dataset checksum failed!"
    MANIFEST = PREP_LOCAL / f"tier_{TIER}" / "train_manifest.jsonl"
    TRAIN_OUT = Path("/content/train_out")

    shared_ckpt = DRIVE_CKPTS / "shared" / f"step_{cfg.split_update:04d}"
    if not (shared_ckpt.is_dir() and not _verify_checksums_resilient(shared_ckpt)):
        run_training_phase(
            phase="shared",
            manifest_path=MANIFEST,
            output_dir=TRAIN_OUT,
            cfg=cfg,
            drive_sync_dir=DRIVE_CKPTS / "shared",
            drive_logs_dir=DRIVE_LOGS,
        )
    for br in ("branch_a", "branch_b"):
        fin = DRIVE_CKPTS / br / f"step_{cfg.total_updates:04d}"
        if fin.is_dir() and not _verify_checksums_resilient(fin):
            continue
        local_res = TRAIN_OUT / f"_resume_{br}" / shared_ckpt.name
        _copy_dir_resilient(shared_ckpt, local_res)
        run_training_phase(
            phase=br,
            manifest_path=MANIFEST,
            output_dir=TRAIN_OUT,
            cfg=cfg,
            resume_dir=local_res,
            drive_sync_dir=DRIVE_CKPTS / br,
            drive_logs_dir=DRIVE_LOGS,
        )
        shutil.rmtree(TRAIN_OUT / f"_resume_{br}", ignore_errors=True)
            """
        ),
        _code_cell(
            """
# 4. One-Time Pre-Tokenization (Cached on Drive; Never Pre-Tokenizes Again Across Resumes/Models)
from transformers import AutoTokenizer
from bge_m3_repro.fast_eval_mldr import prepare_tokenized_mldr

TOKENIZED_LOCAL = Path(f"/content/data/mldr_tokenized_{DOC_MAX_LEN_EVAL}")
tok = AutoTokenizer.from_pretrained(UNSUPERVISED_MODEL_ID, revision=UNSUPERVISED_REVISION)
TOKENIZED_PATHS = prepare_tokenized_mldr(
    mldr_dir=RAW_LOCAL,
    output_dir=TOKENIZED_LOCAL,
    tokenizer=tok,
    drive_tokenized_dir=DRIVE_TOKENIZED,
    query_max_len=QUERY_MAX_LEN_EVAL,
    doc_max_len=DOC_MAX_LEN_EVAL,
    languages=LANGUAGES,
)
del tok
gc.collect()
print("Ready pre-tokenized paths:", {k: str(v) for k, v in TOKENIZED_PATHS.items()})
            """
        ),
        _code_cell(
            """
# 5. Fast Resumable Evaluation (500-Doc Chunks, GPU MaxSim, < 3.5 GB RAM) + Bootstrap
from bge_m3_repro.fast_eval_mldr import run_fast_model_eval
from bge_m3_repro.metrics import paired_stratified_bootstrap


def stage_eval_weights_to_local(drive_ckpt_dir: Path, local_dst: Path) -> Path:
    '''Stage only encoder + heads (skipping 4.54 GB training_state.pt) and verify SHA-256.'''
    if local_dst.exists():
        shutil.rmtree(local_dst)
    local_dst.mkdir(parents=True, exist_ok=True)
    expected = json.loads((drive_ckpt_dir / "checksums.json").read_text(encoding="utf-8"))
    for rel_path, expected_hash in expected.items():
        if rel_path == "training_state.pt":
            continue
        src = drive_ckpt_dir / rel_path
        dst = local_dst / rel_path
        _copy_file_resilient(src, dst)
        actual = sha256_file(dst)
        assert actual == expected_hash, f"Hash mismatch for {rel_path}: {actual} != {expected_hash}"
    return local_dst


EVAL_LOCAL = Path("/content/fast_eval_out")
TARGET_SPECS = {
    "branch_a": (str(DRIVE_CKPTS / "branch_a" / f"step_{cfg.total_updates:04d}"), None),
    "branch_b": (str(DRIVE_CKPTS / "branch_b" / f"step_{cfg.total_updates:04d}"), None),
    "official_bge_m3": (REFERENCE_MODEL_ID, REFERENCE_REVISION),
}

eval_reports = {}
for name in EVAL_MODELS:
    model_arg, rev_arg = TARGET_SPECS[name]
    drive_eval_dir = DRIVE_RESULTS / name
    staged_dir = None
    if Path(model_arg).is_dir() and not (
        (drive_eval_dir / "eval_summary.json").is_file()
        and (drive_eval_dir / "per_query_scores.json").is_file()
    ):
        staged_dir = Path("/content/eval_models") / name
        local_model = str(stage_eval_weights_to_local(Path(model_arg), staged_dir))
    else:
        local_model = model_arg

    report = run_fast_model_eval(
        model_name=name,
        model_path=local_model,
        tokenized_paths=TOKENIZED_PATHS,
        raw_mldr_dir=RAW_LOCAL,
        local_out_dir=EVAL_LOCAL / name,
        drive_out_dir=drive_eval_dir,
        revision=rev_arg,
        max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
        max_batch_size=MAX_EVAL_BATCH_SIZE,
        chunk_docs=CHUNK_DOCS,
        rerank_chunk_docs=RERANK_CHUNK_DOCS,
        verify_parity_samples=VERIFY_PARITY_SAMPLES,
    )
    eval_reports[name] = report
    if staged_dir is not None and staged_dir.exists():
        shutil.rmtree(staged_dir, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    # Compute B - A bootstrap immediately as soon as both branch_a and branch_b are done
    pq_a_path = DRIVE_RESULTS / "branch_a" / "per_query_scores.json"
    pq_b_path = DRIVE_RESULTS / "branch_b" / "per_query_scores.json"
    if pq_a_path.is_file() and pq_b_path.is_file() and not (DRIVE_RESULTS / "bootstrap_comparison.json").is_file():
        pq_a = json.loads(pq_a_path.read_text(encoding="utf-8"))
        pq_b = json.loads(pq_b_path.read_text(encoding="utf-8"))
        comparison = {}
        for method in ("hybrid_all", "dense", "sparse", "colbert", "dense_sparse"):
            scores_a = {lang: pq_a[lang][method]["ndcg@10"] for lang in LANGUAGES}
            scores_b = {lang: pq_b[lang][method]["ndcg@10"] for lang in LANGUAGES}
            comparison[method] = paired_stratified_bootstrap(scores_a, scores_b)
        boot_local = EVAL_LOCAL / "bootstrap_comparison.json"
        boot_local.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        _copy_file_resilient(boot_local, DRIVE_RESULTS / "bootstrap_comparison.json")
        print("=== Paired Bootstrap Comparison (B - A) ===")
        print(json.dumps(comparison, indent=2))
            """
        ),
        _code_cell(
            """
# 6. Final Evaluation Summary Table
for name in EVAL_MODELS:
    p = DRIVE_RESULTS / name / "eval_summary.json"
    if p.is_file():
        rep = json.loads(p.read_text(encoding="utf-8"))
        print(f"=== {name} (macro nDCG@10 x100) ===")
        print(json.dumps(rep["macro"], indent=2))
        print("Per-lang:", json.dumps(rep["per_lang"], indent=2))

boot_p = DRIVE_RESULTS / "bootstrap_comparison.json"
if boot_p.is_file():
    print("=== Bootstrap (B - A) ===")
    print(boot_p.read_text(encoding="utf-8"))
            """
        ),
    ]
    return _notebook(cells)


def build_skd24_b25_dev_notebook() -> Dict[str, object]:
    cells = [
        _md_cell(
            """
# BGE-M3 SKD 24h Verification Round (`B25` vs `A` on MLDR `dev`)

Dedicated Colab T4 notebook for `research/SKD_24H.md` (`D-013`, `D-014`, `D-015`):
- **Preserves historical artifacts**: never modifies `branch_a`, `branch_b` (B50), or `results/` (MLDR `test`).
- **Budget & resume safe (`<= 24h`)**: persists `round_start_epoch` in `results_skd24_dev/budget_state.json`, checks remaining wall-clock and CU budget before training and before each language, and supports automatic checkpoint + chunk resumption.
- **Forward equivalence gate**: verifies `_forward_m3` loss and gradients against FlagEmbedding at `alpha = 0` and `0.50` and verifies `0.75 * L0 + 0.25 * L_KD` with detached teacher at `alpha = 0.25` before B25 training.
- **Strict dev protocol**: locks `100` selection + `100` test queries per language (with the 20 Hindi probe IDs pinned to selection) BEFORE evaluation, saves raw `(D, S_raw, M)` on top-200 Dense candidates, locks shared `s*` on selection only, then evaluates `H1`, `H2`, and `H3` with 10,000-resample paired bootstrap.
            """
        ),
        _code_cell(
            """
# 1. SKD 24h Run Configuration (Edit REMAINING_CU / CU_PER_HOUR if tracking CU explicitly)
DEADLINE_HOURS = 24.0
REMAINING_CU = None              # e.g. 120.0 (float) or None if tracking wall-clock only
CU_PER_HOUR = None               # e.g. 1.9 or 5.0 (float) or None
ALLOW_FALLBACK_A_VS_B50 = True   # Fallback to A vs B50 on dev if budget insufficient for B25

TIER = "target"                  # U=300, W=30 (4,800 queries/branch)
PASSAGE_MAX_LEN = 512
BATCH_SIZE = 2
GRAD_ACCUM = 8
SKD_ALPHA = 0.25

DOC_MAX_LEN_EVAL = 8192
QUERY_MAX_LEN_EVAL = 512
MAX_TOKENS_PER_BATCH = 8192
MAX_EVAL_BATCH_SIZE = 8
CHUNK_DOCS = 500
RERANK_CHUNK_DOCS = 250
VERIFY_PARITY_SAMPLES = 5
            """
        ),
        _code_cell(
            """
# 2. Mount Drive, Sync Repo, Install FlagEmbedding (--no-deps), Run CPU Tests & Stage Dev Data
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
from google.colab import drive

drive.mount("/content/drive")
DRIVE_ROOT = Path("/content/drive/MyDrive/BGE-M3")
WORK_DIR = Path("/content/bge-m3-repro")

assert torch.cuda.is_available(), "CUDA GPU required (Tesla T4 or compatible GPU)."
cc = torch.cuda.get_device_capability(0)
print(
    f"GPU: {torch.cuda.get_device_name(0)} | CC={cc} | "
    f"VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GiB | "
    f"native_bf16={cc[0] >= 8 and torch.cuda.is_bf16_supported()}"
)

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
if (DRIVE_ROOT / "repo" / "src" / "bge_m3_repro").is_dir():
    for _attempt in range(4):
        try:
            shutil.copytree(DRIVE_ROOT / "repo", WORK_DIR)
            break
        except OSError:
            if _attempt == 3:
                raise
            shutil.rmtree(WORK_DIR, ignore_errors=True)
            time.sleep(3 * (2**_attempt))
else:
    CLONE_DIR = Path("/content/NLP-Retrieval-Project")
    if CLONE_DIR.exists():
        shutil.rmtree(CLONE_DIR)
    print(f"Drive repo not found; cloning {GITHUB_REPO_URL}...")
    subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(CLONE_DIR)], check=True)
    WORK_DIR = CLONE_DIR / "bge_m3_finetune" if (CLONE_DIR / "bge_m3_finetune").is_dir() else CLONE_DIR

os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)], check=True)

env = os.environ.copy()
env["PYTHONPATH"] = str(WORK_DIR / "src")
t_res = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    env=env,
    capture_output=True,
    text=True,
)
print(t_res.stdout)
assert t_res.returncode == 0, t_res.stderr

from bge_m3_repro.budget_tracker import (
    BudgetGuardExceeded,
    assess_round_feasibility,
    check_stage_budget_guard,
    load_or_init_budget_state,
    save_budget_state,
    verify_round_completeness,
)
from bge_m3_repro.checkpoint_utils import sha256_file, verify_checksums
from bge_m3_repro.config import (
    LANGUAGES,
    SCALE_TIERS,
    TrainingConfig,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
)
from bge_m3_repro.fast_eval_mldr import (
    prepare_tokenized_mldr,
    resolve_checkpoint_identifier,
    run_fast_model_eval,
)
from bge_m3_repro.skd24_eval import (
    build_or_load_dev_split,
    evaluate_skd24_test_half,
    load_dev_rows_and_qrels,
    select_and_lock_fusion_weight,
)
from bge_m3_repro.train_m3 import (
    _copy_dir_resilient,
    _copy_file_resilient,
    _move_batch_to_device,
    _trim_host_memory,
    _verify_checksums_resilient,
    build_flag_m3_model,
    collate_manifest_batch,
    run_training_phase,
    verify_baseline_pair_compatibility,
    verify_compatible_checkpoint_config,
    verify_skd_forward_equivalence,
)

DRIVE_CKPTS = DRIVE_ROOT / "checkpoints"
DRIVE_LOGS = DRIVE_ROOT / "logs"
DRIVE_ROUND_DIR = DRIVE_ROOT / "results_skd24_dev"
DRIVE_ROUND_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_TOKENIZED_TEST = DRIVE_ROOT / f"datasets/mldr_tokenized_{DOC_MAX_LEN_EVAL}"
DRIVE_TOKENIZED_DEV = DRIVE_ROOT / f"datasets/mldr_tokenized_dev_{DOC_MAX_LEN_EVAL}"

PREP_LOCAL = Path("/content/data/prepared")
if PREP_LOCAL.exists():
    shutil.rmtree(PREP_LOCAL)
_copy_dir_resilient(DRIVE_ROOT / "datasets" / "prepared", PREP_LOCAL)
assert not verify_checksums(PREP_LOCAL), "Prepared dataset checksums failed!"
MANIFEST = PREP_LOCAL / f"tier_{TIER}" / "train_manifest.jsonl"
MANIFEST_SHA = sha256_file(MANIFEST)

RAW_LOCAL = Path("/content/data/mldr_raw")
RAW_LOCAL.mkdir(parents=True, exist_ok=True)
for lang in LANGUAGES:
    dst_lang = RAW_LOCAL / f"mldr-v1.0-{lang}"
    dst_lang.mkdir(parents=True, exist_ok=True)
    for fname in ("dev.jsonl.gz", "corpus.jsonl.gz"):
        if not (dst_lang / fname).is_file():
            _copy_file_resilient(
                DRIVE_ROOT / "datasets" / "mldr_raw" / f"mldr-v1.0-{lang}" / fname,
                dst_lang / fname,
            )
_copy_dir_resilient(DRIVE_ROOT / "datasets" / "mldr_raw" / "qrels", RAW_LOCAL / "qrels")

tier_obj = next(t for t in SCALE_TIERS if t.name == TIER)
cfg = TrainingConfig(
    total_updates=tier_obj.total_updates,
    passage_max_len=PASSAGE_MAX_LEN,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    knowledge_distillation=True,
    skd_alpha=SKD_ALPHA,
)
print(f"Staged prepared manifest (sha={MANIFEST_SHA[:12]}...) and MLDR dev/corpus/qrels.")
            """
        ),
        _code_cell(
            """
# 3. Budget Feasibility Check, Input Checkpoint Verification & Forward Equivalence Gate
BUDGET_PATH = DRIVE_ROUND_DIR / "budget_state.json"
budget_state = load_or_init_budget_state(
    BUDGET_PATH,
    deadline_hours=DEADLINE_HOURS,
    remaining_cu=REMAINING_CU,
    cu_per_hour=CU_PER_HOUR,
)

shared_drive_ckpt = DRIVE_CKPTS / "shared" / f"step_{cfg.split_update:04d}"
branch_a_drive_ckpt = DRIVE_CKPTS / "branch_a" / f"step_{cfg.total_updates:04d}"
branch_b25_final_ckpt = DRIVE_CKPTS / "branch_b25" / f"step_{cfg.total_updates:04d}"
branch_b50_final_ckpt = DRIVE_CKPTS / "branch_b" / f"step_{cfg.total_updates:04d}"

eval_a_drive = DRIVE_ROUND_DIR / "eval_branch_a"
eval_b25_drive = DRIVE_ROUND_DIR / "eval_branch_b25"
eval_a_done = (eval_a_drive / "eval_summary.json").is_file() and (eval_a_drive / "per_query_scores.json").is_file()
eval_b25_done = (eval_b25_drive / "eval_summary.json").is_file() and (eval_b25_drive / "per_query_scores.json").is_file()

LANG_EST_HOURS = {"hi": 1.2, "ko": 2.2, "fr": 3.8}


def _rem_eval_hours(eval_dir: Path) -> float:
    return sum(
        hrs
        for lang, hrs in LANG_EST_HOURS.items()
        if not (eval_dir / "lang_cache" / f"{lang}.json").is_file()
    )


def _find_latest_valid_ckpt(parent_dir: Path) -> Path | None:
    if not parent_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in parent_dir.iterdir() if p.is_dir() and p.name.startswith("step_")),
        key=lambda p: int(p.name.split("_", 1)[1]) if "_" in p.name and p.name.split("_", 1)[1].isdigit() else -1,
        reverse=True,
    )
    for cand in candidates:
        if not _verify_checksums_resilient(cand):
            return cand
    return None


latest_b25_ckpt = _find_latest_valid_ckpt(DRIVE_CKPTS / "branch_b25")
rem_b25_train_hrs = 2.5
if latest_b25_ckpt is not None:
    done_steps = int(json.loads((latest_b25_ckpt / "trainer_state.json").read_text(encoding="utf-8"))["global_step"])
    rem_b25_train_hrs = max(0.0, (cfg.total_updates - done_steps) * 28.0 / 3600.0)

feasibility = assess_round_feasibility(
    state=budget_state,
    shared_ckpt_dir=shared_drive_ckpt,
    branch_a_ckpt_dir=branch_a_drive_ckpt,
    branch_b25_ckpt_dir=branch_b25_final_ckpt,
    branch_b50_ckpt_dir=branch_b50_final_ckpt,
    eval_a_done=eval_a_done,
    eval_b25_done=eval_b25_done,
    b25_train_hours=rem_b25_train_hrs,
    eval_a_remaining_hours=_rem_eval_hours(eval_a_drive),
    eval_b25_remaining_hours=_rem_eval_hours(eval_b25_drive),
)
print("=== Round Feasibility ===")
print(json.dumps(feasibility, indent=2))

if feasibility["action"] == "FEASIBILITY_STOP":
    budget_state["status"] = "FEASIBILITY_STOP"
    budget_state["fallback_reason"] = feasibility["reason"]
    save_budget_state(BUDGET_PATH, budget_state)
    raise RuntimeError(f"Stopped at feasibility check: {feasibility['reason']}")

if feasibility["action"] == "FALLBACK_A_VS_B50_DEV":
    assert ALLOW_FALLBACK_A_VS_B50, feasibility["reason"]
    ACTIVE_BRANCH_B = "branch_b"
    IS_FALLBACK_B50 = True
    budget_state["fallback_mode"] = "a_vs_b50_dev"
    budget_state["fallback_reason"] = feasibility["reason"]
    save_budget_state(BUDGET_PATH, budget_state)
    print("[FALLBACK] Running A vs existing B50 on dev only:", feasibility["reason"])
else:
    ACTIVE_BRANCH_B = "branch_b25"
    IS_FALLBACK_B50 = False
    if feasibility.get("has_shared") and feasibility.get("has_branch_a"):
        baseline_check = verify_baseline_pair_compatibility(
            shared_drive_ckpt, branch_a_drive_ckpt, cfg, MANIFEST_SHA
        )
        print(
            "Verified shared step_0030 & branch_a step_0300:",
            {k: v["global_step"] for k, v in baseline_check.items()},
        )

# Run forward loss & gradient equivalence check (alpha=0, 0.50, 0.25) before B25 training
equiv_path = DRIVE_ROUND_DIR / "forward_equivalence_check.json"
if not IS_FALLBACK_B50 and not equiv_path.is_file():
    print("Running forward equivalence check (alpha = 0, 0.50, 0.25)...")
    first_micro = []
    with MANIFEST.open("rt", encoding="utf-8") as mf:
        for ln in mf:
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            if not first_micro or int(row["batch_idx"]) == int(first_micro[0]["batch_idx"]):
                first_micro.append(row)
            else:
                break
    dev_gpu = torch.device("cuda")
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    local_shared_probe = Path("/content/train_out/_equiv_shared")
    if local_shared_probe.exists():
        shutil.rmtree(local_shared_probe)
    init_probe = None
    if shared_drive_ckpt.is_dir():
        _copy_dir_resilient(shared_drive_ckpt, local_shared_probe)
        init_probe = local_shared_probe
    probe_model, probe_tok = build_flag_m3_model(
        cfg=cfg, use_self_distill=False, self_distill_start_step=0, init_dir=init_probe
    )
    probe_model.to(dev_gpu)
    mb0 = _move_batch_to_device(
        collate_manifest_batch(first_micro, probe_tok, cfg.query_max_len, cfg.passage_max_len),
        dev_gpu,
    )
    equiv_report = verify_skd_forward_equivalence(
        probe_model, mb0, amp_dtype=amp_dtype, atol_loss=2e-3, atol_grad=2e-2
    )
    equiv_path.write_text(json.dumps(equiv_report, indent=2), encoding="utf-8")
    print("Forward equivalence PASSED:", json.dumps(equiv_report, indent=2))
    del probe_model, probe_tok, mb0, first_micro
    shutil.rmtree(local_shared_probe, ignore_errors=True)
    _trim_host_memory()
    torch.cuda.empty_cache()
            """
        ),
        _code_cell(
            """
# 4. Train B25 (alpha=0.25, step 31..300) with Auto-Resume from shared/step_0030 or partial branch_b25
TRAIN_OUT = Path("/content/train_out")
DRIVE_B25_DIR = DRIVE_CKPTS / "branch_b25"
DRIVE_B25_DIR.mkdir(parents=True, exist_ok=True)


if not IS_FALLBACK_B50:
    if feasibility.get("needs_retrain_pair"):
        print("[retrain] Retraining shared (1..30) and branch_a (31..300) because baseline checkpoints were missing...")
        cfg_no_skd = TrainingConfig(
            total_updates=cfg.total_updates,
            passage_max_len=cfg.passage_max_len,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            knowledge_distillation=False,
            skd_alpha=0.0,
        )
        if not (shared_drive_ckpt.is_dir() and not _verify_checksums_resilient(shared_drive_ckpt)):
            check_stage_budget_guard(budget_state, "shared_train", estimated_stage_hours=0.5)
            run_training_phase(
                phase="shared",
                manifest_path=MANIFEST,
                output_dir=TRAIN_OUT,
                cfg=cfg_no_skd,
                drive_sync_dir=DRIVE_CKPTS / "shared",
                drive_logs_dir=DRIVE_LOGS,
            )
        if not (branch_a_drive_ckpt.is_dir() and not _verify_checksums_resilient(branch_a_drive_ckpt)):
            check_stage_budget_guard(budget_state, "branch_a_train", estimated_stage_hours=2.5)
            local_shared_a = TRAIN_OUT / "_resume_a" / shared_drive_ckpt.name
            _copy_dir_resilient(shared_drive_ckpt, local_shared_a)
            run_training_phase(
                phase="branch_a",
                manifest_path=MANIFEST,
                output_dir=TRAIN_OUT,
                cfg=cfg_no_skd,
                resume_dir=local_shared_a,
                drive_sync_dir=DRIVE_CKPTS / "branch_a",
                drive_logs_dir=DRIVE_LOGS,
            )
            shutil.rmtree(TRAIN_OUT / "_resume_a", ignore_errors=True)

    b25_done = branch_b25_final_ckpt.is_dir() and not _verify_checksums_resilient(branch_b25_final_ckpt)
    if b25_done:
        b25_meta = verify_compatible_checkpoint_config(branch_b25_final_ckpt, cfg, MANIFEST_SHA)
        print(
            f"[branch_b25] Already completed step_{cfg.total_updates:04d} "
            f"(skd_alpha={b25_meta.get('skd_alpha')}, skd_fwds={b25_meta.get('skd_active_forwards')})."
        )
    else:
        latest_b25 = _find_latest_valid_ckpt(DRIVE_B25_DIR)
        resume_source = latest_b25 if latest_b25 is not None else shared_drive_ckpt
        rem_steps = cfg.total_updates - int(
            json.loads((resume_source / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
        )
        est_train_hrs = max(0.2, (rem_steps * 28.0) / 3600.0)
        check_stage_budget_guard(budget_state, "branch_b25_train", estimated_stage_hours=est_train_hrs)

        local_resume = TRAIN_OUT / "_resume_b25" / resume_source.name
        if local_resume.exists():
            shutil.rmtree(local_resume)
        _copy_dir_resilient(resume_source, local_resume)
        t_tr0 = time.perf_counter()
        b25_summary = run_training_phase(
            phase="branch_b25",
            manifest_path=MANIFEST,
            output_dir=TRAIN_OUT,
            cfg=cfg,
            resume_dir=local_resume,
            drive_sync_dir=DRIVE_B25_DIR,
            drive_logs_dir=DRIVE_LOGS,
        )
        budget_state["stage_timings_sec"]["branch_b25_train"] = time.perf_counter() - t_tr0
        save_budget_state(BUDGET_PATH, budget_state)
        shutil.rmtree(TRAIN_OUT / "_resume_b25", ignore_errors=True)
        b25_meta = verify_compatible_checkpoint_config(branch_b25_final_ckpt, cfg, MANIFEST_SHA)
        assert int(b25_meta["skd_active_forwards"]) == (cfg.total_updates - cfg.split_update) * cfg.gradient_accumulation_steps
        print("[branch_b25] Finished and verified:", json.dumps(b25_summary, indent=2))
        _trim_host_memory()
            """
        ),
        _code_cell(
            """
# 5. Lock Dev 100+100 Split BEFORE Eval & Pre-Tokenize Dev Queries/Corpus Once
from transformers import AutoTokenizer

SPLIT_MANIFEST_PATH = DRIVE_ROUND_DIR / "dev_split_manifest.json"
dev_split_manifest = build_or_load_dev_split(RAW_LOCAL, SPLIT_MANIFEST_PATH)
assert dev_split_manifest["total_selection_queries"] == 300
assert dev_split_manifest["total_test_queries"] == 300
assert len(dev_split_manifest["probe_qids_hi"]) == 20
print(
    f"Locked dev split (sha={dev_split_manifest['split_sha256'][:12]}...): "
    f"selection={dev_split_manifest['total_selection_queries']}, test={dev_split_manifest['total_test_queries']}"
)

TOKENIZED_DEV_LOCAL = Path(f"/content/data/mldr_tokenized_dev_{DOC_MAX_LEN_EVAL}")
TEST_TOK_LOCAL = Path(f"/content/data/mldr_tokenized_test_{DOC_MAX_LEN_EVAL}")
if DRIVE_TOKENIZED_TEST.is_dir():
    TEST_TOK_LOCAL.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        src_pt = DRIVE_TOKENIZED_TEST / f"{lang}_tokenized.pt"
        dst_pt = TEST_TOK_LOCAL / f"{lang}_tokenized.pt"
        if src_pt.is_file() and not dst_pt.is_file():
            _copy_file_resilient(src_pt, dst_pt)

tok = AutoTokenizer.from_pretrained(UNSUPERVISED_MODEL_ID, revision=UNSUPERVISED_REVISION)
TOKENIZED_DEV_PATHS = prepare_tokenized_mldr(
    mldr_dir=RAW_LOCAL,
    output_dir=TOKENIZED_DEV_LOCAL,
    tokenizer=tok,
    drive_tokenized_dir=DRIVE_TOKENIZED_DEV,
    query_max_len=QUERY_MAX_LEN_EVAL,
    doc_max_len=DOC_MAX_LEN_EVAL,
    languages=LANGUAGES,
    split="dev",
    reuse_corpus_from_dir=TEST_TOK_LOCAL if TEST_TOK_LOCAL.is_dir() else None,
)
del tok
_trim_host_memory()
print("Ready pre-tokenized dev paths:", {k: str(v) for k, v in TOKENIZED_DEV_PATHS.items()})
            """
        ),
        _code_cell(
            """
# 6. Streaming Dev Eval (1 Pass per Branch, Raw Top-200 D/S/M Saved, Budget Guarded)
def stage_eval_weights_to_local(drive_ckpt_dir: Path, local_dst: Path) -> Path:
    if local_dst.exists():
        shutil.rmtree(local_dst)
    local_dst.mkdir(parents=True, exist_ok=True)
    expected = json.loads((drive_ckpt_dir / "checksums.json").read_text(encoding="utf-8"))
    for rel_path, expected_hash in expected.items():
        if rel_path == "training_state.pt":
            continue
        src = drive_ckpt_dir / rel_path
        dst = local_dst / rel_path
        _copy_file_resilient(src, dst)
        actual = sha256_file(dst)
        assert actual == expected_hash, f"Hash mismatch for {rel_path}: {actual} != {expected_hash}"
    return local_dst


LANG_EST_HOURS = {"hi": 1.2, "ko": 2.2, "fr": 3.8}
EVAL_LOCAL = Path("/content/fast_eval_dev_out")
BRANCH_PAIRS = [
    ("branch_a", branch_a_drive_ckpt),
    (ACTIVE_BRANCH_B, DRIVE_CKPTS / ACTIVE_BRANCH_B / f"step_{cfg.total_updates:04d}"),
]

budget_halted = False
for br_name, ckpt_drive_dir in BRANCH_PAIRS:
    drive_eval_dir = DRIVE_ROUND_DIR / f"eval_{br_name}"
    ckpt_id = resolve_checkpoint_identifier(str(ckpt_drive_dir))
    staged_dir = Path("/content/eval_models") / br_name
    need_stage = not (
        (drive_eval_dir / "eval_summary.json").is_file()
        and (drive_eval_dir / "per_query_scores.json").is_file()
        and all((drive_eval_dir / "raw_candidates" / f"{lang}.json").is_file() for lang in LANGUAGES)
    )
    local_model = str(stage_eval_weights_to_local(ckpt_drive_dir, staged_dir)) if need_stage else str(ckpt_drive_dir)

    def _guard(lang: str) -> None:
        est = LANG_EST_HOURS.get(lang, 3.0)
        hi_cache = drive_eval_dir / "lang_cache" / "hi.json"
        if lang != "hi" and hi_cache.is_file():
            try:
                hi_hrs = float(json.loads(hi_cache.read_text(encoding="utf-8"))["timing"]["total_sec"]) / 3600.0
                scale = max(1.0, hi_hrs / LANG_EST_HOURS["hi"])
                est = est * scale
            except Exception:
                pass
        check_stage_budget_guard(
            budget_state,
            stage_name=f"eval_{br_name}_{lang}",
            estimated_stage_hours=est,
            reserve_hours=0.25,
        )

    try:
        t_ev0 = time.perf_counter()
        rep = run_fast_model_eval(
            model_name=br_name,
            model_path=local_model,
            tokenized_paths=TOKENIZED_DEV_PATHS,
            raw_mldr_dir=RAW_LOCAL,
            local_out_dir=EVAL_LOCAL / br_name,
            drive_out_dir=drive_eval_dir,
            max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
            max_batch_size=MAX_EVAL_BATCH_SIZE,
            chunk_docs=CHUNK_DOCS,
            rerank_chunk_docs=RERANK_CHUNK_DOCS,
            verify_parity_samples=VERIFY_PARITY_SAMPLES,
            split="dev",
            checkpoint_identifier=ckpt_id,
            save_raw_candidates=True,
            budget_guard_fn=_guard,
        )
        budget_state["stage_timings_sec"][f"eval_{br_name}"] = time.perf_counter() - t_ev0
        save_budget_state(BUDGET_PATH, budget_state)
        print(f"[dev-eval] {br_name} summary:", json.dumps(rep["macro"], indent=2))
    except BudgetGuardExceeded as exc:
        print("BUDGET GUARD TRIGGERED:", exc)
        budget_state["status"] = "INCOMPLETE_BUDGET_GUARD"
        budget_state["fallback_reason"] = str(exc)
        save_budget_state(BUDGET_PATH, budget_state)
        budget_halted = True
        break
    finally:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        _trim_host_memory()
        torch.cuda.empty_cache()

if budget_halted:
    print("Session paused cleanly due to budget/deadline guard. Resume when more CU or time is available.")
            """
        ),
        _code_cell(
            """
# 7. CPU Fusion Selection, Lock s*, Evaluate H1/H2/H3 on Test-Half & Verify Completeness
eval_a_drive = DRIVE_ROUND_DIR / "eval_branch_a"
eval_b_drive = DRIVE_ROUND_DIR / f"eval_{ACTIVE_BRANCH_B}"
active_b_ckpt = DRIVE_CKPTS / ACTIVE_BRANCH_B / f"step_{cfg.total_updates:04d}"

comp = verify_round_completeness(
    round_dir=DRIVE_ROUND_DIR,
    eval_a_dir=eval_a_drive,
    eval_b_dir=eval_b_drive,
    branch_b_ckpt_dir=active_b_ckpt,
    branch_b_log_path=DRIVE_LOGS / ACTIVE_BRANCH_B / "train_log.jsonl",
)
# Before step 7 outputs exist, ensure eval A and eval B raw_candidates & per_query_scores exist
eval_ready = (
    (eval_a_drive / "per_query_scores.json").is_file()
    and (eval_b_drive / "per_query_scores.json").is_file()
    and all((eval_a_drive / "raw_candidates" / f"{lang}.json").is_file() for lang in LANGUAGES)
    and all((eval_b_drive / "raw_candidates" / f"{lang}.json").is_file() for lang in LANGUAGES)
)

if not eval_ready or budget_halted:
    budget_state["status"] = "INCOMPLETE_BUDGET_GUARD" if budget_halted else "INCOMPLETE_MISSING_ARTIFACT"
    save_budget_state(BUDGET_PATH, budget_state)
    raise RuntimeError(f"Cannot compute H1/H2/H3 yet; missing eval artifacts: {comp['missing']}")

_, dev_qrels = load_dev_rows_and_qrels(RAW_LOCAL, languages=LANGUAGES)
raw_a = {
    lang: json.loads((eval_a_drive / "raw_candidates" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in LANGUAGES
}
raw_b = {
    lang: json.loads((eval_b_drive / "raw_candidates" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in LANGUAGES
}
selection_qids = {lang: dev_split_manifest["per_lang"][lang]["selection_qids"] for lang in LANGUAGES}

# Step 7a: Select & LOCK s strictly on selection split BEFORE opening test-half
selection_res = select_and_lock_fusion_weight(
    raw_a_by_lang=raw_a,
    raw_b_by_lang=raw_b,
    qrels_by_lang=dev_qrels,
    selection_qids_by_lang=selection_qids,
    branch_b_name=ACTIVE_BRANCH_B,
)
locked_s_payload = {
    "locked_s": selection_res["locked_s"],
    "winner_mean_macro_ab": selection_res["winner_mean_macro_ab"],
    "selection_criterion": selection_res["selection_criterion"],
    "tie_break_rule": selection_res["tie_break_rule"],
    "dev_split_sha256": dev_split_manifest["split_sha256"],
    "branch_b_name": ACTIVE_BRANCH_B,
}
(DRIVE_ROUND_DIR / "locked_s.json").write_text(json.dumps(locked_s_payload, indent=2), encoding="utf-8")
(DRIVE_ROUND_DIR / "dev_selection_table.json").write_text(json.dumps(selection_res, indent=2), encoding="utf-8")
print(f"LOCKED s* = {selection_res['locked_s']} (saved before opening test-half)")

# Step 7b: Open test-half once and evaluate H1, H2, H3 with 10k paired bootstrap
pq_a_full = json.loads((eval_a_drive / "per_query_scores.json").read_text(encoding="utf-8"))
pq_b_full = json.loads((eval_b_drive / "per_query_scores.json").read_text(encoding="utf-8"))
h_report, test_per_query = evaluate_skd24_test_half(
    per_query_a_full=pq_a_full,
    per_query_b_full=pq_b_full,
    raw_a_by_lang=raw_a,
    raw_b_by_lang=raw_b,
    qrels_by_lang=dev_qrels,
    dev_split_manifest=dev_split_manifest,
    locked_s=float(locked_s_payload["locked_s"]),
    n_resamples=10000,
    seed=42,
    branch_b_name=ACTIVE_BRANCH_B,
    is_fallback=IS_FALLBACK_B50,
)
(DRIVE_ROUND_DIR / "h1_h2_h3_report.json").write_text(json.dumps(h_report, indent=2), encoding="utf-8")
(DRIVE_ROUND_DIR / "test_per_query_scores.json").write_text(json.dumps(test_per_query), encoding="utf-8")

# Step 7c: Final completeness gate
final_comp = verify_round_completeness(
    round_dir=DRIVE_ROUND_DIR,
    eval_a_dir=eval_a_drive,
    eval_b_dir=eval_b_drive,
    branch_b_ckpt_dir=active_b_ckpt,
    branch_b_log_path=DRIVE_LOGS / ACTIVE_BRANCH_B / "train_log.jsonl",
)
assert final_comp["complete"], f"Incomplete round artifacts: {final_comp['missing']}"
budget_state["status"] = "COMPLETE"
save_budget_state(BUDGET_PATH, budget_state)

print("=== H1 (Primary Hybrid All) ===")
print(json.dumps(h_report["H1_hybrid_all_primary"], indent=2))
print("=== H2 (Delta Sparse - Delta Dense) ===")
print(json.dumps(h_report["H2_sparse_minus_dense"], indent=2))
print("=== H3 (Locked Fusion s*) ===")
print(json.dumps(h_report["H3_locked_fusion_exploratory"], indent=2))
print("ALL ARTIFACTS VERIFIED IN", DRIVE_ROUND_DIR, ". Disconnect runtime to save CU!")
            """
        ),
    ]
    return _notebook(cells)


def build_l4_600_notebook() -> Dict[str, object]:
    cells = [
        _md_cell(
            """
# BGE-M3 Unified Fine-tuning L4 · 600 Steps (`A` vs `B50` on MLDR `dev`)

Dedicated Colab L4 (24 GB) notebook for `research/L4_600.md` (`D-016`):
- **Isolated Run Storage**: saves all configs, pilot logs, checkpoints, caches, scores, CSVs, and Markdown report under `MyDrive/BGE-M3/runs/l4_600_20261218/<RUN_ID>/`, preserving historical `checkpoints/`, `results/`, and `results_skd24_dev/` untouched.
- **Direct `TrainingConfig` Fields**: initializes from `BAAI/bge-m3-unsupervised` (`U=600`, `warmup_ratio=0.08` -> 48 steps, `split_ratio=0.35` -> 210 shared steps, `LR=1e-5`, `passage_max_len=512`, `batch_size=2`, `grad_accum=4`, `checkpoint_interval=150`). Uses `tier_target/train_manifest.jsonl` (4,800 queries, 2,400 microbatches) directly without old `select_scale_tier`.
- **Two-Branch Pilot & Eval Benchmark Before Locking**: benchmarks both A and B50 (1 warmup + 5 measured updates), verifies VRAM `<= 90%` & Host RAM `>= 8 GiB`, finite gradients on both heads, FlagEmbedding forward equivalence, checkpoint save/sync/reload, and two-pass eval timing (`2048 -> 8192/4096/1024`) before locking `doc_max_len` against `22:30` VN / CU budget.
- **Full Auto-Resume**: supports resuming both `shared` (150 -> 210) and `branch_a` / `branch_b` (300 -> 450 -> 600) while keeping `shared/step_0210` intact.
- **Strict Dev Protocol**: evaluates all 600 dev queries (`hi`, `ko`, `fr`), reports primary paired bootstrap (`10,000` resamples, seed `42`) on the 300 test-half queries (`D-015`) plus descriptive table on all 600 queries.
            """
        ),
        _code_cell(
            """
# 1. L4 600-Step Run Configuration (Edit REMAINING_CU / CU_PER_HOUR before running)
RUN_ID = "l4_600_20261218_main"  # Keep constant across Colab disconnects to auto-resume

TOTAL_UPDATES = 600              # Primary approved schedule (420/300 fallback requires explicit approval)
WARMUP_RATIO = 0.08              # 48 warmup steps at U=600
SPLIT_RATIO = 0.35               # 210 shared steps at U=600
LEARNING_RATE = 1e-5
QUERY_MAX_LEN = 512
PASSAGE_MAX_LEN = 512
BATCH_SIZE = 2
GRAD_ACCUM = 4
SUB_BATCH_SIZE = 1
PROBE_SUB_BATCH_2 = True         # Probes sub_batch_size=2 in pilot; uses 2 only if faster & passes checks
CHECKPOINT_INTERVAL = 150        # Saves shared@150,210 and A/B50@300,450,600
SKD_ALPHA = 0.50

REMAINING_CU = None              # Optional float (e.g. 100.0) to enforce CU cap explicitly
CU_PER_HOUR = None               # Optional float (e.g. 4.8) for L4 CU/h burn rate
WALL_CLOCK_BUDGET_HOURS = 12.0   # Default session budget for reproducible runs; set None to enforce VN 22:30 deadline
TARGET_DEADLINE_HOUR_VN = 22     # Used only when WALL_CLOCK_BUDGET_HOURS is None
TARGET_DEADLINE_MINUTE_VN = 30
GITHUB_REPO_URL = "https://github.com/trihohuu/NLP-Retrieval-Project.git"
ALLOW_FALLBACK_STEP_REDUCTION = False  # Must stay False unless user explicitly approves U=420 or U=300
LOCKED_DOC_MAX_LEN_OVERRIDE = None     # Optional int override (8192/4096/2048/1024)

MAX_TOKENS_PER_BATCH = 8192
MAX_EVAL_BATCH_SIZE = 8
CHUNK_DOCS = 500
RERANK_CHUNK_DOCS = 250
VERIFY_PARITY_SAMPLES = 5
            """
        ),
        _code_cell(
            """
# 2. Mount Drive, Sync Repo, Install FlagEmbedding (--no-deps), Run CPU Tests & Stage Manifest/Dev Data
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
from google.colab import drive

drive.mount("/content/drive")
DRIVE_ROOT = Path("/content/drive/MyDrive/BGE-M3")
DRIVE_RUN_DIR = DRIVE_ROOT / "runs" / "l4_600_20261218" / RUN_ID
for sub in ("checkpoints/shared", "checkpoints/branch_a", "checkpoints/branch_b", "logs", "eval/branch_a", "eval/branch_b", "pilot"):
    (DRIVE_RUN_DIR / sub).mkdir(parents=True, exist_ok=True)

WORK_DIR = Path("/content/bge-m3-repro")
assert torch.cuda.is_available(), "CUDA GPU required (NVIDIA L4 recommended)."
cc = torch.cuda.get_device_capability(0)
vram_bytes = torch.cuda.get_device_properties(0).total_memory
vram_gib = vram_bytes / (1024**3)
mem_lines = [ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith(("MemTotal:", "MemAvailable:"))]
mem_avail_kb = int(next(ln.split()[1] for ln in mem_lines if ln.startswith("MemAvailable:")))
mem_avail_gib = mem_avail_kb / (1024**2)

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
if (DRIVE_ROOT / "repo" / "src" / "bge_m3_repro").is_dir():
    for _attempt in range(4):
        try:
            shutil.copytree(DRIVE_ROOT / "repo", WORK_DIR)
            break
        except OSError:
            if _attempt == 3:
                raise
            shutil.rmtree(WORK_DIR, ignore_errors=True)
            time.sleep(3 * (2**_attempt))
else:
    CLONE_DIR = Path("/content/NLP-Retrieval-Project")
    if CLONE_DIR.exists():
        shutil.rmtree(CLONE_DIR)
    print(f"Drive repo not found; cloning {GITHUB_REPO_URL}...")
    subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(CLONE_DIR)], check=True)
    WORK_DIR = CLONE_DIR / "bge_m3_finetune" if (CLONE_DIR / "bge_m3_finetune").is_dir() else CLONE_DIR

os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)], check=True)

env = os.environ.copy()
env["PYTHONPATH"] = str(WORK_DIR / "src")
t_res = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    env=env,
    capture_output=True,
    text=True,
)
print(t_res.stdout)
assert t_res.returncode == 0, t_res.stderr

from bge_m3_repro.checkpoint_utils import sha256_file, verify_checksums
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
    benchmark_eval_at_doc_len,
    build_l4_comparison_report,
    evaluate_l4_schedule_budget,
    format_l4_csv_tables,
    format_l4_markdown_report,
    hours_until_vn_deadline,
    verify_eval_artifacts_completeness,
    vietnam_now,
)
from bge_m3_repro.skd24_eval import build_or_load_dev_split, load_dev_rows_and_qrels
from bge_m3_repro.train_m3 import (
    _copy_dir_resilient,
    _copy_file_resilient,
    _move_batch_to_device,
    _resolve_amp_dtype_and_precision,
    _trim_host_memory,
    _verify_checksums_resilient,
    build_flag_m3_model,
    collate_manifest_batch,
    find_latest_valid_checkpoint,
    group_manifest_batches,
    load_manifest,
    run_training_phase,
    verify_compatible_checkpoint_config,
    verify_skd_forward_equivalence,
)

now_vn = vietnam_now()
session_hours_budget = (
    float(WALL_CLOCK_BUDGET_HOURS)
    if WALL_CLOCK_BUDGET_HOURS is not None
    else hours_until_vn_deadline(now_vn, TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN)
)
print(f"VN Time: {now_vn.isoformat()} | Session budget H={session_hours_budget:.2f}h")
print(f"GPU: {torch.cuda.get_device_name(0)} | CC={cc} | VRAM={vram_bytes} B ({vram_gib:.2f} GiB, 90%={0.90*vram_gib:.2f} GiB) | native_bf16={cc[0] >= 8 and torch.cuda.is_bf16_supported()}")
print(f"Host RAM: {' | '.join(mem_lines)} | MemAvailable={mem_avail_gib:.2f} GiB")
print(subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout.strip())
assert mem_avail_gib >= 8.0, f"Low system RAM: {mem_avail_gib:.2f} GiB < 8.0 GiB"

from bge_m3_repro import prepare_mldr_cli
from bge_m3_repro.checkpoint_utils import write_checksums

# Stage target 4,800-query manifest & raw MLDR dev/corpus/qrels (downloads from HF if missing on Drive)
PREP_LOCAL = Path("/content/data/prepared")
RAW_LOCAL = Path("/content/data/mldr_raw")
PREP_DRIVE = DRIVE_ROOT / "datasets" / "prepared"
RAW_DRIVE = DRIVE_ROOT / "datasets" / "mldr_raw"

if PREP_LOCAL.exists():
    shutil.rmtree(PREP_LOCAL)

if (PREP_DRIVE / "checksums.json").is_file() and (RAW_DRIVE / "qrels").is_dir():
    _copy_dir_resilient(PREP_DRIVE, PREP_LOCAL)
    assert not verify_checksums(PREP_LOCAL), "Prepared dataset checksums failed!"
    RAW_LOCAL.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        dst_lang = RAW_LOCAL / f"mldr-v1.0-{lang}"
        dst_lang.mkdir(parents=True, exist_ok=True)
        for fname in ("dev.jsonl.gz", "corpus.jsonl.gz"):
            if not (dst_lang / fname).is_file():
                _copy_file_resilient(RAW_DRIVE / f"mldr-v1.0-{lang}" / fname, dst_lang / fname)
    _copy_dir_resilient(RAW_DRIVE / "qrels", RAW_LOCAL / "qrels")
else:
    print("Prepared MLDR datasets not found on Drive; downloading Shitao/MLDR and building target manifest...")
    RAW_LOCAL.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        "prepare_mldr_cli",
        "--data-dir", str(RAW_LOCAL),
        "--output-dir", str(PREP_LOCAL),
        "--queries-per-lang", "1600",
    ]
    prepare_mldr_cli.main()
    write_checksums(PREP_LOCAL)
    _copy_dir_resilient(PREP_LOCAL, PREP_DRIVE)

MANIFEST = PREP_LOCAL / "tier_target" / "train_manifest.jsonl"
MANIFEST_META_PATH = PREP_LOCAL / "tier_target" / "manifest_meta.json"
MANIFEST_SHA = sha256_file(MANIFEST)
MANIFEST_BATCHES = group_manifest_batches(load_manifest(MANIFEST))
assert len(MANIFEST_BATCHES) == 2400, f"Expected 2400 microbatches, got {len(MANIFEST_BATCHES)}"

# Lock D-015 dev 100+100 split before pilot or eval
SPLIT_MANIFEST_PATH = DRIVE_RUN_DIR / "dev_split_manifest.json"
dev_split_manifest = build_or_load_dev_split(RAW_LOCAL, SPLIT_MANIFEST_PATH)
assert dev_split_manifest["total_selection_queries"] == 300
assert dev_split_manifest["total_test_queries"] == 300

run_meta = {
    "run_id": RUN_ID,
    "started_at_vn": now_vn.isoformat(),
    "gpu": torch.cuda.get_device_name(0),
    "vram_bytes": int(vram_bytes),
    "vram_gib": round(vram_gib, 3),
    "host_mem_avail_gib": round(mem_avail_gib, 2),
    "manifest_path": "tier_target/train_manifest.jsonl",
    "manifest_sha256": MANIFEST_SHA,
    "dev_split_sha256": dev_split_manifest["split_sha256"],
    "total_updates": TOTAL_UPDATES,
    "warmup_ratio": WARMUP_RATIO,
    "split_ratio": SPLIT_RATIO,
    "learning_rate": LEARNING_RATE,
    "query_max_len": QUERY_MAX_LEN,
    "passage_max_len": PASSAGE_MAX_LEN,
    "batch_size": BATCH_SIZE,
    "grad_accum": GRAD_ACCUM,
    "skd_alpha": SKD_ALPHA,
    "checkpoint_interval": CHECKPOINT_INTERVAL,
    "remaining_cu": REMAINING_CU,
    "cu_per_hour": CU_PER_HOUR,
}
(DRIVE_RUN_DIR / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
_copy_file_resilient(MANIFEST_META_PATH, DRIVE_RUN_DIR / "manifest_meta.json")
print(f"Staged manifest (sha={MANIFEST_SHA[:12]}..., batches={len(MANIFEST_BATCHES)}) & dev split (sha={dev_split_manifest['split_sha256'][:12]}...).")
            """
        ),
        _code_cell(
            """
# 3. Pilot (Two Branches A & B50, Checkpoint Reload, Forward Equivalence, Eval Benchmark & Budget Gate)
from transformers import AutoModel, AutoTokenizer
from FlagEmbedding import BGEM3FlagModel
from bge_m3_repro.train_m3 import _trim_host_memory

PILOT_DECISION_PATH = DRIVE_RUN_DIR / "pilot" / "pilot_decision.json"
PILOT_OUT = Path("/content/pilot_out")
PILOT_OUT.mkdir(parents=True, exist_ok=True)


def _make_cfg(total_u: int, sub_bs: int, skd_on: bool, alpha: float) -> TrainingConfig:
    return TrainingConfig(
        model_name_or_path=UNSUPERVISED_MODEL_ID,
        model_revision=UNSUPERVISED_REVISION,
        seed=42,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        max_grad_norm=1.0,
        temperature=0.02,
        warmup_ratio=WARMUP_RATIO,
        query_max_len=QUERY_MAX_LEN,
        passage_max_len=PASSAGE_MAX_LEN,
        per_device_train_batch_size=BATCH_SIZE,
        train_group_size=8,
        gradient_accumulation_steps=GRAD_ACCUM,
        sub_batch_size=sub_bs,
        total_updates=total_u,
        split_ratio=SPLIT_RATIO,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        knowledge_distillation=skd_on,
        skd_alpha=alpha,
    )


if PILOT_DECISION_PATH.is_file():
    pilot_decision = json.loads(PILOT_DECISION_PATH.read_text(encoding="utf-8"))
    print("Loaded existing pilot_decision.json from Drive:", json.dumps(pilot_decision["budget_decision"], indent=2))
else:
    train_pilots = {}
    for sb in ([SUB_BATCH_SIZE, 2] if (PROBE_SUB_BATCH_2 and SUB_BATCH_SIZE == 1) else [SUB_BATCH_SIZE]):
        label = f"sb{sb}"
        cached_pilot_json = DRIVE_RUN_DIR / "pilot" / label / "pilot_results.json"
        if cached_pilot_json.is_file():
            train_pilots[label] = json.loads(cached_pilot_json.read_text(encoding="utf-8"))
            print(f"=== Loaded cached L4 training pilot ({label}) from {cached_pilot_json} ===")
            continue
        cfg_p = _make_cfg(TOTAL_UPDATES, sb, skd_on=False, alpha=0.0)
        print(f"=== Running L4 training pilot ({label}: 1 warmup + 5 measured updates for A & B50) ===")
        try:
            res = run_training_phase(
                phase="pilot",
                manifest_path=MANIFEST,
                output_dir=PILOT_OUT / label,
                cfg=cfg_p,
                drive_sync_dir=DRIVE_RUN_DIR / "pilot" / f"_ckpt_io_{label}",
                drive_logs_dir=DRIVE_RUN_DIR / "pilot" / label,
                pilot_warmup_updates=1,
                pilot_measure_updates=5,
            )
            train_pilots[label] = res
            print(json.dumps(res, indent=2))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                train_pilots[label] = {"error": f"OOM: {exc}"}
                gc.collect()
                torch.cuda.empty_cache()
            else:
                raise

    def _pilot_ok(res: dict) -> bool:
        if "branch_a" not in res or "branch_b" not in res:
            return False
        for br in ("branch_a", "branch_b"):
            b = res[br]
            if not (b["finite_losses"] and b["all_grads_finite"] and b["sparse_head_has_grad"] and b["colbert_head_has_grad"]):
                return False
            if b["reserved_vram_pct"] > 90.0:
                return False
        return res["branch_b"]["skd_active_forwards"] > 0 and res["branch_a"].get("checkpoint_reload_ok", False)

    assert _pilot_ok(train_pilots[f"sb{SUB_BATCH_SIZE}"]), f"Primary pilot failed checks: {train_pilots}"
    chosen_sb = SUB_BATCH_SIZE
    chosen_pilot = train_pilots[f"sb{SUB_BATCH_SIZE}"]
    if "sb2" in train_pilots and _pilot_ok(train_pilots["sb2"]):
        t1 = max(chosen_pilot["branch_a"]["measured_max_sec"], chosen_pilot["branch_b"]["measured_max_sec"])
        t2 = max(train_pilots["sb2"]["branch_a"]["measured_max_sec"], train_pilots["sb2"]["branch_b"]["measured_max_sec"])
        if t2 < t1:
            chosen_sb = 2
            chosen_pilot = train_pilots["sb2"]
            print(f"[pilot] Adopting sub_batch_size=2 (faster: {t2:.2f}s < {t1:.2f}s and passes all checks).")

    worst_t_sec = max(chosen_pilot["branch_a"]["measured_max_sec"], chosen_pilot["branch_b"]["measured_max_sec"])
    ckpt_io_sec = float(chosen_pilot["branch_a"].get("checkpoint_save_and_sync_sec", 60.0))

    # Forward equivalence check against FlagEmbedding (alpha=0, 0.50, 0.25)
    print("=== Verifying FlagEmbedding forward & gradient equivalence ===")
    _, amp_dtype, _, _ = _resolve_amp_dtype_and_precision(_make_cfg(TOTAL_UPDATES, chosen_sb, False, 0.0))
    probe_m, probe_tok = build_flag_m3_model(
        cfg=_make_cfg(TOTAL_UPDATES, chosen_sb, False, 0.0),
        use_self_distill=False,
        self_distill_start_step=0,
    )
    probe_m.to(torch.device("cuda"))
    mb0 = _move_batch_to_device(
        collate_manifest_batch(MANIFEST_BATCHES[0], probe_tok, QUERY_MAX_LEN, PASSAGE_MAX_LEN),
        torch.device("cuda"),
    )
    equiv_rep = verify_skd_forward_equivalence(probe_m, mb0, amp_dtype=amp_dtype, atol_loss=2e-3, atol_grad=2e-2)
    print("Forward equivalence PASSED:", json.dumps(equiv_rep, indent=2))
    del probe_m, probe_tok, mb0
    _trim_host_memory()
    torch.cuda.empty_cache()

    # Two-pass Eval Benchmark (start at 2048, then try 8192 if feasible, fallback 4096/1024 only as needed)
    print("=== Running two-pass Eval Benchmark (quartile corpus sample, selection queries only) ===")
    t_ml0 = time.perf_counter()
    eval_probe_dir = Path("/content/pilot_eval_model")
    if eval_probe_dir.exists():
        shutil.rmtree(eval_probe_dir)
    pm, ptok = build_flag_m3_model(_make_cfg(TOTAL_UPDATES, 1, False, 0.0), use_self_distill=False, self_distill_start_step=0)
    pm.model.save_pretrained(eval_probe_dir)
    ptok.save_pretrained(eval_probe_dir)
    torch.save(pm.sparse_linear.state_dict(), eval_probe_dir / "sparse_linear.pt")
    torch.save(pm.colbert_linear.state_dict(), eval_probe_dir / "colbert_linear.pt")
    del pm, ptok
    _trim_host_memory()
    flag_eval_probe = BGEM3FlagModel(str(eval_probe_dir), use_fp16=True)
    model_load_sec = time.perf_counter() - t_ml0

    eval_benchmarks = {}
    eval_hours_by_len = {}

    def _run_eval_probe(d_len: int) -> None:
        try:
            bm = benchmark_eval_at_doc_len(
                flag_model=flag_eval_probe,
                raw_mldr_dir=RAW_LOCAL,
                dev_split_manifest=dev_split_manifest,
                doc_max_len=d_len,
                query_max_len=QUERY_MAX_LEN,
                max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
                max_batch_size=MAX_EVAL_BATCH_SIZE,
                n_docs_per_lang=64,
                maxsim_pairs_per_doc=16,
                tmp_dir=PILOT_OUT / "eval_io_tmp",
                model_load_sec=model_load_sec,
            )
            eval_benchmarks[str(d_len)] = bm
            eval_hours_by_len[d_len] = bm["est_total_hours"]
            print(f"[eval-pilot] doc_max_len={d_len}: E={bm['est_total_hours']:.2f}h/ckpt")
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                eval_benchmarks[str(d_len)] = {"error": "OOM"}
                gc.collect()
                torch.cuda.empty_cache()
            else:
                raise

    # Start with 2048 feasibility anchor, then probe 8192 (or 4096/1024 if needed)
    _run_eval_probe(2048)
    hrs_now = (
        float(WALL_CLOCK_BUDGET_HOURS)
        if WALL_CLOCK_BUDGET_HOURS is not None
        else hours_until_vn_deadline(vietnam_now(), TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN)
    )
    io_hours_est = max(1.5, (10.0 * ckpt_io_sec + 1800.0) / 3600.0)
    pre_2048 = evaluate_l4_schedule_budget(
        hours_until_target=hrs_now,
        worst_sec_per_update=worst_t_sec,
        eval_hours_by_doc_len=eval_hours_by_len,
        remaining_cu=REMAINING_CU,
        cu_per_hour=CU_PER_HOUR,
        fixed_overhead_hours=io_hours_est,
        requested_total_updates=TOTAL_UPDATES,
        allow_fallback_step_reduction=ALLOW_FALLBACK_STEP_REDUCTION,
    )
    if 2048 in eval_hours_by_len and pre_2048["projections"][str(TOTAL_UPDATES)]["best_fitting_doc_len"] is not None:
        _run_eval_probe(8192)
        if 8192 not in eval_hours_by_len or (
            io_hours_est + 1.20 * (pre_2048["projections"][str(TOTAL_UPDATES)]["executed_updates"] * worst_t_sec / 3600.0 + 2.0 * eval_hours_by_len[8192])
            > pre_2048["available_hours_H"]
        ):
            _run_eval_probe(4096)
    else:
        _run_eval_probe(1024)

    del flag_eval_probe
    shutil.rmtree(eval_probe_dir, ignore_errors=True)
    _trim_host_memory()
    torch.cuda.empty_cache()

    hrs_after_pilot = (
        float(WALL_CLOCK_BUDGET_HOURS)
        if WALL_CLOCK_BUDGET_HOURS is not None
        else hours_until_vn_deadline(vietnam_now(), TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN)
    )
    budget_decision = evaluate_l4_schedule_budget(
        hours_until_target=hrs_after_pilot,
        worst_sec_per_update=worst_t_sec,
        eval_hours_by_doc_len=eval_hours_by_len,
        remaining_cu=REMAINING_CU,
        cu_per_hour=CU_PER_HOUR,
        fixed_overhead_hours=io_hours_est,
        requested_total_updates=TOTAL_UPDATES,
        allow_fallback_step_reduction=ALLOW_FALLBACK_STEP_REDUCTION,
    )
    pilot_decision = {
        "pilot_finished_vn": vietnam_now().isoformat(),
        "chosen_sub_batch_size": chosen_sb,
        "worst_sec_per_update_t": worst_t_sec,
        "ckpt_io_sec": ckpt_io_sec,
        "train_pilots": train_pilots,
        "forward_equivalence": equiv_rep,
        "eval_benchmarks": eval_benchmarks,
        "budget_decision": budget_decision,
    }
    PILOT_DECISION_PATH.write_text(json.dumps(pilot_decision, indent=2), encoding="utf-8")
    print("=== L4 Schedule & Budget Decision ===")
    print(json.dumps(budget_decision, indent=2))

if LOCKED_DOC_MAX_LEN_OVERRIDE is not None:
    LOCKED_DOC_MAX_LEN = int(LOCKED_DOC_MAX_LEN_OVERRIDE)
    LOCKED_U = int(TOTAL_UPDATES)
else:
    dec = pilot_decision["budget_decision"]
    assert dec["approved_to_train"], f"PILOT GATE STOPPED: {dec['reason']} | Projections: {json.dumps(dec['projections'], indent=2)}"
    LOCKED_U = int(dec["selected_total_updates"])
    LOCKED_DOC_MAX_LEN = int(dec["selected_doc_max_len"])

LOCKED_SUB_BATCH = int(pilot_decision["chosen_sub_batch_size"])
print(f"LOCKED CONFIG -> U={LOCKED_U}, sub_batch_size={LOCKED_SUB_BATCH}, eval doc_max_len={LOCKED_DOC_MAX_LEN}")
            """
        ),
        _code_cell(
            """
# 4. Train shared (1..W), branch_a (W+1..U), branch_b (W+1..U) with Full Auto-Resume
TRAIN_OUT = Path("/content/train_out")
TRAIN_OUT.mkdir(parents=True, exist_ok=True)
DRIVE_CKPTS = DRIVE_RUN_DIR / "checkpoints"
DRIVE_LOGS = DRIVE_RUN_DIR / "logs"

cfg_shared = _make_cfg(LOCKED_U, LOCKED_SUB_BATCH, skd_on=False, alpha=0.0)
cfg_a = _make_cfg(LOCKED_U, LOCKED_SUB_BATCH, skd_on=False, alpha=0.0)
cfg_b = _make_cfg(LOCKED_U, LOCKED_SUB_BATCH, skd_on=True, alpha=SKD_ALPHA)

t_train_start = time.perf_counter()
telemetry = {}

# Phase 1: Shared (auto-resumes from step_0150/step_0210 if present)
print(f"=== Phase 1: shared (1..{cfg_shared.split_update}) | VN={vietnam_now().strftime('%H:%M:%S')} ===")
res_shared = run_training_phase(
    phase="shared",
    manifest_path=MANIFEST,
    output_dir=TRAIN_OUT,
    cfg=cfg_shared,
    drive_sync_dir=DRIVE_CKPTS / "shared",
    drive_logs_dir=DRIVE_LOGS,
)
telemetry["shared"] = res_shared
shared_drive_ckpt = DRIVE_CKPTS / "shared" / f"step_{cfg_shared.split_update:04d}"
shared_meta = verify_compatible_checkpoint_config(
    shared_drive_ckpt, cfg_shared, MANIFEST_SHA, expected_phases=("shared",), expected_skd_alpha=0.0
)
assert int(shared_meta["skd_active_forwards"]) == 0
print(f"[shared] Verified {shared_drive_ckpt} | rem_H={hours_until_vn_deadline(vietnam_now(), TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN):.2f}h")

# Stage a read-only local copy of shared/step_W for fast branch initialization (keeps Drive shared intact)
local_shared_stage = TRAIN_OUT / "_shared_split_stage" / shared_drive_ckpt.name
if not local_shared_stage.is_dir() or _verify_checksums_resilient(local_shared_stage):
    if local_shared_stage.exists():
        shutil.rmtree(local_shared_stage)
    _copy_dir_resilient(shared_drive_ckpt, local_shared_stage)

# Phase 2: Branch A (no SKD)
print(f"=== Phase 2: branch_a ({cfg_a.split_update + 1}..{cfg_a.total_updates}) | VN={vietnam_now().strftime('%H:%M:%S')} ===")
res_a = run_training_phase(
    phase="branch_a",
    manifest_path=MANIFEST,
    output_dir=TRAIN_OUT,
    cfg=cfg_a,
    resume_dir=local_shared_stage,
    drive_sync_dir=DRIVE_CKPTS / "branch_a",
    drive_logs_dir=DRIVE_LOGS,
)
telemetry["branch_a"] = res_a
branch_a_ckpt = DRIVE_CKPTS / "branch_a" / f"step_{cfg_a.total_updates:04d}"
meta_a = verify_compatible_checkpoint_config(
    branch_a_ckpt, cfg_a, MANIFEST_SHA, expected_phases=("branch_a",), expected_skd_alpha=0.0
)
assert int(meta_a["skd_active_forwards"]) == 0, f"Expected 0 SKD forwards for A, got {meta_a['skd_active_forwards']}"
print(f"[branch_a] Verified step_{cfg_a.total_updates:04d} (skd_fwds=0) | rem_H={hours_until_vn_deadline(vietnam_now(), TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN):.2f}h")

# Phase 3: Branch B50 (alpha=0.50 from step W+1)
print(f"=== Phase 3: branch_b ({cfg_b.split_update + 1}..{cfg_b.total_updates}) | VN={vietnam_now().strftime('%H:%M:%S')} ===")
res_b = run_training_phase(
    phase="branch_b",
    manifest_path=MANIFEST,
    output_dir=TRAIN_OUT,
    cfg=cfg_b,
    resume_dir=local_shared_stage,
    drive_sync_dir=DRIVE_CKPTS / "branch_b",
    drive_logs_dir=DRIVE_LOGS,
)
telemetry["branch_b"] = res_b
branch_b_ckpt = DRIVE_CKPTS / "branch_b" / f"step_{cfg_b.total_updates:04d}"
meta_b = verify_compatible_checkpoint_config(
    branch_b_ckpt, cfg_b, MANIFEST_SHA, expected_phases=("branch_b",), expected_skd_alpha=SKD_ALPHA
)
expected_skd_fwds = (cfg_b.total_updates - cfg_b.split_update) * cfg_b.gradient_accumulation_steps
assert int(meta_b["skd_active_forwards"]) == expected_skd_fwds, (
    f"Expected {expected_skd_fwds} SKD forwards for B50, got {meta_b['skd_active_forwards']}"
)
# Re-verify shared/step_W remained untouched
verify_compatible_checkpoint_config(shared_drive_ckpt, cfg_shared, MANIFEST_SHA, expected_phases=("shared",), expected_skd_alpha=0.0)
shutil.rmtree(TRAIN_OUT / "_shared_split_stage", ignore_errors=True)

telemetry["total_train_wall_sec"] = time.perf_counter() - t_train_start
telemetry["finished_train_vn"] = vietnam_now().isoformat()
(DRIVE_LOGS / "train_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
print("=== Training Complete ===", json.dumps(telemetry, indent=2))
            """
        ),
        _code_cell(
            """
# 5. Pre-Tokenize MLDR Dev Queries & Corpus at LOCKED_DOC_MAX_LEN (Separate Folder per Length)
DRIVE_TOKENIZED_DEV = DRIVE_ROOT / f"datasets/mldr_tokenized_dev_{LOCKED_DOC_MAX_LEN}"
TOKENIZED_DEV_LOCAL = Path(f"/content/data/mldr_tokenized_dev_{LOCKED_DOC_MAX_LEN}")
TEST_TOK_LOCAL = Path("/content/data/mldr_tokenized_test_8192")
DRIVE_TOKENIZED_TEST = DRIVE_ROOT / "datasets/mldr_tokenized_8192"

reuse_dir = None
if LOCKED_DOC_MAX_LEN == 8192 and DRIVE_TOKENIZED_TEST.is_dir():
    TEST_TOK_LOCAL.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        src_pt = DRIVE_TOKENIZED_TEST / f"{lang}_tokenized.pt"
        dst_pt = TEST_TOK_LOCAL / f"{lang}_tokenized.pt"
        if src_pt.is_file() and not dst_pt.is_file():
            _copy_file_resilient(src_pt, dst_pt)
    reuse_dir = TEST_TOK_LOCAL

tok = AutoTokenizer.from_pretrained(UNSUPERVISED_MODEL_ID, revision=UNSUPERVISED_REVISION)
TOKENIZED_DEV_PATHS = prepare_tokenized_mldr(
    mldr_dir=RAW_LOCAL,
    output_dir=TOKENIZED_DEV_LOCAL,
    tokenizer=tok,
    drive_tokenized_dir=DRIVE_TOKENIZED_DEV,
    query_max_len=QUERY_MAX_LEN,
    doc_max_len=LOCKED_DOC_MAX_LEN,
    languages=LANGUAGES,
    split="dev",
    reuse_corpus_from_dir=reuse_dir,
)
del tok
_trim_host_memory()
print("Ready pre-tokenized dev paths:", {k: str(v) for k, v in TOKENIZED_DEV_PATHS.items()})
            """
        ),
        _code_cell(
            """
# 6. Streaming Dev Evaluation (600 Queries/Branch across hi/ko/fr) + Completeness Check
def stage_eval_weights_to_local(drive_ckpt_dir: Path, local_dst: Path) -> Path:
    if local_dst.exists():
        shutil.rmtree(local_dst)
    local_dst.mkdir(parents=True, exist_ok=True)
    expected = json.loads((drive_ckpt_dir / "checksums.json").read_text(encoding="utf-8"))
    for rel_path, expected_hash in expected.items():
        if rel_path == "training_state.pt":
            continue
        src = drive_ckpt_dir / rel_path
        dst = local_dst / rel_path
        _copy_file_resilient(src, dst)
        actual = sha256_file(dst)
        assert actual == expected_hash, f"Hash mismatch for {rel_path}: {actual} != {expected_hash}"
    return local_dst


EVAL_LOCAL = Path("/content/fast_eval_l4_dev")
BRANCH_PAIRS = [
    ("branch_a", DRIVE_CKPTS / "branch_a" / f"step_{LOCKED_U:04d}"),
    ("branch_b", DRIVE_CKPTS / "branch_b" / f"step_{LOCKED_U:04d}"),
]

eval_timings = {}
for br_name, ckpt_drive_dir in BRANCH_PAIRS:
    drive_eval_dir = DRIVE_RUN_DIR / "eval" / br_name
    ckpt_id = resolve_checkpoint_identifier(str(ckpt_drive_dir))
    staged_dir = Path("/content/eval_models") / br_name
    need_stage = not (
        (drive_eval_dir / "eval_summary.json").is_file()
        and (drive_eval_dir / "per_query_scores.json").is_file()
        and all((drive_eval_dir / "raw_candidates" / f"{lang}.json").is_file() for lang in LANGUAGES)
    )
    local_model = str(stage_eval_weights_to_local(ckpt_drive_dir, staged_dir)) if need_stage else str(ckpt_drive_dir)

    def _log_time_guard(lang: str) -> None:
        rem_h = hours_until_vn_deadline(vietnam_now(), TARGET_DEADLINE_HOUR_VN, TARGET_DEADLINE_MINUTE_VN)
        print(f"[eval-schedule] Before {br_name}/{lang} | VN={vietnam_now().strftime('%H:%M:%S')} | rem_to_22:30={rem_h:.2f}h", flush=True)

    try:
        t_ev0 = time.perf_counter()
        rep = run_fast_model_eval(
            model_name=br_name,
            model_path=local_model,
            tokenized_paths=TOKENIZED_DEV_PATHS,
            raw_mldr_dir=RAW_LOCAL,
            local_out_dir=EVAL_LOCAL / br_name,
            drive_out_dir=drive_eval_dir,
            max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
            max_batch_size=MAX_EVAL_BATCH_SIZE,
            chunk_docs=CHUNK_DOCS,
            rerank_chunk_docs=RERANK_CHUNK_DOCS,
            verify_parity_samples=VERIFY_PARITY_SAMPLES,
            split="dev",
            checkpoint_identifier=ckpt_id,
            save_raw_candidates=True,
            budget_guard_fn=_log_time_guard,
        )
        eval_timings[br_name] = time.perf_counter() - t_ev0
        print(f"[dev-eval] {br_name} macro:", json.dumps(rep["macro"], indent=2))
    finally:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        _trim_host_memory()
        torch.cuda.empty_cache()

_, dev_qrels = load_dev_rows_and_qrels(RAW_LOCAL, languages=LANGUAGES)
expected_all_qids = {
    lang: list(dev_split_manifest["per_lang"][lang]["selection_qids"]) + list(dev_split_manifest["per_lang"][lang]["test_qids"])
    for lang in LANGUAGES
}
for br_name, _ in BRANCH_PAIRS:
    comp_res = verify_eval_artifacts_completeness(
        eval_dir=DRIVE_RUN_DIR / "eval" / br_name,
        qrels_by_lang=dev_qrels,
        expected_qids_by_lang=expected_all_qids,
    )
    print(f"[verify] {br_name} eval completeness OK:", json.dumps(comp_res["macro"], indent=2))
            """
        ),
        _code_cell(
            """
# 7. Paired Bootstrap Comparison (300 Test-Half & 600 All-Dev), CSV Tables & Markdown Report
pq_a = json.loads((DRIVE_RUN_DIR / "eval" / "branch_a" / "per_query_scores.json").read_text(encoding="utf-8"))
pq_b = json.loads((DRIVE_RUN_DIR / "eval" / "branch_b" / "per_query_scores.json").read_text(encoding="utf-8"))

comp_report = build_l4_comparison_report(
    pq_a=pq_a,
    pq_b=pq_b,
    dev_split_manifest=dev_split_manifest,
    doc_max_len=LOCKED_DOC_MAX_LEN,
    languages=LANGUAGES,
    n_resamples=10000,
    seed=42,
)
csv_300, csv_600 = format_l4_csv_tables(comp_report)
md_report = format_l4_markdown_report(
    report=comp_report,
    run_meta={
        **run_meta,
        "locked_total_updates": LOCKED_U,
        "locked_sub_batch_size": LOCKED_SUB_BATCH,
        "locked_doc_max_len": LOCKED_DOC_MAX_LEN,
        "eval_timings_sec": eval_timings,
        "completed_at_vn": vietnam_now().isoformat(),
    },
    pilot_summary=pilot_decision["budget_decision"],
    train_telemetry=telemetry,
)

(DRIVE_RUN_DIR / "comparison_report.json").write_text(json.dumps(comp_report, indent=2), encoding="utf-8")
(DRIVE_RUN_DIR / "comparison_300_test.csv").write_text(csv_300, encoding="utf-8")
(DRIVE_RUN_DIR / "comparison_600_all.csv").write_text(csv_600, encoding="utf-8")
(DRIVE_RUN_DIR / "report.md").write_text(md_report, encoding="utf-8")

for req_file in (
    DRIVE_CKPTS / "shared" / f"step_{cfg_shared.split_update:04d}" / "checksums.json",
    DRIVE_CKPTS / "branch_a" / f"step_{LOCKED_U:04d}" / "checksums.json",
    DRIVE_CKPTS / "branch_b" / f"step_{LOCKED_U:04d}" / "checksums.json",
    DRIVE_RUN_DIR / "comparison_report.json",
    DRIVE_RUN_DIR / "comparison_300_test.csv",
    DRIVE_RUN_DIR / "comparison_600_all.csv",
    DRIVE_RUN_DIR / "report.md",
):
    assert req_file.is_file(), f"Missing final artifact: {req_file}"

print(md_report)
print(f"ALL L4 ARTIFACTS VERIFIED IN {DRIVE_RUN_DIR}. Disconnect runtime to save CU!")
            """
        ),
    ]
    return _notebook(cells)


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    pilot_path = NOTEBOOKS_DIR / "01_pilot_t4.ipynb"
    train_path = NOTEBOOKS_DIR / "02_train_and_eval.ipynb"
    skd24_path = NOTEBOOKS_DIR / "03_skd24_b25_dev.ipynb"
    l4_600_path = NOTEBOOKS_DIR / "04_l4_600.ipynb"
    pilot_path.write_text(json.dumps(build_pilot_notebook(), indent=2) + "\n", encoding="utf-8")
    train_path.write_text(json.dumps(build_train_eval_notebook(), indent=2) + "\n", encoding="utf-8")
    skd24_path.write_text(json.dumps(build_skd24_b25_dev_notebook(), indent=2) + "\n", encoding="utf-8")
    l4_600_path.write_text(json.dumps(build_l4_600_notebook(), indent=2) + "\n", encoding="utf-8")
    print("Generated:", pilot_path)
    print("Generated:", train_path)
    print("Generated:", skd24_path)
    print("Generated:", l4_600_path)


if __name__ == "__main__":
    main()
