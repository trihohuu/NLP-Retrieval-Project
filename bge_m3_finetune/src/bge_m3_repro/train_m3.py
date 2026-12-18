"""Manifest-driven trainer for BGE-M3 Unified Fine-tuning + SKD reproduction."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .checkpoint_utils import (
    capture_rng_state,
    linear_warmup_decay_multiplier,
    restore_rng_state,
    sha256_file,
    verify_checksums,
    write_checksums,
)
from .config import (
    REFERENCE_MODEL_ID,
    SKD24_ALPHA,
    TrainingConfig,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
)
from .drive_sync import pull_directory, push_directory, push_file
from .losses import SKDStepTracker


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load manifest JSONL rows in exact deterministic order."""
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def group_manifest_batches(rows: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group manifest rows into their pre-assigned collision-free microbatches."""
    batches: List[List[Dict[str, Any]]] = []
    current_idx: Optional[int] = None
    current_batch: List[Dict[str, Any]] = []
    for row in rows:
        b_idx = int(row["batch_idx"])
        if current_idx is None or b_idx != current_idx:
            if current_batch:
                batches.append(current_batch)
            current_idx = b_idx
            current_batch = [dict(row)]
        else:
            current_batch.append(dict(row))
    if current_batch:
        batches.append(current_batch)
    return batches


def collate_manifest_batch(
    batch_items: Sequence[Dict[str, Any]],
    tokenizer: Any,
    query_max_len: int,
    passage_max_len: int,
) -> Dict[str, Any]:
    """Tokenize and uniformly pad queries and passages for a microbatch.

    Uniform padding across all passages in the microbatch ensures FlagEmbedding's
    `sub_batch_size=1` encode concatenation (`torch.cat`) never sees mismatched lengths.
    """
    queries = [str(item["query"]) for item in batch_items]
    passages: List[str] = []
    for item in batch_items:
        passages.append(str(item["pos"]["text"]))
        for neg in item["negs"]:
            passages.append(str(neg["text"]))

    q_enc = tokenizer(
        queries,
        padding=True,
        truncation=True,
        max_length=query_max_len,
        return_tensors="pt",
    )
    p_enc = tokenizer(
        passages,
        padding=True,
        truncation=True,
        max_length=passage_max_len,
        return_tensors="pt",
    )
    return {
        "queries": dict(q_enc),
        "passages": dict(p_enc),
    }


def build_flag_m3_model(
    cfg: TrainingConfig,
    use_self_distill: bool,
    self_distill_start_step: int,
    init_dir: Optional[Path] = None,
) -> Tuple[Any, Any]:
    """Instantiate FlagEmbedding EncoderOnlyEmbedderM3Model with pinned base weights.

    When `init_dir` is None, initializes encoder from `BAAI/bge-m3-unsupervised`
    (never copying heads from `BAAI/bge-m3`). When `init_dir` is provided, loads
    encoder + `sparse_linear.pt` + `colbert_linear.pt` from `init_dir`.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    from FlagEmbedding.finetune.embedder.encoder_only.m3.modeling import (
        EncoderOnlyEmbedderM3Model,
    )

    if init_dir is not None:
        encoder_src = str(init_dir / "encoder")
        tokenizer = AutoTokenizer.from_pretrained(encoder_src)
        base_model = AutoModel.from_pretrained(encoder_src, low_cpu_mem_usage=True)
    else:
        if REFERENCE_MODEL_ID in cfg.model_name_or_path and "unsupervised" not in cfg.model_name_or_path:
            raise ValueError("Initialization must start from bge-m3-unsupervised, not bge-m3.")
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name_or_path, revision=cfg.model_revision
        )
        base_model = AutoModel.from_pretrained(
            cfg.model_name_or_path,
            revision=cfg.model_revision,
            low_cpu_mem_usage=True,
        )

    if cfg.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()

    hidden_size = int(base_model.config.hidden_size)
    colbert_linear = torch.nn.Linear(in_features=hidden_size, out_features=hidden_size)
    sparse_linear = torch.nn.Linear(in_features=hidden_size, out_features=1)

    if init_dir is not None:
        sparse_path = init_dir / "sparse_linear.pt"
        colbert_path = init_dir / "colbert_linear.pt"
        if not sparse_path.is_file() or not colbert_path.is_file():
            raise FileNotFoundError(f"Missing M3 head weights in {init_dir}")
        sparse_linear.load_state_dict(torch.load(sparse_path, map_location="cpu", weights_only=True))
        colbert_linear.load_state_dict(torch.load(colbert_path, map_location="cpu", weights_only=True))

    base_model_dict = {
        "model": base_model,
        "colbert_linear": colbert_linear,
        "sparse_linear": sparse_linear,
    }

    candidate_kwargs = {
        "base_model": base_model_dict,
        "tokenizer": tokenizer,
        "negatives_cross_device": cfg.negatives_cross_device,
        "temperature": cfg.temperature,
        "sub_batch_size": cfg.sub_batch_size,
        "sentence_pooling_method": cfg.sentence_pooling_method,
        "normalize_embeddings": cfg.normalized,
        "unified_finetuning": cfg.unified_finetuning,
        "use_self_distill": use_self_distill,
        "self_distill_start_step": self_distill_start_step,
    }
    sig = inspect.signature(EncoderOnlyEmbedderM3Model.__init__)
    accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    model = EncoderOnlyEmbedderM3Model(**accepted)
    return model, tokenizer


def _copy_file_resilient(src: Path, dst: Path, retries: int = 4) -> None:
    """Copy a file via `copyfile` with exponential backoff on transient Drive FUSE OSError."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            shutil.copyfile(src, dst)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (2**attempt))


def _copy_dir_resilient(src: Path, dst: Path, retries: int = 4) -> None:
    """Copy a checkpoint directory resiliently, writing `checksums.json` very last."""
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.name != "checksums.json")
    for p in files:
        _copy_file_resilient(p, dst / p.relative_to(src), retries=retries)
    checksum_file = src / "checksums.json"
    if checksum_file.is_file():
        _copy_file_resilient(checksum_file, dst / "checksums.json", retries=retries)


def _verify_checksums_resilient(target: Path, retries: int = 4) -> List[str]:
    """Run `verify_checksums` with retries on transient Drive FUSE OSError."""
    for attempt in range(retries):
        try:
            return verify_checksums(target)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (2**attempt))
    return ["Unknown verification error"]


def _prune_old_local_checkpoints(phase_dir: Path, keep_ckpt_name: str) -> None:
    """Remove older local `step_*` folders after Drive verification to keep /content disk small."""
    for p in phase_dir.iterdir():
        if p.is_dir() and p.name.startswith("step_") and p.name != keep_ckpt_name:
            shutil.rmtree(p, ignore_errors=True)


SHARED_LOCKED_CONFIG_FIELDS = (
    "model_name_or_path",
    "model_revision",
    "seed",
    "learning_rate",
    "weight_decay",
    "max_grad_norm",
    "temperature",
    "warmup_ratio",
    "query_max_len",
    "passage_max_len",
    "per_device_train_batch_size",
    "train_group_size",
    "gradient_accumulation_steps",
    "sub_batch_size",
    "total_updates",
    "split_ratio",
    "sentence_pooling_method",
    "normalized",
    "unified_finetuning",
    "negatives_cross_device",
)


def _resolve_amp_dtype_and_precision(cfg: TrainingConfig, use_fp16: bool = False) -> Tuple[Any, Optional[Any], Optional[Any], str]:
    """Select device, AMP dtype, optional GradScaler, and canonical precision label."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return device, None, None, "fp32"
    major_cc, _ = torch.cuda.get_device_capability(0)
    has_native_bf16 = torch.cuda.is_bf16_supported() and major_cc >= 8
    if use_fp16 or not (cfg.use_bf16 and has_native_bf16):
        return device, torch.float16, torch.amp.GradScaler("cuda"), "fp16"
    return device, torch.bfloat16, None, "bf16"


def verify_compatible_checkpoint_config(
    ckpt_dir: Path,
    expected_cfg: TrainingConfig,
    manifest_sha256: str,
    expected_phases: Optional[Sequence[str]] = None,
    expected_skd_alpha: Optional[float] = None,
    expected_precision: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify checksums, manifest SHA-256, phase, alpha, precision, cursor, and locked config."""
    errs = _verify_checksums_resilient(ckpt_dir)
    if errs:
        raise RuntimeError(f"Checkpoint checksum verification failed for {ckpt_dir}: {errs}")

    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing trainer_state.json in {ckpt_dir}")
    state_meta = json.loads(state_path.read_text(encoding="utf-8"))

    if state_meta.get("manifest_sha256") != manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch for {ckpt_dir}: "
            f"expected {manifest_sha256}, got {state_meta.get('manifest_sha256')}"
        )

    ckpt_cfg = state_meta.get("config", {})
    exp_dict = expected_cfg.to_dict()
    mismatches = []
    for field in SHARED_LOCKED_CONFIG_FIELDS:
        if ckpt_cfg.get(field) != exp_dict.get(field):
            mismatches.append(f"{field}: ckpt={ckpt_cfg.get(field)!r} != expected={exp_dict.get(field)!r}")
    if mismatches:
        raise ValueError(f"Config mismatch for {ckpt_dir}: " + "; ".join(mismatches))

    if expected_phases is not None and state_meta.get("phase") not in expected_phases:
        raise ValueError(
            f"Phase mismatch for {ckpt_dir}: ckpt={state_meta.get('phase')!r}, expected one of {list(expected_phases)}"
        )

    if expected_skd_alpha is not None:
        ckpt_alpha = float(state_meta.get("skd_alpha", 0.0))
        if abs(ckpt_alpha - float(expected_skd_alpha)) > 1e-9:
            raise ValueError(
                f"SKD alpha mismatch for {ckpt_dir}: ckpt={ckpt_alpha} != expected={expected_skd_alpha}"
            )

    if expected_precision is not None and state_meta.get("precision") is not None:
        if state_meta.get("precision") != expected_precision:
            raise ValueError(
                f"Precision mismatch for {ckpt_dir}: ckpt={state_meta.get('precision')!r} != expected={expected_precision!r}"
            )

    global_step = int(state_meta.get("global_step", -1))
    batch_cursor = int(state_meta.get("batch_cursor", -1))
    expected_cursor = global_step * expected_cfg.gradient_accumulation_steps
    if global_step < 0 or batch_cursor != expected_cursor:
        raise ValueError(
            f"Batch cursor mismatch for {ckpt_dir}: batch_cursor={batch_cursor} != expected={expected_cursor}"
        )
    forward_step = int(state_meta.get("forward_step", batch_cursor))
    if forward_step != expected_cursor:
        raise ValueError(
            f"Forward step mismatch for {ckpt_dir}: forward_step={forward_step} != expected={expected_cursor}"
        )
    return state_meta


def find_latest_valid_checkpoint(
    search_dirs: Sequence[Optional[Path]],
    expected_cfg: TrainingConfig,
    manifest_sha256: str,
    expected_phases: Sequence[str],
    expected_skd_alpha: Optional[float] = None,
    expected_precision: Optional[str] = None,
    max_step: Optional[int] = None,
) -> Optional[Path]:
    """Return the highest-step valid checkpoint matching phase/config/checksums across candidate dirs."""
    candidates: List[Tuple[int, int, Path]] = []
    for dir_rank, root in enumerate(search_dirs):
        if root is None or not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir() or not entry.name.startswith("step_"):
                continue
            suffix = entry.name.split("_", 1)[1]
            if not suffix.isdigit():
                continue
            step_num = int(suffix)
            if max_step is not None and step_num > max_step:
                continue
            # Prefer local (lower dir_rank) on equal step
            candidates.append((step_num, -dir_rank, entry))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, _, cand in candidates:
        try:
            verify_compatible_checkpoint_config(
                cand,
                expected_cfg=expected_cfg,
                manifest_sha256=manifest_sha256,
                expected_phases=expected_phases,
                expected_skd_alpha=expected_skd_alpha,
                expected_precision=expected_precision,
            )
            return cand
        except Exception:
            continue
    return None


def verify_baseline_pair_compatibility(
    shared_dir: Path,
    branch_a_dir: Path,
    expected_cfg: TrainingConfig,
    manifest_sha256: str,
) -> Dict[str, Any]:
    """Verify shared step-30 and branch_a step-300 checkpoints before running B25."""
    shared_meta = verify_compatible_checkpoint_config(shared_dir, expected_cfg, manifest_sha256)
    branch_a_meta = verify_compatible_checkpoint_config(branch_a_dir, expected_cfg, manifest_sha256)

    if int(shared_meta.get("global_step", -1)) != expected_cfg.split_update:
        raise ValueError(
            f"Expected shared global_step={expected_cfg.split_update}, got {shared_meta.get('global_step')}"
        )
    if int(shared_meta.get("skd_active_forwards", -1)) != 0:
        raise ValueError(
            f"Expected shared skd_active_forwards=0, got {shared_meta.get('skd_active_forwards')}"
        )
    if int(branch_a_meta.get("global_step", -1)) != expected_cfg.total_updates:
        raise ValueError(
            f"Expected branch_a global_step={expected_cfg.total_updates}, got {branch_a_meta.get('global_step')}"
        )
    if int(branch_a_meta.get("skd_active_forwards", -1)) != 0:
        raise ValueError(
            f"Expected branch_a skd_active_forwards=0, got {branch_a_meta.get('skd_active_forwards')}"
        )
    return {"shared": shared_meta, "branch_a": branch_a_meta}


def _trim_host_memory() -> None:
    """Release Python garbage and encourage glibc to return freed arenas to the OS."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def save_full_checkpoint(
    ckpt_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Optional[Any],
    tracker: SKDStepTracker,
    global_step: int,
    batch_cursor: int,
    cfg: TrainingConfig,
    manifest_sha256: str,
    phase: str,
    skd_alpha: Optional[float] = None,
    drive_sync_dir: Optional[Path] = None,
    rclone_ckpt_prefix: Optional[str] = None,
    keep_last_local: int = 1,
    precision: Optional[str] = None,
    next_batch_idx: Optional[int] = None,
) -> Path:
    """Save complete resumable training checkpoint (encoder, both heads, optimizer, scheduler, RNG)."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    encoder_dir = ckpt_dir / "encoder"
    model.model.save_pretrained(encoder_dir)
    tokenizer.save_pretrained(encoder_dir)
    torch.save(model.sparse_linear.state_dict(), ckpt_dir / "sparse_linear.pt")
    torch.save(model.colbert_linear.state_dict(), ckpt_dir / "colbert_linear.pt")
    _trim_host_memory()

    train_state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": capture_rng_state(),
    }
    torch.save(train_state, ckpt_dir / "training_state.pt")
    del train_state
    _trim_host_memory()

    use_skd = bool(getattr(model, "use_self_distill", tracker.use_self_distill))
    effective_alpha = float(skd_alpha if skd_alpha is not None else (cfg.skd_alpha if use_skd else 0.0))
    meta = {
        "phase": phase,
        "global_step": global_step,
        "batch_cursor": batch_cursor,
        "next_batch_idx": next_batch_idx,
        "forward_step": int(getattr(model, "step", tracker.forward_step)),
        "use_self_distill": use_skd,
        "self_distill_start_step": int(
            getattr(model, "self_distill_start_step", tracker.self_distill_start_step)
        ),
        "skd_alpha": effective_alpha,
        "skd_active_forwards": tracker.skd_active_forwards,
        "precision": precision,
        "manifest_sha256": manifest_sha256,
        "config": cfg.to_dict(),
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_checksums(ckpt_dir)

    remote_verified = False
    if drive_sync_dir is not None:
        target = drive_sync_dir / ckpt_dir.name
        target.mkdir(parents=True, exist_ok=True)
        _copy_dir_resilient(ckpt_dir, target)
        errs = _verify_checksums_resilient(target)
        if errs:
            raise RuntimeError(f"Drive sync checksum verification failed for {target}: {errs}")
        remote_verified = True
    if rclone_ckpt_prefix is not None:
        remote_sub = f"{rclone_ckpt_prefix.strip('/')}/{phase}/{ckpt_dir.name}"
        push_directory(ckpt_dir, remote_sub, verify_local_checksums=True, verify_remote=True)
        remote_verified = True

    if remote_verified and keep_last_local == 1 and ckpt_dir.parent.is_dir():
        _prune_old_local_checkpoints(ckpt_dir.parent, ckpt_dir.name)
    return ckpt_dir


def _move_batch_to_device(batch: Dict[str, Any], device: Any) -> Dict[str, Any]:
    return {
        "queries": {k: v.to(device, non_blocking=True) for k, v in batch["queries"].items()},
        "passages": {k: v.to(device, non_blocking=True) for k, v in batch["passages"].items()},
    }


def _supports_custom_alpha_forward(model: Any) -> bool:
    required = (
        "encode",
        "compute_dense_score",
        "compute_sparse_score",
        "compute_colbert_score",
        "ensemble_score",
        "distill_loss",
        "_compute_in_batch_neg_loss",
    )
    return all(hasattr(model, attr) for attr in required)


def _forward_m3(
    model: Any,
    batch: Dict[str, Any],
    amp_dtype: Optional[Any],
    skd_alpha: float = 0.5,
) -> Tuple[Any, Dict[str, float]]:
    import torch

    if not (0.0 <= skd_alpha <= 1.0):
        raise ValueError(f"skd_alpha must be in [0, 1], got {skd_alpha}")

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = amp_dtype is not None and device_type == "cuda"

    if not _supports_custom_alpha_forward(model):
        if skd_alpha not in (0.0, 0.5):
            raise RuntimeError("Model does not expose M3 score methods required for custom skd_alpha")
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                queries=batch["queries"],
                passages=batch["passages"],
                teacher_scores=None,
                no_in_batch_neg_flag=False,
            )
        loss = out.loss if hasattr(out, "loss") else out["loss"]
        val = float(loss.detach().item())
        return loss, {
            "loss": val,
            "l0": val,
            "l_kd": 0.0,
            "skd_active": 0.0,
            "query_pos_sparse_ratio": 0.0,
            "teacher_pos_top1_group": 0.0,
            "teacher_pos_top1_inbatch": 0.0,
        }

    compute_loss_func = (
        model._compute_cross_device_neg_loss
        if getattr(model, "negatives_cross_device", False)
        else model._compute_in_batch_neg_loss
    )
    q_mask = (
        model._get_queries_attention_mask(batch["queries"])
        if hasattr(model, "_get_queries_attention_mask")
        else batch["queries"]["attention_mask"]
    )
    cur_step = int(getattr(model, "step", 0))
    skd_active = (
        bool(getattr(model, "use_self_distill", False))
        and (cur_step > int(getattr(model, "self_distill_start_step", 0)))
        and (skd_alpha > 0.0)
    )

    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        q_dense_vecs, q_sparse_vecs, q_colbert_vecs = model.encode(batch["queries"])
        p_dense_vecs, p_sparse_vecs, p_colbert_vecs = model.encode(batch["passages"])

        dense_scores, dense_loss = compute_loss_func(
            q_dense_vecs,
            p_dense_vecs,
            teacher_targets=None,
            compute_score_func=model.compute_dense_score,
        )
        if getattr(model, "unified_finetuning", True):
            sparse_scores, sparse_loss = compute_loss_func(
                q_sparse_vecs,
                p_sparse_vecs,
                teacher_targets=None,
                compute_score_func=model.compute_sparse_score,
            )
            colbert_scores, colbert_loss = compute_loss_func(
                q_colbert_vecs,
                p_colbert_vecs,
                teacher_targets=None,
                compute_score_func=model.compute_colbert_score,
                q_mask=q_mask,
            )
            ensemble_scores, ensemble_loss = compute_loss_func(
                q_dense_vecs,
                p_dense_vecs,
                teacher_targets=None,
                compute_score_func=model.ensemble_score,
                dense_scores=dense_scores,
                sparse_scores=sparse_scores,
                colbert_scores=colbert_scores,
            )
            l0 = (dense_loss + ensemble_loss + 0.1 * sparse_loss + colbert_loss) / 4.0

            if skd_active:
                with torch.no_grad():
                    self_teacher_targets = torch.softmax(ensemble_scores.detach(), dim=-1)
                dense_distill = model.distill_loss("kl_div", self_teacher_targets, dense_scores)
                sparse_distill = model.distill_loss("kl_div", self_teacher_targets, sparse_scores)
                colbert_distill = model.distill_loss("kl_div", self_teacher_targets, colbert_scores)
                l_kd = (dense_distill + 0.1 * sparse_distill + colbert_distill) / 3.0
                loss = (1.0 - float(skd_alpha)) * l0 + float(skd_alpha) * l_kd
            else:
                l_kd = torch.zeros((), dtype=l0.dtype, device=l0.device)
                loss = l0
        else:
            ensemble_scores = dense_scores
            l0 = dense_loss
            l_kd = torch.zeros((), dtype=l0.dtype, device=l0.device)
            loss = l0

    if getattr(model, "training", False):
        model.step = cur_step + 1

    with torch.no_grad():
        bsz = int(q_dense_vecs.size(0))
        group_size = max(1, int(p_dense_vecs.size(0)) // max(1, bsz))
        q_sp_flat = q_sparse_vecs.detach().reshape(bsz, -1)
        q_pos_sparse_ratio = float((q_sp_flat.max(dim=-1).values > 0).float().mean().item())

        ens_det = ensemble_scores.detach()
        inbatch_targets = torch.arange(bsz, device=ens_det.device, dtype=torch.long) * group_size
        teacher_pos_top1_inbatch = float((ens_det.argmax(dim=-1) == inbatch_targets).float().mean().item())
        group_hits = [
            int(ens_det[i, i * group_size : (i + 1) * group_size].argmax().item() == 0)
            for i in range(bsz)
        ]
        teacher_pos_top1_group = float(sum(group_hits) / max(bsz, 1))

    stats = {
        "loss": float(loss.detach().item()),
        "l0": float(l0.detach().item()),
        "l_kd": float(l_kd.detach().item()),
        "skd_active": 1.0 if skd_active else 0.0,
        "query_pos_sparse_ratio": q_pos_sparse_ratio,
        "teacher_pos_top1_group": teacher_pos_top1_group,
        "teacher_pos_top1_inbatch": teacher_pos_top1_inbatch,
    }
    return loss, stats


def verify_skd_forward_equivalence(
    model: Any,
    batch: Dict[str, Any],
    amp_dtype: Optional[Any] = None,
    atol_loss: float = 1e-5,
    atol_grad: float = 1e-4,
    _allow_amp_fallback_fp32_verify: bool = True,
) -> Dict[str, Any]:
    """Verify `_forward_m3` matches FlagEmbedding forward at alpha=0 & 0.5 and linear combo at 0.25.

    Uses chunked Rademacher linear projections across all parameters (< 5 MB Host RAM) plus exact
    elementwise checks on heads and boundary encoder layers (safe on 12.7 GB Colab VMs).
    When AMP (`bf16`/`fp16`) exceeds absolute `atol_grad` due to CUDA backward non-determinism or
    large tensor norms, automatically records the offending tensor, FlagEmbedding's own AMP repeat
    noise, and runs a strict FP32 (`atol_loss=1e-4`, `atol_grad=1e-3`) verification.
    """
    import torch

    was_training = bool(model.training)
    orig_step = int(getattr(model, "step", 0))
    orig_use_skd = bool(getattr(model, "use_self_distill", False))
    orig_start = int(getattr(model, "self_distill_start_step", 0))
    orig_rng = capture_rng_state()

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = amp_dtype is not None and device_type == "cuda"
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    total_numel = sum(p.numel() for _, p in named_params)

    def _keep_exact_tensor(name: str, numel: int) -> bool:
        if total_numel <= 5_000_000:
            return True
        if numel > 2_000_000:
            return False
        return (
            "sparse_linear" in name
            or "colbert_linear" in name
            or ".layer.0." in name
            or ".layer.23." in name
            or "pooler" in name
        )

    def _collect_grad_signature() -> Tuple[Dict[str, Tuple[float, ...]], Dict[str, Any], Dict[str, float]]:
        proj_sigs: Dict[str, Tuple[float, ...]] = {}
        exact_grads: Dict[str, Any] = {}
        grad_norms: Dict[str, float] = {}
        chunk_elems = 4_194_304
        n_proj = 4
        with torch.no_grad():
            for p_idx, (name, p) in enumerate(named_params):
                if p.grad is None:
                    continue
                g_flat = p.grad.detach().reshape(-1)
                n_el = g_flat.numel()
                inv_sqrt_n = 1.0 / math.sqrt(float(n_el))
                sums = [0.0] * n_proj
                sq_sum = 0.0
                for c_idx, start in enumerate(range(0, n_el, chunk_elems)):
                    chunk = g_flat[start : start + chunk_elems].float()
                    sq_sum += float((chunk * chunk).sum().item())
                    for k in range(n_proj):
                        gen = torch.Generator(device=chunk.device)
                        gen.manual_seed(10007 + p_idx * 131 + c_idx * 17 + k)
                        bits = torch.randint(0, 2, (chunk.numel(),), generator=gen, device=chunk.device, dtype=torch.int8)
                        signs = bits.to(dtype=torch.float32) * 2.0 - 1.0
                        sums[k] += float((chunk * signs).sum().item())
                proj_sigs[name] = tuple(s * inv_sqrt_n for s in sums)
                grad_norms[name] = math.sqrt(sq_sum)
                if _keep_exact_tensor(name, n_el):
                    exact_grads[name] = p.grad.detach().float().cpu().clone()
        return proj_sigs, exact_grads, grad_norms

    def _run_flag_ref(
        use_skd: bool,
    ) -> Tuple[float, Dict[str, Tuple[float, ...]], Dict[str, Any], Dict[str, float]]:
        restore_rng_state(orig_rng)
        model.train()
        model.step = 10
        model.use_self_distill = use_skd
        model.self_distill_start_step = -1 if use_skd else 0
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                queries=batch["queries"],
                passages=batch["passages"],
                teacher_scores=None,
                no_in_batch_neg_flag=False,
            )
        loss = out.loss if hasattr(out, "loss") else out["loss"]
        loss_val = float(loss.detach().item())
        loss.backward()
        del out, loss
        sigs, exact, norms = _collect_grad_signature()
        model.zero_grad(set_to_none=True)
        return loss_val, sigs, exact, norms

    def _run_ours(
        use_skd: bool, alpha: float
    ) -> Tuple[float, Dict[str, float], Dict[str, Tuple[float, ...]], Dict[str, Any], Dict[str, float]]:
        restore_rng_state(orig_rng)
        model.train()
        model.step = 10
        model.use_self_distill = use_skd
        model.self_distill_start_step = -1 if use_skd else 0
        model.zero_grad(set_to_none=True)
        loss, stats = _forward_m3(model, batch, amp_dtype=amp_dtype, skd_alpha=alpha)
        loss_val = float(loss.detach().item())
        loss.backward()
        del loss
        sigs, exact, norms = _collect_grad_signature()
        model.zero_grad(set_to_none=True)
        return loss_val, stats, sigs, exact, norms

    def _max_sig_and_exact_diff(
        s1: Dict[str, Tuple[float, ...]],
        e1: Dict[str, Any],
        s2: Dict[str, Tuple[float, ...]],
        e2: Dict[str, Any],
        n2: Dict[str, float],
    ) -> Tuple[float, float, Dict[str, Any]]:
        if set(s1.keys()) != set(s2.keys()):
            raise AssertionError(f"Gradient key mismatch: {set(s1.keys()) ^ set(s2.keys())}")
        max_abs = 0.0
        max_rel = 0.0
        max_info: Dict[str, Any] = {"name": None, "kind": None, "diff": 0.0, "ref_norm": 0.0}
        for k in s1:
            ref_norm = max(float(n2.get(k, 0.0)), 1.0)
            for v1, v2 in zip(s1[k], s2[k]):
                d = abs(v1 - v2)
                rel = d / ref_norm
                if rel > max_rel:
                    max_rel = rel
                if d > max_abs:
                    max_abs = d
                    max_info = {"name": k, "kind": "proj", "diff": d, "ref_norm": float(n2.get(k, 0.0))}
        for k in e1:
            d = float((e1[k] - e2[k]).abs().max().item())
            ref_scale = max(float(e2[k].abs().max().item()), 1.0)
            rel = d / ref_scale
            if rel > max_rel:
                max_rel = rel
            if d > max_abs:
                max_abs = d
                max_info = {"name": k, "kind": "exact", "diff": d, "ref_max": float(e2[k].abs().max().item())}
        return max_abs, max_rel, max_info

    try:
        ref_loss_0, ref_sig_0, ref_ex_0, ref_norm_0 = _run_flag_ref(False)
        our_loss_0, our_stats_0, our_sig_0, our_ex_0, _ = _run_ours(False, 0.0)
        diff_loss_0 = abs(our_loss_0 - ref_loss_0)
        diff_grad_0, rel_grad_0, detail_0 = _max_sig_and_exact_diff(
            our_sig_0, our_ex_0, ref_sig_0, ref_ex_0, ref_norm_0
        )
        del our_sig_0, our_ex_0

        ref_loss_50, ref_sig_50, ref_ex_50, ref_norm_50 = _run_flag_ref(True)
        our_loss_50, our_stats_50, our_sig_50, our_ex_50, _ = _run_ours(True, 0.5)
        diff_loss_50 = abs(our_loss_50 - ref_loss_50)
        diff_grad_50, rel_grad_50, detail_50 = _max_sig_and_exact_diff(
            our_sig_50, our_ex_50, ref_sig_50, ref_ex_50, ref_norm_50
        )
        del our_sig_50, our_ex_50

        our_loss_25, our_stats_25, our_sig_25, our_ex_25, _ = _run_ours(True, 0.25)

        # Since L(0.25) = 0.75*L0 + 0.25*L_KD = 0.5*L(0.0) + 0.5*L(0.50),
        # grad(0.25) must equal 0.5*grad_ref(0.0) + 0.5*grad_ref(0.50) with detached teacher.
        expected_loss_25 = 0.75 * our_stats_25["l0"] + 0.25 * our_stats_25["l_kd"]
        diff_loss_25_formula = abs(our_loss_25 - expected_loss_25)
        diff_loss_25_linear = abs(our_loss_25 - 0.5 * (ref_loss_0 + ref_loss_50))
        expected_sig_25 = {
            k: tuple(0.5 * (a + b) for a, b in zip(ref_sig_0[k], ref_sig_50[k]))
            for k in ref_sig_0
        }
        expected_ex_25 = {k: 0.5 * ref_ex_0[k] + 0.5 * ref_ex_50[k] for k in ref_ex_0}
        expected_norm_25 = {
            k: max(float(ref_norm_0.get(k, 0.0)), float(ref_norm_50.get(k, 0.0)))
            for k in ref_sig_0
        }
        diff_grad_25, rel_grad_25, detail_25 = _max_sig_and_exact_diff(
            our_sig_25, our_ex_25, expected_sig_25, expected_ex_25, expected_norm_25
        )
        del ref_ex_0, our_ex_25, expected_ex_25, our_sig_25

        report: Dict[str, Any] = {
            "amp_dtype": str(amp_dtype or torch.float32),
            "ref_loss_alpha0": ref_loss_0,
            "our_loss_alpha0": our_loss_0,
            "diff_loss_alpha0": diff_loss_0,
            "diff_grad_alpha0": diff_grad_0,
            "rel_grad_alpha0": rel_grad_0,
            "max_grad_detail_alpha0": detail_0,
            "ref_loss_alpha50": ref_loss_50,
            "our_loss_alpha50": our_loss_50,
            "diff_loss_alpha50": diff_loss_50,
            "diff_grad_alpha50": diff_grad_50,
            "rel_grad_alpha50": rel_grad_50,
            "max_grad_detail_alpha50": detail_50,
            "our_loss_alpha25": our_loss_25,
            "our_l0_alpha25": our_stats_25["l0"],
            "our_lkd_alpha25": our_stats_25["l_kd"],
            "diff_loss_alpha25_formula": diff_loss_25_formula,
            "diff_loss_alpha25_linear": diff_loss_25_linear,
            "diff_grad_alpha25_linear": diff_grad_25,
            "rel_grad_alpha25_linear": rel_grad_25,
            "max_grad_detail_alpha25": detail_25,
            "l1_alpha0": our_stats_0["l_kd"],
            "l1_alpha50": our_stats_50["l_kd"],
            "checked_all_param_tensors": len(ref_sig_0),
        }

        losses_ok = (
            diff_loss_0 <= atol_loss
            and diff_loss_50 <= atol_loss
            and diff_loss_25_formula <= atol_loss
            and diff_loss_25_linear <= atol_loss
        )
        grads_ok = (
            diff_grad_0 <= atol_grad
            and diff_grad_50 <= atol_grad
            and diff_grad_25 <= atol_grad
        )

        if losses_ok and not grads_ok and use_amp and _allow_amp_fallback_fp32_verify:
            # Measure FlagEmbedding's own CUDA AMP backward repeat noise, then verify exact math in FP32
            rep_loss_50, rep_sig_50, rep_ex_50, _ = _run_flag_ref(True)
            rep_grad_50, rep_rel_50, rep_detail_50 = _max_sig_and_exact_diff(
                rep_sig_50, rep_ex_50, ref_sig_50, ref_ex_50, ref_norm_50
            )
            del ref_ex_50, rep_ex_50, ref_sig_50, rep_sig_50
            if device_type == "cuda":
                torch.cuda.empty_cache()

            report["flag_amp_repeat_check"] = {
                "diff_loss_alpha50_repeat": abs(rep_loss_50 - ref_loss_50),
                "diff_grad_alpha50_repeat": rep_grad_50,
                "rel_grad_alpha50_repeat": rep_rel_50,
                "detail": rep_detail_50,
            }
            fp32_report = verify_skd_forward_equivalence(
                model,
                batch,
                amp_dtype=None,
                atol_loss=1e-4,
                atol_grad=1e-3,
                _allow_amp_fallback_fp32_verify=False,
            )
            report["fp32_equivalence"] = {
                "passed": True,
                "diff_loss_alpha0": fp32_report["diff_loss_alpha0"],
                "diff_grad_alpha0": fp32_report["diff_grad_alpha0"],
                "diff_loss_alpha50": fp32_report["diff_loss_alpha50"],
                "diff_grad_alpha50": fp32_report["diff_grad_alpha50"],
                "diff_loss_alpha25_linear": fp32_report["diff_loss_alpha25_linear"],
                "diff_grad_alpha25_linear": fp32_report["diff_grad_alpha25_linear"],
            }
            rel_bound = max(atol_grad, 4.0 * rep_rel_50)
            if (
                rel_grad_0 <= rel_bound
                and rel_grad_50 <= rel_bound
                and rel_grad_25 <= rel_bound
            ):
                report["amp_grad_noise_verified_by_fp32"] = True
                return report
        elif not losses_ok or not grads_ok:
            del ref_ex_50, ref_sig_50

        if not (losses_ok and grads_ok):
            raise AssertionError(f"SKD forward equivalence check failed: {report}")
        return report
    finally:
        model.zero_grad(set_to_none=True)
        model.step = orig_step
        model.use_self_distill = orig_use_skd
        model.self_distill_start_step = orig_start
        if not was_training:
            model.eval()
        restore_rng_state(orig_rng)
        _trim_host_memory()


def run_training_phase(
    phase: str,
    manifest_path: Path,
    output_dir: Path,
    cfg: TrainingConfig,
    resume_dir: Optional[Path] = None,
    drive_sync_dir: Optional[Path] = None,
    drive_logs_dir: Optional[Path] = None,
    rclone_ckpt_prefix: Optional[str] = None,
    rclone_restore_subdir: Optional[str] = None,
    rclone_logs_subdir: Optional[str] = None,
    use_fp16: bool = False,
    pilot_warmup_updates: int = 1,
    pilot_measure_updates: int = 3,
    stop_after_update: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute `pilot`, `shared`, `branch_a`, or `branch_b` cleanly with full telemetry."""
    import torch

    set_global_seed(cfg.seed)
    device, amp_dtype, scaler, precision_str = _resolve_amp_dtype_and_precision(cfg, use_fp16=use_fp16)

    manifest_sha = sha256_file(manifest_path)
    batches = group_manifest_batches(load_manifest(manifest_path))
    warmup_steps = math.ceil(cfg.warmup_ratio * cfg.total_updates)

    if phase == "pilot":
        results: Dict[str, Any] = {}
        for branch_name, skd_flag in (("branch_a", False), ("branch_b", True)):
            set_global_seed(cfg.seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()

            pilot_skd_alpha = (0.5 if cfg.skd_alpha is None else float(cfg.skd_alpha)) if skd_flag else 0.0
            model = optimizer = scheduler = None
            try:
                model, tokenizer = build_flag_m3_model(
                    cfg=cfg,
                    use_self_distill=skd_flag,
                    self_distill_start_step=-1 if skd_flag else 0,
                    init_dir=None,
                )
                model.to(device)
                model.train()

                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
                )
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lr_lambda=lambda s: linear_warmup_decay_multiplier(
                        s, warmup_steps, cfg.total_updates
                    ),
                )
                tracker = SKDStepTracker(
                    forward_step=0,
                    self_distill_start_step=-1 if skd_flag else 0,
                    use_self_distill=skd_flag,
                )

                total_pilot_updates = pilot_warmup_updates + pilot_measure_updates
                cursor = 0
                latencies: List[float] = []
                losses: List[float] = []
                all_grads_finite = True
                sparse_head_has_grad = False
                colbert_head_has_grad = False

                for upd in range(total_pilot_updates):
                    t0 = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    upd_loss = 0.0
                    for mb_idx in range(cfg.gradient_accumulation_steps):
                        micro = batches[cursor % len(batches)]
                        cursor += 1
                        mb = _move_batch_to_device(
                            collate_manifest_batch(
                                micro, tokenizer, cfg.query_max_len, cfg.passage_max_len
                            ),
                            device,
                        )
                        loss, stats = _forward_m3(model, mb, amp_dtype, skd_alpha=pilot_skd_alpha)
                        tracker.step_forward()
                        scaled_loss = loss / cfg.gradient_accumulation_steps
                        if scaler is not None:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()
                        upd_loss += stats["loss"] / cfg.gradient_accumulation_steps
                        if upd == 0 and mb_idx == 0:
                            alloc0 = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                            res0 = torch.cuda.memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
                            print(
                                f"  [{branch_name}] first micro-batch OK (loss={stats['loss']:.4f}, "
                                f"vram_alloc={alloc0:.2f} GiB, vram_res={res0:.2f} GiB)",
                                flush=True,
                            )

                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    for _, p in model.named_parameters():
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                            all_grads_finite = False
                    if model.sparse_linear.weight.grad is not None:
                        sparse_head_has_grad = sparse_head_has_grad or (
                            float(model.sparse_linear.weight.grad.abs().sum().item()) > 0.0
                        )
                    if model.colbert_linear.weight.grad is not None:
                        colbert_head_has_grad = colbert_head_has_grad or (
                            float(model.colbert_linear.weight.grad.abs().sum().item()) > 0.0
                        )

                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t0
                    losses.append(upd_loss)
                    if upd >= pilot_warmup_updates:
                        latencies.append(elapsed)
                    alloc_u = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                    res_u = torch.cuda.memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"  [{branch_name}] upd {upd + 1}/{total_pilot_updates}: loss={upd_loss:.4f} "
                        f"sec={elapsed:.2f}s alloc={alloc_u:.2f} GiB res={res_u:.2f} GiB",
                        flush=True,
                    )

                peak_alloc = (
                    torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                )
                peak_res = (
                    torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
                )
                total_vram = (
                    torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )

                ckpt_io_info: Dict[str, Any] = {}
                # Verify save, optional Drive sync, checksum, and reload on pilot branch_a
                if branch_name == "branch_a":
                    pilot_ckpt = output_dir / "pilot_ckpt_check"
                    t_sv0 = time.perf_counter()
                    save_full_checkpoint(
                        pilot_ckpt,
                        model,
                        tokenizer,
                        optimizer,
                        scheduler,
                        scaler,
                        tracker,
                        global_step=total_pilot_updates,
                        batch_cursor=cursor,
                        cfg=cfg,
                        manifest_sha256=manifest_sha,
                        phase="pilot",
                        skd_alpha=0.0,
                        drive_sync_dir=drive_sync_dir,
                        precision=precision_str,
                        next_batch_idx=int(batches[cursor % len(batches)][0]["batch_idx"]),
                    )
                    ckpt_save_total_sec = time.perf_counter() - t_sv0
                    ckpt_size_bytes = sum(p.stat().st_size for p in pilot_ckpt.rglob("*") if p.is_file())
                    errs = verify_checksums(pilot_ckpt)
                    if errs:
                        raise RuntimeError(f"Pilot checkpoint verification failed: {errs}")
                    verify_compatible_checkpoint_config(
                        pilot_ckpt,
                        expected_cfg=cfg,
                        manifest_sha256=manifest_sha,
                        expected_phases=("pilot",),
                        expected_skd_alpha=0.0,
                        expected_precision=precision_str,
                    )
                    reload_state = torch.load(pilot_ckpt / "training_state.pt", map_location="cpu", weights_only=False)
                    reload_ok = "optimizer" in reload_state and "scheduler" in reload_state and "rng_state" in reload_state
                    del reload_state
                    shutil.rmtree(pilot_ckpt)
                    if drive_sync_dir is not None and (drive_sync_dir / "pilot_ckpt_check").is_dir():
                        shutil.rmtree(drive_sync_dir / "pilot_ckpt_check", ignore_errors=True)
                    ckpt_io_info = {
                        "checkpoint_save_and_sync_sec": ckpt_save_total_sec,
                        "checkpoint_size_bytes": ckpt_size_bytes,
                        "checkpoint_reload_ok": reload_ok,
                    }

                results[branch_name] = {
                    "dtype": str(amp_dtype or torch.float32),
                    "precision": precision_str,
                    "skd_alpha": pilot_skd_alpha,
                    "losses": losses,
                    "finite_losses": all(math.isfinite(x) for x in losses),
                    "all_grads_finite": all_grads_finite,
                    "sparse_head_has_grad": sparse_head_has_grad,
                    "colbert_head_has_grad": colbert_head_has_grad,
                    "measured_p50_sec": statistics.median(latencies),
                    "measured_max_sec": max(latencies),
                    "peak_allocated_gib": peak_alloc,
                    "peak_reserved_gib": peak_res,
                    "total_vram_gib": total_vram,
                    "reserved_vram_pct": (100.0 * peak_res / total_vram) if total_vram else 0.0,
                    "skd_active_forwards": tracker.skd_active_forwards,
                    **ckpt_io_info,
                }
            finally:
                del model, optimizer, scheduler
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        log_path = output_dir / "pilot_results.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if drive_logs_dir is not None:
            drive_logs_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, drive_logs_dir / log_path.name)
        if rclone_logs_subdir is not None:
            push_file(log_path, rclone_logs_subdir)
        return results

    # Full phases: shared, branch_a, branch_b, branch_b25
    split_u = cfg.split_update
    if phase == "shared":
        target_end_step = stop_after_update or split_u
        skd_flag = False
        skd_start_step = 0
        skd_alpha = 0.0
    elif phase in {"branch_a", "branch_b", "branch_b25"}:
        target_end_step = stop_after_update or cfg.total_updates
        skd_flag = phase in {"branch_b", "branch_b25"}
        skd_start_step = -1 if skd_flag else 0
        if phase == "branch_a":
            skd_alpha = 0.0
        elif phase == "branch_b":
            skd_alpha = 0.5 if cfg.skd_alpha is None else float(cfg.skd_alpha)
        else:
            skd_alpha = SKD24_ALPHA if cfg.skd_alpha is None else float(cfg.skd_alpha)
    else:
        raise ValueError(f"Unknown phase: {phase}")

    phase_dir = output_dir / phase
    phase_dir.mkdir(parents=True, exist_ok=True)

    # Auto-resume: prefer highest valid checkpoint of the SAME phase (local or Drive) over `resume_dir`
    same_phase_ckpt = find_latest_valid_checkpoint(
        search_dirs=[phase_dir, drive_sync_dir],
        expected_cfg=cfg,
        manifest_sha256=manifest_sha,
        expected_phases=(phase,),
        expected_skd_alpha=skd_alpha,
        expected_precision=precision_str,
        max_step=target_end_step,
    )

    explicit_meta: Optional[Dict[str, Any]] = None
    if resume_dir is not None:
        if not resume_dir.is_dir() and rclone_restore_subdir is not None:
            pull_directory(rclone_restore_subdir, resume_dir, verify_local_checksums=True)
        if resume_dir.is_dir():
            allowed_phases = ("shared",) if phase == "shared" else ("shared", phase)
            explicit_meta = verify_compatible_checkpoint_config(
                resume_dir,
                expected_cfg=cfg,
                manifest_sha256=manifest_sha,
                expected_phases=allowed_phases,
                expected_precision=precision_str,
            )
            if explicit_meta.get("phase") == "shared":
                if abs(float(explicit_meta.get("skd_alpha", 0.0))) > 1e-9:
                    raise ValueError(f"Shared checkpoint must have skd_alpha=0, got {explicit_meta.get('skd_alpha')}")
                if int(explicit_meta.get("skd_active_forwards", 0)) != 0:
                    raise ValueError(
                        f"Shared checkpoint must have skd_active_forwards=0, got {explicit_meta.get('skd_active_forwards')}"
                    )
                if phase != "shared" and int(explicit_meta.get("global_step", -1)) != split_u:
                    raise ValueError(
                        f"Branch {phase} resuming from shared requires global_step={split_u}, got {explicit_meta.get('global_step')}"
                    )
            else:
                if abs(float(explicit_meta.get("skd_alpha", 0.0)) - skd_alpha) > 1e-9:
                    raise ValueError(
                        f"Resumed {phase} skd_alpha mismatch: ckpt={explicit_meta.get('skd_alpha')} vs cfg={skd_alpha}"
                    )

    chosen_source: Optional[Path] = None
    staged_resume_dir: Optional[Path] = None
    if same_phase_ckpt is not None:
        same_step = int(json.loads((same_phase_ckpt / "trainer_state.json").read_text(encoding="utf-8"))["global_step"])
        explicit_step = int(explicit_meta["global_step"]) if explicit_meta is not None else -1
        if same_step >= explicit_step:
            chosen_source = same_phase_ckpt
    if chosen_source is None and explicit_meta is not None:
        chosen_source = resume_dir

    if phase in {"branch_a", "branch_b", "branch_b25"} and chosen_source is None:
        raise ValueError(f"--resume-dir is required for phase={phase}")

    if chosen_source is not None:
        # If chosen_source lives on Drive (outside phase_dir), stage locally before loading
        if drive_sync_dir is not None and chosen_source.parent == drive_sync_dir:
            staged_resume_dir = phase_dir / f"_staging_{chosen_source.name}"
            if staged_resume_dir.exists():
                shutil.rmtree(staged_resume_dir)
            _copy_dir_resilient(chosen_source, staged_resume_dir)
            init_dir = staged_resume_dir
        else:
            init_dir = chosen_source
        state_meta = verify_compatible_checkpoint_config(
            init_dir,
            expected_cfg=cfg,
            manifest_sha256=manifest_sha,
            expected_phases=("shared",) if phase == "shared" else ("shared", phase),
            expected_precision=precision_str,
        )
        start_step = int(state_meta["global_step"])
        if start_step >= target_end_step:
            if staged_resume_dir is not None and staged_resume_dir.exists():
                shutil.rmtree(staged_resume_dir, ignore_errors=True)
            return {
                "phase": phase,
                "start_step": start_step,
                "end_step": start_step,
                "batch_cursor": int(state_meta["batch_cursor"]),
                "skd_alpha": skd_alpha,
                "skd_active_forwards": int(state_meta.get("skd_active_forwards", 0)),
                "precision": precision_str,
                "resumed_from": str(chosen_source),
            }
    else:
        init_dir = None
        state_meta = {}
        start_step = 0

    model, tokenizer = build_flag_m3_model(
        cfg=cfg,
        use_self_distill=skd_flag,
        self_distill_start_step=skd_start_step,
        init_dir=init_dir,
    )
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: linear_warmup_decay_multiplier(s, warmup_steps, cfg.total_updates),
    )

    if init_dir is not None:
        state_meta = json.loads((init_dir / "trainer_state.json").read_text(encoding="utf-8"))
        train_state = torch.load(init_dir / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(train_state["optimizer"])
        scheduler.load_state_dict(train_state["scheduler"])
        if scaler is not None:
            if train_state.get("scaler") is None:
                raise ValueError(f"Missing GradScaler state for fp16 resume from {init_dir}")
            scaler.load_state_dict(train_state["scaler"])
        if "rng_state" not in train_state:
            raise ValueError(f"Missing rng_state in {init_dir / 'training_state.pt'}")
        restore_rng_state(train_state["rng_state"])
        del train_state
        _trim_host_memory()

        expected_lr = cfg.learning_rate * linear_warmup_decay_multiplier(start_step, warmup_steps, cfg.total_updates)
        actual_lr = float(scheduler.get_last_lr()[0])
        if int(scheduler.last_epoch) != start_step:
            raise ValueError(f"Scheduler last_epoch mismatch on resume: {scheduler.last_epoch} != {start_step}")
        if abs(actual_lr - expected_lr) > 1e-12:
            raise ValueError(f"Scheduler LR mismatch on resume at step {start_step}: {actual_lr} != {expected_lr}")

        batch_cursor = int(state_meta["batch_cursor"])
        expected_cursor = start_step * cfg.gradient_accumulation_steps
        if batch_cursor != expected_cursor:
            raise ValueError(f"Batch cursor mismatch on resume: {batch_cursor} != {expected_cursor}")
        if batch_cursor < len(batches) and state_meta.get("next_batch_idx") is not None:
            actual_next_idx = int(batches[batch_cursor][0]["batch_idx"])
            if actual_next_idx != int(state_meta["next_batch_idx"]):
                raise ValueError(
                    f"Next batch_idx mismatch on resume: {actual_next_idx} != {state_meta['next_batch_idx']}"
                )

        prev_skd = int(state_meta.get("skd_active_forwards", 0))
        model.step = int(state_meta["forward_step"])
        model.use_self_distill = skd_flag
        model.self_distill_start_step = skd_start_step
        tracker = SKDStepTracker(
            forward_step=int(model.step),
            self_distill_start_step=skd_start_step,
            use_self_distill=skd_flag,
            skd_active_forwards=prev_skd,
        )
        if staged_resume_dir is not None and staged_resume_dir.exists():
            shutil.rmtree(staged_resume_dir, ignore_errors=True)
            staged_resume_dir = None
    else:
        batch_cursor = 0
        tracker = SKDStepTracker(
            forward_step=0,
            self_distill_start_step=0,
            use_self_distill=False,
            skd_active_forwards=0,
        )

    log_file = phase_dir / "train_log.jsonl"
    if start_step == 0:
        if log_file.is_file():
            log_file.unlink()
    else:
        log_source = log_file if log_file.is_file() else (
            (drive_logs_dir / phase / "train_log.jsonl") if drive_logs_dir is not None else None
        )
        if log_source is not None and log_source.is_file():
            kept_lines = []
            for raw_ln in log_source.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                try:
                    rec = json.loads(raw_ln)
                    if int(rec.get("global_step", 0)) <= start_step:
                        kept_lines.append(raw_ln)
                except ValueError:
                    continue
            log_file.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    try:
        for global_step in range(start_step + 1, target_end_step + 1):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_l0 = 0.0
            step_lkd = 0.0
            step_q_sparse_pos = 0.0
            step_teacher_group = 0.0
            step_teacher_inbatch = 0.0
            for _ in range(cfg.gradient_accumulation_steps):
                if batch_cursor >= len(batches):
                    raise IndexError(
                        f"Manifest exhausted at batch_cursor={batch_cursor} (total={len(batches)})"
                    )
                micro = batches[batch_cursor]
                batch_cursor += 1
                mb = _move_batch_to_device(
                    collate_manifest_batch(micro, tokenizer, cfg.query_max_len, cfg.passage_max_len),
                    device,
                )
                loss, stats = _forward_m3(model, mb, amp_dtype, skd_alpha=skd_alpha)
                tracker.step_forward()
                scaled = loss / cfg.gradient_accumulation_steps
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                inv_ga = 1.0 / cfg.gradient_accumulation_steps
                step_loss += stats["loss"] * inv_ga
                step_l0 += stats["l0"] * inv_ga
                step_lkd += stats["l_kd"] * inv_ga
                step_q_sparse_pos += stats["query_pos_sparse_ratio"] * inv_ga
                step_teacher_group += stats["teacher_pos_top1_group"] * inv_ga
                step_teacher_inbatch += stats["teacher_pos_top1_inbatch"] * inv_ga

            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss at {phase} global_step={global_step}: {step_loss}")

            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
            scheduler.step()
            elapsed = time.perf_counter() - t0

            record = {
                "phase": phase,
                "global_step": global_step,
                "batch_cursor": batch_cursor,
                "lr": scheduler.get_last_lr()[0],
                "loss": step_loss,
                "l0": step_l0,
                "l_kd": step_lkd,
                "skd_alpha": skd_alpha,
                "query_pos_sparse_ratio": step_q_sparse_pos,
                "teacher_pos_top1_group": step_teacher_group,
                "teacher_pos_top1_inbatch": step_teacher_inbatch,
                "forward_step": int(getattr(model, "step", tracker.forward_step)),
                "skd_active_forwards": tracker.skd_active_forwards,
                "precision": precision_str,
                "sec": elapsed,
            }
            with log_file.open("at", encoding="utf-8") as lf:
                lf.write(json.dumps(record) + "\n")

            is_milestone = (
                global_step == target_end_step
                or global_step == split_u
                or (global_step % cfg.checkpoint_interval == 0)
            )
            if global_step == start_step + 1 or global_step % 5 == 0 or is_milestone:
                print(
                    f"[{phase}] step {global_step}/{target_end_step} | loss={step_loss:.4f} "
                    f"(l0={step_l0:.4f}, lkd={step_lkd:.4f}, a={skd_alpha}) "
                    f"| q_sp>0={step_q_sparse_pos:.2f} t_top1={step_teacher_group:.2f} "
                    f"| lr={record['lr']:.2e} | skd_fwds={tracker.skd_active_forwards} | {elapsed:.1f}s",
                    flush=True,
                )
            if is_milestone:
                ckpt_name = f"step_{global_step:04d}"
                next_idx = int(batches[batch_cursor][0]["batch_idx"]) if batch_cursor < len(batches) else None
                save_full_checkpoint(
                    phase_dir / ckpt_name,
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    scaler,
                    tracker,
                    global_step=global_step,
                    batch_cursor=batch_cursor,
                    cfg=cfg,
                    manifest_sha256=manifest_sha,
                    phase=phase,
                    skd_alpha=skd_alpha,
                    drive_sync_dir=drive_sync_dir,
                    rclone_ckpt_prefix=rclone_ckpt_prefix,
                    precision=precision_str,
                    next_batch_idx=next_idx,
                )
                if drive_logs_dir is not None and log_file.is_file():
                    phase_log_dir = drive_logs_dir / phase
                    phase_log_dir.mkdir(parents=True, exist_ok=True)
                    _copy_file_resilient(log_file, phase_log_dir / log_file.name)
                if rclone_logs_subdir is not None:
                    push_file(log_file, f"{rclone_logs_subdir.strip('/')}/{phase}")

        if drive_logs_dir is not None and log_file.is_file():
            phase_log_dir = drive_logs_dir / phase
            phase_log_dir.mkdir(parents=True, exist_ok=True)
            _copy_file_resilient(log_file, phase_log_dir / log_file.name)
        if rclone_logs_subdir is not None and log_file.is_file():
            push_file(log_file, f"{rclone_logs_subdir.strip('/')}/{phase}")

        return {
            "phase": phase,
            "start_step": start_step,
            "end_step": target_end_step,
            "batch_cursor": batch_cursor,
            "skd_alpha": skd_alpha,
            "skd_active_forwards": tracker.skd_active_forwards,
            "precision": precision_str,
            "resumed_from": str(chosen_source) if chosen_source is not None else None,
        }
    finally:
        if staged_resume_dir is not None and staged_resume_dir.exists():
            shutil.rmtree(staged_resume_dir, ignore_errors=True)
        del model, optimizer, scheduler
        _trim_host_memory()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BGE-M3 Unified Fine-tuning + SKD from manifest")
    parser.add_argument(
        "--phase",
        choices=["pilot", "shared", "branch_a", "branch_b", "branch_b25"],
        required=True,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path, default=None)
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--drive-logs-dir", type=Path, default=None)
    parser.add_argument("--rclone-ckpt-prefix", type=str, default=None)
    parser.add_argument("--rclone-restore-subdir", type=str, default=None)
    parser.add_argument("--rclone-logs-subdir", type=str, default=None)
    parser.add_argument("--total-updates", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--split-ratio", type=float, default=0.1)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--sub-batch-size", type=int, default=1)
    parser.add_argument("--passage-max-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--skd-alpha", type=float, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--stop-after-update", type=int, default=None)
    args = parser.parse_args()

    default_alpha = SKD24_ALPHA if args.phase == "branch_b25" else (0.5 if args.phase == "branch_b" else 0.0)
    skd_alpha = default_alpha if args.skd_alpha is None else args.skd_alpha
    cfg = TrainingConfig(
        total_updates=args.total_updates,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        split_ratio=args.split_ratio,
        checkpoint_interval=args.checkpoint_interval,
        sub_batch_size=args.sub_batch_size,
        passage_max_len=args.passage_max_len,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        knowledge_distillation=args.phase in {"branch_b", "branch_b25"},
        skd_alpha=skd_alpha,
    )
    summary = run_training_phase(
        phase=args.phase,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        cfg=cfg,
        resume_dir=args.resume_dir,
        drive_sync_dir=args.drive_sync_dir,
        drive_logs_dir=args.drive_logs_dir,
        rclone_ckpt_prefix=args.rclone_ckpt_prefix,
        rclone_restore_subdir=args.rclone_restore_subdir,
        rclone_logs_subdir=args.rclone_logs_subdir,
        use_fp16=args.fp16,
        stop_after_update=args.stop_after_update,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
