"""Pinned revisions, hyperparameters, and budget-aware scaling rules."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

FLAG_EMBEDDING_COMMIT = "897baa67c0ffddbfccf4e6776ff55310d67809d4"
UNSUPERVISED_MODEL_ID = "BAAI/bge-m3-unsupervised"
UNSUPERVISED_REVISION = "46f03bc86361cf88102b0b517b36c8259f2946b1"
REFERENCE_MODEL_ID = "BAAI/bge-m3"
REFERENCE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MLDR_DATASET_ID = "Shitao/MLDR"
MLDR_REVISION = "d67138e705d963e346253a80e59676ddb418810a"

LANGUAGES: Tuple[str, ...] = ("hi", "ko", "fr")

# Hybrid weights from FlagEmbedding C_MTEB/MLDR scripts (EVIDENCE.md E4)
HYBRID_WEIGHTS_MLDR: Tuple[float, float, float] = (0.15, 0.50, 0.35)  # D, S, M
HYBRID_WEIGHTS_DENSE_SPARSE: Tuple[float, float] = (0.20, 0.80)

# SKD 24-hour verification round constants (D-013, D-014, D-015, SKD_24H.md)
SKD24_ALPHA: float = 0.25
SKD24_FUSION_GRID: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.50)
SKD24_DEV_SELECT_PER_LANG: int = 100
SKD24_DEV_HI_PROBE_COUNT: int = 20
SKD24_DEADLINE_HOURS: float = 24.0
SKD24_SPLIT_SEED_PREFIX: str = "skd24-v1"


@dataclass(frozen=True)
class ScaleTier:
    """Discrete training scale tier defined in TRAIN_PLAN.md Section 4."""

    name: str
    queries_per_lang: int
    queries_per_branch: int
    total_updates: int
    split_update: int

    @property
    def executed_updates(self) -> int:
        return 2 * self.total_updates - self.split_update


SCALE_TIERS: Tuple[ScaleTier, ...] = (
    ScaleTier("target", queries_per_lang=1600, queries_per_branch=4800, total_updates=300, split_update=30),
    ScaleTier("compact", queries_per_lang=800, queries_per_branch=2400, total_updates=150, split_update=15),
    ScaleTier("minimal", queries_per_lang=400, queries_per_branch=1200, total_updates=75, split_update=8),
)


def compute_split_update(total_updates: int, split_ratio: float = 0.1) -> int:
    """Return W = ceil(split_ratio * U) shared warmup updates before branching."""
    if total_updates <= 0:
        raise ValueError(f"total_updates must be positive, got {total_updates}")
    if not (0.0 < split_ratio < 1.0):
        raise ValueError(f"split_ratio must be in (0, 1), got {split_ratio}")
    return math.ceil(split_ratio * total_updates)


def estimate_total_hours(
    total_updates: int,
    split_update: int,
    worst_sec_per_update: float,
    io_overhead_hours: float = 1.0,
    safety_factor: float = 1.2,
) -> float:
    """Estimate total GPU wall-clock hours for shared W + branch A (U-W) + branch B (U-W)."""
    if worst_sec_per_update <= 0:
        raise ValueError(f"worst_sec_per_update must be positive, got {worst_sec_per_update}")
    if io_overhead_hours < 1.0:
        raise ValueError(f"io_overhead_hours must be >= 1.0 per TRAIN_PLAN.md, got {io_overhead_hours}")
    executed = 2 * total_updates - split_update
    return safety_factor * executed * worst_sec_per_update / 3600.0 + io_overhead_hours


def select_scale_tier(
    clean_counts_by_lang: Dict[str, int],
    cu_per_hour: float,
    worst_sec_per_update: float,
    train_cu_budget: float = 80.0,
    hours_until_deadline: float = 16.0,
    io_overhead_hours: float = 1.0,
) -> Optional[ScaleTier]:
    """Select the largest scale tier fitting clean data and compute/time window H."""
    if cu_per_hour <= 0:
        raise ValueError(f"cu_per_hour must be positive, got {cu_per_hour}")
    min_clean = min(clean_counts_by_lang.get(lang, 0) for lang in LANGUAGES)
    available_hours = min(16.0, hours_until_deadline, train_cu_budget / cu_per_hour)

    for tier in SCALE_TIERS:
        if min_clean < tier.queries_per_lang:
            continue
        needed = estimate_total_hours(
            total_updates=tier.total_updates,
            split_update=tier.split_update,
            worst_sec_per_update=worst_sec_per_update,
            io_overhead_hours=io_overhead_hours,
        )
        if needed <= available_hours:
            return tier
    return None


@dataclass
class TrainingConfig:
    """Locked hyperparameter configuration template per TRAIN_PLAN.md Section 3."""

    model_name_or_path: str = UNSUPERVISED_MODEL_ID
    model_revision: str = UNSUPERVISED_REVISION
    seed: int = 42
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    temperature: float = 0.02
    warmup_ratio: float = 0.1
    query_max_len: int = 512
    passage_max_len: int = 1024
    per_device_train_batch_size: int = 2
    train_group_size: int = 8
    gradient_accumulation_steps: int = 8
    sub_batch_size: int = 1
    total_updates: int = 300
    split_ratio: float = 0.1
    checkpoint_interval: int = 25
    sentence_pooling_method: str = "cls"
    normalized: bool = True
    unified_finetuning: bool = True
    negatives_cross_device: bool = False
    knowledge_distillation: bool = False
    skd_alpha: Optional[float] = None
    use_bf16: bool = True
    gradient_checkpointing: bool = True

    @property
    def split_update(self) -> int:
        return compute_split_update(self.total_updates, self.split_ratio)

    @property
    def queries_per_update(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["split_update"] = self.split_update
        data["queries_per_update"] = self.queries_per_update
        return data
