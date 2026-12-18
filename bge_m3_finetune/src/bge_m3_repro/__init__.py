"""BGE-M3 Unified Fine-tuning & SKD controlled reproduction package."""

from .config import (
    FLAG_EMBEDDING_COMMIT,
    HYBRID_WEIGHTS_DENSE_SPARSE,
    HYBRID_WEIGHTS_MLDR,
    LANGUAGES,
    MLDR_DATASET_ID,
    MLDR_REVISION,
    REFERENCE_MODEL_ID,
    REFERENCE_REVISION,
    SCALE_TIERS,
    UNSUPERVISED_MODEL_ID,
    UNSUPERVISED_REVISION,
    ScaleTier,
    TrainingConfig,
    compute_split_update,
    estimate_total_hours,
    select_scale_tier,
)

__all__ = [
    "FLAG_EMBEDDING_COMMIT",
    "HYBRID_WEIGHTS_DENSE_SPARSE",
    "HYBRID_WEIGHTS_MLDR",
    "LANGUAGES",
    "MLDR_DATASET_ID",
    "MLDR_REVISION",
    "REFERENCE_MODEL_ID",
    "REFERENCE_REVISION",
    "SCALE_TIERS",
    "UNSUPERVISED_MODEL_ID",
    "UNSUPERVISED_REVISION",
    "ScaleTier",
    "TrainingConfig",
    "compute_split_update",
    "estimate_total_hours",
    "select_scale_tier",
]
