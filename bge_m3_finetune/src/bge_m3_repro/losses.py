"""Reference and PyTorch implementations of BGE-M3 Unified Fine-tuning + SKD loss.

Matches FlagEmbedding revision 897baa67 (modeling.py:392-470, AbsModeling.py:304-325)
and M3-Embedding (ACL 2024 Findings, Eqs. 1-6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def _log_softmax_1d(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    log_z = m + math.log(sum(exps))
    return [x - log_z for x in logits]


def _softmax_1d(logits: Sequence[float]) -> List[float]:
    lsm = _log_softmax_1d(logits)
    return [math.exp(v) for v in lsm]


def _cross_entropy_hard(logits_rows: Sequence[Sequence[float]], targets: Sequence[int]) -> float:
    total = 0.0
    for row, tgt in zip(logits_rows, targets):
        total += -_log_softmax_1d(row)[tgt]
    return total / len(logits_rows)


def _cross_entropy_soft(
    teacher_probs_rows: Sequence[Sequence[float]],
    student_logits_rows: Sequence[Sequence[float]],
) -> float:
    total = 0.0
    for t_row, s_row in zip(teacher_probs_rows, student_logits_rows):
        lsm = _log_softmax_1d(s_row)
        total += -sum(t * ls for t, ls in zip(t_row, lsm))
    return total / len(student_logits_rows)


def compute_m3_loss_reference(
    dense_logits: Sequence[Sequence[float]],
    sparse_logits: Sequence[Sequence[float]],
    colbert_logits: Sequence[Sequence[float]],
    targets: Sequence[int],
    use_self_distill: bool,
    skd_alpha: float = 0.5,
) -> Dict[str, float]:
    """Pure-Python scalar reference for BGE-M3 Unified + SKD loss verification."""
    if not (0.0 <= skd_alpha <= 1.0):
        raise ValueError(f"skd_alpha must be in [0, 1], got {skd_alpha}")

    ensemble_logits = [
        [d + 0.3 * s + m for d, s, m in zip(d_row, s_row, m_row)]
        for d_row, s_row, m_row in zip(dense_logits, sparse_logits, colbert_logits)
    ]

    ce_dense = _cross_entropy_hard(dense_logits, targets)
    ce_sparse = _cross_entropy_hard(sparse_logits, targets)
    ce_colbert = _cross_entropy_hard(colbert_logits, targets)
    ce_ensemble = _cross_entropy_hard(ensemble_logits, targets)
    l0 = (ce_dense + 0.1 * ce_sparse + ce_colbert + ce_ensemble) / 4.0

    if not use_self_distill:
        return {
            "loss": l0,
            "l0": l0,
            "l1": 0.0,
            "ce_dense": ce_dense,
            "ce_sparse": ce_sparse,
            "ce_colbert": ce_colbert,
            "ce_ensemble": ce_ensemble,
        }

    teacher_probs = [_softmax_1d(e_row) for e_row in ensemble_logits]
    h_dense = _cross_entropy_soft(teacher_probs, dense_logits)
    h_sparse = _cross_entropy_soft(teacher_probs, sparse_logits)
    h_colbert = _cross_entropy_soft(teacher_probs, colbert_logits)
    l1 = (h_dense + 0.1 * h_sparse + h_colbert) / 3.0
    total = (1.0 - skd_alpha) * l0 + skd_alpha * l1

    return {
        "loss": total,
        "l0": l0,
        "l1": l1,
        "ce_dense": ce_dense,
        "ce_sparse": ce_sparse,
        "ce_colbert": ce_colbert,
        "ce_ensemble": ce_ensemble,
    }


@dataclass
class SKDStepTracker:
    """Mirrors FlagEmbedding's `self.step > self_distill_start_step` forward counter."""

    forward_step: int = 0
    self_distill_start_step: int = 0
    use_self_distill: bool = False
    skd_active_forwards: int = 0

    def is_skd_active(self) -> bool:
        return self.use_self_distill and (self.forward_step > self.self_distill_start_step)

    def step_forward(self) -> bool:
        active = self.is_skd_active()
        if active:
            self.skd_active_forwards += 1
        self.forward_step += 1
        return active


def compute_m3_loss_torch(
    dense_logits,
    sparse_logits,
    colbert_logits,
    targets,
    use_self_distill: bool,
    skd_alpha: float = 0.5,
):
    """PyTorch implementation matching FlagEmbedding M3 loss + detached SKD teacher."""
    import torch
    import torch.nn.functional as F

    if not (0.0 <= skd_alpha <= 1.0):
        raise ValueError(f"skd_alpha must be in [0, 1], got {skd_alpha}")

    ensemble_logits = dense_logits + 0.3 * sparse_logits + colbert_logits

    ce_dense = F.cross_entropy(dense_logits, targets)
    ce_sparse = F.cross_entropy(sparse_logits, targets)
    ce_colbert = F.cross_entropy(colbert_logits, targets)
    ce_ensemble = F.cross_entropy(ensemble_logits, targets)
    l0 = (ce_dense + 0.1 * ce_sparse + ce_colbert + ce_ensemble) / 4.0

    if not use_self_distill:
        zero = torch.zeros((), dtype=l0.dtype, device=l0.device)
        return l0, {
            "loss": l0.detach(),
            "l0": l0.detach(),
            "l1": zero,
            "ce_dense": ce_dense.detach(),
            "ce_sparse": ce_sparse.detach(),
            "ce_colbert": ce_colbert.detach(),
            "ce_ensemble": ce_ensemble.detach(),
        }

    with torch.no_grad():
        teacher_probs = torch.softmax(ensemble_logits.detach(), dim=-1)

    def soft_ce(student_logits):
        return -(teacher_probs * F.log_softmax(student_logits, dim=-1)).sum(dim=-1).mean()

    h_dense = soft_ce(dense_logits)
    h_sparse = soft_ce(sparse_logits)
    h_colbert = soft_ce(colbert_logits)
    l1 = (h_dense + 0.1 * h_sparse + h_colbert) / 3.0
    total = (1.0 - skd_alpha) * l0 + skd_alpha * l1

    return total, {
        "loss": total.detach(),
        "l0": l0.detach(),
        "l1": l1.detach(),
        "ce_dense": ce_dense.detach(),
        "ce_sparse": ce_sparse.detach(),
        "ce_colbert": ce_colbert.detach(),
        "ce_ensemble": ce_ensemble.detach(),
    }
