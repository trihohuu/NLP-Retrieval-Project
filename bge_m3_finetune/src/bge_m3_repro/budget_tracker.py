"""Wall-clock (<=24h), CU budget, checkpoint availability, and completeness guards for SKD24."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .checkpoint_utils import verify_checksums
from .config import LANGUAGES, SKD24_DEADLINE_HOURS


class BudgetGuardExceeded(RuntimeError):
    """Raised when remaining wall-clock time or CU budget cannot safely finish the next stage."""


def load_or_init_budget_state(
    state_path: Path,
    now_epoch: Optional[float] = None,
    deadline_hours: float = SKD24_DEADLINE_HOURS,
    remaining_cu: Optional[float] = None,
    cu_per_hour: Optional[float] = None,
) -> Dict[str, Any]:
    """Load persisted round budget state or initialize it, keeping `round_start_epoch` immutable."""
    now = float(time.time() if now_epoch is None else now_epoch)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if "round_start_epoch" not in state:
            state["round_start_epoch"] = now
    else:
        state = {
            "round_start_epoch": now,
            "deadline_hours": float(deadline_hours),
            "fallback_mode": None,
            "fallback_reason": None,
            "stage_timings_sec": {},
            "status": "IN_PROGRESS",
        }

    # Update current session's CU parameters if explicitly supplied
    state["last_resume_epoch"] = now
    if remaining_cu is not None:
        state["session_remaining_cu"] = float(remaining_cu)
        state["session_cu_recorded_epoch"] = now
    if cu_per_hour is not None:
        state["cu_per_hour"] = float(cu_per_hour)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def save_budget_state(state_path: Path, state: Mapping[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")


def compute_remaining_hours(
    state: Mapping[str, Any],
    now_epoch: Optional[float] = None,
) -> Dict[str, float]:
    """Compute remaining wall-clock hours until 24h deadline and remaining CU-hours (if known)."""
    now = float(time.time() if now_epoch is None else now_epoch)
    start = float(state["round_start_epoch"])
    deadline = float(state.get("deadline_hours", SKD24_DEADLINE_HOURS))
    elapsed_wall_hours = max(0.0, (now - start) / 3600.0)
    remaining_wall_hours = deadline - elapsed_wall_hours

    rem_cu = state.get("session_remaining_cu")
    cu_rate = state.get("cu_per_hour")
    cu_recorded_epoch = state.get("session_cu_recorded_epoch", now)
    if rem_cu is not None and cu_rate is not None and float(cu_rate) > 0.0:
        elapsed_since_cu = max(0.0, (now - float(cu_recorded_epoch)) / 3600.0)
        remaining_cu_hours = (float(rem_cu) / float(cu_rate)) - elapsed_since_cu
        effective_hours = min(remaining_wall_hours, remaining_cu_hours)
    else:
        remaining_cu_hours = float("inf")
        effective_hours = remaining_wall_hours

    return {
        "elapsed_wall_hours": elapsed_wall_hours,
        "remaining_wall_hours": remaining_wall_hours,
        "remaining_cu_hours": remaining_cu_hours,
        "effective_remaining_hours": effective_hours,
    }


def _ckpt_is_valid(ckpt_dir: Optional[Path]) -> bool:
    if ckpt_dir is None or not ckpt_dir.is_dir():
        return False
    if verify_checksums(ckpt_dir):
        return False
    return (ckpt_dir / "trainer_state.json").is_file()


def assess_round_feasibility(
    state: Mapping[str, Any],
    shared_ckpt_dir: Optional[Path],
    branch_a_ckpt_dir: Optional[Path],
    branch_b25_ckpt_dir: Optional[Path],
    branch_b50_ckpt_dir: Optional[Path] = None,
    eval_a_done: bool = False,
    eval_b25_done: bool = False,
    now_epoch: Optional[float] = None,
    b25_train_hours: float = 2.5,
    retrain_shared_and_a_hours: float = 3.0,
    eval_per_model_hours: float = 7.0,
    eval_a_remaining_hours: Optional[float] = None,
    eval_b25_remaining_hours: Optional[float] = None,
    overhead_hours: float = 1.5,
) -> Dict[str, Any]:
    """Decide whether to proceed with B25, fall back to A vs B50 dev eval, or stop on feasibility."""
    rem = compute_remaining_hours(state, now_epoch=now_epoch)
    eff_hours = rem["effective_remaining_hours"]

    has_shared = _ckpt_is_valid(shared_ckpt_dir)
    has_a = _ckpt_is_valid(branch_a_ckpt_dir)
    has_b25 = _ckpt_is_valid(branch_b25_ckpt_dir)
    has_b50 = _ckpt_is_valid(branch_b50_ckpt_dir)

    need_eval_a = 0.0 if eval_a_done else (eval_per_model_hours if eval_a_remaining_hours is None else float(eval_a_remaining_hours))
    need_eval_b25 = 0.0 if eval_b25_done else (eval_per_model_hours if eval_b25_remaining_hours is None else float(eval_b25_remaining_hours))

    needed_b25_hours = overhead_hours + need_eval_a + need_eval_b25
    if not has_b25:
        if not (has_shared and has_a):
            needed_b25_hours += retrain_shared_and_a_hours
        needed_b25_hours += b25_train_hours

    if eff_hours >= needed_b25_hours:
        return {
            "action": "PROCEED_B25",
            "needed_hours": needed_b25_hours,
            "has_shared": has_shared,
            "has_branch_a": has_a,
            "has_branch_b25": has_b25,
            "has_branch_b50": has_b50,
            "needs_retrain_pair": (not has_b25) and (not (has_shared and has_a)),
            **rem,
        }

    # Check conservative fallback: dev eval of existing A and B50 (estimated ~15.5h)
    needed_fallback_hours = overhead_hours + need_eval_a + eval_per_model_hours
    if has_a and has_b50 and eff_hours >= needed_fallback_hours:
        return {
            "action": "FALLBACK_A_VS_B50_DEV",
            "reason": (
                f"Insufficient budget for B25 path (needed {needed_b25_hours:.2f}h, "
                f"available {eff_hours:.2f}h); falling back to existing A vs B50 on dev."
            ),
            "needed_hours": needed_fallback_hours,
            "has_shared": has_shared,
            "has_branch_a": has_a,
            "has_branch_b25": has_b25,
            "has_branch_b50": has_b50,
            **rem,
        }

    reasons: List[str] = []
    if not has_shared and not has_b25:
        reasons.append("missing/invalid shared step-30 checkpoint")
    if not has_a:
        reasons.append("missing/invalid branch_a step-300 checkpoint")
    if eff_hours < needed_b25_hours:
        reasons.append(f"effective remaining {eff_hours:.2f}h < needed {needed_b25_hours:.2f}h")
    return {
        "action": "FEASIBILITY_STOP",
        "reason": "; ".join(reasons) or "insufficient budget/checkpoints",
        "needed_hours": needed_b25_hours,
        "has_shared": has_shared,
        "has_branch_a": has_a,
        "has_branch_b25": has_b25,
        "has_branch_b50": has_b50,
        **rem,
    }


def check_stage_budget_guard(
    state: Mapping[str, Any],
    stage_name: str,
    estimated_stage_hours: float,
    reserve_hours: float = 0.25,
    now_epoch: Optional[float] = None,
) -> Dict[str, float]:
    """Raise `BudgetGuardExceeded` if remaining wall-clock or CU hours cannot finish the stage."""
    rem = compute_remaining_hours(state, now_epoch=now_epoch)
    required = float(estimated_stage_hours) + float(reserve_hours)
    if rem["effective_remaining_hours"] < required:
        raise BudgetGuardExceeded(
            f"Budget guard stopped before {stage_name}: "
            f"effective_remaining={rem['effective_remaining_hours']:.2f}h < "
            f"required={required:.2f}h (stage={estimated_stage_hours:.2f}h + reserve={reserve_hours:.2f}h)"
        )
    return rem


def verify_round_completeness(
    round_dir: Path,
    eval_a_dir: Path,
    eval_b_dir: Path,
    branch_b_ckpt_dir: Path,
    branch_b_log_path: Optional[Path] = None,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    """Verify every required artifact exists before allowing COMPLETE status."""
    missing: List[str] = []

    required_round_files = (
        "dev_split_manifest.json",
        "locked_s.json",
        "dev_selection_table.json",
        "h1_h2_h3_report.json",
        "test_per_query_scores.json",
        "budget_state.json",
    )
    for fname in required_round_files:
        if not (round_dir / fname).is_file():
            missing.append(f"round/{fname}")

    for label, eval_dir in (("eval_a", eval_a_dir), ("eval_b", eval_b_dir)):
        for fname in ("eval_summary.json", "per_query_scores.json"):
            if not (eval_dir / fname).is_file():
                missing.append(f"{label}/{fname}")
        for lang in languages:
            if not (eval_dir / "raw_candidates" / f"{lang}.json").is_file():
                missing.append(f"{label}/raw_candidates/{lang}.json")

    if not _ckpt_is_valid(branch_b_ckpt_dir):
        missing.append("branch_b_checkpoint_checksums")
    if branch_b_log_path is not None and not branch_b_log_path.is_file():
        missing.append("branch_b_train_log")

    return {"complete": len(missing) == 0, "missing": missing}
