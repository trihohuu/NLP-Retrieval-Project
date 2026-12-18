"""Deterministic LR schedule, RNG/state checkpointing, and SHA-256 integrity helpers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def linear_warmup_decay_multiplier(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
) -> float:
    """Linear warmup from 0->1 over `num_warmup_steps`, then linear decay 1->0."""
    if num_training_steps <= 0:
        raise ValueError(f"num_training_steps must be positive, got {num_training_steps}")
    if current_step < num_warmup_steps and num_warmup_steps > 0:
        return float(current_step) / float(max(1, num_warmup_steps))
    if current_step >= num_training_steps:
        return 0.0
    remaining = num_training_steps - current_step
    decay_span = max(1, num_training_steps - num_warmup_steps)
    return max(0.0, float(remaining) / float(decay_span))


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_directory_checksums(directory: Path, filenames: Optional[Iterable[str]] = None) -> Dict[str, str]:
    """Compute SHA-256 digests for key files in a checkpoint directory."""
    if filenames is None:
        files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "checksums.json")
        return {str(p.relative_to(directory)): sha256_file(p) for p in files}

    checksums: Dict[str, str] = {}
    for name in filenames:
        p = directory / name
        if p.is_file():
            checksums[name] = sha256_file(p)
    return checksums


def write_checksums(directory: Path) -> Path:
    """Write `checksums.json` for all files inside `directory`."""
    checksums = compute_directory_checksums(directory)
    out_path = directory / "checksums.json"
    out_path.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def verify_checksums(directory: Path) -> List[str]:
    """Verify `checksums.json` in `directory`; return list of error strings (empty if valid)."""
    checksum_path = directory / "checksums.json"
    if not checksum_path.is_file():
        return [f"Missing checksums.json in {directory}"]
    expected: Dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    for rel_path, expected_hash in expected.items():
        target = directory / rel_path
        if not target.is_file():
            errors.append(f"Missing file: {rel_path}")
            continue
        actual = sha256_file(target)
        if actual != expected_hash:
            errors.append(f"Hash mismatch for {rel_path}: expected {expected_hash}, got {actual}")
    return errors


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy (if present), and PyTorch/CUDA (if present) RNG states."""
    state: Dict[str, Any] = {"python": random.getstate()}
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch/CUDA RNG states captured by `capture_rng_state`."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        import numpy as np

        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        import torch

        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda_all" in state:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda_all"])
