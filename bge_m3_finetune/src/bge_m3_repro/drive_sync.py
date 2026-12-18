"""Non-interactive Rclone persistence helpers for Colab <-> Google Drive (`gdrive:`).

Always uses `rclone copy` (never `rclone sync` or remote delete), verifies artifact
integrity with `checksums.json` and `rclone check`, and never reads or logs credentials.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

from .checkpoint_utils import verify_checksums

DRIVE_PROJECT_ROOT = "gdrive:BGE-M3"
DEFAULT_RCLONE_CONF = "/root/.config/rclone/rclone.conf"


def _rclone_env() -> dict:
    env = os.environ.copy()
    if "RCLONE_CONFIG" not in env and Path(DEFAULT_RCLONE_CONF).is_file():
        env["RCLONE_CONFIG"] = DEFAULT_RCLONE_CONF
    return env


def ensure_rclone_available(remote_name: str = "gdrive:") -> None:
    """Verify `rclone` binary exists and the configured remote is listed."""
    if shutil.which("rclone") is None:
        raise RuntimeError("`rclone` binary not found in PATH.")
    res = subprocess.run(
        ["rclone", "listremotes"],
        capture_output=True,
        text=True,
        env=_rclone_env(),
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"`rclone listremotes` failed (code {res.returncode}): {res.stderr.strip()}")
    remotes = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if remote_name not in remotes:
        raise RuntimeError(f"Expected Rclone remote {remote_name!r}, found: {remotes}")


def remote_path(subdir: str, project_root: str = DRIVE_PROJECT_ROOT) -> str:
    """Build a project-scoped remote path under `gdrive:BGE-M3-Reproduction`."""
    cleaned = subdir.strip("/")
    return f"{project_root}/{cleaned}" if cleaned else project_root


def ensure_remote_dirs(
    subdirs: List[str],
    project_root: str = DRIVE_PROJECT_ROOT,
) -> None:
    """Create project subdirectories on Drive idempotently."""
    ensure_rclone_available()
    env = _rclone_env()
    for sub in subdirs:
        target = remote_path(sub, project_root=project_root)
        res = subprocess.run(["rclone", "mkdir", target], capture_output=True, text=True, env=env, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"`rclone mkdir {target}` failed: {res.stderr.strip()}")


def remote_has_files(subdir: str, project_root: str = DRIVE_PROJECT_ROOT) -> bool:
    """Return True if the remote directory exists and contains at least one entry."""
    ensure_rclone_available()
    target = remote_path(subdir, project_root=project_root)
    res = subprocess.run(
        ["rclone", "lsf", target, "--max-depth", "1"],
        capture_output=True,
        text=True,
        env=_rclone_env(),
        check=False,
    )
    if res.returncode != 0:
        return False
    return bool(res.stdout.strip())


def push_directory(
    local_dir: Path,
    remote_subdir: str,
    project_root: str = DRIVE_PROJECT_ROOT,
    verify_local_checksums: bool = True,
    verify_remote: bool = True,
    transfers: int = 4,
) -> str:
    """Copy a local directory to Drive via `rclone copy` and verify integrity."""
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")
    if verify_local_checksums and (local_dir / "checksums.json").is_file():
        errs = verify_checksums(local_dir)
        if errs:
            raise RuntimeError(f"Local checksum verification failed before push: {errs}")

    ensure_rclone_available()
    env = _rclone_env()
    dst = remote_path(remote_subdir, project_root=project_root)
    copy_res = subprocess.run(
        ["rclone", "copy", str(local_dir), dst, f"--transfers={transfers}"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if copy_res.returncode != 0:
        raise RuntimeError(f"`rclone copy` to {dst} failed: {copy_res.stderr.strip()}")

    if verify_remote:
        chk_res = subprocess.run(
            ["rclone", "check", str(local_dir), dst, "--one-way"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if chk_res.returncode != 0:
            raise RuntimeError(f"`rclone check` failed for {dst}: {chk_res.stderr.strip()}")

    return dst


def push_file(
    local_file: Path,
    remote_subdir: str,
    project_root: str = DRIVE_PROJECT_ROOT,
) -> str:
    """Copy a single file (e.g., log or summary JSON) to a Drive folder via `rclone copy`."""
    if not local_file.is_file():
        raise FileNotFoundError(f"Local file does not exist: {local_file}")
    ensure_rclone_available()
    env = _rclone_env()
    dst = remote_path(remote_subdir, project_root=project_root)
    res = subprocess.run(
        ["rclone", "copy", str(local_file), dst],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"`rclone copy` file to {dst} failed: {res.stderr.strip()}")
    return f"{dst}/{local_file.name}"


def pull_directory(
    remote_subdir: str,
    local_dir: Path,
    project_root: str = DRIVE_PROJECT_ROOT,
    verify_local_checksums: bool = True,
    transfers: int = 4,
) -> Path:
    """Restore a directory from Drive to local storage via `rclone copy` and verify checksums."""
    ensure_rclone_available()
    env = _rclone_env()
    local_dir.mkdir(parents=True, exist_ok=True)
    src = remote_path(remote_subdir, project_root=project_root)
    res = subprocess.run(
        ["rclone", "copy", src, str(local_dir), f"--transfers={transfers}"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"`rclone copy` from {src} failed: {res.stderr.strip()}")

    if verify_local_checksums and (local_dir / "checksums.json").is_file():
        errs = verify_checksums(local_dir)
        if errs:
            raise RuntimeError(f"Checksum verification failed after pull from {src}: {errs}")

    return local_dir
