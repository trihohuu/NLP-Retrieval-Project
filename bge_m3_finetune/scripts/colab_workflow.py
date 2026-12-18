"""Non-interactive Colab ADC + Rclone orchestration helper (runs from local workspace)."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = "gdrive:BGE-M3"
REMOTE_WORK_DIR = "/content/bge-m3-repro"


def _run(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def _colab_cmd(*args: str) -> List[str]:
    return ["colab", "--auth=adc", *args]


def _get_rclone_conf_path() -> Path:
    res = subprocess.run(
        ["rclone", "config", "file"],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in res.stdout.splitlines():
        candidate = Path(line.strip())
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate existing rclone.conf via `rclone config file`")


def _active_session_names() -> set[str]:
    res = subprocess.run(
        _colab_cmd("sessions"),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return set()
    names = set()
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if parts and not parts[0].startswith("[") and parts[0] not in {"NAME", "Current", "No"}:
            names.add(parts[0])
    return names


def create_code_bundle(bundle_path: Path) -> Path:
    """Package src/, tests/, scripts/, pyproject.toml, and requirements-colab.txt into a tarball."""
    include_items = ["pyproject.toml", "requirements-colab.txt", "src", "tests", "scripts"]
    with tarfile.open(bundle_path, "w:gz") as tar:
        for rel in include_items:
            target = REPO_ROOT / rel
            if target.exists():
                tar.add(target, arcname=rel, filter=_exclude_pycache)
    return bundle_path


def _exclude_pycache(tarinfo: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
    if "__pycache__" in tarinfo.name or tarinfo.name.endswith(".pyc"):
        return None
    return tarinfo


def colab_exec_py(session: str, code: str, timeout: int = 300) -> None:
    """Execute inline Python code on a Colab session via temporary script file."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        _run(_colab_cmd("exec", "-s", session, "--timeout", str(timeout), "-f", str(tmp_path)))
    finally:
        tmp_path.unlink(missing_ok=True)


def setup_session(
    session: str,
    gpu: Optional[str] = None,
    install_deps: bool = False,
) -> None:
    """Reuse or create Colab session, upload code + rclone.conf securely, verify Drive."""
    # Ensure project Drive folders exist locally first
    for sub in ("datasets", "checkpoints", "logs", "results", "smoke_test"):
        _run(["rclone", "mkdir", f"{DRIVE_ROOT}/{sub}"])

    active = _active_session_names()
    if session not in active:
        new_cmd = _colab_cmd("new", "-s", session)
        if gpu:
            new_cmd.extend(["--gpu", gpu])
        _run(new_cmd)

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / "bge_m3_bundle.tar.gz"
        create_code_bundle(bundle_path)
        _run(_colab_cmd("upload", "-s", session, str(bundle_path), "/tmp/bge_m3_bundle.tar.gz"))

    rclone_conf = _get_rclone_conf_path()
    _run(_colab_cmd("upload", "-s", session, str(rclone_conf), "/tmp/.rclone.conf"))

    bootstrap_py = f"""
import os
import shutil
import subprocess
from pathlib import Path

work = Path("{REMOTE_WORK_DIR}")
work.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", "/tmp/bge_m3_bundle.tar.gz", "-C", str(work)], check=True)
Path("/tmp/bge_m3_bundle.tar.gz").unlink(missing_ok=True)

rclone_dir = Path("/root/.config/rclone")
rclone_dir.mkdir(parents=True, exist_ok=True)
os.chmod(rclone_dir, 0o700)
dest_conf = rclone_dir / "rclone.conf"
shutil.move("/tmp/.rclone.conf", dest_conf)
os.chmod(dest_conf, 0o600)

if shutil.which("rclone") is None:
    subprocess.run(
        ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq rclone"],
        check=True,
    )

res = subprocess.run(["rclone", "lsd", "{DRIVE_ROOT}"], capture_output=True, text=True, check=True)
print("Remote Drive folders OK:")
print(res.stdout.strip())
"""
    colab_exec_py(session, bootstrap_py, timeout=300)

    if install_deps:
        install_py = f"""
import subprocess, sys
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "{REMOTE_WORK_DIR}"], check=True)
print("Dependencies installed successfully.")
"""
        colab_exec_py(session, install_py, timeout=0)


def run_cpu_smoke(session: str, run_torch_tests: bool = False) -> None:
    """Run unit tests + non-interactive Drive round-trip smoke test on Colab CPU."""
    smoke_py = f"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.chdir("{REMOTE_WORK_DIR}")
env = os.environ.copy()
env["PYTHONPATH"] = "{REMOTE_WORK_DIR}/src"

# 0. Log runtime package versions
for mod_name in ("torch", "transformers", "datasets", "huggingface_hub", "FlagEmbedding"):
    try:
        mod = __import__(mod_name)
        print(f"pkg {{mod_name}}: {{getattr(mod, '__version__', 'installed')}}")
    except Exception as exc:
        print(f"pkg {{mod_name}}: MISSING ({{type(exc).__name__}})")

# 1. Run unit test suite (including torch/FlagEmbedding if installed)
res = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    env=env,
    capture_output=True,
    text=True,
    check=False,
)
print(res.stdout)
if res.stderr:
    print(res.stderr)
if res.returncode != 0:
    raise RuntimeError(f"unittest failed with code {{res.returncode}}")

# 2. Verify non-interactive Colab-to-Drive push & pull with checksums
sys.path.insert(0, "{REMOTE_WORK_DIR}/src")
from bge_m3_repro.checkpoint_utils import verify_checksums, write_checksums
from bge_m3_repro.drive_sync import pull_directory, push_directory

with tempfile.TemporaryDirectory() as tmp:
    src_dir = Path(tmp) / "smoke_artifact"
    src_dir.mkdir()
    (src_dir / "smoke.json").write_text(
        json.dumps({{"status": "ok", "runtime": "colab-cpu"}}),
        encoding="utf-8",
    )
    write_checksums(src_dir)
    dst = push_directory(src_dir, "smoke_test/cpu_smoke")
    print("Pushed smoke artifact to:", dst)

    restore_dir = Path(tmp) / "restored_artifact"
    pull_directory("smoke_test/cpu_smoke", restore_dir, verify_local_checksums=True)
    errs = verify_checksums(restore_dir)
    assert not errs, f"Checksum errors: {{errs}}"
    restored = json.loads((restore_dir / "smoke.json").read_text(encoding="utf-8"))
    assert restored["status"] == "ok"
    print("Restored & verified smoke artifact:", restored)
"""
    colab_exec_py(session, smoke_py, timeout=300)


def stop_session(session: str) -> None:
    """Remove remote rclone.conf from VM and release Colab session gracefully."""
    cleanup_py = """
from pathlib import Path
Path("/root/.config/rclone/rclone.conf").unlink(missing_ok=True)
print("Cleaned remote rclone.conf")
"""
    try:
        colab_exec_py(session, cleanup_py, timeout=30)
    except Exception:
        pass
    res = _run(_colab_cmd("stop", "-s", session), check=False)
    if res.returncode != 0:
        # Refresh session state; Colab backend may have already pruned the assignment (404)
        _run(_colab_cmd("sessions"), check=False)
        if session in _active_session_names():
            raise RuntimeError(f"Failed to stop active Colab session {session!r}")


def run_l4_pilot(session: str) -> None:
    """Provision L4, install deps, run pilot end-to-end, log CU usage, and release L4."""
    _run(_colab_cmd("usage"), check=False)
    try:
        setup_session(session, gpu="L4", install_deps=True)
        _run(_colab_cmd("usage"), check=False)
        runner_code = f"""
import runpy
runpy.run_path("{REMOTE_WORK_DIR}/scripts/remote_l4_pilot.py", run_name="__main__")
"""
        colab_exec_py(session, runner_code, timeout=0)
    finally:
        _run(_colab_cmd("usage"), check=False)
        stop_session(session)
        _run(_colab_cmd("usage"), check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage non-interactive Colab ADC + Rclone workflow")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("setup", help="Create/reuse Colab session and configure code + Rclone")
    sp.add_argument("-s", "--session", required=True)
    sp.add_argument("--gpu", default=None)
    sp.add_argument("--install-deps", action="store_true")

    sm = sub.add_parser("smoke", help="Run CPU unit tests and Colab<->Drive Rclone round-trip")
    sm.add_argument("-s", "--session", required=True)

    pl = sub.add_parser("pilot-l4", help="Run end-to-end L4 pilot in a single lifecycle and stop VM")
    pl.add_argument("-s", "--session", default="bge-m3-l4-pilot")

    st = sub.add_parser("stop", help="Clean credentials from VM and release Colab session")
    st.add_argument("-s", "--session", required=True)

    args = parser.parse_args()
    if args.cmd == "setup":
        setup_session(args.session, gpu=args.gpu, install_deps=args.install_deps)
    elif args.cmd == "smoke":
        run_cpu_smoke(args.session)
    elif args.cmd == "pilot-l4":
        run_l4_pilot(args.session)
    elif args.cmd == "stop":
        stop_session(args.session)


if __name__ == "__main__":
    main()
