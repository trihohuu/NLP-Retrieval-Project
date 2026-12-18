"""Unit tests for non-interactive Rclone persistence helpers."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bge_m3_repro.checkpoint_utils import write_checksums
from bge_m3_repro.drive_sync import (
    DRIVE_PROJECT_ROOT,
    ensure_rclone_available,
    pull_directory,
    push_directory,
    remote_path,
)


def _ok_proc(stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["rclone"], returncode=0, stdout=stdout, stderr="")


class TestDriveSync(unittest.TestCase):
    def test_remote_path_scoped_to_project(self) -> None:
        self.assertEqual(remote_path("checkpoints/shared"), f"{DRIVE_PROJECT_ROOT}/checkpoints/shared")
        self.assertEqual(remote_path(""), DRIVE_PROJECT_ROOT)

    @patch("bge_m3_repro.drive_sync.shutil.which", return_value="/usr/bin/rclone")
    @patch("bge_m3_repro.drive_sync.subprocess.run")
    def test_push_uses_rclone_copy_and_check(self, mock_run, _mock_which) -> None:
        mock_run.side_effect = [
            _ok_proc("gdrive:\n"),  # listremotes
            _ok_proc(""),          # rclone copy
            _ok_proc(""),          # rclone check
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "step_0030"
            ckpt.mkdir()
            (ckpt / "weights.bin").write_bytes(b"12345")
            write_checksums(ckpt)

            dst = push_directory(ckpt, "checkpoints/shared/step_0030")
            self.assertEqual(dst, f"{DRIVE_PROJECT_ROOT}/checkpoints/shared/step_0030")

        cmds = [call.args[0] for call in mock_run.call_args_list]
        self.assertEqual(cmds[0], ["rclone", "listremotes"])
        self.assertEqual(cmds[1][:2], ["rclone", "copy"])
        self.assertNotIn("sync", cmds[1])
        self.assertEqual(cmds[2][:2], ["rclone", "check"])
        self.assertIn("--one-way", cmds[2])

    @patch("bge_m3_repro.drive_sync.shutil.which", return_value="/usr/bin/rclone")
    @patch("bge_m3_repro.drive_sync.subprocess.run")
    def test_pull_verifies_checksums(self, mock_run, _mock_which) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst_dir = Path(tmp) / "restored"
            dst_dir.mkdir()
            (dst_dir / "state.json").write_text('{"step": 30}', encoding="utf-8")
            write_checksums(dst_dir)

            mock_run.side_effect = [_ok_proc("gdrive:\n"), _ok_proc("")]
            res = pull_directory("checkpoints/shared/step_0030", dst_dir)
            self.assertEqual(res, dst_dir)

            # Tamper file and ensure pull detects corruption
            (dst_dir / "state.json").write_text("tampered", encoding="utf-8")
            mock_run.side_effect = [_ok_proc("gdrive:\n"), _ok_proc("")]
            with self.assertRaises(RuntimeError):
                pull_directory("checkpoints/shared/step_0030", dst_dir)

    @patch("bge_m3_repro.drive_sync.shutil.which", return_value="/usr/bin/rclone")
    @patch("bge_m3_repro.drive_sync.subprocess.run", return_value=_ok_proc("other:\n"))
    def test_missing_gdrive_remote_raises(self, _mock_run, _mock_which) -> None:
        with self.assertRaises(RuntimeError):
            ensure_rclone_available()


if __name__ == "__main__":
    unittest.main()
