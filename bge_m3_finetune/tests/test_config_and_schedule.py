"""Unit tests for config, budget-aware tier selection, LR schedule, and checksums."""

import tempfile
import unittest
from pathlib import Path

from bge_m3_repro.checkpoint_utils import (
    linear_warmup_decay_multiplier,
    verify_checksums,
    write_checksums,
)
from bge_m3_repro.config import compute_split_update, estimate_total_hours, select_scale_tier


class TestConfigAndSchedule(unittest.TestCase):
    def test_split_update_matches_train_plan(self) -> None:
        self.assertEqual(compute_split_update(300, 0.1), 30)
        self.assertEqual(compute_split_update(150, 0.1), 15)
        self.assertEqual(compute_split_update(75, 0.1), 8)

    def test_estimate_total_hours_and_tier_selection(self) -> None:
        # Target tier: U=300, W=30 => 570 executed updates. At 78s/update + 1h IO:
        # 1.2 * 570 * 78 / 3600 + 1.0 = 15.82h <= 16.0h
        hrs = estimate_total_hours(300, 30, worst_sec_per_update=78.0, io_overhead_hours=1.0)
        self.assertLessEqual(hrs, 16.0)

        clean = {"hi": 1600, "ko": 2000, "fr": 1600}
        tier_target = select_scale_tier(clean, cu_per_hour=5.0, worst_sec_per_update=78.0)
        self.assertIsNotNone(tier_target)
        self.assertEqual(tier_target.name, "target")

        # When r=8 -> H = 80/8 = 10h: target (15.82h) fails, compact (285 * 78 * 1.2 / 3600 + 1 = 8.41h) fits!
        tier_compact = select_scale_tier(clean, cu_per_hour=8.0, worst_sec_per_update=78.0)
        self.assertIsNotNone(tier_compact)
        self.assertEqual(tier_compact.name, "compact")

        # Insufficient clean data limits to minimal
        tier_data_limited = select_scale_tier(
            {"hi": 500, "ko": 2000, "fr": 1600}, cu_per_hour=5.0, worst_sec_per_update=30.0
        )
        self.assertIsNotNone(tier_data_limited)
        self.assertEqual(tier_data_limited.name, "minimal")

        # Too slow even for minimal -> None
        tier_none = select_scale_tier(clean, cu_per_hour=5.0, worst_sec_per_update=400.0)
        self.assertIsNone(tier_none)

    def test_linear_warmup_decay_multiplier(self) -> None:
        self.assertAlmostEqual(linear_warmup_decay_multiplier(0, 30, 300), 0.0)
        self.assertAlmostEqual(linear_warmup_decay_multiplier(15, 30, 300), 0.5)
        self.assertAlmostEqual(linear_warmup_decay_multiplier(30, 30, 300), 1.0)
        # Halfway through decay (30 -> 300): step 165 => 135/270 = 0.5
        self.assertAlmostEqual(linear_warmup_decay_multiplier(165, 30, 300), 0.5)
        self.assertAlmostEqual(linear_warmup_decay_multiplier(300, 30, 300), 0.0)

    def test_checksums_detect_modification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "weights.bin").write_bytes(b"hello-world")
            (d / "meta.json").write_text('{"step": 30}', encoding="utf-8")
            write_checksums(d)
            self.assertEqual(verify_checksums(d), [])

            (d / "weights.bin").write_bytes(b"corrupted!")
            errs = verify_checksums(d)
            self.assertEqual(len(errs), 1)
            self.assertIn("weights.bin", errs[0])

    def test_resilient_copy_and_local_pruning(self) -> None:
        from unittest.mock import patch
        from bge_m3_repro.train_m3 import _copy_dir_resilient, _prune_old_local_checkpoints

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s50 = root / "phase" / "step_0050"
            s75 = root / "phase" / "step_0075"
            (s50 / "encoder").mkdir(parents=True)
            (s75 / "encoder").mkdir(parents=True)
            (s50 / "encoder" / "cfg.json").write_text("{}", encoding="utf-8")
            (s75 / "encoder" / "cfg.json").write_text("{}", encoding="utf-8")
            write_checksums(s75)

            dst = root / "drive" / "step_0075"
            calls = {"n": 0}
            real_copyfile = __import__("shutil").copyfile

            def flaky_copyfile(src, d):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError(5, "Input/output error")
                return real_copyfile(src, d)

            with patch("bge_m3_repro.train_m3.shutil.copyfile", side_effect=flaky_copyfile), patch(
                "bge_m3_repro.train_m3.time.sleep"
            ):
                _copy_dir_resilient(s75, dst, retries=3)

            self.assertEqual(verify_checksums(dst), [])
            _prune_old_local_checkpoints(root / "phase", keep_ckpt_name="step_0075")
            self.assertFalse(s50.exists())
            self.assertTrue(s75.exists())


if __name__ == "__main__":
    unittest.main()
