"""Unit tests for M3 Unified Fine-tuning + SKD reference loss and step gating."""

import math
import unittest

from bge_m3_repro.losses import SKDStepTracker, compute_m3_loss_reference


class TestLossesReference(unittest.TestCase):
    def test_unified_loss_without_and_with_skd(self) -> None:
        dense = [[2.0, 0.5, -1.0]]
        sparse = [[1.0, 0.0, -0.5]]
        colbert = [[1.5, 0.2, 0.0]]
        targets = [0]

        res_a = compute_m3_loss_reference(dense, sparse, colbert, targets, use_self_distill=False)
        res_b = compute_m3_loss_reference(dense, sparse, colbert, targets, use_self_distill=True)

        # Manual check for ensemble E = D + 0.3*S + M
        e = [2.0 + 0.3 * 1.0 + 1.5, 0.5 + 0.0 + 0.2, -1.0 + 0.3 * (-0.5) + 0.0]

        def ce(row):
            m = max(row)
            return -(row[0] - (m + math.log(sum(math.exp(x - m) for x in row))))

        l0_expected = (ce(dense[0]) + 0.1 * ce(sparse[0]) + ce(colbert[0]) + ce(e)) / 4.0
        self.assertAlmostEqual(res_a["loss"], l0_expected, places=10)
        self.assertAlmostEqual(res_a["l1"], 0.0, places=10)
        self.assertAlmostEqual(res_b["l0"], l0_expected, places=10)
        self.assertGreater(res_b["l1"], 0.0)
        self.assertAlmostEqual(res_b["loss"], (res_b["l0"] + res_b["l1"]) / 2.0, places=10)

    def test_skd_branch_step_counting(self) -> None:
        # Shared warmup: W=30 updates * 8 grad_accum = 240 forwards, SKD off
        shared = SKDStepTracker(forward_step=0, self_distill_start_step=0, use_self_distill=False)
        for _ in range(240):
            shared.step_forward()
        self.assertEqual(shared.skd_active_forwards, 0)
        self.assertEqual(shared.forward_step, 240)

        # Branch A continues 270 updates * 8 = 2160 forwards with SKD off
        branch_a = SKDStepTracker(
            forward_step=shared.forward_step,
            self_distill_start_step=0,
            use_self_distill=False,
        )
        for _ in range(2160):
            branch_a.step_forward()
        self.assertEqual(branch_a.skd_active_forwards, 0)

        # Branch B resumes at W with use_self_distill=True, self_distill_start_step=-1
        branch_b = SKDStepTracker(
            forward_step=shared.forward_step,
            self_distill_start_step=-1,
            use_self_distill=True,
        )
        for _ in range(2160):
            active = branch_b.step_forward()
            self.assertTrue(active)
        self.assertEqual(branch_b.skd_active_forwards, 2160)


if __name__ == "__main__":
    unittest.main()
