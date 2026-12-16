#!/usr/bin/env python3
"""Unit tests for tools/ese_dwq_calibrate.py."""

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import ese_dwq_calibrate as dwq


class TestDwqCalibrate(unittest.TestCase):
    def test_zero_block(self) -> None:
        sc, qs, res = dwq.calibrate_block_dwq([0.0] * 32, bits=4)
        self.assertEqual(sc, 0.0)
        self.assertEqual(qs, [0] * 32)
        self.assertEqual(res.wmse_after, 0.0)

    def test_outlier_activation_weighted_gain(self) -> None:
        # 31 normal weights with high activation energy + 1 low-importance outlier
        weights = [0.22 if (i % 2 == 0) else -0.18 for i in range(32)]
        importance = [5.0] * 32
        weights[0] = 2.10
        importance[0] = 0.01

        sc, qs, res = dwq.calibrate_block_dwq(weights, importance=importance, bits=4, iters=6)
        self.assertGreater(sc, 0.0)
        self.assertEqual(len(qs), 32)
        self.assertLess(res.wmse_after, res.wmse_before * 0.5)
        self.assertLess(res.new_scale, res.old_scale)

    def test_tensor_block_calibration_summary(self) -> None:
        weights = []
        importance = []
        for b in range(8):
            for i in range(32):
                w = 0.15 * ((i % 7) - 3)
                imp = 2.0
                if i == 0:
                    w = 2.5
                    imp = 0.02
                weights.append(w)
                importance.append(imp)
        scales, qblocks, summary = dwq.calibrate_tensor_blocks(
            weights, block_size=32, importance=importance, bits=4, iters=4
        )
        self.assertEqual(len(scales), 8)
        self.assertEqual(len(qblocks), 8)
        self.assertEqual(summary["n_blocks"], 8)
        self.assertGreater(summary["wmse_reduction_pct"], 25.0)
        self.assertLess(summary["mean_wmse_after"], summary["mean_wmse_before"])

    def test_cli_self_test_exits_zero(self) -> None:
        rc = dwq.main(["--self-test", "--bits", "4", "--block-size", "32"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
