"""Regression tests for the GSQ-to-RCO layer quality comparison."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from compare_gsq_rco_layer import compare


def metric(relative_l2: float) -> dict:
    return {
        "elements": 100,
        "mse": relative_l2**2,
        "rmse": relative_l2,
        "relative_l2": relative_l2,
        "cosine_similarity": 0.99,
        "max_abs_error": relative_l2 * 2,
    }


class GsqRcoQualityTests(unittest.TestCase):
    def _reports(self, gsq_error: float = 0.25, hybrid_error: float = 0.20):
        quality = {
            "status": "PASS",
            "decoder_layer": 0,
            "seed_model": "GSQ",
            "candidate_model": "GSQ->RCO",
            "samples": 64,
            "rco_calibration_bitwidth": 4,
            "rco_candidate_bitwidths": [3, 4, 5, 8],
            "evaluation_protocol": "Layer-0 output reconstruction on C4 inputs.",
            "gsq_vs_fp32": metric(gsq_error),
            "gsq_rco_vs_gsq": metric(0.10),
            "gsq_rco_vs_fp32": metric(hybrid_error),
            "quality_interpretation": {
                "gsq_rco_closer_to_fp32": hybrid_error < gsq_error,
                "lower_relative_l2_is_better": True,
            },
        }
        gsq_audit = {
            "status": "PASS",
            "algorithm": "GSQ",
            "decoder_layer": 0,
            "run_id": "test-run",
            "report": "/tmp/gsq-audit.json",
        }
        rco_audit = {
            "status": "PASS",
            "decoder_layer": 0,
            "input_mode": "GSQ-seeded",
            "gsq_run_id": "test-run",
            "candidate_and_qparams_pairs_verified": 1536,
            "quality_comparison": quality,
            "database": "/tmp/rco-db",
            "report": "/tmp/rco-report.json",
        }
        return gsq_audit, rco_audit

    def test_reports_improvement_when_rco_is_closer_to_fp32(self):
        gsq_audit, rco_audit = self._reports()

        result = compare(gsq_audit, rco_audit)

        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["gsq_rco_closer_to_fp32"])
        self.assertAlmostEqual(result["relative_l2_improvement_percent"], 20.0)
        self.assertEqual(result["audit_status"]["rco_candidate_pairs"], 1536)

    def test_reports_regression_when_rco_is_farther_from_fp32(self):
        gsq_audit, rco_audit = self._reports(gsq_error=0.20, hybrid_error=0.25)

        result = compare(gsq_audit, rco_audit)

        self.assertFalse(result["gsq_rco_closer_to_fp32"])
        self.assertLess(result["relative_l2_improvement_percent"], 0)

    def test_rejects_rco_audit_without_seeded_quality_report(self):
        gsq_audit, rco_audit = self._reports()
        rco_audit["quality_comparison"] = None

        with self.assertRaisesRegex(RuntimeError, "no successful GSQ-to-RCO"):
            compare(gsq_audit, rco_audit)

    def test_rejects_non_finite_quality_metrics(self):
        gsq_audit, rco_audit = self._reports()
        rco_audit["quality_comparison"]["gsq_rco_vs_fp32"]["relative_l2"] = math.inf

        with self.assertRaisesRegex(RuntimeError, "Invalid quality metric"):
            compare(gsq_audit, rco_audit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
