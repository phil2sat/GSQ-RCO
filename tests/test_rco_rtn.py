"""GPU-backed tests for the RCO zero-token RTN fallback and report."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RCO_SRC = ROOT / "vendor" / "RCO" / "src"
if str(RCO_SRC) not in sys.path:
    sys.path.insert(0, str(RCO_SRC))

from quant.fast_obq import FastOBQ
from quant.qparams import dequantize_from_qparams, load_qparams
from quant.gemma4_support import Gemma4Quantizer
from quant.rco_rtn import ZeroTokenRTNHandle


class ZeroTokenRTNIntegrationTests(unittest.TestCase):
    bitwidths = (3, 4, 5, 8)
    group_size = 64
    module_name = "model.language_model.layers.0.experts.0.gate_proj"

    def _model_with_projection(self, layer: nn.Module) -> nn.Module:
        model = nn.Module()
        model.config = SimpleNamespace(_name_or_path="synthetic-zero-token-rtn-test")
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList()
        block = nn.Module()
        block.experts = nn.ModuleList()
        expert = nn.Module()
        expert.gate_proj = layer
        block.experts.append(expert)
        model.model.language_model.layers.append(block)
        return model

    def test_zero_token_expert_writes_candidates_qparams_and_report(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(20261207)
        print(f"[RCO RTN TEST] device={device}")

        layer = nn.Linear(128, 32, bias=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            layer.weight.copy_(torch.randn_like(layer.weight) * 0.2)
            layer.bias.copy_(torch.randn_like(layer.bias) * 0.05)

        fastobq = FastOBQ(
            layer,
            bitwidth_options=list(self.bitwidths),
            perchannel=True,
            group_size=self.group_size,
            sym=True,
            act_order=False,
        )
        self.assertIsNone(fastobq.H)
        self.assertEqual(fastobq.num_samples, 0)

        quantizer = Gemma4Quantizer.__new__(Gemma4Quantizer)
        quantizer.model = self._model_with_projection(layer)
        quantizer.verbose = False
        quantizer._rtn_fallback_records = []
        quantizer._rtn_started_at = datetime.now(timezone.utc)
        quantizer._rtn_started_clock = time.perf_counter()
        quantizer._rtn_replay_records = []
        quantizer._rtn_max_layers = 1

        with tempfile.TemporaryDirectory(prefix="gsqrco-rtn-test-") as temp_dir:
            quantizer.save_dir = temp_dir
            quantizer._quantize_expert_handles_with_rtn(
                {self.module_name: fastobq},
                list(self.bitwidths),
                calibration_bitwidth=4,
                block_id=0,
                expert_id=0,
            )

            self.assertEqual(len(quantizer._rtn_fallback_records), 1)
            record = quantizer._rtn_fallback_records[0]
            self.assertEqual(record["method"], "RTN")
            self.assertEqual(record["calibration_tokens"], 0)
            self.assertEqual(record["weight_shape"], [32, 128])
            self.assertEqual(record["group_size"], self.group_size)

            layer_dir = Path(temp_dir) / self.module_name
            for bits in self.bitwidths:
                candidate_path = layer_dir / f"{bits}.pth"
                qparams_path = layer_dir / f"{bits}_qparams.pt"
                self.assertTrue(candidate_path.is_file(), str(candidate_path))
                self.assertTrue(qparams_path.is_file(), str(qparams_path))

                candidate = torch.load(
                    candidate_path, map_location="cpu", weights_only=True
                )
                qparams = load_qparams(layer_dir, bits)
                reconstructed = dequantize_from_qparams(qparams)

                self.assertEqual(tuple(candidate.shape), (32, 128))
                self.assertEqual(tuple(qparams["qweight"].shape), (32, 128))
                self.assertEqual(tuple(qparams["scales"].shape), (32, 2))
                self.assertEqual(qparams["group_size"], self.group_size)
                self.assertEqual(qparams["bits"], bits)
                self.assertTrue(torch.isfinite(candidate).all())
                self.assertLessEqual(
                    int(qparams["qweight"].max().item()), (1 << bits) - 1
                )
                torch.testing.assert_close(candidate, reconstructed)

            report_path = Path(temp_dir) / "reports" / "rtn-fallback-report.json"
            previous_report_path = os.environ.get("RCO_RTN_REPORT_PATH")
            os.environ["RCO_RTN_REPORT_PATH"] = str(report_path)
            try:
                quantizer._write_rtn_fallback_report(
                    list(self.bitwidths), calibration_bitwidth=4
                )
            finally:
                if previous_report_path is None:
                    os.environ.pop("RCO_RTN_REPORT_PATH", None)
                else:
                    os.environ["RCO_RTN_REPORT_PATH"] = previous_report_path

            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["method"], "RTN")
            self.assertEqual(report["summary"]["fallback_modules"], 1)
            self.assertEqual(report["summary"]["fallback_experts"], 1)
            self.assertEqual(report["summary"]["zero_token_modules"], 1)
            self.assertEqual(report["run_scope"]["decoder_layer_limit"], 1)
            self.assertEqual(report["run_scope"]["decoder_layers_replayed"], [])
            self.assertEqual(report["replay_validation"], [])
            self.assertEqual(report["fallbacks"][0]["bitwidths"], list(self.bitwidths))
            self.assertEqual(report["fallbacks"][0]["calibration_tokens"], 0)

    def test_fallback_rejects_handles_with_calibration_samples(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        layer = nn.Linear(128, 16, device=device, dtype=torch.float32)
        handle = FastOBQ(
            layer,
            bitwidth_options=list(self.bitwidths),
            perchannel=True,
            group_size=self.group_size,
            sym=True,
        )
        handle.update(torch.randn(2, 128, device=device))
        with self.assertRaisesRegex(ValueError, "zero calibration samples"):
            ZeroTokenRTNHandle(handle)

    def test_fallback_rejects_activation_order_without_calibration(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        layer = nn.Linear(128, 16, device=device, dtype=torch.float32)
        handle = FastOBQ(
            layer,
            bitwidth_options=list(self.bitwidths),
            perchannel=True,
            group_size=self.group_size,
            sym=True,
            act_order=True,
        )
        with self.assertRaisesRegex(ValueError, "activation ordering"):
            ZeroTokenRTNHandle(handle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
