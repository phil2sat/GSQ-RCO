"""Regression tests for fused Gemma 4 gate/up FastOBQ artifact output."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "integration") not in sys.path:
    sys.path.insert(0, str(ROOT / "integration"))

RCO_SRC = ROOT / "vendor" / "RCO" / "src"
if str(RCO_SRC) not in sys.path:
    sys.path.insert(0, str(RCO_SRC))

from quant.fast_obq import FastOBQ
from quant.qparams import dequantize_from_qparams, load_qparams
from quant.quant_utils import QLinear
from integration.rco_gemma4 import Gemma4Quantizer, Gemma4SingleExpert


class Gemma4GateUpPairTests(unittest.TestCase):
    def test_combined_gate_up_quantization_writes_separate_candidates(self):
        torch.manual_seed(20261207)
        expert = Gemma4SingleExpert(
            hidden_size=128,
            intermediate_size=64,
            act_fn=torch.nn.functional.silu,
        )
        with torch.no_grad():
            expert.gate_proj.weight.copy_(torch.randn_like(expert.gate_proj.weight) * 0.1)
            expert.up_proj.weight.copy_(torch.randn_like(expert.up_proj.weight) * 0.1)

        combined = torch.nn.Linear(128, 128, bias=False, device="meta")
        combined.weight = torch.nn.Parameter(
            torch.cat(
                (expert.gate_proj.weight.detach(), expert.up_proj.weight.detach()),
                dim=0,
            ),
            requires_grad=False,
        )
        handle = FastOBQ(
            combined,
            bitwidth_options=[3, 4, 5, 8],
            perchannel=True,
            group_size=64,
            sym=True,
            rel_damp=0.01,
            block_size=128,
            act_order=False,
        )
        handle.update(torch.randn(256, 128))

        quantizer = Gemma4Quantizer.__new__(Gemma4Quantizer)
        quantizer.device = torch.device("cpu")

        with tempfile.TemporaryDirectory(prefix="gsq-rco-gate-up-") as temp_dir:
            quantizer.save_dir = temp_dir
            prefix = "model.language_model.layers.0.experts.0."
            quantizer._quantize_gate_up_pair(
                handle,
                expert,
                prefix,
                [3, 4, 5, 8],
                calibration_bitwidth=4,
            )

            for projection in ("gate_proj", "up_proj"):
                layer_dir = Path(temp_dir) / f"{prefix}{projection}"
                self.assertIsInstance(getattr(expert, projection), QLinear)
                for bits in (3, 4, 5, 8):
                    candidate_path = layer_dir / f"{bits}.pth"
                    qparams_path = layer_dir / f"{bits}_qparams.pt"
                    self.assertTrue(candidate_path.is_file())
                    self.assertTrue(qparams_path.is_file())

                    candidate = torch.load(
                        candidate_path, map_location="cpu", weights_only=True
                    )
                    bundle = load_qparams(layer_dir, bits)
                    reconstructed = dequantize_from_qparams(bundle)
                    self.assertEqual(tuple(candidate.shape), (64, 128))
                    self.assertEqual(tuple(bundle["qweight"].shape), (64, 128))
                    self.assertEqual(tuple(bundle["scales"].shape), (64, 2))
                    self.assertEqual(bundle["group_size"], 64)
                    self.assertEqual(bundle["bits"], bits)
                    torch.testing.assert_close(candidate, reconstructed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
