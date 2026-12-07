"""Regression tests for resumable Gemma 4 RCO expert quantization."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RCO_SRC = ROOT / "vendor" / "RCO" / "src"
if str(RCO_SRC) not in sys.path:
    sys.path.insert(0, str(RCO_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.rco_gemma4 import Gemma4Quantizer, Gemma4SingleExpert
from quant.quant_utils import QLinear


class RcoResumeTests(unittest.TestCase):
    bitwidths = (3, 4, 5, 8)

    def _quantizer(self, save_dir: str) -> Gemma4Quantizer:
        quantizer = Gemma4Quantizer.__new__(Gemma4Quantizer)
        quantizer.save_dir = save_dir
        quantizer.block_modules = "model.language_model.layers"
        quantizer.obq_kwargs = {
            "group_size": 4,
            "sym": True,
            "perchannel": True,
            "act_order": False,
        }
        quantizer.device = torch.device("cpu")
        quantizer.verbose = False
        quantizer._calibration_bitwidth = 4
        quantizer._rtn_fallback_records = []
        return quantizer

    def _write_complete_expert(self, save_dir: str, expert_id: int = 0) -> None:
        expert = Gemma4SingleExpert(
            hidden_size=8,
            intermediate_size=4,
            act_fn=torch.nn.functional.silu,
        )
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(expert, projection)
            shape = tuple(layer.weight.shape)
            layer_dir = (
                Path(save_dir)
                / f"model.language_model.layers.0.experts.{expert_id}.{projection}"
            )
            layer_dir.mkdir(parents=True, exist_ok=True)
            group_count = (shape[1] + 3) // 4
            for bits in self.bitwidths:
                torch.save(
                    torch.zeros(shape, dtype=torch.float32),
                    layer_dir / f"{bits}.pth",
                )
                torch.save(
                    {
                        "qweight": torch.ones(shape, dtype=torch.uint8),
                        "scales": torch.ones((shape[0], group_count), dtype=torch.float32),
                        "zeros": torch.zeros((shape[0], group_count), dtype=torch.float32),
                        "perm": None,
                        "bits": bits,
                        "group_size": 4,
                        "sym": True,
                        "perchannel": True,
                        "act_order": False,
                        "shape": shape,
                        "dtype": "float32",
                        "schema": 1,
                    },
                    layer_dir / f"{bits}_qparams.pt",
                )

    def test_complete_expert_is_restored_from_qparams(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gsq-rco-resume-") as temp_dir:
            self._write_complete_expert(temp_dir)
            quantizer = self._quantizer(temp_dir)
            expert = Gemma4SingleExpert(
                hidden_size=8,
                intermediate_size=4,
                act_fn=torch.nn.functional.silu,
            )
            block = nn.Module()
            block.experts = nn.ModuleList([expert])

            completed = quantizer._prepare_resumed_experts(
                block,
                block_id=0,
                bitwidth_options=list(self.bitwidths),
                calibration_bitwidth=4,
                device=torch.device("cpu"),
            )

            self.assertEqual(completed, {0})
            self.assertIsInstance(expert.gate_proj, QLinear)
            self.assertIsInstance(expert.up_proj, QLinear)
            self.assertIsInstance(expert.down_proj, QLinear)

    def test_partial_expert_is_cleaned_and_recomputed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gsq-rco-resume-") as temp_dir:
            quantizer = self._quantizer(temp_dir)
            expert = Gemma4SingleExpert(
                hidden_size=8,
                intermediate_size=4,
                act_fn=torch.nn.functional.silu,
            )
            block = nn.Module()
            block.experts = nn.ModuleList([expert])
            partial_dir = (
                Path(temp_dir)
                / "model.language_model.layers.0.experts.0.gate_proj"
            )
            partial_dir.mkdir(parents=True)
            torch.save(torch.zeros((4, 8)), partial_dir / "3.pth")

            completed = quantizer._prepare_resumed_experts(
                block,
                block_id=0,
                bitwidth_options=list(self.bitwidths),
                calibration_bitwidth=4,
                device=torch.device("cpu"),
            )

            self.assertEqual(completed, set())
            self.assertFalse((partial_dir / "3.pth").exists())
            self.assertIsInstance(expert.gate_proj, nn.Linear)

    def test_atomic_torch_save_produces_a_loadable_artifact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gsq-rco-resume-") as temp_dir:
            target = Path(temp_dir) / "candidate.pth"
            expected = torch.arange(64, dtype=torch.float32).reshape(8, 8)

            Gemma4Quantizer._atomic_torch_save(expected, target)

            actual = torch.load(target, map_location="cpu", weights_only=True)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(list(Path(temp_dir).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
