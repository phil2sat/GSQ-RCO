"""Tests for the layer-at-a-time Gemma 4 Safetensors loader."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from integration.rco_streaming import Gemma4SafetensorsStream


class TinyStreamModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(11, 4, device="meta")
        self.model.language_model.layers = nn.ModuleList(
            [
                nn.Linear(4, 4, bias=True, device="meta"),
                nn.Linear(4, 4, bias=True, device="meta"),
            ]
        )


class Gemma4SafetensorsStreamTests(unittest.TestCase):
    def test_only_requested_module_is_materialized_and_released(self):
        torch.manual_seed(20261207)
        embed_weight = torch.randn(11, 4)
        layer0_weight = torch.randn(4, 4)
        layer0_bias = torch.randn(4)
        layer1_weight = torch.randn(4, 4)
        layer1_bias = torch.randn(4)

        with tempfile.TemporaryDirectory(prefix="gsq-rco-stream-") as temp_dir:
            model_dir = Path(temp_dir)
            shard_name = "model-00001-of-00001.safetensors"
            weights = {
                "model.language_model.embed_tokens.weight": embed_weight,
                "model.language_model.layers.0.weight": layer0_weight,
                "model.language_model.layers.0.bias": layer0_bias,
                "model.language_model.layers.1.weight": layer1_weight,
                "model.language_model.layers.1.bias": layer1_bias,
            }
            save_file(weights, str(model_dir / shard_name))
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 0},
                        "weight_map": {name: shard_name for name in weights},
                    }
                ),
                encoding="utf-8",
            )

            model = TinyStreamModel()
            stream = Gemma4SafetensorsStream(model, model_dir, torch.float32)

            stream.load_module("model.language_model.embed_tokens", "cpu")
            torch.testing.assert_close(
                model.model.language_model.embed_tokens.weight, embed_weight
            )
            self.assertTrue(model.model.language_model.layers[0].weight.is_meta)
            self.assertTrue(model.model.language_model.layers[1].weight.is_meta)

            stream.release_module("model.language_model.embed_tokens")
            self.assertTrue(model.model.language_model.embed_tokens.weight.is_meta)

            stream.load_decoder_layer(0, "cpu")
            torch.testing.assert_close(
                model.model.language_model.layers[0].weight, layer0_weight
            )
            torch.testing.assert_close(
                model.model.language_model.layers[0].bias, layer0_bias
            )
            self.assertTrue(model.model.language_model.layers[1].weight.is_meta)

            stream.release_module("model.language_model.layers.0")
            self.assertTrue(model.model.language_model.layers[0].weight.is_meta)
            self.assertTrue(model.model.language_model.layers[1].weight.is_meta)


if __name__ == "__main__":
    unittest.main(verbosity=2)
