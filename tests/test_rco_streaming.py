"""Tests for the layer-at-a-time Gemma 4 Safetensors loader."""

from __future__ import annotations

import json
import tempfile
import unittest
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "integration") not in sys.path:
    sys.path.insert(0, str(ROOT / "integration"))

from integration.rco_streaming import Gemma4SafetensorsStream
from run_rco import patch_rco_quantizer_source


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


class Gemma4QuantizerPatchTests(unittest.TestCase):
    def test_patch_uses_streaming_loader_and_is_idempotent(self):
        upstream = """\
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=args.dtype,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
        attn_implementation=args.attn_implementation,
    )
    print(model)
    if not args.cpu_offload_modules:
        model = model.to(device)
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=False)
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings
    calibration_data = get_data(
        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True
    )
    # Take slice (if running on multiple workers)
    if dist_utils.is_dist_available_and_initialized():
        num_seq_per_rank = len(calibration_data) // world_size
        calibration_data = calibration_data[rank * num_seq_per_rank : (rank + 1) * num_seq_per_rank]
    calibration_data = [([], {"input_ids": input_ids}) for input_ids in calibration_data]
    dist.barrier()
    # Quantizer
    if args.calibration_bitwidth not in args.bitwidth_options:
        raise ValueError(f"Calibration bitwidth {args.calibration_bitwidth} is not in bitwidth_options.")
    args.bitwidth_options = [bits for bits in args.bitwidth_options if bits != args.calibration_bitwidth] + [
        args.calibration_bitwidth
    ]
    args.save_dir = os.path.join(
        args.save_dir, args.model_name_or_path.split("/")[-1], f"{args.calibration_bitwidth}bit"
    )
    quantizer = Quantizer(
        model,
        calibration_data,
        quantizable_modules=args.quantizable_modules,
        pre_block_modules=args.pre_block_modules,
        block_modules=args.block_modules,
        obq_kwargs=dict(
            rel_damp=args.rel_damp,
            block_size=args.block_size,
            perchannel=args.perchannel,
            group_size=args.group_size,
            sym=args.sym,
            act_order=args.act_order,
        ),
        save_dir=args.save_dir,
        device=device,
        cpu_offload_modules=args.cpu_offload_modules,
        cpu_offload_activations=args.cpu_offload_activations,
        verbose=args.verbose,
    )
    # Prepare save dir
    if dist_utils.is_main():
        os.makedirs(args.save_dir, exist_ok=True)
"""

        patched = patch_rco_quantizer_source(upstream)
        self.assertIn("load_gemma4_streamed_model", patched)
        self.assertIn("attn_implementation=args.attn_implementation", patched)
        self.assertIn("text_config.max_position_embeddings", patched)
        self.assertIn('print("[RCO STREAM]', patched)
        self.assertIn('log_rco_timing("tokenizer_load"', patched)
        self.assertIn('log_rco_timing("calibration_data_load"', patched)
        self.assertIn('log_rco_timing("calibration_data_prepare"', patched)
        self.assertIn('log_rco_timing("quantizer_init"', patched)
        self.assertNotIn("AutoModelForCausalLM.from_pretrained", patched)
        self.assertEqual(patch_rco_quantizer_source(patched), patched)


if __name__ == "__main__":
    unittest.main(verbosity=2)
