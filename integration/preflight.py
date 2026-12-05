#!/usr/bin/env python3
"""Validate the local Gemma 4 A4B checkpoint and the GSQ/RCO runtime."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path


EXPECTED = {
    "num_hidden_layers": 30,
    "num_experts": 128,
    "hidden_size": 2816,
    "moe_intermediate_size": 704,
}
EXPECTED_TENSORS = {
    "model.language_model.layers.0.experts.gate_up_proj": (128, 1408, 2816),
    "model.language_model.layers.0.experts.down_proj": (128, 2816, 704),
    "model.language_model.layers.0.router.proj.weight": (128, 2816),
    "model.language_model.layers.0.router.scale": (2816,),
    "model.language_model.layers.0.router.per_expert_scale": (128,),
}
REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "safetensors",
    "datasets",
)


def fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/models/gemma-4-26B-A4B-it-SOMPOA-heresy"),
    )
    parser.add_argument("--mode", choices=("gsq", "rco", "all"), default="all")
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()

    model_dir = args.model.expanduser().resolve()
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        fail(f"Missing local model config: {config_path}")

    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if not index_path.is_file() and not single_path.is_file():
        fail(f"No safetensors checkpoint found under {model_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config") or config
    for key, expected_value in EXPECTED.items():
        actual = text_config.get(key)
        if actual != expected_value:
            fail(f"{key}: expected {expected_value}, found {actual!r}")

    top_k = (
        text_config.get("top_k_experts")
        or text_config.get("num_experts_per_tok")
        or text_config.get("num_experts_per_token")
    )
    if top_k != 8:
        fail(f"Expected top-k experts = 8, found {top_k!r}")

    ple_size = int(text_config.get("hidden_size_per_layer_input") or 0)
    if args.mode in ("gsq", "all") and ple_size != 0:
        fail(
            "The committed GSQ adapter requires hidden_size_per_layer_input=0; "
            f"this checkpoint reports {ple_size}. RCO mode supports PLE."
        )

    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map", {})
        missing = [name for name in EXPECTED_TENSORS if name not in weight_map]
        if missing:
            fail("Missing checkpoint tensors: " + ", ".join(missing))
        tensor_shards = {
            name: model_dir / weight_map[name] for name in EXPECTED_TENSORS
        }
    else:
        tensor_shards = {name: single_path for name in EXPECTED_TENSORS}

    from safetensors import safe_open

    for name, shard in tensor_shards.items():
        if not shard.is_file():
            fail(f"Missing safetensors shard for {name}: {shard}")
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            actual_shape = tuple(handle.get_slice(name).get_shape())
        expected_shape = EXPECTED_TENSORS[name]
        if actual_shape != expected_shape:
            fail(f"{name}: expected shape {expected_shape}, found {actual_shape}")

    print(f"Model: {model_dir}")
    print(f"Layers: {EXPECTED['num_hidden_layers']}")
    print(f"Experts per MoE layer: {EXPECTED['num_experts']}")
    print(f"Hidden size: {EXPECTED['hidden_size']}")
    print(f"MoE intermediate size: {EXPECTED['moe_intermediate_size']}")
    print(f"Top-k: {top_k}")
    print(f"PLE input size: {ple_size}")
    print("Fused expert and router checkpoint tensors: OK")

    required_packages = list(REQUIRED_PACKAGES)
    if args.mode in ("gsq", "all"):
        required_packages.append("compressed-tensors")

    missing_packages = []
    for package in required_packages:
        try:
            version = importlib.metadata.version(package)
            print(f"{package}: {version}")
        except importlib.metadata.PackageNotFoundError:
            missing_packages.append(package)
    if missing_packages:
        fail("Missing Python packages: " + ", ".join(missing_packages))

    if not args.skip_gpu:
        import torch

        if not torch.cuda.is_available():
            fail("PyTorch cannot access an AMD ROCm GPU through torch.cuda.")
        if not torch.version.hip:
            fail("PyTorch reports no HIP runtime; this project expects ROCm.")
        properties = torch.cuda.get_device_properties(0)
        memory_gib = properties.total_memory / (1024**3)
        print(f"GPU: {properties.name}")
        print(f"VRAM: {memory_gib:.2f} GiB")
        print(f"HIP: {torch.version.hip}")
        try:
            test_input = torch.randn((16, 2816), device="cuda", dtype=torch.bfloat16)
            test_weight = torch.randn((32, 2816), device="cuda", dtype=torch.bfloat16)
            test_output = torch.nn.functional.linear(test_input, test_weight)
            if not torch.isfinite(test_output).all():
                fail("BF16 linear smoke test produced non-finite values.")
            del test_input, test_weight, test_output
            torch.cuda.empty_cache()
        except Exception as error:
            fail(f"BF16 linear smoke test failed: {type(error).__name__}: {error}")

    print("Preflight: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
