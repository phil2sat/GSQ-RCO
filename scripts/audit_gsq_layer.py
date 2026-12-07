#!/usr/bin/env python3
"""Audit one GSQ decoder-layer checkpoint and verify every packed weight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from compressed_tensors import PackedQuantizationCompressor
from safetensors import safe_open


PROJECTIONS = {
    "gate_proj": (704, 2816),
    "up_proj": (704, 2816),
    "down_proj": (2816, 704),
}
LAYER_PREFIX = "model.language_model.layers"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantization_scheme(group_size: int, bits: int) -> SimpleNamespace:
    """Match the PackedQuantizationCompressor scheme used by the GSQ wrapper."""
    weights = SimpleNamespace(
        actorder=None,
        block_structure=None,
        dynamic=False,
        group_size=group_size,
        num_bits=bits,
        observer="minmax",
        observer_kwargs={},
        strategy="group",
        symmetric=True,
        type="int",
    )
    return SimpleNamespace(
        input_activations=None,
        output_activations=None,
        targets=["Linear"],
        weights=weights,
    )


def _read_packed_weight(
    tensors,
    base_name: str,
    expected_shape: tuple[int, int] | None,
    compressor: PackedQuantizationCompressor,
    scheme: SimpleNamespace,
) -> dict:
    packed_key = f"{base_name}.weight_packed"
    scale_key = f"{base_name}.weight_scale"
    shape_key = f"{base_name}.weight_shape"
    missing = [key for key in (packed_key, scale_key, shape_key) if key not in tensors]
    if missing:
        raise RuntimeError(f"Missing GSQ tensors for {base_name}: {missing}")

    packed = tensors[packed_key]
    scales = tensors[scale_key]
    stored_shape = tuple(int(value) for value in tensors[shape_key].reshape(-1).tolist())
    if len(stored_shape) != 2 or any(value < 1 for value in stored_shape):
        raise RuntimeError(f"Invalid stored matrix shape for {base_name}: {stored_shape}")
    if expected_shape is not None and stored_shape != expected_shape:
        raise RuntimeError(
            f"Stored shape mismatch for {base_name}: {stored_shape} != {expected_shape}"
        )
    expected_scales = (
        stored_shape[0],
        (stored_shape[1] + scheme.weights.group_size - 1) // scheme.weights.group_size,
    )
    if tuple(scales.shape) != expected_scales:
        raise RuntimeError(
            f"Scale shape mismatch for {base_name}: {tuple(scales.shape)} != {expected_scales}"
        )
    if not bool(torch.isfinite(scales).all().item()) or not bool((scales > 0).all().item()):
        raise RuntimeError(f"Invalid GSQ scales for {base_name}")
    if packed.numel() == 0:
        raise RuntimeError(f"Packed weight is empty: {packed_key}")

    decoded = compressor.decompress(
        {
            "weight_packed": packed,
            "weight_scale": scales,
            "weight_shape": tensors[shape_key],
        },
        scheme,
    )["weight"]
    if tuple(decoded.shape) != stored_shape:
        raise RuntimeError(
            f"Decompressed shape mismatch for {base_name}: "
            f"{tuple(decoded.shape)} != {stored_shape}"
        )
    if not bool(torch.isfinite(decoded).all().item()):
        raise RuntimeError(f"Decompressed weight contains NaN/Inf: {base_name}")
    return {
        "packed_bytes": int(packed.numel() * packed.element_size()),
        "scale_shape": list(scales.shape),
        "weight_shape": list(decoded.shape),
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def audit_layer(
    run_dir: Path,
    *,
    layer: int,
    experts: int,
    group_size: int,
    bits: int,
) -> dict:
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"GSQ run directory does not exist: {run_dir}")

    progress_path = run_dir / "progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError(f"GSQ progress file not found: {progress_path}")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    last_completed = int(progress.get("last_completed_layer", -1))
    if last_completed < layer:
        raise RuntimeError(
            f"Layer {layer} is not marked complete in {progress_path}: "
            f"last_completed_layer={last_completed}"
        )

    compressor = PackedQuantizationCompressor()
    scheme = _quantization_scheme(group_size, bits)
    verified = []
    packed_bytes = 0

    dense_path = run_dir / f"model_language_model_layers_{layer}_mlp.safetensors"
    if not dense_path.is_file():
        raise FileNotFoundError(f"Missing dense MLP checkpoint: {dense_path}")
    with safe_open(str(dense_path), framework="pt", device="cpu") as handle:
        dense_tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    dense_shapes = {}
    for projection in PROJECTIONS:
        name = f"{LAYER_PREFIX}.{layer}.mlp.{projection}"
        record = _read_packed_weight(
            dense_tensors, name, None, compressor, scheme
        )
        dense_shapes[projection] = tuple(record["weight_shape"])
        record.update({"module": name, "kind": "dense"})
        verified.append(record)
        packed_bytes += record["packed_bytes"]
    if dense_shapes["gate_proj"] != dense_shapes["up_proj"]:
        raise RuntimeError("GSQ dense gate_proj and up_proj shapes do not match")
    if (
        dense_shapes["down_proj"][0] != dense_shapes["gate_proj"][1]
        or dense_shapes["down_proj"][1] != dense_shapes["gate_proj"][0]
    ):
        raise RuntimeError("GSQ dense down_proj shape is incompatible with gate/up")

    for expert_id in range(experts):
        expert_path = run_dir / (
            f"model_language_model_layers_{layer}_experts_{expert_id}.safetensors"
        )
        if not expert_path.is_file():
            raise FileNotFoundError(f"Missing GSQ expert checkpoint: {expert_path}")
        with safe_open(str(expert_path), framework="pt", device="cpu") as handle:
            expert_tensors = {name: handle.get_tensor(name) for name in handle.keys()}
        for projection, shape in PROJECTIONS.items():
            name = f"{LAYER_PREFIX}.{layer}.experts.{expert_id}.{projection}"
            record = _read_packed_weight(
                expert_tensors, name, shape, compressor, scheme
            )
            record.update({
                "module": name,
                "kind": "expert",
                "expert_id": expert_id,
                "projection": projection,
            })
            verified.append(record)
            packed_bytes += record["packed_bytes"]

    required_shards = [
        f"model_language_model_layers_{layer}_{name}.safetensors"
        for name in (
            "input_layernorm",
            "self_attn",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "layer_scalar",
            "router",
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
        )
    ]
    missing_shards = [
        name for name in required_shards
        if not (run_dir / name).is_file()
    ]
    if missing_shards:
        raise FileNotFoundError(
            "Missing layer state shards required for restoration: "
            + ", ".join(missing_shards)
        )

    source_files = [
        dense_path,
        *[
            run_dir / f"model_language_model_layers_{layer}_experts_{expert_id}.safetensors"
            for expert_id in range(experts)
        ],
    ]
    source_sha256 = {
        path.name: _sha256(path)
        for path in source_files
    }

    expected_expert_modules = experts * len(PROJECTIONS)
    expected_modules = expected_expert_modules + len(PROJECTIONS)
    if len(verified) != expected_modules:
        raise RuntimeError(
            f"Verified {len(verified)} packed modules; expected {expected_modules}"
        )

    return {
        "schema_version": 1,
        "status": "PASS",
        "algorithm": "GSQ",
        "decoder_layer": layer,
        "experts": experts,
        "projections_per_expert": len(PROJECTIONS),
        "dense_mlp_projections": len(PROJECTIONS),
        "expert_projection_modules_verified": expected_expert_modules,
        "packed_modules_verified": len(verified),
        "bitwidth": bits,
        "group_size": group_size,
        "last_completed_layer": last_completed,
        "run_id": progress.get("run_id") or run_dir.name,
        "run_dir": str(run_dir),
        "packed_weight_bytes": packed_bytes,
        "source_sha256": source_sha256,
        "verified_modules": verified,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    if args.layer < 0 or args.experts < 1 or args.group_size < 1 or args.bits < 1:
        parser.error("layer must be non-negative; experts, group-size and bits must be positive")

    report = audit_layer(
        args.run_dir,
        layer=args.layer,
        experts=args.experts,
        group_size=args.group_size,
        bits=args.bits,
    )
    report_path = args.report or (
        args.run_dir / "audit" / f"layer-{args.layer:03d}.json"
    )
    report_path = report_path.expanduser().resolve()
    _atomic_write_json(report_path, report)
    print(
        f"[GSQ AUDIT] PASS layer={args.layer} "
        f"modules={report['packed_modules_verified']} "
        f"experts={args.experts} bits={args.bits} report={report_path}",
        flush=True,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "verified_modules"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
