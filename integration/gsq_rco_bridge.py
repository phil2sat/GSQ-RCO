#!/usr/bin/env python3
"""Build a layer-local RCO input checkpoint from an audited GSQ run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from compressed_tensors import PackedQuantizationCompressor
from safetensors import safe_open
from safetensors.torch import save_file


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
LAYER_PREFIX = "model.language_model.layers"
STATE_SHARDS = (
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scheme(group_size: int, bits: int) -> SimpleNamespace:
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


def _dequantize(tensors, base_name: str, compressor, scheme) -> torch.Tensor:
    keys = (
        f"{base_name}.weight_packed",
        f"{base_name}.weight_scale",
        f"{base_name}.weight_shape",
    )
    missing = [key for key in keys if key not in tensors]
    if missing:
        raise RuntimeError(f"Missing GSQ tensors for {base_name}: {missing}")

    packed = tensors[keys[0]]
    scales = tensors[keys[1]]
    shape = tuple(int(value) for value in tensors[keys[2]].reshape(-1).tolist())
    if len(shape) != 2 or any(value < 1 for value in shape):
        raise RuntimeError(f"Invalid GSQ matrix shape for {base_name}: {shape}")
    expected_scale_shape = (
        shape[0],
        (shape[1] + scheme.weights.group_size - 1) // scheme.weights.group_size,
    )
    if tuple(scales.shape) != expected_scale_shape:
        raise RuntimeError(
            f"GSQ scale shape mismatch for {base_name}: "
            f"{tuple(scales.shape)} != {expected_scale_shape}"
        )
    if not bool(torch.isfinite(scales).all().item()) or not bool((scales > 0).all().item()):
        raise RuntimeError(f"GSQ scales are invalid for {base_name}")
    decoded = compressor.decompress(
        {
            "weight_packed": packed,
            "weight_scale": scales,
            "weight_shape": tensors[keys[2]],
        },
        scheme,
    )["weight"].detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(decoded.shape) != shape:
        raise RuntimeError(
            f"GSQ decompression shape mismatch for {base_name}: "
            f"{tuple(decoded.shape)} != {shape}"
        )
    if not bool(torch.isfinite(decoded).all().item()):
        raise RuntimeError(f"GSQ weight contains NaN/Inf: {base_name}")
    return decoded


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {name: handle.get_tensor(name) for name in handle.keys()}


def _load_source_index(model_dir: Path) -> tuple[dict, list[str], Path | None]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Invalid Safetensors index: {index_path}")
        return index, sorted(set(weight_map.values())), index_path
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            weight_map = {name: single_path.name for name in handle.keys()}
        return {"metadata": {}, "weight_map": weight_map}, [single_path.name], None
    raise FileNotFoundError(f"No Safetensors checkpoint found under {model_dir}")


def _atomic_json(path: Path, payload: dict) -> None:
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
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _build_overrides(
    gsq_run_dir: Path,
    base_weight_names: set[str],
    *,
    layer: int,
    experts: int,
    group_size: int,
    bits: int,
) -> dict[str, torch.Tensor]:
    compressor = PackedQuantizationCompressor()
    scheme = _scheme(group_size, bits)
    overrides: dict[str, torch.Tensor] = {}

    dense_path = gsq_run_dir / f"model_language_model_layers_{layer}_mlp.safetensors"
    if not dense_path.is_file():
        raise FileNotFoundError(f"Missing GSQ dense MLP shard: {dense_path}")
    dense_tensors = _load_safetensors(dense_path)
    dense_shapes = {}
    for projection in PROJECTIONS:
        name = f"{LAYER_PREFIX}.{layer}.mlp.{projection}"
        weight = _dequantize(dense_tensors, name, compressor, scheme)
        dense_shapes[projection] = tuple(weight.shape)
        overrides[f"{name}.weight"] = weight

    if dense_shapes["gate_proj"] != dense_shapes["up_proj"]:
        raise RuntimeError("GSQ dense gate_proj and up_proj shapes do not match")
    if (
        dense_shapes["down_proj"][0] != dense_shapes["gate_proj"][1]
        or dense_shapes["down_proj"][1] != dense_shapes["gate_proj"][0]
    ):
        raise RuntimeError("GSQ dense down_proj shape is incompatible with gate/up")

    gate_weights = []
    up_weights = []
    down_weights = []
    for expert_id in range(experts):
        expert_path = gsq_run_dir / (
            f"model_language_model_layers_{layer}_experts_{expert_id}.safetensors"
        )
        if not expert_path.is_file():
            raise FileNotFoundError(f"Missing GSQ expert shard: {expert_path}")
        expert_tensors = _load_safetensors(expert_path)
        expert_base = f"{LAYER_PREFIX}.{layer}.experts.{expert_id}"
        gate = _dequantize(
            expert_tensors, f"{expert_base}.gate_proj", compressor, scheme
        )
        up = _dequantize(
            expert_tensors, f"{expert_base}.up_proj", compressor, scheme
        )
        down = _dequantize(
            expert_tensors, f"{expert_base}.down_proj", compressor, scheme
        )
        if gate.shape != up.shape:
            raise RuntimeError(f"GSQ expert {expert_id} gate/up shapes do not match")
        if down.shape != (gate.shape[1], gate.shape[0]):
            raise RuntimeError(f"GSQ expert {expert_id} down shape is incompatible")
        gate_weights.append(gate)
        up_weights.append(up)
        down_weights.append(down)

    overrides[f"{LAYER_PREFIX}.{layer}.experts.gate_up_proj"] = torch.stack(
        [torch.cat((gate, up), dim=0) for gate, up in zip(gate_weights, up_weights)],
        dim=0,
    ).contiguous()
    overrides[f"{LAYER_PREFIX}.{layer}.experts.down_proj"] = torch.stack(
        down_weights,
        dim=0,
    ).contiguous()

    # Restore the remaining layer state exactly as it was saved by GSQ.
    for shard_stem in STATE_SHARDS:
        state_path = gsq_run_dir / (
            f"model_language_model_layers_{layer}_{shard_stem}.safetensors"
        )
        state_tensors = _load_safetensors(state_path)
        restored_count = 0
        for tensor_name, tensor in state_tensors.items():
            if tensor_name not in base_weight_names:
                continue
            if tensor_name in overrides:
                raise RuntimeError(f"Duplicate GSQ layer tensor while bridging: {tensor_name}")
            restored = tensor.detach().to(
                device="cpu",
                dtype=torch.float32,
            ).contiguous()
            if not bool(torch.isfinite(restored).all().item()):
                raise RuntimeError(f"GSQ layer state contains NaN/Inf: {tensor_name}")
            overrides[tensor_name] = restored
            restored_count += 1
        if restored_count == 0:
            raise RuntimeError(
                f"GSQ state shard has no tensors mapped by the base checkpoint: {state_path.name}"
            )

    return overrides


def build_overlay(
    base_model: Path,
    gsq_run_dir: Path,
    audit_report: Path,
    output_dir: Path,
    *,
    layer: int,
    experts: int,
    group_size: int,
    bits: int,
) -> dict:
    base_model = base_model.expanduser().resolve()
    gsq_run_dir = gsq_run_dir.expanduser().resolve()
    audit_report = audit_report.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not base_model.is_dir():
        raise FileNotFoundError(f"Base model directory does not exist: {base_model}")
    if not (base_model / "config.json").is_file():
        raise FileNotFoundError(f"Missing base model config: {base_model / 'config.json'}")
    if not audit_report.is_file():
        raise FileNotFoundError(f"GSQ audit report does not exist: {audit_report}")

    audit = json.loads(audit_report.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("algorithm") != "GSQ":
        raise RuntimeError("RCO input requires a successful GSQ layer audit.")
    if (
        Path(audit.get("run_dir", "")).resolve() != gsq_run_dir
        or int(audit.get("decoder_layer", -1)) != layer
        or int(audit.get("experts", -1)) != experts
        or int(audit.get("group_size", -1)) != group_size
        or int(audit.get("bitwidth", -1)) != bits
    ):
        raise RuntimeError("GSQ audit report does not match the requested run or settings.")

    progress = json.loads((gsq_run_dir / "progress.json").read_text(encoding="utf-8"))
    if int(progress.get("last_completed_layer", -1)) < layer:
        raise RuntimeError(f"GSQ layer {layer} is not marked complete.")

    source_index, shard_names, index_path = _load_source_index(base_model)
    weight_map = dict(source_index["weight_map"])
    overrides = _build_overrides(
        gsq_run_dir,
        set(weight_map),
        layer=layer,
        experts=experts,
        group_size=group_size,
        bits=bits,
    )
    missing_keys = sorted(set(overrides) - set(weight_map))
    if missing_keys:
        raise RuntimeError(
            "The base model index is missing GSQ override tensors: "
            + ", ".join(missing_keys[:12])
        )

    source_hashes = {
        "config.json": _sha256(base_model / "config.json"),
        "gsq_audit": _sha256(audit_report),
    }
    if index_path is not None:
        source_hashes["model.safetensors.index.json"] = _sha256(index_path)
    gsq_files = sorted(
        [gsq_run_dir / f"model_language_model_layers_{layer}_mlp.safetensors"]
        + [
            gsq_run_dir / f"model_language_model_layers_{layer}_experts_{expert}.safetensors"
            for expert in range(experts)
        ]
        + [
            gsq_run_dir / f"model_language_model_layers_{layer}_{state_shard}.safetensors"
            for state_shard in STATE_SHARDS
        ]
    )
    audited_hashes = audit.get("source_sha256")
    if not isinstance(audited_hashes, dict):
        raise RuntimeError(
            "GSQ audit report does not include checkpoint hashes. Re-run the GSQ audit."
        )
    for path in gsq_files:
        current_hash = _sha256(path)
        if audited_hashes.get(path.name) != current_hash:
            raise RuntimeError(
                f"GSQ checkpoint changed after its audit: {path.name}. "
                "Re-run scripts/audit_gsq_layer.py before RCO."
            )
        source_hashes[str(path.name)] = current_hash

    manifest_path = output_dir / "gsq-rco-input.json"
    expected_manifest = {
        "schema_version": 1,
        "status": "PASS",
        "method": "GSQ-dequantized weights as RCO starting checkpoint",
        "base_model": str(base_model),
        "gsq_run_id": progress.get("run_id") or gsq_run_dir.name,
        "gsq_run_dir": str(gsq_run_dir),
        "gsq_audit_report": str(audit_report),
        "decoder_layer": layer,
        "experts": experts,
        "bitwidth": bits,
        "group_size": group_size,
        "source_sha256": source_hashes,
        "overridden_tensor_names": sorted(overrides),
    }

    if output_dir.exists():
        if not manifest_path.is_file():
            raise FileExistsError(
                f"GSQ/RCO overlay already exists without a provenance manifest: {output_dir}"
            )
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != expected_manifest:
            raise RuntimeError(
                "Existing GSQ/RCO overlay does not match the requested GSQ run. "
                "Choose a new RCO_GSQ_INPUT_DIR; existing files were not modified."
            )
        return expected_manifest

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        for shard_name in shard_names:
            source = base_model / shard_name
            if not source.is_file():
                raise FileNotFoundError(f"Missing base model shard: {source}")
            os.symlink(source, temporary_dir / shard_name)

        # Reuse the base tokenizer and model metadata without copying large files.
        for source in base_model.iterdir():
            if not source.is_file() or source.name in {
                "model.safetensors.index.json",
                "model.safetensors",
            }:
                continue
            if source.suffix in {".safetensors", ".bin", ".pt", ".pth"}:
                continue
            target = temporary_dir / source.name
            if not target.exists():
                os.symlink(source, target)

        override_name = f"gsq-layer-{layer:03d}-weights.safetensors"
        save_file(overrides, temporary_dir / override_name)
        for tensor_name in overrides:
            weight_map[tensor_name] = override_name

        old_total_size = int(source_index.get("metadata", {}).get("total_size", 0))
        original_sizes = 0
        names_by_shard: dict[str, list[str]] = {}
        for tensor_name in overrides:
            names_by_shard.setdefault(source_index["weight_map"][tensor_name], []).append(
                tensor_name
            )
        for shard_name, tensor_names in names_by_shard.items():
            with safe_open(str(base_model / shard_name), framework="pt", device="cpu") as handle:
                for tensor_name in tensor_names:
                    tensor = handle.get_tensor(tensor_name)
                    replacement = overrides[tensor_name]
                    if tuple(tensor.shape) != tuple(replacement.shape):
                        raise RuntimeError(
                            f"GSQ override shape mismatch for {tensor_name}: "
                            f"{tuple(replacement.shape)} != {tuple(tensor.shape)}"
                        )
                    original_sizes += int(tensor.numel() * tensor.element_size())
        replacement_size = sum(
            int(tensor.numel() * tensor.element_size()) for tensor in overrides.values()
        )
        index = {
            "metadata": {
                "total_size": max(0, old_total_size - original_sizes + replacement_size)
            },
            "weight_map": weight_map,
        }
        with (temporary_dir / "model.safetensors.index.json").open(
            "w", encoding="utf-8"
        ) as output:
            json.dump(index, output, indent=2)
            output.write("\n")

        _atomic_json(temporary_dir / "gsq-rco-input.json", expected_manifest)
        os.replace(temporary_dir, output_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return expected_manifest



def build_full_overlay(
    base_model: Path,
    gsq_run_dir: Path,
    audit_dir: Path,
    output_dir: Path,
    *,
    num_layers: int,
    experts: int,
    group_size: int,
    bits: int,
) -> dict:
    """Build one indexed RCO input checkpoint from every audited GSQ layer."""
    base_model = base_model.expanduser().resolve()
    gsq_run_dir = gsq_run_dir.expanduser().resolve()
    audit_dir = audit_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if num_layers < 1:
        raise ValueError("num_layers must be positive.")
    if not base_model.is_dir() or not (base_model / "config.json").is_file():
        raise FileNotFoundError(f"Invalid base model directory: {base_model}")
    progress_path = gsq_run_dir / "progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError(f"Missing GSQ progress file: {progress_path}")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if int(progress.get("last_completed_layer", -1)) != num_layers - 1:
        raise RuntimeError(
            "GSQ run is incomplete: "
            f"last_completed_layer={progress.get('last_completed_layer')}, "
            f"expected={num_layers - 1}."
        )

    source_index, shard_names, index_path = _load_source_index(base_model)
    weight_map = dict(source_index["weight_map"])
    source_hashes = {"config.json": _sha256(base_model / "config.json")}
    if index_path is not None:
        source_hashes["model.safetensors.index.json"] = _sha256(index_path)

    layer_records = []
    audit_hashes = {}
    expected_audit_names = []

    for layer in range(num_layers):
        audit_path = audit_dir / f"layer-{layer:03d}.json"
        if not audit_path.is_file():
            raise FileNotFoundError(f"Missing GSQ audit report: {audit_path}")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            audit.get("status") != "PASS"
            or audit.get("algorithm") != "GSQ"
            or Path(audit.get("run_dir", "")).resolve() != gsq_run_dir
            or int(audit.get("decoder_layer", -1)) != layer
            or int(audit.get("experts", -1)) != experts
            or int(audit.get("group_size", -1)) != group_size
            or int(audit.get("bitwidth", -1)) != bits
        ):
            raise RuntimeError(f"GSQ audit report does not match layer {layer}: {audit_path}")

        audited_hashes = audit.get("source_sha256")
        if not isinstance(audited_hashes, dict):
            raise RuntimeError(f"GSQ audit report has no source hashes: {audit_path}")
        layer_files = [
            gsq_run_dir / f"model_language_model_layers_{layer}_mlp.safetensors",
            *[
                gsq_run_dir / f"model_language_model_layers_{layer}_experts_{expert}.safetensors"
                for expert in range(experts)
            ],
            *[
                gsq_run_dir / f"model_language_model_layers_{layer}_{stem}.safetensors"
                for stem in STATE_SHARDS
            ],
        ]
        for path in layer_files:
            if not path.is_file():
                raise FileNotFoundError(f"Missing GSQ layer file: {path}")
            current_hash = _sha256(path)
            if audited_hashes.get(path.name) != current_hash:
                raise RuntimeError(
                    f"GSQ checkpoint changed after its audit: {path.name}. "
                    "Re-run audit.sh MODE=GSQ."
                )
            source_hashes[path.name] = current_hash

        audit_hash = _sha256(audit_path)
        audit_hashes[audit_path.name] = audit_hash
        layer_records.append({
            "layer": layer,
            "audit_report": str(audit_path),
            "audit_sha256": audit_hash,
            "source_files": [path.name for path in layer_files],
            "override_file": f"gsq-layer-{layer:03d}-weights.safetensors",
        })
        expected_audit_names.append(audit_path.name)

    expected_manifest = {
        "schema_version": 2,
        "status": "PASS",
        "method": "Full-model GSQ dequantization followed by RCO FastOBQ",
        "base_model": str(base_model),
        "gsq_run_id": progress.get("run_id") or gsq_run_dir.name,
        "gsq_run_dir": str(gsq_run_dir),
        "decoder_layers": num_layers,
        "experts": experts,
        "bitwidth": bits,
        "group_size": group_size,
        "audit_reports": expected_audit_names,
        "audit_sha256": audit_hashes,
        "source_sha256": source_hashes,
        "layers": layer_records,
    }

    manifest_path = output_dir / "gsq-rco-input.json"
    if output_dir.exists():
        if not manifest_path.is_file():
            raise FileExistsError(
                f"GSQ/RCO input already exists without a provenance manifest: {output_dir}"
            )
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != expected_manifest:
            raise RuntimeError(
                "Existing GSQ/RCO input does not match this GSQ run. "
                "Use FORCE=1 to rebuild the generated overlay."
            )
        required_outputs = [
            output_dir / "model.safetensors.index.json",
            *[output_dir / item["override_file"] for item in layer_records],
        ]
        missing = [str(path) for path in required_outputs if not path.is_file()]
        if missing:
            raise RuntimeError("Existing GSQ/RCO input is incomplete: " + ", ".join(missing))
        print(f"[GSQ/RCO BRIDGE] Reusing validated input checkpoint: {output_dir}", flush=True)
        return expected_manifest

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    total_original_bytes = 0
    total_replacement_bytes = 0
    bridge_started = time.perf_counter()
    try:
        for shard_name in shard_names:
            source = base_model / shard_name
            if not source.is_file():
                raise FileNotFoundError(f"Missing base model shard: {source}")
            os.symlink(source, temporary_dir / shard_name)

        for source in base_model.iterdir():
            if not source.is_file() or source.name in {
                "model.safetensors.index.json",
                "model.safetensors",
            }:
                continue
            if source.suffix in {".safetensors", ".bin", ".pt", ".pth"}:
                continue
            target = temporary_dir / source.name
            if not target.exists():
                os.symlink(source, target)

        old_total_size = int(source_index.get("metadata", {}).get("total_size", 0))
        for layer in range(num_layers):
            overrides = _build_overrides(
                gsq_run_dir,
                set(weight_map),
                layer=layer,
                experts=experts,
                group_size=group_size,
                bits=bits,
            )
            missing = sorted(set(overrides) - set(weight_map))
            if missing:
                raise RuntimeError(
                    f"Base model index is missing GSQ layer-{layer} tensors: {missing[:8]}"
                )

            override_name = f"gsq-layer-{layer:03d}-weights.safetensors"
            save_file(overrides, temporary_dir / override_name)
            layer_replacement_bytes = sum(
                int(tensor.numel() * tensor.element_size())
                for tensor in overrides.values()
            )

            names_by_shard: dict[str, list[str]] = {}
            for tensor_name in overrides:
                source_shard = source_index["weight_map"][tensor_name]
                names_by_shard.setdefault(source_shard, []).append(tensor_name)
                weight_map[tensor_name] = override_name

            layer_original_bytes = 0
            for shard_name, tensor_names in names_by_shard.items():
                with safe_open(
                    str(base_model / shard_name),
                    framework="pt",
                    device="cpu",
                ) as handle:
                    for tensor_name in tensor_names:
                        original = handle.get_tensor(tensor_name)
                        replacement = overrides[tensor_name]
                        if tuple(original.shape) != tuple(replacement.shape):
                            raise RuntimeError(
                                f"GSQ override shape mismatch for {tensor_name}: "
                                f"{tuple(replacement.shape)} != {tuple(original.shape)}"
                            )
                        layer_original_bytes += int(
                            original.numel() * original.element_size()
                        )

            total_original_bytes += layer_original_bytes
            total_replacement_bytes += layer_replacement_bytes
            del overrides

            elapsed = max(time.perf_counter() - bridge_started, 0.001)
            average = elapsed / (layer + 1)
            remaining = average * (num_layers - layer - 1)
            def fmt(seconds: float) -> str:
                value = max(0, int(seconds))
                hours, rest = divmod(value, 3600)
                minutes, seconds_left = divmod(rest, 60)
                return f"{hours:02d}:{minutes:02d}:{seconds_left:02d}"
            print(
                f"[GSQ/RCO BRIDGE] layers={layer + 1}/{num_layers} "
                f"elapsed={fmt(elapsed)} ETA={fmt(remaining)} "
                f"replacement={layer_replacement_bytes / (1024 ** 3):.2f} GiB",
                flush=True,
            )

        index = {
            "metadata": {
                "total_size": max(
                    0,
                    old_total_size - total_original_bytes + total_replacement_bytes,
                )
            },
            "weight_map": weight_map,
        }
        with (temporary_dir / "model.safetensors.index.json").open(
            "w", encoding="utf-8"
        ) as output:
            json.dump(index, output, indent=2)
            output.write("\n")

        _atomic_json(temporary_dir / "gsq-rco-input.json", expected_manifest)
        os.replace(temporary_dir, output_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return expected_manifest

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--gsq-run-dir", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()

    manifest = build_full_overlay(
        args.base_model,
        args.gsq_run_dir,
        args.audit_dir,
        args.output_dir,
        num_layers=args.num_layers,
        experts=args.experts,
        group_size=args.group_size,
        bits=args.bits,
    )
    print(
        f"[GSQ/RCO BRIDGE] PASS layers={manifest['decoder_layers']} "
        f"run_id={manifest['gsq_run_id']} output={args.output_dir}",
        flush=True,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
