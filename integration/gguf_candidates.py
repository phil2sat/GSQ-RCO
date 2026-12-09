#!/usr/bin/env python3
"""Write a disk-backed native-GGUF candidate database from resident GSQ layers.

The runner is invoked from the GSQ layer lifecycle. Quantized candidates are
packed once with llama.cpp's own GGUF quantizers and written to disk. A small
manifest records the final GGUF tensor names, logical shapes, byte costs and
module-to-tensor slices used by the RCO search.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

try:
    from .gguf_profile import (
        DENSE_GGUF_QTYPES,
        EXPERT_DOWN_GGUF_QTYPES,
        EXPERT_GATE_UP_GGUF_QTYPES,
        FIXED_GGUF_TENSOR_PARTS,
    )
except ImportError:
    from gguf_profile import (
        DENSE_GGUF_QTYPES,
        EXPERT_DOWN_GGUF_QTYPES,
        EXPERT_GATE_UP_GGUF_QTYPES,
        FIXED_GGUF_TENSOR_PARTS,
    )


SCHEMA_VERSION = 2


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_gguf_runtime(llama_cpp_root: str | Path):
    root = Path(llama_cpp_root).expanduser().resolve()
    package_root = root / "gguf-py"
    if not (package_root / "gguf" / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing llama.cpp gguf-py package: {package_root}")
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    import gguf

    return gguf


def _normalized_gemma4_name(source_name: str) -> str:
    """Normalize a HF Gemma 4 key exactly as the llama.cpp Gemma4 map expects."""
    name = source_name
    if name.endswith(("per_dim_scale", "layer_scalar")):
        name += ".weight"
    if ".experts." in name and not name.endswith(
        (".weight", ".weight_scale", ".weight_scale_2", ".input_scale")
    ):
        name += ".weight"
    return name.replace("language_model.", "")


def _tensor_category(source_name: str, gguf_name: str) -> str:
    if ".experts.gate_up_proj." in source_name or "ffn_gate_up_exps." in gguf_name:
        return "expert_gate_up"
    if ".experts.down_proj." in source_name or "ffn_down_exps." in gguf_name:
        return "expert_down"
    return "dense"


def _is_fixed_tensor(gguf_name: str) -> bool:
    return any(part in gguf_name for part in FIXED_GGUF_TENSOR_PARTS)


def _candidate_names(category: str) -> tuple[str, ...]:
    if category == "expert_gate_up":
        return EXPERT_GATE_UP_GGUF_QTYPES
    if category == "expert_down":
        return EXPERT_DOWN_GGUF_QTYPES
    return DENSE_GGUF_QTYPES


def _candidate_layout(gguf, qtype, shape: tuple[int, ...]):
    if not shape or shape[-1] < 1:
        return None
    if qtype not in gguf.quants._type_traits and qtype != gguf.GGMLQuantizationType.F32:
        return None

    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    input_size = shape[-1]
    if input_size % block_size:
        return None

    row_bytes = (input_size // block_size) * type_size
    row_count = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    if qtype == gguf.GGMLQuantizationType.F32:
        output_dtype = np.dtype("<f4")
        packed_shape = shape
    else:
        # llama.cpp's BF16 and quantized traits both return byte arrays.
        output_dtype = np.dtype("u1")
        packed_shape = (*shape[:-1], row_bytes)

    return {
        "block_size": int(block_size),
        "type_size": int(type_size),
        "row_bytes": int(row_bytes),
        "row_count": row_count,
        "output_dtype": output_dtype.str,
        "packed_shape": [int(value) for value in packed_shape],
    }


def _write_candidate(
    *,
    gguf,
    source_tensor: torch.Tensor,
    output_path: Path,
    qtype,
    max_chunk_mib: int,
) -> dict[str, Any]:
    shape = tuple(int(value) for value in source_tensor.shape)
    layout = _candidate_layout(gguf, qtype, shape)
    if layout is None:
        raise ValueError(f"{qtype.name} cannot represent tensor shape {shape}")

    input_size = shape[-1]
    row_count = layout["row_count"]
    bytes_per_input_row = input_size * 4
    chunk_rows = max(
        1,
        min(
            row_count,
            (max_chunk_mib * 1024 * 1024) // max(1, bytes_per_input_row),
        ),
    )
    flat = source_tensor.detach().reshape(row_count, input_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")

    try:
        with temporary.open("wb") as stream:
            for start in range(0, row_count, chunk_rows):
                stop = min(start + chunk_rows, row_count)
                chunk = (
                    flat[start:stop]
                    .to(device="cpu", dtype=torch.float32, non_blocking=False)
                    .contiguous()
                    .numpy()
                )
                packed = gguf.quants.quantize(chunk, qtype)
                if packed.dtype != np.dtype(layout["output_dtype"]):
                    packed = packed.astype(layout["output_dtype"], copy=False)
                packed.tofile(stream)
                del chunk, packed
            stream.flush()
            os.fsync(stream.fileno())

        expected_bytes = row_count * layout["row_bytes"]
        actual_bytes = temporary.stat().st_size
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"Packed size mismatch for {qtype.name} shape {shape}: "
                f"{actual_bytes} != {expected_bytes} bytes."
            )
        os.replace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    numel = math.prod(shape)
    return {
        "qtype": qtype.name,
        "qtype_id": int(qtype),
        "actual_bpw": round(output_path.stat().st_size * 8 / numel, 8),
        "bytes": output_path.stat().st_size,
        "sha256": _sha256_file(output_path),
        "logical_shape": list(shape),
        **layout,
    }


def _module_bindings(
    source_name: str,
    gguf_name: str,
    shape: tuple[int, ...],
    layer_id: int,
) -> list[dict[str, Any]]:
    base = f"model.language_model.layers.{layer_id}"

    if ".experts.gate_up_proj.weight" in source_name:
        if len(shape) != 3 or shape[1] % 2:
            raise RuntimeError(
                f"Gemma 4 fused gate_up_proj has an unexpected shape: {shape}"
            )
        expert_count, fused_rows, input_size = shape
        intermediate = fused_rows // 2
        bindings = []
        for expert_id in range(expert_count):
            for projection, start, stop in (
                ("gate_proj", 0, intermediate),
                ("up_proj", intermediate, fused_rows),
            ):
                bindings.append({
                    "module_name": f"{base}.experts.{expert_id}.{projection}",
                    "tensor_name": gguf_name,
                    "slice": {
                        "leading_index": expert_id,
                        "row_start": start,
                        "row_end": stop,
                    },
                    "shape": [stop - start, input_size],
                })
        return bindings

    if ".experts.down_proj.weight" in source_name:
        if len(shape) != 3:
            raise RuntimeError(f"Gemma 4 fused down_proj has an unexpected shape: {shape}")
        expert_count, output_size, input_size = shape
        return [
            {
                "module_name": f"{base}.experts.{expert_id}.down_proj",
                "tensor_name": gguf_name,
                "slice": {
                    "leading_index": expert_id,
                    "row_start": 0,
                    "row_end": output_size,
                },
                "shape": [output_size, input_size],
            }
            for expert_id in range(expert_count)
        ]

    module_name = source_name
    if module_name.endswith(".weight"):
        module_name = module_name[:-7]
    return [{
        "module_name": module_name,
        "tensor_name": gguf_name,
        "slice": None,
        "shape": list(shape),
    }]


class GGUFCandidateDatabase:
    """Incrementally writes shape-valid, packed GGUF candidates per output tensor."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        output_dir: str | Path,
        llama_cpp_root: str | Path,
        num_layers: int,
        run_id: str,
        max_chunk_mib: int = 32,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_layers = int(num_layers)
        self.run_id = str(run_id)
        self.max_chunk_mib = int(max_chunk_mib)
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive.")
        if self.max_chunk_mib < 1:
            raise ValueError("max_chunk_mib must be positive.")

        self.gguf = load_gguf_runtime(llama_cpp_root)
        self.name_map = self.gguf.TensorNameMap(
            self.gguf.MODEL_ARCH.GEMMA4,
            self.num_layers,
        )
        index_path = self.model_path / "model.safetensors.index.json"
        single_path = self.model_path / "model.safetensors"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = index.get("weight_map", {})
            if not isinstance(self.weight_map, dict) or not self.weight_map:
                raise RuntimeError(f"Invalid source Safetensors index: {index_path}")
        elif single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as handle:
                self.weight_map = {name: single_path.name for name in handle.keys()}
        else:
            raise FileNotFoundError(f"No indexed Safetensors checkpoint found: {self.model_path}")

        self.manifest_path = self.output_dir / "candidate-manifest.json"
        if self.manifest_path.is_file():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if (
                self.manifest.get("schema_version") != SCHEMA_VERSION
                or self.manifest.get("model_path") != str(self.model_path)
                or self.manifest.get("run_id") != self.run_id
                or int(self.manifest.get("decoder_layers", -1)) != self.num_layers
            ):
                raise RuntimeError(
                    "Existing GGUF candidate database belongs to another model, run or schema."
                )
            if self.manifest.get("status") == "PASS":
                raise RuntimeError("GGUF candidate database is already finalized.")
        else:
            self.manifest = {
                "schema_version": SCHEMA_VERSION,
                "status": "IN_PROGRESS",
                "model_path": str(self.model_path),
                "run_id": self.run_id,
                "decoder_layers": self.num_layers,
                "completed_layers": [],
                "tensors": {},
                "module_bindings": {},
                "fixed_tensor_names": [],
            }
            self._save_manifest()

    def _save_manifest(self) -> None:
        _atomic_json(self.manifest_path, self.manifest)

    def _map_name(self, source_name: str) -> str | None:
        normalized = _normalized_gemma4_name(source_name)
        return self.name_map.get_name(
            normalized,
            try_suffixes=(".weight", ".bias"),
        )

    def _original_tensor(self, source_name: str) -> torch.Tensor | None:
        shard_name = self.weight_map.get(source_name)
        if shard_name is None:
            return None
        shard_path = self.model_path / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(source_name)

    def process_layer(self, layer_id: int, block: torch.nn.Module) -> None:
        layer_id = int(layer_id)
        if layer_id < 0 or layer_id >= self.num_layers:
            raise ValueError(f"Invalid decoder layer index: {layer_id}")
        if layer_id in self.manifest["completed_layers"]:
            print(f"[GGUF CANDIDATES] Reusing completed layer {layer_id}.", flush=True)
            return
        if any(parameter.device.type == "meta" for parameter in block.parameters()):
            raise RuntimeError(
                f"GSQ layer {layer_id} must be resident before candidate generation."
            )

        started = time.perf_counter()
        exported = 0
        skipped = 0
        seen_names = set()

        for local_name, parameter in block.named_parameters(recurse=True):
            if parameter.ndim < 2 or not local_name.endswith("weight"):
                continue

            source_name = f"model.language_model.layers.{layer_id}.{local_name}"
            gguf_name = self._map_name(source_name)
            if gguf_name is None:
                skipped += 1
                continue
            if _is_fixed_tensor(gguf_name):
                self.manifest["fixed_tensor_names"].append(gguf_name)
                skipped += 1
                continue
            if gguf_name in seen_names or gguf_name in self.manifest["tensors"]:
                raise RuntimeError(f"Duplicate candidate tensor name: {gguf_name}")
            seen_names.add(gguf_name)

            tensor = parameter.detach()
            shape = tuple(int(value) for value in tensor.shape)
            category = _tensor_category(source_name, gguf_name)
            qtype_names = _candidate_names(category)
            qtypes = []
            for name in qtype_names:
                qtype = getattr(self.gguf.GGMLQuantizationType, name, None)
                if qtype is None or qtype not in self.gguf.GGML_QUANT_SIZES:
                    continue
                if _candidate_layout(self.gguf, qtype, shape) is None:
                    continue
                qtypes.append(qtype)

            tensor_key = hashlib.sha256(gguf_name.encode("utf-8")).hexdigest()[:24]
            tensor_dir = self.output_dir / "tensors" / tensor_key
            candidate_records = []
            original = None
            for qtype in qtypes:
                source_for_candidate = tensor
                source_kind = "gsq-layer"
                if qtype.name in {"BF16", "F32"}:
                    if original is None:
                        original = self._original_tensor(source_name)
                    if original is not None:
                        source_for_candidate = original
                        source_kind = "source-checkpoint"

                candidate_path = tensor_dir / f"{qtype.name}.bin"
                record = _write_candidate(
                    gguf=self.gguf,
                    source_tensor=source_for_candidate,
                    output_path=candidate_path,
                    qtype=qtype,
                    max_chunk_mib=self.max_chunk_mib,
                )
                record["path"] = candidate_path.relative_to(self.output_dir).as_posix()
                record["source"] = source_kind
                candidate_records.append(record)

            del original
            if len(candidate_records) < 2:
                raise RuntimeError(
                    f"GGUF tensor {gguf_name} has fewer than two valid candidate types "
                    f"for shape {shape}: {[item['qtype'] for item in candidate_records]}"
                )

            bindings = _module_bindings(source_name, gguf_name, shape, layer_id)
            for binding in bindings:
                module_name = binding["module_name"]
                if module_name in self.manifest["module_bindings"]:
                    raise RuntimeError(f"Duplicate RCO module binding: {module_name}")
                self.manifest["module_bindings"][module_name] = binding

            self.manifest["tensors"][gguf_name] = {
                "source_name": source_name,
                "layer": layer_id,
                "shape": list(shape),
                "numel": int(math.prod(shape)),
                "category": category,
                "candidates": candidate_records,
                "module_names": [item["module_name"] for item in bindings],
            }
            exported += 1

        if not exported:
            raise RuntimeError(f"GSQ layer {layer_id} produced no GGUF candidates.")

        self.manifest["completed_layers"].append(layer_id)
        self.manifest["completed_layers"].sort()
        self._save_manifest()
        elapsed = time.perf_counter() - started
        print(
            f"[GGUF CANDIDATES] layer={layer_id + 1}/{self.num_layers} "
            f"tensors={exported} skipped_fixed_or_unmapped={skipped} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    def finalize(self) -> None:
        expected = list(range(self.num_layers))
        if self.manifest["completed_layers"] != expected:
            raise RuntimeError(
                "GGUF candidate database incomplete: "
                f"completed={self.manifest['completed_layers']} expected={expected}"
            )
        if not self.manifest["tensors"]:
            raise RuntimeError("GGUF candidate database is empty.")
        self.manifest["fixed_tensor_names"] = sorted(set(self.manifest["fixed_tensor_names"]))
        self.manifest["status"] = "PASS"
        self._save_manifest()
        print(
            f"[GGUF CANDIDATES] PASS tensors={len(self.manifest['tensors'])} "
            f"modules={len(self.manifest['module_bindings'])} "
            f"output={self.output_dir}",
            flush=True,
        )
