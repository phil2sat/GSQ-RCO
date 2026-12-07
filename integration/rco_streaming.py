"""Layer-at-a-time Gemma 4 checkpoint loading for RCO.

Only the input embedding and the active decoder block are materialized. All other
checkpoint parameters remain on the meta device until their decoder block is
processed, preventing the full checkpoint from consuming host RAM or swap.
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open


_GIB = 1024**3


def _process_memory() -> Dict[str, float]:
    values = {}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            key, _, raw = line.partition(":")
            if key in {"VmRSS", "VmHWM", "VmSwap"}:
                values[key] = int(raw.strip().split()[0]) * 1024 / _GIB
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, raw = line.partition(":")
            if key in {"MemAvailable", "SwapFree", "SwapTotal"}:
                values[key] = int(raw.strip().split()[0]) * 1024 / _GIB
    except (OSError, ValueError, IndexError):
        pass
    return values


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def log_rco_timing(
    label: str,
    wall_started: float,
    cpu_started: float,
    *,
    device: torch.device | str | None = None,
    details: str = "",
) -> None:
    """Emit wall time, process CPU time, host memory, swap, and GPU memory."""
    resolved_device = torch.device(device) if device is not None else None
    if resolved_device is not None:
        _sync(resolved_device)

    memory = _process_memory()
    fields = [
        f"stage={label}",
        f"wall_s={time.perf_counter() - wall_started:.3f}",
        f"cpu_s={time.process_time() - cpu_started:.3f}",
    ]
    for key in ("VmRSS", "VmHWM", "VmSwap", "MemAvailable"):
        if key in memory:
            fields.append(f"{key.lower()}_gib={memory[key]:.2f}")
    if resolved_device is not None and resolved_device.type == "cuda" and torch.cuda.is_available():
        fields.extend(
            [
                f"gpu_allocated_gib={torch.cuda.memory_allocated(resolved_device) / _GIB:.2f}",
                f"gpu_reserved_gib={torch.cuda.memory_reserved(resolved_device) / _GIB:.2f}",
                f"gpu_peak_allocated_gib={torch.cuda.max_memory_allocated(resolved_device) / _GIB:.2f}",
            ]
        )
    if details:
        fields.append(details)
    print("[RCO TIMING] " + " ".join(fields), flush=True)


class Gemma4SafetensorsStream:
    """Load one model submodule directly from its indexed Safetensors shards."""

    def __init__(self, model: torch.nn.Module, model_path: str | Path, dtype: torch.dtype):
        self.model = model
        self.model_path = Path(model_path).expanduser().resolve()
        self.dtype = dtype
        self.loaded_modules: set[str] = set()

        index_path = self.model_path / "model.safetensors.index.json"
        single_path = self.model_path / "model.safetensors"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = index.get("weight_map", {})
            if not isinstance(self.weight_map, dict) or not self.weight_map:
                raise RuntimeError(f"Invalid or empty Safetensors index: {index_path}")
        elif single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as handle:
                self.weight_map = {name: single_path.name for name in handle.keys()}
        else:
            raise FileNotFoundError(
                f"No supported Safetensors checkpoint found under {self.model_path}"
            )

        self.shard_paths = {
            name: self.model_path / name for name in set(self.weight_map.values())
        }
        missing_shards = [str(path) for path in self.shard_paths.values() if not path.is_file()]
        if missing_shards:
            raise FileNotFoundError("Missing Safetensors shards: " + ", ".join(missing_shards[:8]))

    def load_module(self, module_name: str, device: torch.device | str) -> None:
        """Materialize exactly one module on the requested device."""
        module_key = module_name.rstrip(".")
        prefix = module_key + "."
        if module_key in self.loaded_modules:
            raise RuntimeError(f"Module is already materialized: {module_key}")

        target_names = {
            name for name in self.model.state_dict().keys() if name.startswith(prefix)
        }
        if not target_names:
            raise RuntimeError(f"No model state entries found for {module_key}")

        checkpoint_names = target_names.intersection(self.weight_map)
        missing = sorted(target_names - checkpoint_names)
        if missing:
            raise RuntimeError(
                f"Checkpoint is missing {len(missing)} tensors for {module_key}: "
                + ", ".join(missing[:8])
            )

        target_device = torch.device(device)
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        names_by_shard: dict[str, list[str]] = defaultdict(list)
        for name in sorted(checkpoint_names):
            names_by_shard[self.weight_map[name]].append(name)

        tensors = {}
        for shard_name, tensor_names in names_by_shard.items():
            shard_path = self.shard_paths[shard_name]
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for tensor_name in tensor_names:
                    source_tensor = handle.get_tensor(tensor_name)
                    tensors[tensor_name] = source_tensor.to(
                        device=target_device,
                        dtype=self.dtype,
                        non_blocking=False,
                    )
                    del source_tensor

        module = self.model.get_submodule(module_key)
        local_tensors = {
            name[len(prefix):]: tensor
            for name, tensor in tensors.items()
        }
        incompatible = module.load_state_dict(
            local_tensors, strict=False, assign=True
        )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected checkpoint tensors for {module_key}: "
                + ", ".join(incompatible.unexpected_keys[:8])
            )

        meta_parameters = [
            name for name, parameter in module.named_parameters() if parameter.is_meta
        ]
        if meta_parameters:
            raise RuntimeError(
                f"Module {module_key} still has meta parameters after loading: "
                + ", ".join(meta_parameters[:8])
            )
        meta_buffers = [
            name for name, buffer in module.named_buffers() if buffer.is_meta
        ]
        if meta_buffers:
            raise RuntimeError(
                f"Module {module_key} still has meta buffers after loading: "
                + ", ".join(meta_buffers[:8])
            )

        self.loaded_modules.add(module_key)
        del tensors
        log_rco_timing(
            f"checkpoint_load:{module_key}",
            wall_started,
            cpu_started,
            device=target_device,
            details=f"tensors={len(checkpoint_names)} shards={len(names_by_shard)}",
        )

    def load_decoder_layer(self, layer_id: int, device: torch.device | str) -> None:
        self.load_module(f"model.language_model.layers.{layer_id}", device)

    def release_module(self, module_name: str) -> None:
        """Replace a materialized module's storage with meta tensors."""
        module_key = module_name.rstrip(".")
        if module_key not in self.loaded_modules:
            return
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        self.model.get_submodule(module_key).to(device="meta")
        self.loaded_modules.remove(module_key)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_rco_timing(
            f"checkpoint_release:{module_key}",
            wall_started,
            cpu_started,
        )


def load_gemma4_streamed_model(
    model_path: str | Path,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    attn_implementation: str | None = None,
) -> torch.nn.Module:
    """Construct Gemma 4 on meta and load only embeddings plus decoder block 0."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    model_path = Path(model_path).expanduser().resolve()
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    if getattr(config, "model_type", None) != "gemma4":
        raise RuntimeError(
            f"Layer-streamed RCO loader requires model_type='gemma4', got "
            f"{getattr(config, 'model_type', None)!r}"
        )
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        )
    model.eval()
    model.config._name_or_path = str(model_path)
    log_rco_timing(
        "model_structure_init",
        wall_started,
        cpu_started,
        details=f"model_type={config.model_type} parameters_on_meta=1",
    )

    stream = Gemma4SafetensorsStream(model, model_path, dtype)
    object.__setattr__(model, "_rco_stream_loader", stream)
    stream.load_module("model.language_model.embed_tokens", device)
    stream.load_decoder_layer(0, device)
    print(
        "[RCO STREAM] Full checkpoint was not loaded. "
        "Only model.language_model.embed_tokens and decoder block 0 are resident.",
        flush=True,
    )
    return model
