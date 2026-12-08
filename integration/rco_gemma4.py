"""RCO support for Gemma 4 hybrid-attention models with fused MoE experts.

The quantizer keeps the upstream RCO FastOBQ/QLinear/qparams pipeline. It
calibrates configurable groups of MoE experts in each decoder-block pass to
reduce repeated full-block execution while bounding concurrent Hessian memory.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from common import to, maybe_first_element
from quant.quantizer import Quantizer as UpstreamQuantizer
from quant.rco_rtn import ZeroTokenRTNHandle
from quant.model_utils import (
    InputCollector,
    ForwardInterrupt,
    LINEAR_LAYERS,
    select_layers,
)

try:
    from integration.rco_streaming import log_rco_timing
except ImportError:
    from rco_streaming import log_rco_timing


class Gemma4SingleExpert(nn.Module):
    """Single Gemma 4 expert represented by three ordinary Linear modules."""

    def __init__(self, hidden_size: int, intermediate_size: int, act_fn):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        object.__setattr__(self, "act_fn", act_fn)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        return self.down_proj(self.act_fn(gate) * up)


class Gemma4UnfusedExperts(nn.ModuleList):
    """Drop-in expert dispatcher with RCO-compatible module paths."""

    def __init__(self, experts: List[Gemma4SingleExpert], act_fn):
        super().__init__(experts)
        self.num_experts = len(experts)
        object.__setattr__(self, "act_fn", act_fn)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(hidden_states)
        expert_mask = torch.nn.functional.one_hot(
            top_k_index, num_classes=self.num_experts
        ).permute(2, 1, 0)
        expert_hits = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_tensor in expert_hits:
            expert_id = int(expert_tensor.item())
            top_k_pos, token_ids = torch.where(expert_mask[expert_id])
            expert_input = hidden_states.index_select(0, token_ids)
            expert_output = self[expert_id](expert_input)
            expert_output = expert_output * top_k_weights[token_ids, top_k_pos, None]
            output.index_add_(0, token_ids, expert_output.to(output.dtype))
        return output


def unfuse_gemma4_block(block: nn.Module) -> bool:
    """Unfuse only the current decoder block, using views to avoid weight copies."""
    if not bool(getattr(block, "enable_moe_block", False)):
        return False

    experts = block.experts
    gate_up = getattr(experts, "gate_up_proj", None)
    down = getattr(experts, "down_proj", None)
    if gate_up is None or down is None:
        if isinstance(experts, Gemma4UnfusedExperts):
            return False
        raise RuntimeError("Gemma 4 MoE block does not expose fused expert tensors.")

    if gate_up.ndim != 3 or down.ndim != 3:
        raise RuntimeError(
            f"Unexpected Gemma 4 fused expert shapes: gate_up={tuple(gate_up.shape)}, "
            f"down={tuple(down.shape)}"
        )

    num_experts, fused_intermediate, hidden_size = gate_up.shape
    if fused_intermediate % 2:
        raise RuntimeError("Gemma 4 gate_up_proj intermediate dimension must be even.")
    intermediate_size = fused_intermediate // 2
    expected = (num_experts, hidden_size, intermediate_size)
    if tuple(down.shape) != expected:
        raise RuntimeError(
            f"Unexpected down_proj shape {tuple(down.shape)}; expected {expected}."
        )

    act_fn = experts.act_fn
    replacement = []
    for expert_id in range(num_experts):
        expert = Gemma4SingleExpert.__new__(Gemma4SingleExpert)
        nn.Module.__init__(expert)
        # Construct empty linear shells on meta to avoid initializing and
        # immediately discarding several gigabytes of random expert weights.
        expert.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False,
                                     device="meta", dtype=gate_up.dtype)
        expert.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False,
                                   device="meta", dtype=gate_up.dtype)
        expert.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False,
                                     device="meta", dtype=down.dtype)

        # These parameters are views into the original fused storage. No tensor
        # copy is made; the fused storage is released as the views are quantized.
        expert.gate_proj.weight = nn.Parameter(
            gate_up.data[expert_id, :intermediate_size, :], requires_grad=False
        )
        expert.up_proj.weight = nn.Parameter(
            gate_up.data[expert_id, intermediate_size:, :], requires_grad=False
        )
        expert.down_proj.weight = nn.Parameter(
            down.data[expert_id], requires_grad=False
        )
        object.__setattr__(expert, "act_fn", act_fn)
        replacement.append(expert)

    block.experts = Gemma4UnfusedExperts(replacement, act_fn)
    return True


def _get_path_module(root: nn.Module, path: str):
    """Resolve a dotted module path without assuming a specific Gemma 4 wrapper."""
    module = root
    if not path:
        return module
    for component in path.split("."):
        module = getattr(module, component)
    return module


def _resolve_gemma4_language_model_path(model: nn.Module) -> str:
    """Return the text-model path for both full Gemma 4 and GSQ text-only roots."""
    candidates = (
        "model.language_model",
        "model",
        "language_model",
        "",
    )
    for path in candidates:
        try:
            language_model = _get_path_module(model, path)
        except AttributeError:
            continue
        if (
            hasattr(language_model, "layers")
            and hasattr(language_model, "rotary_emb")
            and hasattr(language_model, "embed_tokens")
        ):
            return path
    raise AttributeError(
        "Could not locate Gemma 4 text model. Expected one of "
        "'model.language_model', 'model', 'language_model', or the model root."
    )


def _is_gemma4_model(model: nn.Module) -> bool:
    """Identify Gemma 4 by its model type or its text-model module structure."""
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    if "gemma4" in model_type.lower():
        return True
    try:
        _resolve_gemma4_language_model_path(model)
        return True
    except AttributeError:
        return False


def patch_model_utils(model_utils_module) -> None:
    """Add Gemma 4 text-model traversal to upstream RCO model utilities."""
    original = {
        name: getattr(model_utils_module, name)
        for name in (
            "get_layers",
            "get_lm_head",
            "get_transformer_block_class",
            "get_mlp_layer_name",
            "get_attn_layer_name",
            "get_lm_logits",
            "get_hidden_size",
        )
    }

    def get_layers(model):
        if _is_gemma4_model(model):
            return _get_path_module(
                model, _resolve_gemma4_language_model_path(model)
            ).layers
        return original["get_layers"](model)

    def get_lm_head(model):
        if _is_gemma4_model(model):
            modules = nn.ModuleList()
            norm = _get_path_module(
                model, _resolve_gemma4_language_model_path(model)
            ).norm
            if norm is not None:
                modules.append(norm)
            modules.append(model.lm_head)
            return modules
        return original["get_lm_head"](model)

    def get_transformer_block_class(model):
        if _is_gemma4_model(model):
            from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer
            return Gemma4TextDecoderLayer
        return original["get_transformer_block_class"](model)

    def get_mlp_layer_name(model):
        if _is_gemma4_model(model):
            return "mlp"
        return original["get_mlp_layer_name"](model)

    def get_attn_layer_name(model):
        if _is_gemma4_model(model):
            return "self_attn"
        return original["get_attn_layer_name"](model)

    def get_lm_logits(hidden_states, model):
        if _is_gemma4_model(model):
            text_config = getattr(model.config, "text_config", model.config)
            language_model = _get_path_module(
                model, _resolve_gemma4_language_model_path(model)
            )
            hidden_states = language_model.norm(hidden_states)
            logits = model.lm_head(hidden_states)
            softcap = getattr(text_config, "final_logit_softcapping", None)
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            return logits
        return original["get_lm_logits"](hidden_states, model)

    def get_hidden_size(model):
        if _is_gemma4_model(model):
            text_config = getattr(model.config, "text_config", model.config)
            return text_config.hidden_size
        return original["get_hidden_size"](model)

    model_utils_module.get_layers = get_layers
    model_utils_module.get_lm_head = get_lm_head
    model_utils_module.get_transformer_block_class = get_transformer_block_class
    model_utils_module.get_mlp_layer_name = get_mlp_layer_name
    model_utils_module.get_attn_layer_name = get_attn_layer_name
    model_utils_module.get_lm_logits = get_lm_logits
    model_utils_module.get_hidden_size = get_hidden_size


class Gemma4Quantizer(UpstreamQuantizer):
    """Layer-aware RCO quantizer for Gemma 4.

    Attention masks, RoPE tables, PLE inputs, and shared KV state are rebuilt
    per decoder layer. MoE experts are quantized independently to bound the
    Hessian memory footprint.
    """

    @staticmethod
    def _resolve_language_model_path(model) -> str:
        """Expose the actual text-model path for the inline GSQ adapter."""
        return _resolve_gemma4_language_model_path(model)

    def _language_model_path(self) -> str:
        return self._resolve_language_model_path(self.model)

    def _language_model(self):
        return _get_path_module(self.model, self._language_model_path())

    def _prepare_layer_metadata(self, input_ids: torch.Tensor, input_embeds: torch.Tensor):
        from transformers.models.gemma4.modeling_gemma4 import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )

        language_model = self._language_model()
        config = language_model.config
        batch_size, sequence_length = input_ids.shape
        position_ids = torch.arange(
            sequence_length, device=input_embeds.device
        ).unsqueeze(0).expand(batch_size, -1)

        position_embeddings = {
            layer_type: language_model.rotary_emb(input_embeds, position_ids, layer_type)
            for layer_type in language_model.unique_layer_types
        }
        mask_kwargs = {
            "config": config,
            "inputs_embeds": input_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        attention_masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

        per_layer_inputs = None
        if getattr(language_model, "hidden_size_per_layer_input", 0):
            token_inputs = language_model.get_per_layer_inputs(input_ids, input_embeds)
            per_layer_inputs = language_model.project_per_layer_inputs(input_embeds, token_inputs)

        return position_ids, position_embeddings, attention_masks, per_layer_inputs

    def _block_kwargs(self, block_id: int, metadata: dict, shared_kv_states: dict):
        layer_type = self._language_model().config.layer_types[block_id]
        per_layer_inputs = metadata["per_layer_inputs"]
        per_layer_input = (
            per_layer_inputs[:, :, block_id, :] if per_layer_inputs is not None else None
        )
        return {
            "per_layer_input": per_layer_input,
            "shared_kv_states": shared_kv_states,
            "position_embeddings": metadata["position_embeddings"][layer_type],
            "attention_mask": metadata["attention_masks"][layer_type],
            "position_ids": metadata["position_ids"],
            "cache": None,
        }

    @staticmethod
    def _copy_shared_state_to_cpu(shared_states: dict) -> dict:
        copied = {}
        for key, value in shared_states.items():
            if isinstance(value, tuple):
                copied[key] = tuple(
                    item.detach().cpu().clone() if isinstance(item, torch.Tensor) else item
                    for item in value
                )
            elif isinstance(value, torch.Tensor):
                copied[key] = value.detach().cpu().clone()
            else:
                copied[key] = value
        return copied

    @staticmethod
    def _combine_batch_values(values):
        first = values[0]
        if first is None:
            return None
        if isinstance(first, torch.Tensor):
            return torch.cat(values, dim=0)
        if isinstance(first, dict):
            return {
                key: Gemma4Quantizer._combine_batch_values([value[key] for value in values])
                for key in first
            }
        if isinstance(first, tuple):
            return tuple(
                Gemma4Quantizer._combine_batch_values([value[index] for value in values])
                for index in range(len(first))
            )
        return first

    @staticmethod
    def _split_batch_value(value, count: int):
        if value is None:
            return [None] * count
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return [value] * count
            return [
                value[index:index + 1].detach().cpu()
                for index in range(count)
            ]
        if isinstance(value, dict):
            split_values = {
                key: Gemma4Quantizer._split_batch_value(item, count)
                for key, item in value.items()
            }
            return [
                {key: items[index] for key, items in split_values.items()}
                for index in range(count)
            ]
        if isinstance(value, tuple):
            split_values = [
                Gemma4Quantizer._split_batch_value(item, count)
                for item in value
            ]
            return [
                tuple(items[index] for items in split_values)
                for index in range(count)
            ]
        return [value] * count

    def _calibration_batch_size(self) -> int:
        value = os.environ.get("RCO_CALIBRATION_BATCH_SIZE", "8")
        try:
            batch_size = int(value)
        except ValueError as error:
            raise ValueError("RCO_CALIBRATION_BATCH_SIZE must be a positive integer.") from error
        if batch_size < 1:
            raise ValueError("RCO_CALIBRATION_BATCH_SIZE must be a positive integer.")
        return batch_size

    @staticmethod
    def _system_memory_available_bytes() -> int:
        for line in open("/proc/meminfo", "r", encoding="utf-8"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
        return 0


    @staticmethod
    def _fsync_directory(directory: Path | str) -> None:
        """Best-effort directory sync after an atomic rename."""
        try:
            descriptor = os.open(str(directory), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)

    @classmethod
    def _atomic_torch_save(cls, value, target_path: Path | str) -> None:
        """Write a PyTorch artifact through a same-filesystem temporary file."""
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(descriptor, "wb") as output:
                torch.save(value, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, target)
            cls._fsync_directory(target.parent)
        except BaseException:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    @classmethod
    def _atomic_save_qparams(cls, save_qparams, layer_save_dir: str, **kwargs) -> None:
        """Use the upstream qparams writer in a staging directory, then rename."""
        os.makedirs(layer_save_dir, exist_ok=True)
        bits = int(kwargs["bits"])
        with tempfile.TemporaryDirectory(
            prefix=".rco-qparams-",
            dir=layer_save_dir,
        ) as temporary_dir:
            save_qparams(temporary_dir, **kwargs)
            staged_path = Path(temporary_dir) / f"{bits}_qparams.pt"
            if not staged_path.is_file() or staged_path.stat().st_size == 0:
                raise RuntimeError(f"RCO qparams writer did not produce {staged_path}")
            target_path = Path(layer_save_dir) / f"{bits}_qparams.pt"
            try:
                with staged_path.open("rb") as staged_file:
                    os.fsync(staged_file.fileno())
            except OSError:
                pass
            os.replace(staged_path, target_path)
            cls._fsync_directory(layer_save_dir)

    def _build_resume_manifest(
        self,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
    ) -> dict:
        """Describe the model and quantization settings required for safe resume."""
        model_path = Path(
            str(getattr(self.model.config, "_name_or_path", ""))
        ).expanduser().resolve()
        metadata_hashes = {}
        for filename in ("config.json", "model.safetensors.index.json"):
            metadata_path = model_path / filename
            if metadata_path.is_file():
                metadata_hashes[filename] = hashlib.sha256(
                    metadata_path.read_bytes()
                ).hexdigest()

        shard_metadata = []
        index_path = model_path / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(index.get("weight_map", {}).values()))
        else:
            shard_names = ["model.safetensors"]
        for shard_name in shard_names:
            shard_path = model_path / shard_name
            if shard_path.is_file():
                shard_stat = shard_path.stat()
                shard_metadata.append({
                    "name": shard_name,
                    "size": shard_stat.st_size,
                    "mtime_ns": shard_stat.st_mtime_ns,
                })
            else:
                shard_metadata.append({"name": shard_name, "missing": True})

        return {
            "schema_version": 1,
            "model_path": str(model_path),
            "model_metadata_sha256": metadata_hashes,
            "model_shards": shard_metadata,
            "block_modules": str(self.block_modules),
            "quantizable_modules": str(self.quantizable_modules),
            "bitwidth_options": sorted(int(bits) for bits in bitwidth_options),
            "calibration_bitwidth": int(calibration_bitwidth),
            "obq_kwargs": dict(sorted((self.obq_kwargs or {}).items())),
            "calibration": {
                "data": os.environ.get("RCO_CALIBRATION_DATA", "c4"),
                "tokens": int(os.environ.get("RCO_CALIBRATION_TOKENS", "32768")),
                "sequence_length": int(os.environ.get("RCO_SEQUENCE_LENGTH", "512")),
                "batch_size": self._calibration_batch_size(),
            },
            "experts_only": os.environ.get("RCO_EXPERTS_ONLY", "0") == "1",
            "gsq_inline": {
                "enabled": os.environ.get("RCO_INLINE_GSQ", "0") == "1",
                "run_id": os.environ.get("RCO_GSQ_RUN_ID"),
                "checkpoint_dir": os.environ.get("GSQ_RUN_DIR"),
            },
        }

    @classmethod
    def _atomic_write_json(cls, payload: dict, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            dir=str(target_path.parent),
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(payload, output, indent=2, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, target_path)
            cls._fsync_directory(target_path.parent)
        except BaseException:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    def _ensure_resume_manifest(
        self,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
    ) -> None:
        """Reject resume attempts made with a different model or quantization setup."""
        save_dir = Path(self.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = save_dir / "rco-resume.json"
        current = self._build_resume_manifest(bitwidth_options, calibration_bitwidth)

        if manifest_path.is_file():
            try:
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"Cannot read RCO resume manifest {manifest_path}: {error}"
                ) from error
            if previous != current:
                changed = sorted(
                    key for key in set(previous) | set(current)
                    if previous.get(key) != current.get(key)
                )
                raise RuntimeError(
                    "RCO resume configuration does not match the existing run. "
                    f"Changed fields: {', '.join(changed)}. "
                    "Use the original settings or start a clean output directory."
                )
            return

        existing_entries = [
            entry for entry in save_dir.iterdir()
            if entry.name != "rco-resume.json"
        ]
        if self._rco_resume_enabled and existing_entries:
            print(
                "[RCO RESUME] Existing artifacts predate the resume manifest. "
                "Compatibility will be checked against every candidate and QParams file.",
                flush=True,
            )
        self._atomic_write_json(current, manifest_path)

    def _inspect_expert_artifacts(
        self,
        block_id: int,
        expert_id: int,
        expert: nn.Module,
        bitwidth_options: List[int],
    ) -> tuple[bool, bool, str]:
        """Check artifact completeness using filesystem metadata only.

        Artifact writers use fsync plus atomic rename, so a present non-empty file
        is a completed write. Full tensor deserialization here needlessly reads
        every candidate and QParams archive before selected QParams are restored.
        """
        found_any = False
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer_dir = (
                Path(self.save_dir)
                / f"{self.block_modules}.{block_id}.experts.{expert_id}.{projection}"
            )
            if layer_dir.is_dir():
                if any(layer_dir.glob(".*.tmp")) or any(layer_dir.glob(".rco-qparams-*")):
                    found_any = True

            for bits in bitwidth_options:
                candidate_path = layer_dir / f"{int(bits)}.pth"
                qparams_path = layer_dir / f"{int(bits)}_qparams.pt"
                candidate_exists = candidate_path.is_file()
                qparams_exists = qparams_path.is_file()
                found_any = found_any or candidate_exists or qparams_exists

                if not candidate_exists or not qparams_exists:
                    return False, found_any, (
                        f"missing {int(bits)}-bit candidate/QParams for {projection}"
                    )
                try:
                    candidate_size = candidate_path.stat().st_size
                    qparams_size = qparams_path.stat().st_size
                except OSError as error:
                    return False, found_any, (
                        f"cannot stat {int(bits)}-bit artifacts for {projection}: {error}"
                    )
                if candidate_size == 0 or qparams_size == 0:
                    return False, found_any, (
                        f"empty {int(bits)}-bit candidate/QParams for {projection}"
                    )

        return True, found_any, "all candidate and QParams files are present and non-empty"

    def _cleanup_incomplete_expert_artifacts(
        self,
        block_id: int,
        expert_id: int,
        bitwidth_options: List[int],
    ) -> None:
        """Remove only this expert's incomplete candidate and QParams files."""
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer_dir = (
                Path(self.save_dir)
                / f"{self.block_modules}.{block_id}.experts.{expert_id}.{projection}"
            )
            if not layer_dir.is_dir():
                continue
            for bits in bitwidth_options:
                for filename in (f"{int(bits)}.pth", f"{int(bits)}_qparams.pt"):
                    (layer_dir / filename).unlink(missing_ok=True)
            for temporary_path in layer_dir.glob(".*.tmp"):
                temporary_path.unlink(missing_ok=True)
            for staging_path in layer_dir.glob(".rco-qparams-*"):
                if staging_path.is_dir():
                    shutil.rmtree(staging_path, ignore_errors=True)
                else:
                    staging_path.unlink(missing_ok=True)

    def _cleanup_expert_temporary_files(
        self,
        block_id: int,
        expert_id: int,
    ) -> None:
        """Remove abandoned staging files without touching completed artifacts."""
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer_dir = (
                Path(self.save_dir)
                / f"{self.block_modules}.{block_id}.experts.{expert_id}.{projection}"
            )
            if not layer_dir.is_dir():
                continue
            for temporary_path in layer_dir.glob(".*.tmp"):
                temporary_path.unlink(missing_ok=True)
            for staging_path in layer_dir.glob(".rco-qparams-*"):
                if staging_path.is_dir():
                    shutil.rmtree(staging_path, ignore_errors=True)
                else:
                    staging_path.unlink(missing_ok=True)

    def _restore_completed_expert(
        self,
        expert: nn.Module,
        block_id: int,
        expert_id: int,
        calibration_bitwidth: int,
        device: torch.device,
    ) -> None:
        """Restore the selected fake-quant projections so calibration replay is exact."""
        from quant.quant_utils import QLinear

        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer_dir = (
                Path(self.save_dir)
                / f"{self.block_modules}.{block_id}.experts.{expert_id}.{projection}"
            )
            qparams_path = layer_dir / f"{int(calibration_bitwidth)}_qparams.pt"
            bundle = torch.load(
                str(qparams_path),
                map_location="cpu",
                weights_only=True,
            )
            original_layer = getattr(expert, projection)
            qweight = bundle["qweight"].to(device=device, non_blocking=False)
            scales = bundle["scales"].to(device=device, non_blocking=False)
            zeros = bundle["zeros"].to(device=device, non_blocking=False)
            permutation = bundle["perm"]
            if permutation is not None:
                permutation = permutation.to(device=device, non_blocking=False)
            qlayer = QLinear(
                qweight,
                scales,
                zeros,
                bias=original_layer.bias,
                perm=permutation,
                bits=8 if int(calibration_bitwidth) > 4 else 4,
            )
            setattr(expert, projection, qlayer)
            del bundle, qweight, scales, zeros, permutation, qlayer

    def _prepare_resumed_experts(
        self,
        block: nn.Module,
        block_id: int,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
        device: torch.device,
    ) -> set[int]:
        """Restore complete experts and discard partial output for incomplete experts."""
        completed = set()
        for expert_id, expert in enumerate(block.experts):
            is_complete, found_any, reason = self._inspect_expert_artifacts(
                block_id,
                expert_id,
                expert,
                bitwidth_options,
            )
            if is_complete:
                self._restore_completed_expert(
                    expert,
                    block_id,
                    expert_id,
                    calibration_bitwidth,
                    device,
                )
                completed.add(expert_id)
                self._cleanup_expert_temporary_files(block_id, expert_id)
                print(
                    f"[RCO RESUME] layer={block_id} expert={expert_id}: "
                    "complete artifacts restored; FastOBQ skipped.",
                    flush=True,
                )
            elif found_any:
                print(
                    f"[RCO RESUME] layer={block_id} expert={expert_id}: "
                    f"incomplete artifacts ({reason}); recalculating this expert.",
                    flush=True,
                )
                self._cleanup_incomplete_expert_artifacts(
                    block_id,
                    expert_id,
                    bitwidth_options,
                )
        if completed:
            print(
                f"[RCO RESUME] layer={block_id}: restored {len(completed)}/"
                f"{len(block.experts)} experts.",
                flush=True,
            )
        return completed

    def _append_resumed_rtn_fallbacks(
        self,
        block_id: int,
        expert_id: int,
        bitwidth_options: List[int],
    ) -> None:
        """Record zero-token RTN metadata without loading QParams archives."""
        expert = self._language_model().layers[block_id].experts[expert_id]
        model_dtype = str(self.model.dtype).replace("torch.", "")
        configured_group_size = int((self.obq_kwargs or {}).get("group_size") or 0)
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer_name = (
                f"{self.block_modules}.{block_id}.experts.{expert_id}.{projection}"
            )
            layer = getattr(expert, projection)
            weight_shape = [int(layer.out_features), int(layer.in_features)]
            group_size = configured_group_size or int(layer.in_features)
            self._rtn_fallback_records.append({
                "module_name": layer_name,
                "decoder_layer": int(block_id),
                "expert_id": int(expert_id),
                "projection": projection,
                "method": "RTN",
                "calibration_tokens": 0,
                "calibration_samples": 0,
                "weight_shape": weight_shape,
                "weight_dtype": model_dtype,
                "group_size": group_size,
                "bitwidths": [int(bits) for bits in bitwidth_options],
                "candidate_files": [
                    os.path.join(self.save_dir, layer_name, f"{int(bits)}.pth")
                    for bits in bitwidth_options
                ],
                "qparams_files": [
                    os.path.join(self.save_dir, layer_name, f"{int(bits)}_qparams.pt")
                    for bits in bitwidth_options
                ],
            })

    def _capture_expert_activations(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
        skip_expert_ids: Optional[set[int]] = None,
    ) -> dict:
        """Run the block once and retain routed expert inputs in bounded host RAM."""
        expert_count = block.experts.num_experts
        skip_expert_ids = set(skip_expert_ids or ())
        gate_inputs = [[] for _ in range(expert_count)]
        down_inputs = [[] for _ in range(expert_count)]
        resumed_gate_counts = [0 for _ in range(expert_count)]
        resumed_down_counts = [0 for _ in range(expert_count)]
        hooks = []
        captured_bytes = 0
        next_memory_check = 256 * 1024**2
        max_cache_bytes = int(
            float(os.environ.get("RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB", "8"))
            * 1024**3
        )
        min_available_bytes = int(
            float(os.environ.get("RCO_MIN_MEM_AVAILABLE_GIB", "6"))
            * 1024**3
        )

        def make_capture_hook(cache: list, expert_id: int, projection: str):
            def capture_input(_module, inputs):
                nonlocal captured_bytes, next_memory_check
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    raise RuntimeError(
                        f"Invalid activation input for expert {expert_id} {projection}."
                    )
                activation = inputs[0].detach().to(device="cpu")
                captured_bytes += activation.numel() * activation.element_size()
                if captured_bytes > max_cache_bytes:
                    raise MemoryError(
                        "RCO expert activation cache exceeded "
                        f"{max_cache_bytes / (1024**3):.2f} GiB. "
                        "Reduce RCO_CALIBRATION_TOKENS or increase the explicitly "
                        "configured RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB limit."
                    )
                cache.append(activation)
                if captured_bytes >= next_memory_check:
                    available = self._system_memory_available_bytes()
                    if available and available < min_available_bytes:
                        raise MemoryError(
                            "RCO expert activation capture stopped before host swap: "
                            f"MemAvailable={available / (1024**3):.2f} GiB, "
                            f"required minimum={min_available_bytes / (1024**3):.2f} GiB."
                        )
                    next_memory_check += 256 * 1024**2
                return None
            return capture_input

        def make_count_hook(counts: list, expert_id: int, projection: str):
            def capture_count(_module, inputs):
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    raise RuntimeError(
                        f"Invalid activation input for resumed expert {expert_id} {projection}."
                    )
                counts[expert_id] += int(inputs[0].shape[0])
                return None
            return capture_count

        for expert_id, expert in enumerate(block.experts):
            if expert_id in skip_expert_ids:
                hooks.append(
                    expert.gate_proj.register_forward_pre_hook(
                        make_count_hook(resumed_gate_counts, expert_id, "gate_proj")
                    )
                )
                hooks.append(
                    expert.down_proj.register_forward_pre_hook(
                        make_count_hook(resumed_down_counts, expert_id, "down_proj")
                    )
                )
                continue
            hooks.append(
                expert.gate_proj.register_forward_pre_hook(
                    make_capture_hook(gate_inputs[expert_id], expert_id, "gate_proj")
                )
            )
            hooks.append(
                expert.down_proj.register_forward_pre_hook(
                    make_capture_hook(down_inputs[expert_id], expert_id, "down_proj")
                )
            )

        calibration_shared_states = [dict(state) for state in shared_states]
        capture_wall = time.perf_counter()
        capture_cpu = time.process_time()
        try:
            self._run_block_pass(
                block,
                block_id,
                input_args,
                metadata,
                calibration_shared_states,
            )
        finally:
            for hook in hooks:
                hook.remove()

        gate_token_counts = [
            resumed_gate_counts[expert_id]
            if expert_id in skip_expert_ids
            else sum(int(batch.shape[0]) for batch in batches)
            for expert_id, batches in enumerate(gate_inputs)
        ]
        down_token_counts = [
            resumed_down_counts[expert_id]
            if expert_id in skip_expert_ids
            else sum(int(batch.shape[0]) for batch in batches)
            for expert_id, batches in enumerate(down_inputs)
        ]
        if gate_token_counts != down_token_counts:
            raise RuntimeError(
                "Gemma 4 expert gate/down routing token counts differ during calibration."
            )

        active_experts = sum(count > 0 for count in gate_token_counts)
        log_rco_timing(
            f"expert_activation_capture:layer{block_id}",
            capture_wall,
            capture_cpu,
            device=self.device,
            details=(
                f"block_passes=1 sequences={len(input_args)} "
                f"batch_size={self._calibration_batch_size()} "
                f"active_experts={active_experts}/{expert_count} "
                f"resumed_experts={len(skip_expert_ids)} "
                f"captured_gib={captured_bytes / (1024**3):.2f}"
            ),
        )
        print(
            f"[RCO] Layer {block_id}: one calibration pass captured "
            f"{captured_bytes / (1024**3):.2f} GiB for {active_experts}/{expert_count} "
            f"routed experts; {len(skip_expert_ids)} already-complete experts were count-only.",
            flush=True,
        )
        return {
            "gate_inputs": gate_inputs,
            "down_inputs": down_inputs,
            "gate_token_counts": gate_token_counts,
            "captured_bytes": captured_bytes,
            "resumed_experts": sorted(skip_expert_ids),
        }

    def _quantize_gate_up_pair(
        self,
        handle,
        expert: Gemma4SingleExpert,
        expert_prefix: str,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
    ) -> None:
        """Quantize gate/up together because they share identical input rows."""
        from types import SimpleNamespace
        from quant.quant_utils import QLinear
        from quant.qparams import save_qparams

        projection_rows = {
            "gate_proj": slice(0, expert.gate_proj.out_features),
            "up_proj": slice(expert.gate_proj.out_features, 2 * expert.gate_proj.out_features),
        }
        original_layers = {
            "gate_proj": expert.gate_proj,
            "up_proj": expert.up_proj,
        }

        quant_wall = time.perf_counter()
        quant_cpu = time.process_time()
        qweight_dict, scale_dict, zero_dict, perm = handle.quantize(bitwidth_options)
        log_rco_timing(
            f"fastobq:{expert_prefix}gate_up_pair",
            quant_wall,
            quant_cpu,
            device=self.device,
        )

        write_wall = time.perf_counter()
        write_cpu = time.process_time()
        for projection, rows in projection_rows.items():
            module_name = f"{expert_prefix}{projection}"
            layer_save_dir = os.path.join(self.save_dir, module_name)
            os.makedirs(layer_save_dir, exist_ok=True)
            original_layer = original_layers[projection]
            save_handle = SimpleNamespace(
                quantizer_dict=handle.quantizer_dict,
                group_size=handle.group_size,
                d_col=handle.d_col,
                W_shape=tuple(original_layer.weight.shape),
                W_dtype=original_layer.weight.dtype,
                act_order=handle.act_order,
            )

            for bits in bitwidth_options:
                qweight = qweight_dict[bits][rows, :]
                scales = scale_dict[bits][rows, :]
                zeros = zero_dict[bits][rows, :]
                qlayer = QLinear(
                    qweight,
                    scales,
                    zeros,
                    bias=original_layer.bias,
                    perm=perm,
                    bits=8 if bits > 4 else 4,
                )
                self._atomic_torch_save(
                    qlayer.get_weight().cpu(),
                    os.path.join(layer_save_dir, f"{int(bits)}.pth"),
                )
                self._atomic_save_qparams(
                    save_qparams,
                    layer_save_dir,
                    bits=int(bits),
                    qweight=qweight,
                    scales=scales,
                    zeros=zeros,
                    perm=perm,
                    handle=save_handle,
                )
                if bits == calibration_bitwidth:
                    setattr(expert, projection, qlayer)

        log_rco_timing(
            f"artifact_write:{expert_prefix}gate_up_pair",
            write_wall,
            write_cpu,
            device=self.device,
            details=f"bitwidths={','.join(str(bits) for bits in bitwidth_options)}",
        )

        handle.W = handle.layer.weight
        handle.H = None
        handle.num_samples = 0

    def _report_rco_expert_progress(
        self,
        block_id: int,
        expert_id: int,
        expert_count: int,
    ) -> None:
        completed = int(getattr(self, "_rco_experts_completed", 0)) + 1
        self._rco_experts_completed = completed
        total = int(getattr(self, "_rco_experts_total", 0))
        if total < 1 or (completed != total and completed % 8 != 0):
            return
        elapsed = max(time.perf_counter() - self._rco_experts_started, 0.001)
        rate = completed / elapsed
        remaining = max(0, total - completed) / rate
        def fmt(seconds: float) -> str:
            value = max(0, int(seconds))
            hours, rest = divmod(value, 3600)
            minutes, seconds_left = divmod(rest, 60)
            return f"{hours:02d}:{minutes:02d}:{seconds_left:02d}"
        print(
            f"[RCO PROGRESS] experts={completed}/{total} "
            f"({100.0 * completed / total:.1f}%) "
            f"current_layer={block_id + 1} current_expert={expert_id + 1}/{expert_count} "
            f"elapsed={fmt(elapsed)} ETA_expert_quantization={fmt(remaining)} "
            f"rate={rate:.2f} experts/s",
            flush=True,
        )

    def _quantize_cached_experts(
        self,
        block: nn.Module,
        block_id: int,
        activation_cache: dict,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
        skip_expert_ids: Optional[set[int]] = None,
    ) -> None:
        """Build one expert's Hessians at a time from the single-pass CPU cache."""
        device = self.device or next(block.parameters()).device
        gate_inputs = activation_cache["gate_inputs"]
        down_inputs = activation_cache["down_inputs"]
        gate_token_counts = activation_cache["gate_token_counts"]
        expert_count = block.experts.num_experts
        skip_expert_ids = set(skip_expert_ids or ())

        for expert_id, expert in enumerate(block.experts):
            expert_wall = time.perf_counter()
            expert_cpu = time.process_time()
            expert_prefix = f"{self.block_modules}.{block_id}.experts.{expert_id}."
            if expert_id in skip_expert_ids:
                if gate_token_counts[expert_id] == 0:
                    self._append_resumed_rtn_fallbacks(
                        block_id,
                        expert_id,
                        bitwidth_options,
                    )
                log_rco_timing(
                    f"expert_resume:layer{block_id}:expert{expert_id}",
                    expert_wall,
                    expert_cpu,
                    device=device,
                    details=f"routed_tokens={gate_token_counts[expert_id]}",
                )
                self._report_rco_expert_progress(block_id, expert_id, expert_count)
                if self.verbose:
                    from quant import dist_utils
                    dist_utils.print_on_main(
                        f"  Restored expert {expert_id + 1}/{expert_count}; quantization skipped."
                    )
                continue

            if gate_token_counts[expert_id] == 0:
                handles = {
                    f"{expert_prefix}gate_proj": self._create_handle(
                        bitwidth_options, expert.gate_proj
                    ),
                    f"{expert_prefix}up_proj": self._create_handle(
                        bitwidth_options, expert.up_proj
                    ),
                    f"{expert_prefix}down_proj": self._create_handle(
                        bitwidth_options, expert.down_proj
                    ),
                }
                self._quantize_expert_handles_with_rtn(
                    handles,
                    bitwidth_options,
                    calibration_bitwidth,
                    block_id,
                    expert_id,
                )
                del handles
            else:
                combined_layer = nn.Linear(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features * 2,
                    bias=False,
                    device="meta",
                    dtype=expert.gate_proj.weight.dtype,
                )
                combined_layer.weight = nn.Parameter(
                    torch.cat(
                        (
                            expert.gate_proj.weight.detach(),
                            expert.up_proj.weight.detach(),
                        ),
                        dim=0,
                    ),
                    requires_grad=False,
                )
                gate_up_handle = self._create_handle(bitwidth_options, combined_layer)
                down_handle = self._create_handle(bitwidth_options, expert.down_proj)

                hessian_wall = time.perf_counter()
                hessian_cpu = time.process_time()
                for activation in gate_inputs[expert_id]:
                    gate_up_handle.update(activation.to(device=device, non_blocking=False))
                for activation in down_inputs[expert_id]:
                    down_handle.update(activation.to(device=device, non_blocking=False))
                log_rco_timing(
                    f"expert_hessian_build:layer{block_id}:expert{expert_id}",
                    hessian_wall,
                    hessian_cpu,
                    device=device,
                    details=f"routed_tokens={gate_token_counts[expert_id]} gate_up_hessian_shared=1",
                )

                self._quantize_gate_up_pair(
                    gate_up_handle,
                    expert,
                    expert_prefix,
                    bitwidth_options,
                    calibration_bitwidth,
                )
                self._quantize_expert_handles_with_rtn(
                    {f"{expert_prefix}down_proj": down_handle},
                    bitwidth_options,
                    calibration_bitwidth,
                    block_id,
                    expert_id,
                )
                del gate_up_handle, down_handle, combined_layer

            gate_inputs[expert_id].clear()
            down_inputs[expert_id].clear()
            log_rco_timing(
                f"expert_total:layer{block_id}:expert{expert_id}",
                expert_wall,
                expert_cpu,
                device=device,
                details=f"routed_tokens={gate_token_counts[expert_id]}",
            )
            self._report_rco_expert_progress(block_id, expert_id, expert_count)
            if self.verbose and ((expert_id + 1) % 8 == 0 or expert_id + 1 == expert_count):
                from quant import dist_utils
                dist_utils.print_on_main(
                    f"  Quantized experts {expert_id + 1}/{expert_count} "
                    f"(single-pass activation cache)."
                )

        activation_cache.clear()
        del gate_inputs, down_inputs
        gc.collect()
        torch.cuda.empty_cache()

    def _forward_block_batch(
        self,
        block: nn.Module,
        block_id: int,
        args_batch: list,
        metadata_batch: list,
        shared_batch: list,
    ):
        device = self.device or next(block.parameters()).device
        kwargs_batch = [
            self._block_kwargs(block_id, metadata, shared)
            for metadata, shared in zip(metadata_batch, shared_batch)
        ]
        batched_kwargs = self._combine_batch_values(kwargs_batch)
        argument_count = len(args_batch[0])
        batched_args = tuple(
            torch.cat([args[index] for args in args_batch], dim=0)
            for index in range(argument_count)
        )
        device_args = to(batched_args, device=device)
        device_kwargs = to(batched_kwargs, device=device)
        output = maybe_first_element(block(*device_args, **device_kwargs))
        updated_states = self._split_batch_value(
            device_kwargs["shared_kv_states"], len(args_batch)
        )
        updated_states = [
            self._copy_shared_state_to_cpu(state) for state in updated_states
        ]
        return output, updated_states

    def _run_block_pass(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
    ) -> None:
        batch_size = self._calibration_batch_size()
        for start in range(0, len(input_args), batch_size):
            stop = min(start + batch_size, len(input_args))
            _, updated_states = self._forward_block_batch(
                block,
                block_id,
                input_args[start:stop],
                metadata[start:stop],
                shared_states[start:stop],
            )
            shared_states[start:stop] = updated_states

    def _capture_block_outputs(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
    ) -> list[torch.Tensor]:
        """Capture decoder-block outputs on a copy of the same KV-state inputs."""
        batch_size = self._calibration_batch_size()
        local_shared = [
            self._copy_shared_state_to_cpu(state) for state in shared_states
        ]
        outputs = []
        for start in range(0, len(input_args), batch_size):
            stop = min(start + batch_size, len(input_args))
            args_batch = input_args[start:stop]
            output, updated_states = self._forward_block_batch(
                block,
                block_id,
                args_batch,
                metadata[start:stop],
                local_shared[start:stop],
            )
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Decoder layer {block_id} reference pass did not return a tensor."
                )
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(
                    f"Decoder layer {block_id} reference pass produced NaN/Inf."
                )
            offset = 0
            for sample_args in args_batch:
                sample_count = int(sample_args[0].shape[0])
                outputs.append(
                    output[offset:offset + sample_count].detach().to("cpu").contiguous()
                )
                offset += sample_count
            local_shared[start:stop] = updated_states
        return outputs

    @staticmethod
    def _new_output_metric() -> dict:
        return {
            "elements": 0,
            "squared_error_sum": 0.0,
            "reference_squared_sum": 0.0,
            "candidate_squared_sum": 0.0,
            "dot_product_sum": 0.0,
            "max_abs_error": 0.0,
        }

    @staticmethod
    def _update_output_metric(metric: dict, reference: torch.Tensor, candidate: torch.Tensor) -> None:
        reference = reference.detach().to(device=candidate.device, dtype=torch.float32)
        candidate = candidate.detach().to(dtype=torch.float32)
        delta = candidate - reference
        metric["elements"] += int(delta.numel())
        metric["squared_error_sum"] += float(delta.square().sum().item())
        metric["reference_squared_sum"] += float(reference.square().sum().item())
        metric["candidate_squared_sum"] += float(candidate.square().sum().item())
        metric["dot_product_sum"] += float((reference * candidate).sum().item())
        metric["max_abs_error"] = max(
            metric["max_abs_error"],
            float(delta.abs().max().item()) if delta.numel() else 0.0,
        )

    @staticmethod
    def _finish_output_metric(metric: dict) -> dict:
        elements = int(metric["elements"])
        if elements < 1:
            raise RuntimeError("Cannot finalize an empty layer-output quality metric.")
        squared_error = float(metric["squared_error_sum"])
        reference_squared = float(metric["reference_squared_sum"])
        candidate_squared = float(metric["candidate_squared_sum"])
        denominator = (reference_squared * candidate_squared) ** 0.5
        return {
            "elements": elements,
            "mse": squared_error / elements,
            "rmse": squared_error ** 0.5 / (elements ** 0.5),
            "relative_l2": (
                squared_error ** 0.5 / reference_squared ** 0.5
                if reference_squared > 0 else None
            ),
            "cosine_similarity": (
                float(metric["dot_product_sum"]) / denominator
                if denominator > 0 else None
            ),
            "max_abs_error": float(metric["max_abs_error"]),
        }

    def _capture_gsq_seeded_references(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
    ) -> dict | None:
        """Compare GSQ and FP32 block outputs before RCO modifies GSQ weights."""
        if os.environ.get("RCO_GSQ_INPUT", "0") != "1":
            return None
        base_model_path = os.environ.get("RCO_GSQ_BASE_MODEL")
        if not base_model_path:
            raise RuntimeError(
                "RCO_GSQ_INPUT=1 requires RCO_GSQ_BASE_MODEL for the FP32 reference."
            )
        overlay_stream = getattr(self.model, "_rco_stream_loader", None)
        if overlay_stream is None:
            raise RuntimeError(
                "GSQ-seeded quality comparison requires the layer-streamed RCO loader."
            )

        try:
            from integration.rco_streaming import Gemma4SafetensorsStream
        except ImportError:
            from rco_streaming import Gemma4SafetensorsStream

        module_name = f"{self.block_modules}.{block_id}"
        if module_name not in overlay_stream.loaded_modules:
            raise RuntimeError(
                f"GSQ overlay layer is not resident before quality capture: {module_name}"
            )

        # The overlay and original checkpoint share the same model structure.
        # Swap only the active layer's weights to avoid constructing a second model.
        model_dtype = next(self.model.parameters()).dtype
        base_stream = Gemma4SafetensorsStream(
            self.model,
            base_model_path,
            model_dtype,
        )
        overlay_stream.release_module(module_name)
        try:
            base_stream.load_decoder_layer(block_id, self.device)
            fp32_outputs = self._capture_block_outputs(
                block, block_id, input_args, metadata, shared_states
            )
        finally:
            if module_name in base_stream.loaded_modules:
                base_stream.release_module(module_name)
            overlay_stream.load_decoder_layer(block_id, self.device)

        gsq_outputs = self._capture_block_outputs(
            block, block_id, input_args, metadata, shared_states
        )
        if len(fp32_outputs) != len(gsq_outputs) or len(gsq_outputs) != len(input_args):
            raise RuntimeError("GSQ/FP32 quality reference sample counts do not match.")

        metric = self._new_output_metric()
        for reference, candidate in zip(fp32_outputs, gsq_outputs):
            self._update_output_metric(metric, reference, candidate)
        return {
            "fp32_outputs": fp32_outputs,
            "gsq_outputs": gsq_outputs,
            "gsq_vs_fp32": self._finish_output_metric(metric),
            "samples": len(gsq_outputs),
        }

    def _replay_quantized_block(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
        quality_references: dict | None = None,
    ) -> None:
        batch_size = self._calibration_batch_size()
        hybrid_vs_gsq = self._new_output_metric() if quality_references else None
        hybrid_vs_fp32 = self._new_output_metric() if quality_references else None
        for start in range(0, len(input_args), batch_size):
            stop = min(start + batch_size, len(input_args))
            args_batch = input_args[start:stop]
            output, updated_states = self._forward_block_batch(
                block,
                block_id,
                args_batch,
                metadata[start:stop],
                shared_states[start:stop],
            )
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Decoder layer {block_id} replay did not return a tensor."
                )
            expected_shape = (
                sum(int(args[0].shape[0]) for args in args_batch),
                *tuple(args_batch[0][0].shape[1:]),
            )
            if tuple(output.shape) != expected_shape:
                raise RuntimeError(
                    f"Decoder layer {block_id} replay shape mismatch: "
                    f"expected {expected_shape}, got {tuple(output.shape)}."
                )
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(
                    f"Decoder layer {block_id} replay produced NaN or Inf values."
                )

            if quality_references is not None:
                gsq_reference = torch.cat(
                    [
                        quality_references["gsq_outputs"][sample_idx]
                        for sample_idx in range(start, stop)
                    ],
                    dim=0,
                ).to(device=output.device)
                fp32_reference = torch.cat(
                    [
                        quality_references["fp32_outputs"][sample_idx]
                        for sample_idx in range(start, stop)
                    ],
                    dim=0,
                ).to(device=output.device)
                if tuple(gsq_reference.shape) != tuple(output.shape):
                    raise RuntimeError(
                        f"GSQ/RCO quality shape mismatch: "
                        f"{tuple(gsq_reference.shape)} != {tuple(output.shape)}"
                    )
                if tuple(fp32_reference.shape) != tuple(output.shape):
                    raise RuntimeError(
                        f"FP32/RCO quality shape mismatch: "
                        f"{tuple(fp32_reference.shape)} != {tuple(output.shape)}"
                    )
                self._update_output_metric(hybrid_vs_gsq, gsq_reference, output)
                self._update_output_metric(hybrid_vs_fp32, fp32_reference, output)

            offset = 0
            for local_index, sample_idx in enumerate(range(start, stop)):
                hidden = args_batch[local_index][0]
                sample_count = int(hidden.shape[0])
                sample_output = output[offset:offset + sample_count]
                offset += sample_count
                self._rtn_replay_records.append({
                    "decoder_layer": int(block_id),
                    "sample_index": int(sample_idx),
                    "shape": [int(value) for value in sample_output.shape],
                    "dtype": str(sample_output.dtype).replace("torch.", ""),
                    "finite": True,
                })
                if self.cpu_offload_activations:
                    sample_output = sample_output.cpu()
                updated = list(input_args[sample_idx])
                updated[0].data = sample_output
                input_args[sample_idx] = tuple(updated)
                shared_states[sample_idx] = updated_states[local_index]

        if quality_references is not None:
            self._gsq_rco_quality = {
                "schema_version": 1,
                "status": "PASS",
                "decoder_layer": int(block_id),
                "seed_model": "GSQ",
                "candidate_model": "GSQ->RCO",
                "samples": int(quality_references["samples"]),
                "rco_calibration_bitwidth": int(self._calibration_bitwidth),
                "rco_candidate_bitwidths": [
                    int(bits) for bits in self._rtn_bitwidth_options
                ],
                "evaluation_protocol": (
                    "Decoder-block output reconstruction on the same C4 calibration "
                    "sequences and identical layer inputs; this is not end-to-end perplexity."
                ),
                "gsq_vs_fp32": quality_references["gsq_vs_fp32"],
                "gsq_rco_vs_gsq": self._finish_output_metric(hybrid_vs_gsq),
                "gsq_rco_vs_fp32": self._finish_output_metric(hybrid_vs_fp32),
                "quality_interpretation": {
                    "gsq_rco_closer_to_fp32": (
                        self._finish_output_metric(hybrid_vs_fp32)["relative_l2"]
                        < quality_references["gsq_vs_fp32"]["relative_l2"]
                    ),
                    "lower_relative_l2_is_better": True,
                },
                "gsq_run_id": os.environ.get("RCO_GSQ_RUN_ID"),
                "base_model": os.environ.get("RCO_GSQ_BASE_MODEL"),
                "calibration_dataset": os.environ.get("RCO_CALIBRATION_DATA", "c4"),
                "calibration_tokens": int(os.environ.get("RCO_CALIBRATION_TOKENS", "32768")),
                "sequence_length": int(os.environ.get("RCO_SEQUENCE_LENGTH", "512")),
            }
            if not hasattr(self, "_gsq_rco_quality_records"):
                self._gsq_rco_quality_records = []
            self._gsq_rco_quality_records.append(self._gsq_rco_quality)

    def _quant_group(
        self,
        handles: Dict[str, object],
        bitwidth_options: List[int],
        calibration_bitwidth: int,
    ) -> None:
        from quant.quant_utils import QLinear
        from quant.qparams import save_qparams

        for handle_name, handle in handles.items():
            quant_wall = time.perf_counter()
            quant_cpu = time.process_time()
            if self.verbose:
                from quant import dist_utils
                dist_utils.print_on_main(f"Quantizing {handle_name}")
            qweight_dict, scale_dict, zero_dict, perm = handle.quantize(bitwidth_options)
            method = "rtn" if isinstance(handle, ZeroTokenRTNHandle) else "fastobq"
            log_rco_timing(
                f"{method}:{handle_name}",
                quant_wall,
                quant_cpu,
                device=self.device,
            )

            write_wall = time.perf_counter()
            write_cpu = time.process_time()
            layer_save_dir = os.path.join(self.save_dir, handle_name)
            os.makedirs(layer_save_dir, exist_ok=True)
            for bits in bitwidth_options:
                qlayer = QLinear(
                    qweight_dict[bits],
                    scale_dict[bits],
                    zero_dict[bits],
                    bias=handle.layer.bias,
                    perm=perm,
                    bits=8 if bits > 4 else 4,
                )
                dequantized_weight = qlayer.get_weight()
                self._atomic_torch_save(
                    dequantized_weight.cpu(),
                    os.path.join(layer_save_dir, f"{int(bits)}.pth"),
                )
                self._atomic_save_qparams(
                    save_qparams,
                    layer_save_dir,
                    bits=int(bits),
                    qweight=qweight_dict[bits],
                    scales=scale_dict[bits],
                    zeros=zero_dict[bits],
                    perm=perm,
                    handle=handle,
                )
                if bits == calibration_bitwidth:
                    parent_name, child_name = handle_name.rsplit(".", 1)
                    parent_module = self.model.get_submodule(parent_name)
                    setattr(parent_module, child_name, qlayer)
            log_rco_timing(
                f"artifact_write:{handle_name}",
                write_wall,
                write_cpu,
                device=self.device,
                details=f"bitwidths={','.join(str(bits) for bits in bitwidth_options)}",
            )

            # Drop the Hessian without flushing the CUDA caching allocator for
            # every projection. The allocator reuses this memory for the next one.
            base_handle = getattr(handle, "_handle", handle)
            base_handle.W = base_handle.layer.weight
            base_handle.H = None
            base_handle.num_samples = 0

    def _collect_handles(
        self,
        block: nn.Module,
        block_id: int,
        prefix: str,
        regex: str,
        bitwidth_options: List[int],
        input_args: list,
        metadata: list,
        shared_states: list,
    ):
        layer_prefix = f"{self.block_modules}.{block_id}."
        layers = select_layers(self.model, layer_prefix, regex, LINEAR_LAYERS)
        if not layers:
            raise RuntimeError(
                f"No RCO linear layers matched {regex!r} in decoder block {block_id}."
            )

        handles, hooks = self._prepare_hooks_and_handles(bitwidth_options, layers)
        calibration_shared_states = [dict(state) for state in shared_states]
        try:
            self._run_block_pass(
                block, block_id, input_args, metadata, calibration_shared_states
            )
        finally:
            for hook in hooks.values():
                hook.remove()

        missing = [name for name, handle in handles.items() if handle.H is None]
        if missing:
            sample = ", ".join(missing[:4])
            raise RuntimeError(
                "No routed calibration activations were collected for these RCO "
                f"modules: {sample}. Increase --calibration_tokens or use a "
                "different official RCO calibration dataset."
            )

        self._quant_group(handles, bitwidth_options, self._calibration_bitwidth)
        del handles, hooks

    def _quantize_expert_handles_with_rtn(
        self,
        handles: Dict[str, object],
        bitwidth_options: List[int],
        calibration_bitwidth: int,
        block_id: int,
        expert_id: int,
    ) -> None:
        """Use RTN only for expert projections that received zero activations."""
        calibrated_handles = {}
        zero_token_handles = {}
        pending_records = []

        for name, handle in handles.items():
            if handle.H is None:
                sample_count = int(getattr(handle, "num_samples", 0))
                if sample_count != 0:
                    raise RuntimeError(
                        f"Inconsistent FastOBQ state for {name}: H is missing but "
                        f"num_samples={sample_count}. Refusing the RTN fallback."
                    )
                zero_token_handles[name] = ZeroTokenRTNHandle(handle)
                pending_records.append({
                    "module_name": name,
                    "decoder_layer": int(block_id),
                    "expert_id": int(expert_id),
                    "projection": name.rsplit(".", 1)[-1],
                    "method": "RTN",
                    "calibration_tokens": 0,
                    "calibration_samples": 0,
                    "weight_shape": [int(value) for value in handle.W_shape],
                    "weight_dtype": str(handle.W_dtype).replace("torch.", ""),
                    "group_size": int(handle.group_size or handle.d_col),
                    "bitwidths": [int(bits) for bits in bitwidth_options],
                    "candidate_files": [
                        os.path.join(self.save_dir, name, f"{int(bits)}.pth")
                        for bits in bitwidth_options
                    ],
                    "qparams_files": [
                        os.path.join(self.save_dir, name, f"{int(bits)}_qparams.pt")
                        for bits in bitwidth_options
                    ],
                })
            else:
                calibrated_handles[name] = handle

        if calibrated_handles:
            self._quant_group(
                calibrated_handles, bitwidth_options, calibration_bitwidth
            )
        if zero_token_handles:
            self._quant_group(
                zero_token_handles, bitwidth_options, calibration_bitwidth
            )
            self._rtn_fallback_records.extend(pending_records)

    def _write_rtn_fallback_report(
        self, bitwidth_options: List[int], calibration_bitwidth: int
    ) -> None:
        """Atomically write a machine-readable report after a successful run."""
        from quant import dist_utils

        if not dist_utils.is_main():
            return

        records = list(self._rtn_fallback_records)
        report_path = os.environ.get(
            "RCO_RTN_REPORT_PATH",
            os.path.join(self.save_dir, "rtn-fallback-report.json"),
        )
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        completed_at = datetime.now(timezone.utc)
        started_at = self._rtn_started_at
        report = {
            "schema_version": 1,
            "status": "PASS",
            "method": "RTN",
            "algorithm": "RCO FastOBQ with zero-token RTN fallback",
            "input_mode": (
                "GSQ-inline"
                if os.environ.get("RCO_INLINE_GSQ", "0") == "1"
                else (
                    "GSQ-seeded"
                    if os.environ.get("RCO_GSQ_INPUT", "0") == "1"
                    else "original-model"
                )
            ),
            "gsq_run_id": os.environ.get("RCO_GSQ_RUN_ID"),
            "gsq_inline": (
                {
                    "run_id": os.environ.get("RCO_GSQ_RUN_ID"),
                    "checkpoint_dir": os.environ.get("GSQ_RUN_DIR"),
                    "layerwise": True,
                }
                if os.environ.get("RCO_INLINE_GSQ", "0") == "1"
                else None
            ),
            "model": getattr(self.model.config, "_name_or_path", None),
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "duration_seconds": round(time.perf_counter() - self._rtn_started_clock, 6),
            "quantization": {
                "bitwidths": [int(bits) for bits in bitwidth_options],
                "calibration_bitwidth": int(calibration_bitwidth),
            },
            "run_scope": {
                "decoder_layer_limit": getattr(self, "_rtn_max_layers", None),
                "decoder_layers_replayed": sorted({
                    item["decoder_layer"]
                    for item in getattr(self, "_rtn_replay_records", [])
                }),
                "expert_layers": sorted(
                    int(layer)
                    for layer in getattr(self, "_rco_expert_layers", [])
                ),
                "replay_samples": len(getattr(self, "_rtn_replay_records", [])),
            },
            "replay_validation": getattr(self, "_rtn_replay_records", []),
            "quality_comparison": getattr(self, "_gsq_rco_quality", None),
            "quality_comparison_by_layer": getattr(self, "_gsq_rco_quality_records", []),
            "summary": {
                "fallback_modules": len(records),
                "fallback_experts": len({
                    (item["decoder_layer"], item["expert_id"]) for item in records
                }),
                "zero_token_modules": sum(
                    1 for item in records if item["calibration_tokens"] == 0
                ),
            },
            "fallbacks": records,
        }
        temporary_path = f"{report_path}.{os.getpid()}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2, sort_keys=True)
            report_file.write("\n")
            report_file.flush()
            os.fsync(report_file.fileno())
        os.replace(temporary_path, report_path)
        print(
            f"[RCO RTN] Report: {report_path} "
            f"(fallback_modules={len(records)}, "
            f"fallback_experts={report['summary']['fallback_experts']})",
            flush=True,
        )

    @torch.no_grad()
    def quantize(self, bitwidth_options: List[int], calibration_bitwidth: int):
        resume_value = os.environ.get("RCO_RESUME", "0")
        if resume_value not in {"0", "1"}:
            raise ValueError(f"RCO_RESUME must be 0 or 1, got {resume_value!r}.")
        self._rco_resume_enabled = resume_value == "1"

        quantize_wall = time.perf_counter()
        quantize_cpu = time.process_time()
        device = self.device or next(self.model.parameters()).device
        self._calibration_bitwidth = int(calibration_bitwidth)
        self._rtn_bitwidth_options = sorted(int(bits) for bits in bitwidth_options)
        self._rtn_fallback_records = []
        self._rtn_started_at = datetime.now(timezone.utc)
        self._rtn_started_clock = time.perf_counter()

        blocks = self._get_submodule(self.block_modules)
        max_layers_value = os.environ.get("RCO_MAX_LAYERS")
        max_layers = None
        if max_layers_value is not None:
            try:
                max_layers = int(max_layers_value)
            except ValueError as error:
                raise ValueError(
                    f"RCO_MAX_LAYERS must be a positive integer, got {max_layers_value!r}."
                ) from error
            if max_layers < 1 or max_layers > len(blocks):
                raise ValueError(
                    f"RCO_MAX_LAYERS must be between 1 and {len(blocks)}, got {max_layers}."
                )
        self._rtn_max_layers = max_layers
        active_blocks = blocks[:max_layers] if max_layers is not None else blocks
        moe_layers = [
            block for block in active_blocks
            if bool(getattr(block, "enable_moe_block", False))
        ]
        expert_count = len(moe_layers[0].experts) if moe_layers else 0
        self._rco_experts_completed = 0
        self._rco_experts_total = len(moe_layers) * expert_count
        self._rco_experts_started = time.perf_counter()
        if self._rco_experts_total:
            print(
                f"[RCO PROGRESS] planned_experts={self._rco_experts_total} "
                f"moe_layers={len(moe_layers)} experts_per_layer={expert_count}",
                flush=True,
            )
        self._rtn_replay_records = []
        self._gsq_rco_quality = None
        self._gsq_rco_quality_records = []
        self._ensure_resume_manifest(bitwidth_options, calibration_bitwidth)
        if self._rco_resume_enabled:
            print(
                "[RCO RESUME] Enabled: complete experts will be restored and skipped; "
                "partial expert artifacts will be rebuilt.",
                flush=True,
            )
        if max_layers is not None:
            print(
                f"[RCO] Limiting quantization to the first {max_layers} decoder layer(s).",
                flush=True,
            )

        stream_loader = getattr(self.model, "_rco_stream_loader", None)
        if stream_loader is None:
            blocks[0] = blocks[0].to(device)

        language_model = self._language_model()
        language_model_path = self._language_model_path()
        language_prefix = f"{language_model_path}." if language_model_path else ""
        pre_block_names = list(self.pre_block_modules)
        pre_block_names.append(f"{language_prefix}rotary_emb")
        if getattr(language_model, "hidden_size_per_layer_input", 0):
            pre_block_names.extend(
                [
                    f"{language_prefix}embed_tokens_per_layer",
                    f"{language_prefix}per_layer_model_projection",
                    f"{language_prefix}per_layer_projection_norm",
                ]
            )
        pre_blocks = []
        seen_pre_blocks = set()
        for name in pre_block_names:
            if name in seen_pre_blocks:
                continue
            seen_pre_blocks.add(name)
            try:
                pre_blocks.append(self._get_submodule(name))
            except AttributeError:
                # Optional Gemma 4 PLE modules are absent when PLE is disabled.
                if name in self.pre_block_modules:
                    raise
        if not blocks:
            raise RuntimeError(f"No decoder blocks found at {self.block_modules!r}.")

        for module in pre_blocks:
            module.to(device)

        config_objects = [self.model.config]
        text_config = getattr(self.model.config, "text_config", None)
        if text_config is not None:
            config_objects.append(text_config)
        cache_values = [(cfg, getattr(cfg, "use_cache", None)) for cfg in config_objects]
        for cfg, value in cache_values:
            if value is not None:
                cfg.use_cache = False

        capture_wall = time.perf_counter()
        capture_cpu = time.process_time()
        collector = InputCollector(blocks[0], cpu_offload=self.cpu_offload_activations)
        blocks[0] = collector
        token_batches = []
        try:
            for input_args, input_kwargs in self.data_loader:
                if "input_ids" not in input_kwargs:
                    raise ValueError(
                        "Gemma 4 RCO calibration expects input_ids in each calibration batch."
                    )
                token_batches.append(input_kwargs["input_ids"].detach().cpu())
                try:
                    self.model(
                        *to(input_args, device=device),
                        **to(input_kwargs, device=device),
                    )
                except ForwardInterrupt:
                    pass
        finally:
            blocks[0] = collector.module
        log_rco_timing(
            "initial_embedding_to_block0_capture",
            capture_wall,
            capture_cpu,
            device=device,
            details=f"sequences={len(token_batches)}",
        )

        captured_args = collector.input_args
        if len(captured_args) != len(token_batches):
            raise RuntimeError(
                f"Gemma 4 calibration capture mismatch: got {len(captured_args)} "
                f"block inputs for {len(token_batches)} token batches."
            )

        # Gemma4TextModel passes per_layer_input as the second positional
        # decoder-layer argument. It is rebuilt from input_ids below, so keep
        # only hidden_states to avoid passing per_layer_input twice.
        input_args = []
        for captured in captured_args:
            if not captured:
                raise RuntimeError("Gemma 4 input collector captured no hidden_states.")
            input_args.append((captured[0],))

        metadata_wall = time.perf_counter()
        metadata_cpu = time.process_time()
        metadata = []
        for sample_idx, token_ids in enumerate(token_batches):
            hidden = input_args[sample_idx][0].to(device)
            ids = token_ids.to(device)
            pos, rope, masks, ple = self._prepare_layer_metadata(ids, hidden)
            metadata.append({
                "position_ids": pos.detach().cpu(),
                "position_embeddings": {
                    key: tuple(value.detach().cpu() for value in pair)
                    for key, pair in rope.items()
                },
                "attention_masks": {
                    key: (value.detach().cpu() if value is not None else None)
                    for key, value in masks.items()
                },
                "per_layer_inputs": ple.detach().cpu() if ple is not None else None,
            })

        log_rco_timing(
            "calibration_metadata",
            metadata_wall,
            metadata_cpu,
            device=device,
            details=f"sequences={len(metadata)}",
        )

        if stream_loader is not None:
            for name, module in zip(pre_block_names, pre_blocks):
                if name in stream_loader.loaded_modules:
                    stream_loader.release_module(name)
                else:
                    module.to(device="meta")
            # The output head is tied to the input embedding and is not used by RCO.
            self.model.get_submodule("lm_head").to(device="meta")
        elif self.cpu_offload_modules:
            for module in pre_blocks:
                module.cpu()

        shared_states = [{} for _ in input_args]
        for block_id, block in enumerate(blocks):
            if self._rtn_max_layers is not None and block_id >= self._rtn_max_layers:
                break
            if self.verbose:
                from quant import dist_utils
                dist_utils.print_on_main(
                    f"Processing Gemma 4 decoder block {block_id + 1}/{len(blocks)}."
                )

            layer_wall = time.perf_counter()
            layer_cpu = time.process_time()
            if stream_loader is not None and block_id > 0:
                stream_loader.load_decoder_layer(block_id, device)

            quality_references = None
            if os.environ.get("RCO_GSQ_INPUT", "0") == "1":
                quality_references = self._capture_gsq_seeded_references(
                    block,
                    block_id,
                    input_args,
                    metadata,
                    shared_states,
                )

            if bool(getattr(block, "enable_moe_block", False)):
                unfuse_gemma4_block(block)

            block = block.to(device)
            prefix = f"{self.block_modules}.{block_id}."

            # Keep attention and dense MLP weights at their original precision
            # when the final GGUF profile pins them to Q8_0.
            experts_only = os.environ.get("RCO_EXPERTS_ONLY", "0") == "1"
            if not experts_only:
                non_expert_regex = rf"^(?!.*\.experts\.)(?:{self.quantizable_modules})"
                self._collect_handles(
                    block,
                    block_id,
                    prefix,
                    non_expert_regex,
                    bitwidth_options,
                    input_args,
                    metadata,
                    shared_states,
                )

            if isinstance(getattr(block, "experts", None), Gemma4UnfusedExperts):
                resumed_experts = set()
                if self._rco_resume_enabled:
                    resumed_experts = self._prepare_resumed_experts(
                        block,
                        block_id,
                        bitwidth_options,
                        calibration_bitwidth,
                        device,
                    )
                activation_cache = self._capture_expert_activations(
                    block,
                    block_id,
                    input_args,
                    metadata,
                    shared_states,
                    skip_expert_ids=resumed_experts,
                )
                self._quantize_cached_experts(
                    block,
                    block_id,
                    activation_cache,
                    bitwidth_options,
                    calibration_bitwidth,
                    skip_expert_ids=resumed_experts,
                )

            # Replay the quantized block in calibration microbatches. This keeps
            # the full sequence workload on the GPU without creating a full-model copy.
            replay_wall = time.perf_counter()
            replay_cpu = time.process_time()
            self._replay_quantized_block(
                block,
                block_id,
                input_args,
                metadata,
                shared_states,
                quality_references=quality_references,
            )
            log_rco_timing(
                f"quantized_block_replay:layer{block_id}",
                replay_wall,
                replay_cpu,
                device=device,
                details=f"replay_samples={len(input_args)} batch_size={self._calibration_batch_size()}",
            )

            if stream_loader is not None:
                stream_loader.release_module(f"{self.block_modules}.{block_id}")
            elif self.cpu_offload_modules:
                block.cpu()
            log_rco_timing(
                f"decoder_layer_total:layer{block_id}",
                layer_wall,
                layer_cpu,
                device=device,
            )
            del block
            gc.collect()
            torch.cuda.empty_cache()

        for cfg, value in cache_values:
            if value is not None:
                cfg.use_cache = value

        if os.environ.get("RCO_GSQ_INPUT", "0") == "1":
            expected_quality_layers = (
                max_layers if max_layers is not None else len(blocks)
            )
            quality_layers = [
                int(item["decoder_layer"])
                for item in self._gsq_rco_quality_records
            ]
            if quality_layers != list(range(expected_quality_layers)):
                raise RuntimeError(
                    "GSQ-seeded RCO run has incomplete layer-quality records: "
                    f"found {quality_layers}, expected {list(range(expected_quality_layers))}."
                )

        report_wall = time.perf_counter()
        report_cpu = time.process_time()
        self._write_rtn_fallback_report(bitwidth_options, calibration_bitwidth)
        log_rco_timing(
            "rtn_report_write",
            report_wall,
            report_cpu,
            device=device,
        )
        log_rco_timing(
            "quantize_total",
            quantize_wall,
            quantize_cpu,
            device=device,
            details=f"replay_records={len(self._rtn_replay_records)}",
        )
