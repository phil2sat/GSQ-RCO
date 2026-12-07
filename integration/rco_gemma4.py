"""RCO support for Gemma 4 hybrid-attention models with fused MoE experts.

The quantizer keeps the upstream RCO FastOBQ/QLinear/qparams pipeline. It
calibrates configurable groups of MoE experts in each decoder-block pass to
reduce repeated full-block execution while bounding concurrent Hessian memory.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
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
        self.calibration_expert_ids = None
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
            if (
                self.calibration_expert_ids is not None
                and expert_id not in self.calibration_expert_ids
            ):
                continue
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
        if model.config.model_type == "gemma4":
            return model.model.language_model.layers
        return original["get_layers"](model)

    def get_lm_head(model):
        if model.config.model_type == "gemma4":
            modules = nn.ModuleList()
            norm = model.model.language_model.norm
            if norm is not None:
                modules.append(norm)
            modules.append(model.lm_head)
            return modules
        return original["get_lm_head"](model)

    def get_transformer_block_class(model):
        if model.config.model_type == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer
            return Gemma4TextDecoderLayer
        return original["get_transformer_block_class"](model)

    def get_mlp_layer_name(model):
        if model.config.model_type == "gemma4":
            return "mlp"
        return original["get_mlp_layer_name"](model)

    def get_attn_layer_name(model):
        if model.config.model_type == "gemma4":
            return "self_attn"
        return original["get_attn_layer_name"](model)

    def get_lm_logits(hidden_states, model):
        if model.config.model_type == "gemma4":
            text_config = getattr(model.config, "text_config", model.config)
            hidden_states = model.model.language_model.norm(hidden_states)
            logits = model.lm_head(hidden_states)
            softcap = getattr(text_config, "final_logit_softcapping", None)
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            return logits
        return original["get_lm_logits"](hidden_states, model)

    def get_hidden_size(model):
        if model.config.model_type == "gemma4":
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

    def _language_model(self):
        if self.model.config.model_type != "gemma4":
            raise ValueError("Gemma4Quantizer requires a Gemma 4 model.")
        return self.model.model.language_model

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

    def _capture_expert_activations(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
    ) -> dict:
        """Run the block once and retain routed expert inputs in bounded host RAM."""
        expert_count = block.experts.num_experts
        gate_inputs = [[] for _ in range(expert_count)]
        down_inputs = [[] for _ in range(expert_count)]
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

        for expert_id, expert in enumerate(block.experts):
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

        gate_token_counts = [sum(int(batch.shape[0]) for batch in batches) for batches in gate_inputs]
        down_token_counts = [sum(int(batch.shape[0]) for batch in batches) for batches in down_inputs]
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
                f"captured_gib={captured_bytes / (1024**3):.2f}"
            ),
        )
        print(
            f"[RCO] Layer {block_id}: one calibration pass captured "
            f"{captured_bytes / (1024**3):.2f} GiB for {active_experts}/{expert_count} "
            f"routed experts.",
            flush=True,
        )
        return {
            "gate_inputs": gate_inputs,
            "down_inputs": down_inputs,
            "gate_token_counts": gate_token_counts,
            "captured_bytes": captured_bytes,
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
                torch.save(
                    qlayer.get_weight().cpu(),
                    os.path.join(layer_save_dir, f"{int(bits)}.pth"),
                )
                save_qparams(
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

    def _quantize_cached_experts(
        self,
        block: nn.Module,
        block_id: int,
        activation_cache: dict,
        bitwidth_options: List[int],
        calibration_bitwidth: int,
    ) -> None:
        """Build one expert's Hessians at a time from the single-pass CPU cache."""
        device = self.device or next(block.parameters()).device
        gate_inputs = activation_cache["gate_inputs"]
        down_inputs = activation_cache["down_inputs"]
        gate_token_counts = activation_cache["gate_token_counts"]
        expert_count = block.experts.num_experts

        for expert_id, expert in enumerate(block.experts):
            expert_wall = time.perf_counter()
            expert_cpu = time.process_time()
            expert_prefix = f"{self.block_modules}.{block_id}.experts.{expert_id}."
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

    def _resolve_expert_group_size(self, block_id: int, expert_count: int) -> int:
        requested = os.environ.get("RCO_EXPERT_CALIBRATION_GROUP_SIZE", "auto").strip().lower()
        if requested != "auto":
            try:
                group_size = int(requested)
            except ValueError as error:
                raise ValueError(
                    "RCO_EXPERT_CALIBRATION_GROUP_SIZE must be a positive integer or 'auto'."
                ) from error
            if group_size < 1:
                raise ValueError(
                    "RCO_EXPERT_CALIBRATION_GROUP_SIZE must be a positive integer or 'auto'."
                )
            return min(group_size, expert_count)

        expert_prefix = f"{self.block_modules}.{block_id}.experts.0."
        expert_layers = select_layers(
            self.model, expert_prefix, self.quantizable_modules, LINEAR_LAYERS
        )
        if not expert_layers:
            raise RuntimeError(f"Cannot estimate Hessian memory for {expert_prefix}")
        hessian_bytes_per_expert = sum(
            int(layer.weight[0].numel()) ** 2 * 4
            for layer in expert_layers.values()
        )
        device = torch.device(self.device or "cuda:0")
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        reserve_gib = float(os.environ.get("RCO_EXPERT_HESSIAN_RESERVED_GIB", "4"))
        usable_bytes = max(0, free_bytes - int(reserve_gib * 1024**3))
        estimated_group = max(1, min(expert_count, usable_bytes // hessian_bytes_per_expert))
        if estimated_group < expert_count:
            estimated_group = max(1, (estimated_group // 8) * 8)
        estimated_gib = estimated_group * hessian_bytes_per_expert / (1024**3)
        print(
            f"[RCO] Hessian-aware expert grouping: group_size={estimated_group}, "
            f"estimated_hessian_gib={estimated_gib:.2f}, "
            f"free_vram_gib={free_bytes / (1024**3):.2f}, "
            f"reserved_gib={reserve_gib:.2f}, "
            f"gpu_total_gib={total_bytes / (1024**3):.2f}",
            flush=True,
        )
        return estimated_group

    def _replay_quantized_block(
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
            log_rco_timing(
                f"fastobq:{handle_name}",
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
                torch.save(
                    dequantized_weight.cpu(),
                    os.path.join(layer_save_dir, f"{int(bits)}.pth"),
                )
                save_qparams(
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
                "replay_samples": len(getattr(self, "_rtn_replay_records", [])),
            },
            "replay_validation": getattr(self, "_rtn_replay_records", []),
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
        quantize_wall = time.perf_counter()
        quantize_cpu = time.process_time()
        device = self.device or next(self.model.parameters()).device
        self._calibration_bitwidth = calibration_bitwidth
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
        self._rtn_replay_records = []
        if max_layers is not None:
            print(
                f"[RCO] Limiting quantization to the first {max_layers} decoder layer(s).",
                flush=True,
            )

        stream_loader = getattr(self.model, "_rco_stream_loader", None)
        if stream_loader is None:
            blocks[0] = blocks[0].to(device)

        language_model = self._language_model()
        pre_block_names = list(self.pre_block_modules)
        pre_block_names.append("model.language_model.rotary_emb")
        if getattr(language_model, "hidden_size_per_layer_input", 0):
            pre_block_names.extend(
                [
                    "model.language_model.embed_tokens_per_layer",
                    "model.language_model.per_layer_model_projection",
                    "model.language_model.per_layer_projection_norm",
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
                activation_cache = self._capture_expert_activations(
                    block,
                    block_id,
                    input_args,
                    metadata,
                    shared_states,
                )
                self._quantize_cached_experts(
                    block,
                    block_id,
                    activation_cache,
                    bitwidth_options,
                    calibration_bitwidth,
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
