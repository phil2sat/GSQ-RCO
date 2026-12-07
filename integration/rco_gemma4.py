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
        expert.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False,
                                     device=gate_up.device, dtype=gate_up.dtype)
        expert.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False,
                                   device=gate_up.device, dtype=gate_up.dtype)
        expert.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False,
                                     device=down.device, dtype=down.dtype)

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

    def _run_block_pass(
        self,
        block: nn.Module,
        block_id: int,
        input_args: list,
        metadata: list,
        shared_states: list,
    ) -> None:
        device = self.device or next(block.parameters()).device
        for sample_idx, args in enumerate(input_args):
            layer_kwargs = self._block_kwargs(
                block_id, metadata[sample_idx], shared_states[sample_idx]
            )
            device_kwargs = to(layer_kwargs, device=device)
            output = block(*to(args, device=device), **device_kwargs)
            maybe_first_element(output)
            shared_states[sample_idx] = self._copy_shared_state_to_cpu(
                device_kwargs["shared_kv_states"]
            )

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

        blocks[0] = blocks[0].to(device)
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

        if self.cpu_offload_modules:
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
                expert_count = block.experts.num_experts
                group_size_value = os.environ.get("RCO_EXPERT_CALIBRATION_GROUP_SIZE", "8")
                try:
                    expert_group_size = int(group_size_value)
                except ValueError as error:
                    raise ValueError(
                        "RCO_EXPERT_CALIBRATION_GROUP_SIZE must be a positive integer."
                    ) from error
                if expert_group_size < 1:
                    raise ValueError(
                        "RCO_EXPERT_CALIBRATION_GROUP_SIZE must be a positive integer."
                    )

                for group_start in range(0, expert_count, expert_group_size):
                    group_ids = range(
                        group_start, min(group_start + expert_group_size, expert_count)
                    )
                    group_layers = {}
                    for expert_id in group_ids:
                        expert_prefix = f"{prefix}experts.{expert_id}."
                        expert_layers = select_layers(
                            self.model, expert_prefix, self.quantizable_modules, LINEAR_LAYERS
                        )
                        if not expert_layers:
                            raise RuntimeError(
                                f"No RCO linear layers found for expert {expert_id} "
                                f"in decoder block {block_id}."
                            )
                        group_layers.update(expert_layers)

                    handles, hooks = self._prepare_hooks_and_handles(
                        bitwidth_options, group_layers
                    )
                    expert_calibration_shared_states = [
                        dict(state) for state in shared_states
                    ]
                    try:
                        self._run_block_pass(
                            block,
                            block_id,
                            input_args,
                            metadata,
                            expert_calibration_shared_states,
                        )
                    finally:
                        for hook in hooks.values():
                            hook.remove()

                    for expert_id in group_ids:
                        expert_prefix = f"{prefix}experts.{expert_id}."
                        expert_handles = {
                            name: handle
                            for name, handle in handles.items()
                            if name.startswith(expert_prefix)
                        }
                        if not expert_handles:
                            raise RuntimeError(
                                f"No RCO handles were created for expert {expert_id} "
                                f"in decoder block {block_id}."
                            )
                        self._quantize_expert_handles_with_rtn(
                            expert_handles,
                            bitwidth_options,
                            calibration_bitwidth,
                            block_id,
                            expert_id,
                        )
                        del expert_handles

                    del handles, hooks, group_layers
                    completed_experts = min(group_start + expert_group_size, expert_count)
                    if self.verbose:
                        from quant import dist_utils
                        dist_utils.print_on_main(
                            f"  Quantized experts {completed_experts}/{expert_count} "
                            f"in decoder block {block_id} "
                            f"(group_size={expert_group_size})."
                        )
                    gc.collect()
                    torch.cuda.empty_cache()

            # Replay the fully quantized block once. This advances hidden states
            # and produces the shared K/V tensors consumed by later Gemma 4 blocks.
            for sample_idx, args in enumerate(input_args):
                layer_kwargs = self._block_kwargs(
                    block_id, metadata[sample_idx], shared_states[sample_idx]
                )
                device_kwargs = to(layer_kwargs, device=device)
                input_hidden_states = args[0] if args else None
                output = block(*to(args, device=device), **device_kwargs)
                shared_states[sample_idx] = self._copy_shared_state_to_cpu(
                    device_kwargs["shared_kv_states"]
                )
                output = maybe_first_element(output)
                if not isinstance(output, torch.Tensor):
                    raise RuntimeError(
                        f"Decoder layer {block_id} replay did not return a tensor."
                    )
                if input_hidden_states is None or tuple(output.shape) != tuple(input_hidden_states.shape):
                    expected_shape = (
                        tuple(input_hidden_states.shape) if input_hidden_states is not None else None
                    )
                    raise RuntimeError(
                        f"Decoder layer {block_id} replay shape mismatch: "
                        f"expected {expected_shape}, got {tuple(output.shape)}."
                    )
                finite_output = bool(torch.isfinite(output).all().item())
                if not finite_output:
                    raise RuntimeError(
                        f"Decoder layer {block_id} replay produced NaN or Inf values."
                    )
                self._rtn_replay_records.append({
                    "decoder_layer": int(block_id),
                    "sample_index": int(sample_idx),
                    "shape": [int(value) for value in output.shape],
                    "dtype": str(output.dtype).replace("torch.", ""),
                    "finite": True,
                })
                if self.cpu_offload_activations:
                    output = output.cpu()
                updated = list(args)
                if updated:
                    updated[0].data = output
                    input_args[sample_idx] = tuple(updated)
                else:
                    raise ValueError("Gemma 4 decoder block input collector returned no hidden_states.")

            if self.cpu_offload_modules:
                block.cpu()
            del block
            gc.collect()
            torch.cuda.empty_cache()

        for cfg, value in cache_values:
            if value is not None:
                cfg.use_cache = value

        self._write_rtn_fallback_report(bitwidth_options, calibration_bitwidth)
