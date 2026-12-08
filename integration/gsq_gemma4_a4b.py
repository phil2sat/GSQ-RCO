"""GSQ adapter for Gemma 4 A4B models with fused, layer-local MoE experts.

This module is copied into the upstream GSQ checkout by integration/install_gsq.py.
It keeps the official GSQ GPTQ initialization and Gumbel trainer; it only
adapts model traversal, routing, calibration, and fused-checkpoint I/O.
"""

from __future__ import annotations

import gc
import hashlib
import os
import re
import time
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from accelerate.utils import set_module_tensor_to_device
from safetensors.torch import load_file as safe_load_file

from src.models.gemma4 import Gemma4Wrapper
from src.prior.gptq import GPTQ, rtn_quantize
from src.prior.quant import Quantizer
from src.utils.progress_reporter import report_gptq_calib, report_gptq_linear
from src.utils.gsq_eta import GSQArchitectureETA, format_model_eta


class Gemma4A4BWrapper(Gemma4Wrapper):
    """Gemma 4 text wrapper with routed, fused experts quantized by upstream GSQ."""

    _EXPERT_NAME = re.compile(
        r"^(model(?:\.language_model)?\.layers\.\d+)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$"
    )

    def __init__(self, model_name, tokenizer, batch_size, seqlen, device, dtype):
        super().__init__(model_name, tokenizer, batch_size, seqlen, device, dtype)
        cfg = getattr(self.model.config, "text_config", self.model.config)
        self.text_config = cfg
        self.layer_prefix = "model.language_model.layers"
        self.num_layers = len(self.model.model.layers)
        self.num_experts = int(getattr(cfg, "num_experts", 0) or 0)
        self.fused_expert_intermediate_size = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
        self.is_moe = self.num_experts > 0
        self.fused_experts = self.is_moe
        if self.is_moe and not self.fused_expert_intermediate_size:
            raise ValueError("Gemma 4 A4B config is missing moe_intermediate_size.")
        self._active_shared_kv_states = None
        self._gpt_shared_state_queue = None
        self._gpt_shared_state_cursor = 0
        self._expert_calibration_cache = None
        # PROTECTED: keep both grouped execution paths disabled until Gumbel training begins.
        # Do not move this activation into layer setup, calibration, or GPTQ/Hessian initialization.
        self._gsq_run_grouping_active = False
        self._reference_cache = {}
        self._reference_cache_bytes = 0
        self._reference_cache_full_warned = False
        self._reference_cache_verified = 0
        hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
        expert_intermediate_size = int(self.fused_expert_intermediate_size or 0)
        expert_work_units = max(1, 3 * hidden_size * max(1, expert_intermediate_size))
        layer_profiles = []
        for layer_index, decoder_layer in enumerate(self.model.model.layers):
            is_moe_layer = bool(getattr(decoder_layer, "enable_moe_block", False))
            layer_profiles.append({
                "index": layer_index,
                "kind": "moe" if is_moe_layer else "dense",
                "experts": self.num_experts if is_moe_layer else 0,
                "expert_work_units": expert_work_units,
                "has_dense_branch": getattr(decoder_layer, "mlp", None) is not None,
            })
        self._gsq_eta = GSQArchitectureETA(layer_profiles)
        if self.rank == 0:
            print(
                "[GSQ MODEL-WIDE ETA] scope=all-decoder-layers | "
                f"decoder_layers=0/{self._gsq_eta.total_layers} completed "
                f"({self._gsq_eta.total_layers} remaining) | "
                f"moe_layers=0/{self._gsq_eta.total_moe_layers} completed "
                f"({self._gsq_eta.total_moe_layers} remaining) | "
                f"experts=0/{self._gsq_eta.total_experts} completed | "
                f"expert projections={hidden_size}x{self.fused_expert_intermediate_size} "
                "(gate/up/down) | ETA=pending first expert timing sample.",
                flush=True,
            )
        if getattr(cfg, "hidden_size_per_layer_input", 0):
            raise NotImplementedError(
                "This GSQ adapter requires hidden_size_per_layer_input=0. "
                "PLE-aware GSQ training is not silently approximated."
            )
        if self.is_moe and self.world_size != 1:
            raise NotImplementedError(
                "This Gemma 4 A4B adapter currently requires one GPU process. "
                "Use one ROCm device; distributed expert sharding is not enabled."
            )

    def rco_prepare_inline(self, run_id):
        """Initialize the independent RCO calibration stream before GSQ offloads embeddings."""
        if os.environ.get("RCO_INLINE_GSQ", "0") != "1":
            return
        from src.utils.rco_inline import RCOInlineRunner

        runner = getattr(self, "_rco_inline_runner", None)
        if runner is not None:
            raise RuntimeError("RCO inline runner was already initialized.")
        runner = RCOInlineRunner(self, run_id)
        runner.prepare()
        self._rco_inline_runner = runner

    def rco_process_layer(self, layer_idx):
        """Run RCO FastOBQ on the current resident GSQ-quantized decoder layer."""
        runner = getattr(self, "_rco_inline_runner", None)
        if runner is not None:
            runner.process_layer(layer_idx)

    def rco_finalize_inline(self, success=True):
        """Flush and validate the inline RCO stage before GSQ process teardown."""
        runner = getattr(self, "_rco_inline_runner", None)
        if runner is not None:
            runner.finalize(success=bool(success))
            self._rco_inline_runner = None

    def get_layer_module(self, idx):
        return self.model.model.layers[idx]

    @staticmethod
    def _format_eta_seconds(seconds):
        value = max(0, int(seconds))
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def gsq_eta_begin_layer(self, layer_index):
        self._gsq_eta.begin_layer(layer_index)
        self._report_gsq_architecture_eta(layer_index)

    def _report_gsq_architecture_eta(self, layer_index):
        if self.rank != 0:
            return
        estimate = self._gsq_eta.estimate(layer_index)
        if estimate is None:
            completed_layers = len(self._gsq_eta.completed_layers)
            completed_moe_layers = sum(
                1
                for profile in self._gsq_eta.profiles
                if profile["kind"] == "moe"
                and int(profile["index"]) in self._gsq_eta.completed_layers
            )
            print(
                "[GSQ MODEL-WIDE ETA] scope=all-decoder-layers | "
                f"current_layer={int(layer_index) + 1}/{self._gsq_eta.total_layers} | "
                f"decoder_layers={completed_layers}/{self._gsq_eta.total_layers} "
                f"completed ({self._gsq_eta.total_layers - completed_layers} remaining) | "
                f"moe_layers={completed_moe_layers}/{self._gsq_eta.total_moe_layers} "
                f"completed ({self._gsq_eta.total_moe_layers - completed_moe_layers} remaining) | "
                f"experts=0/{self._gsq_eta.total_experts} completed | "
                "ETA=pending first expert timing sample.",
                flush=True,
            )
            return

        remaining = self._format_eta_seconds(estimate["remaining_seconds"])
        print(format_model_eta(estimate, remaining), flush=True)

    def gsq_eta_finish_layer(self, layer_index):
        self._gsq_eta.finish_layer(layer_index)
        self._report_gsq_architecture_eta(layer_index)

    def _layer_prefixes(self, layer_name):
        layer_idx = int(layer_name.split(".")[-1])
        base = f"{self.layer_prefix}.{layer_idx}"
        non_mlp = [
            f"{base}.input_layernorm",
            f"{base}.self_attn",
            f"{base}.post_attention_layernorm",
            f"{base}.pre_feedforward_layernorm",
            f"{base}.post_feedforward_layernorm",
            f"{base}.layer_scalar",
            f"{base}.mlp",
        ]
        result = {"non_mlp": non_mlp, "mlp": []}
        layer = self.get_layer_module(layer_idx)
        if bool(getattr(layer, "enable_moe_block", False)):
            non_mlp.extend(
                [
                    f"{base}.router",
                    f"{base}.pre_feedforward_layernorm_2",
                    f"{base}.post_feedforward_layernorm_1",
                    f"{base}.post_feedforward_layernorm_2",
                ]
            )
            result["mlp"] = [f"{base}.experts"]
            result["mlp_offload_params"] = [
                f"{base}.experts.gate_up_proj",
                f"{base}.experts.down_proj",
            ]
        return result

    @staticmethod
    def _copy_shared_kv_states(shared_states):
        copied = {}
        if shared_states is None:
            return copied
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
    def _slice_shared_kv_states(shared_states, sample_idx):
        sliced = {}
        for key, value in shared_states.items():
            if isinstance(value, tuple):
                sliced[key] = tuple(
                    item[sample_idx : sample_idx + 1]
                    if isinstance(item, torch.Tensor) and item.ndim > 0 else item
                    for item in value
                )
            elif isinstance(value, torch.Tensor):
                sliced[key] = (
                    value[sample_idx : sample_idx + 1]
                    if value.ndim > 0 else value
                )
            else:
                sliced[key] = value
        return sliced

    @torch.no_grad()
    def get_inputs(self, data_dict, data_loader):
        from transformers.models.gemma4.modeling_gemma4 import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )

        current_layer = self.get_layer_module(self.current_layer_idx)
        cache = {"index": 0}
        data_dict["_shared_kv_states"] = []
        self.kwargs = {}

        def store_input_hook(_, args, kwargs):
            start = cache["index"] * self.batch_size
            end = min(start + self.batch_size, data_dict["input"].shape[0])
            hidden_states = args[0] if isinstance(args, tuple) else args
            data_dict["input"][start:end] = hidden_states
            data_dict["_shared_kv_states"].append(
                self._copy_shared_kv_states(kwargs.get("shared_kv_states"))
            )
            cache["index"] += 1
            for key, value in kwargs.items():
                if key == "shared_kv_states":
                    continue
                if key == "attention_mask":
                    if value is not None:
                        self._attention_mask_1 = value[:1]
                elif key not in ("hidden_states", "past_key_values", "past_key_value"):
                    self.kwargs[key] = value
            raise ValueError

        handle = current_layer.register_forward_pre_hook(store_input_hook, with_kwargs=True)
        try:
            total_batches = len(data_loader)
            for batch_idx, batch in enumerate(data_loader):
                try:
                    self.model(batch.to(self.device))
                except ValueError:
                    pass
                if self.rank == 0 and (batch_idx + 1) % max(
                    1, total_batches // self.batch_report_divisor
                ) == 0:
                    print(
                        f"  get_inputs: {batch_idx + 1}/{total_batches} batches",
                        flush=True,
                    )
        finally:
            handle.remove()

        position_ids = torch.arange(
            data_dict["input"].shape[1], device=self.device
        ).unsqueeze(0)
        sample = data_dict["input"][0:1].to(self.device)
        self.position_embeddings = {
            layer_type: self.model.model.rotary_emb(sample, position_ids, layer_type)
            for layer_type in self.model.model.unique_layer_types
        }
        mask_kwargs = {
            "config": self.model.config,
            "inputs_embeds": sample,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        self.causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

    def _build_layer_inputs(self, batch_size=None):
        inputs = dict(self.kwargs)
        layer_type = self.model.config.layer_types[self.current_layer_idx]
        mask = self.causal_mask_mapping[layer_type]
        if mask is not None and batch_size is not None:
            mask = mask.expand(batch_size, *mask.shape[1:])
        inputs["attention_mask"] = mask
        position_embeddings = self.position_embeddings[layer_type]
        if batch_size is not None:
            position_embeddings = tuple(
                value.expand(batch_size, *value.shape[1:]) for value in position_embeddings
            )
        inputs["position_embeddings"] = position_embeddings

        shared = self._active_shared_kv_states
        if shared is None and self._gpt_shared_state_queue is not None:
            sample_cursor = self._gpt_shared_state_cursor
            self._gpt_shared_state_cursor += 1
            batch_index = sample_cursor // self.batch_size
            local_index = sample_cursor % self.batch_size
            captured = (
                self._gpt_shared_state_queue[batch_index]
                if batch_index < len(self._gpt_shared_state_queue) else {}
            )
            shared = self._slice_shared_kv_states(captured, local_index)
        if shared is None:
            shared = self.kwargs.get("shared_kv_states", {})
        inputs["shared_kv_states"] = {
            key: tuple(
                item.to(self.device) if isinstance(item, torch.Tensor) else item
                for item in value
            ) if isinstance(value, tuple) else (
                value.to(self.device) if isinstance(value, torch.Tensor) else value
            )
            for key, value in shared.items()
        }
        inputs["cache"] = None
        return inputs

    @torch.no_grad()
    def get_mlp_input_all(self, data_all):
        num_samples = data_all["input"].shape[0]
        num_batches = (num_samples + self.batch_size - 1) // self.batch_size
        shared_states = data_all.setdefault("_shared_kv_states", [{} for _ in range(num_batches)])
        try:
            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min((batch_idx + 1) * self.batch_size, num_samples)
                self._active_shared_kv_states = shared_states[batch_idx]
                batch = data_all["input"][start_idx:end_idx].to(self.device)
                output = self.get_mlp_input(batch)
                data_all["input"][start_idx:end_idx] = output.detach().cpu()
                shared_states[batch_idx] = self._copy_shared_kv_states(
                    self._active_shared_kv_states
                )
        finally:
            self._active_shared_kv_states = None

    @torch.no_grad()
    def get_layer_activations(self, data_all):
        layer = self.get_layer_module(self.current_layer_idx)
        num_samples = data_all["input"].shape[0]
        num_batches = (num_samples + self.batch_size - 1) // self.batch_size
        shared_states = data_all.setdefault("_shared_kv_states", [{} for _ in range(num_batches)])
        try:
            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min((batch_idx + 1) * self.batch_size, num_samples)
                self._active_shared_kv_states = shared_states[batch_idx]
                batch = data_all["input"][start_idx:end_idx].to(self.device)
                layer_inputs = self._build_layer_inputs(batch.shape[0])
                output = layer(batch, **layer_inputs)
                if isinstance(output, tuple):
                    output = output[0]
                data_all["input"][start_idx:end_idx] = output.detach().cpu()
                shared_states[batch_idx] = self._copy_shared_kv_states(
                    layer_inputs["shared_kv_states"]
                )
        finally:
            self._active_shared_kv_states = None

    def get_mlp_input(self, batch):
        layer = self.get_layer_module(self.current_layer_idx)
        kwargs = self._build_layer_inputs(batch.shape[0])
        hidden = layer.input_layernorm(batch)
        hidden, _ = layer.self_attn(hidden, **kwargs)
        if self._active_shared_kv_states is not None:
            self._active_shared_kv_states.clear()
            self._active_shared_kv_states.update(
                self._copy_shared_kv_states(kwargs["shared_kv_states"])
            )
        hidden = layer.post_attention_layernorm(hidden)
        return hidden + batch

    @staticmethod
    def _weight(weights, name, fallback):
        if weights is None or name not in weights:
            return fallback
        value = weights[name]
        if isinstance(value, tuple):
            value = value[0]
        return value

    def _dense_mlp(self, layer, residual, weights=None):
        prefix = f"{self.get_current_layer()}.mlp"
        mlp = layer.mlp
        x = layer.pre_feedforward_layernorm(residual)
        gate = F.linear(
            x,
            self._weight(weights, f"{prefix}.gate_proj", mlp.gate_proj.weight),
            getattr(mlp.gate_proj, "bias", None),
        )
        up = F.linear(
            x,
            self._weight(weights, f"{prefix}.up_proj", mlp.up_proj.weight),
            getattr(mlp.up_proj, "bias", None),
        )
        hidden = mlp.act_fn(gate) * up
        return F.linear(
            hidden,
            self._weight(weights, f"{prefix}.down_proj", mlp.down_proj.weight),
            getattr(mlp.down_proj, "bias", None),
        )

    def _expert_moe(self, layer, residual, weights=None):
        prefix = self.get_current_layer()
        flat = residual.reshape(-1, residual.shape[-1])
        expert_input = layer.pre_feedforward_layernorm_2(flat)
        _, top_weights, top_indices = layer.router(flat)
        token_ids = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(top_indices.shape[-1])
        expert_ids = top_indices.reshape(-1)
        route_weights = top_weights.reshape(-1).to(expert_input.dtype)
        output = torch.zeros_like(expert_input)
        intermediate = self.fused_expert_intermediate_size
        fused = layer.experts

        for expert_id_tensor in torch.unique(expert_ids, sorted=True):
            expert_id = int(expert_id_tensor.item())
            selected = expert_ids == expert_id
            token_idx = token_ids[selected]
            x = expert_input.index_select(0, token_idx)
            expert_prefix = f"{prefix}.experts.{expert_id}"

            gate_fallback = fused.gate_up_proj[expert_id, :intermediate, :]
            up_fallback = fused.gate_up_proj[expert_id, intermediate : 2 * intermediate, :]
            down_fallback = fused.down_proj[expert_id, :, :]

            gate_weight = self._weight(weights, f"{expert_prefix}.gate_proj", gate_fallback)
            up_weight = self._weight(weights, f"{expert_prefix}.up_proj", up_fallback)
            down_weight = self._weight(weights, f"{expert_prefix}.down_proj", down_fallback)

            gate = F.linear(x, gate_weight)
            up = F.linear(x, up_weight)
            hidden = fused.act_fn(gate) * up
            expert_output = F.linear(hidden, down_weight)
            expert_output = expert_output * route_weights[selected].unsqueeze(-1)
            output.index_add_(0, token_idx, expert_output.to(output.dtype))

        return layer.post_feedforward_layernorm_2(output).reshape_as(residual)

    def _feedforward(self, residual, weights=None):
        layer = self.get_layer_module(self.current_layer_idx)
        dense_output = self._dense_mlp(layer, residual, weights)
        if bool(getattr(layer, "enable_moe_block", False)):
            dense_output = layer.post_feedforward_layernorm_1(dense_output)
            expert_output = self._expert_moe(layer, residual, weights)
            combined = dense_output + expert_output
        else:
            combined = dense_output
        combined = layer.post_feedforward_layernorm(combined)
        return (residual + combined) * layer.layer_scalar

    def get_mlp_output(self, mlp_input_batch):
        return self._feedforward(mlp_input_batch)

    def calculate_mse(
        self,
        batch,
        quantized_weights,
        self_attn=False,
        validation=False,
        accumulation_steps=1,
    ):
        if self_attn:
            return super().calculate_mse(
                batch,
                quantized_weights,
                self_attn=True,
                validation=validation,
                accumulation_steps=accumulation_steps,
            )
        with torch.no_grad():
            reference = self._feedforward(batch, None)
        quantized = self._feedforward(batch, quantized_weights)
        loss = self.loss_fn(quantized, reference)
        if not validation:
            (loss / accumulation_steps).backward()
        return loss.item()

    def _virtual_expert_linear(self, layer_idx, expert_id, projection):
        layer = self.get_layer_module(layer_idx)
        experts = layer.experts
        hidden = int(self.model.config.hidden_size)
        intermediate = self.fused_expert_intermediate_size
        if projection == "gate_proj":
            weight = experts.gate_up_proj.data[expert_id, :intermediate, :]
            in_features, out_features = hidden, intermediate
        elif projection == "up_proj":
            weight = experts.gate_up_proj.data[expert_id, intermediate : 2 * intermediate, :]
            in_features, out_features = hidden, intermediate
        elif projection == "down_proj":
            weight = experts.down_proj.data[expert_id, :, :]
            in_features, out_features = intermediate, hidden
        else:
            raise ValueError(f"Unknown expert projection: {projection}")
        linear = torch.nn.Linear(
            in_features,
            out_features,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        return linear

    @torch.no_grad()
    def _collect_expert_calibration(self, gpt_all):
        if self._expert_calibration_cache is not None:
            return self._expert_calibration_cache

        layer = self.get_layer_module(self.current_layer_idx)
        hidden_batches = []
        route_batches = []
        total = gpt_all["input"].shape[0]
        shared_batches = gpt_all.get("_shared_kv_states", [])

        try:
            for index in range(total):
                batch_index = index // self.batch_size
                local_index = index % self.batch_size
                shared = (
                    shared_batches[batch_index]
                    if batch_index < len(shared_batches) else {}
                )
                self._active_shared_kv_states = self._slice_shared_kv_states(
                    shared, local_index
                )
                raw = gpt_all["input"][index : index + 1].to(self.device)
                residual = self.get_mlp_input(raw)
                flat = residual.reshape(-1, residual.shape[-1])
                expert_input = layer.pre_feedforward_layernorm_2(flat)
                _, _, route_indices = layer.router(flat)
                hidden_batches.append(expert_input.detach().cpu())
                route_batches.append(route_indices.detach().cpu())
                if self.rank == 0 and (index + 1) % max(
                    1, total // self.calib_report_divisor
                ) == 0:
                    report_gptq_calib(index + 1, total, 0.0)
        finally:
            self._active_shared_kv_states = None

        self._expert_calibration_cache = (hidden_batches, route_batches)
        return self._expert_calibration_cache

    def _initialize_one_expert_gptq(
        self, trainer, config, logging, expert_id, calibration_cache
    ):
        layer = self.get_layer_module(self.current_layer_idx)
        layer_key = self.get_current_layer()
        names = {
            projection: f"{layer_key}.experts.{expert_id}.{projection}"
            for projection in ("gate_proj", "up_proj", "down_proj")
        }
        linears = {
            projection: self._virtual_expert_linear(
                self.current_layer_idx, expert_id, projection
            )
            for projection in ("gate_proj", "up_proj", "down_proj")
        }
        handles = {
            projection: GPTQ(
                linears[projection],
                names[projection],
                config,
                self.device,
                self.dtype,
            )
            for projection in ("gate_proj", "up_proj", "down_proj")
        }

        for handle in handles.values():
            if config.gptq.wbits < 16:
                handle.quantizer = Quantizer()
                handle.quantizer.configure(
                    config.gptq.wbits,
                    perchannel=True,
                    sym=config.gptq.sym,
                    mse=True,
                    trits=config.gptq.trits,
                )

        hidden_batches, route_batches = calibration_cache

        def _accumulate(expert_input):
            gate_output = F.linear(expert_input, linears["gate_proj"].weight)
            up_output = F.linear(expert_input, linears["up_proj"].weight)
            activated = layer.experts.act_fn(gate_output) * up_output
            down_output = F.linear(activated, linears["down_proj"].weight)
            handles["gate_proj"].add_batch(expert_input, gate_output)
            handles["up_proj"].add_batch(expert_input, up_output)
            handles["down_proj"].add_batch(activated, down_output)

        routed_tokens = 0
        for hidden_cpu, routes_cpu in zip(hidden_batches, route_batches):
            selected = (routes_cpu == expert_id).any(dim=-1).nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            _accumulate(hidden_cpu.index_select(0, selected).to(self.device))
            routed_tokens += int(selected.numel())

        if routed_tokens == 0:
            # Dead/rarely-used expert: the router never selects it for any
            # calibration token. Fall back to unrouted layer-input statistics
            # so GPTQ gets a valid, non-degenerate Hessian instead of aborting
            # the whole multi-day run. The expert is not used on this data, so
            # its Gumbel refinement is a no-op and it keeps its GPTQ init.
            fallback_limit = int(
                os.environ.get("GSQ_DEAD_EXPERT_FALLBACK_TOKENS", "4096")
            )
            fallback_tokens = 0
            for hidden_cpu in hidden_batches:
                if fallback_tokens >= fallback_limit:
                    break
                take = min(hidden_cpu.shape[0], fallback_limit - fallback_tokens)
                _accumulate(hidden_cpu[:take].to(self.device))
                fallback_tokens += take
            if fallback_tokens == 0:
                raise RuntimeError(
                    f"Expert {expert_id} received no calibration tokens and no "
                    "fallback tokens are available (empty calibration cache)."
                )
            print(
                f"[GSQ] WARNING Layer {self.current_layer_idx + 1} Expert "
                f"{expert_id}: 0 routed calibration tokens; using "
                f"{fallback_tokens} unrouted tokens for the GPTQ Hessian.",
                flush=True,
            )

        gptq_losses = []
        projections = ("gate_proj", "up_proj", "down_proj")
        for projection in projections:
            handle = handles[projection]
            if self.world_size > 1:
                handle.sync_H(self.world_size)
            quantized, scales = handle.fasterquant(
                logging.logger if logging is not None else None,
                percdamp=config.gptq.percdamp,
                blocksize=config.gptq.blocksize,
                groupsize=config.gptq.groupsize,
                static_groups=config.gptq.static_groups,
                prunen=config.gptq.prunen,
                prunem=config.gptq.prunem,
            )
            if hasattr(handle, "last_gptq_loss"):
                gptq_losses.append(handle.last_gptq_loss)
            trainer.setup_layer_training(names[projection], quantized, scales)
            handle.free()

        del handles, linears
        return sum(gptq_losses) / len(gptq_losses) if gptq_losses else None

    # ------------------------------------------------------------------
    # Reference cache for single-expert Gumbel training.
    #
    # In the single-expert loss, everything except the trained expert (dense
    # MLP, router, the sum over all experts with their original weights) is a
    # constant that depends only on the calibration sample. It was recomputed
    # for every step of every expert (~78 % of the step time). It is computed
    # once per sample and layer and kept resident on the GPU so expert steps do
    # not repeatedly transfer the same reference tensors from host memory.
    # Disable with GSQ_REFERENCE_CACHE=0; cap with GSQ_REFERENCE_CACHE_GB.
    # ------------------------------------------------------------------
    @staticmethod
    def _reference_cache_enabled():
        return os.environ.get("GSQ_REFERENCE_CACHE", "1") != "0"

    def _reference_cache_key(self, batch):
        active_key = getattr(self, "_gsq_active_batch_key", None)
        if active_key is not None:
            return (
                self.current_layer_idx,
                tuple(batch.shape),
                str(batch.dtype),
                active_key,
            )

        # Keep a content-based fallback for calls outside the optimizer train step.
        sample = batch.detach().reshape(-1)[::997].float().cpu().numpy().tobytes()
        digest = hashlib.blake2b(sample, digest_size=16).hexdigest()
        return (self.current_layer_idx, tuple(batch.shape), str(batch.dtype), digest)

    def _reference_cache_clear(self):
        self._reference_cache.clear()
        self._reference_cache_bytes = 0
        self._reference_cache_full_warned = False
        self._gsq_reference_cache_gpu_logged = False

    def _compute_reference_parts(self, layer, batch):
        dense_output = self._dense_mlp(layer, batch, None)
        dense_output = layer.post_feedforward_layernorm_1(dense_output)
        base_sum, expert_input, top_weights, top_indices = self._expert_moe(
            layer, batch, None, return_components=True
        )
        return dense_output, base_sum, expert_input, top_weights, top_indices

    def _reference_from_parts(self, layer, batch, dense_output, base_sum):
        reference_expert = layer.post_feedforward_layernorm_2(base_sum).reshape_as(batch)
        return (
            batch + layer.post_feedforward_layernorm(dense_output + reference_expert)
        ) * layer.layer_scalar

    def _single_expert_reference(self, layer, batch):
        """Return (dense_output, base_sum, expert_input, top_weights,
        top_indices, reference) for the original, unquantized layer."""
        with torch.no_grad():
            if not self._reference_cache_enabled():
                parts = self._compute_reference_parts(layer, batch)
                reference = self._reference_from_parts(layer, batch, parts[0], parts[1])
                return (*parts, reference)

            key = self._reference_cache_key(batch)
            entry = self._reference_cache.get(key)
            if entry is not None:
                device = batch.device
                dense_output = entry[0].to(device)
                base_sum = entry[1].to(device)
                top_weights = entry[2].to(device)
                top_indices = entry[3].to(device)
                flat = batch.reshape(-1, batch.shape[-1])
                expert_input = layer.pre_feedforward_layernorm_2(flat)
                reference = self._reference_from_parts(layer, batch, dense_output, base_sum)
                if (
                    os.environ.get("GSQ_REFERENCE_CACHE_VERIFY", "0") == "1"
                    and self._reference_cache_verified < 8
                ):
                    fresh = self._compute_reference_parts(layer, batch)
                    fresh_reference = self._reference_from_parts(
                        layer, batch, fresh[0], fresh[1]
                    )
                    diff = (fresh_reference.float() - reference.float()).abs().max().item()
                    self._reference_cache_verified += 1
                    print(
                        f"[GSQ] reference-cache verify: max_abs_diff={diff:.3e} "
                        f"(reference max_abs={fresh_reference.float().abs().max().item():.3e})",
                        flush=True,
                    )
                return dense_output, base_sum, expert_input, top_weights, top_indices, reference

            dense_output, base_sum, expert_input, top_weights, top_indices = (
                self._compute_reference_parts(layer, batch)
            )
            tensors = (dense_output, base_sum, top_weights, top_indices)
            size = sum(t.numel() * t.element_size() for t in tensors)
            limit = int(float(os.environ.get("GSQ_REFERENCE_CACHE_GB", "8")) * (1024 ** 3))
            if self._reference_cache_bytes + size <= limit:
                self._reference_cache[key] = tuple(t.detach() for t in tensors)
                self._reference_cache_bytes += size
            elif not self._reference_cache_full_warned:
                self._reference_cache_full_warned = True
                print(
                    "[GSQ] reference cache full "
                    f"({self._reference_cache_bytes / 1024 ** 3:.2f} GiB); remaining "
                    "samples are recomputed each step. Raise GSQ_REFERENCE_CACHE_GB "
                    "only when sufficient GPU VRAM is available.",
                    flush=True,
                )
            reference = self._reference_from_parts(layer, batch, dense_output, base_sum)
            return dense_output, base_sum, expert_input, top_weights, top_indices, reference

    def _freeze_current_layer(self):
        """Stop autograd from tracking the frozen base weights of this layer.

        GSQ only optimizes the quantizer parameters; the original weights are
        constants. They were left with requires_grad=True, so every backward
        pass also built weight gradients for all 128 fused experts of the layer
        (several seconds per Gumbel step in the dense phase, plus extra VRAM).
        """
        layer = self.get_layer_module(self.current_layer_idx)
        for parameter in layer.parameters():
            if parameter.requires_grad:
                parameter.requires_grad_(False)

    def get_layer_initialization(self, trainer, gpt_all, config, logging, is_attn=False):
        if is_attn:
            return super().get_layer_initialization(
                trainer, gpt_all, config, logging, is_attn=True
            )

        self._freeze_current_layer()
        self._reference_cache_clear()
        layer = self.get_layer_module(self.current_layer_idx)
        layer_index = self.current_layer_idx
        setup_started = time.monotonic()
        if not bool(getattr(layer, "enable_moe_block", False)):
            self._gpt_shared_state_queue = gpt_all.get("_shared_kv_states", [])
            self._gpt_shared_state_cursor = 0
            try:
                result = super().get_layer_initialization(
                    trainer, gpt_all, config, logging, is_attn=False
                )
            finally:
                self._gpt_shared_state_queue = None
                self._gpt_shared_state_cursor = 0
            self._gsq_eta.record_setup(layer_index, time.monotonic() - setup_started)
            original_dense_train = trainer.train_layer

            def train_dense_measured(*args, **kwargs):
                self._freeze_current_layer()
                train_started = time.monotonic()
                try:
                    return original_dense_train(*args, **kwargs)
                finally:
                    self._gsq_eta.record_dense_train(
                        layer_index, time.monotonic() - train_started
                    )

            trainer.train_layer = train_dense_measured
            return result

        if not config.quantization.gsq_enabled:
            raise NotImplementedError(
                "Gemma 4 A4B currently requires GSQ Gumbel refinement. "
                "The GPTQ-only upstream save path does not preserve the separate dense+MoE branches."
            )
        if config.gptq.groupsize != config.quantization.groupsize:
            raise ValueError(
                "For Gemma 4 A4B, set gptq.groupsize and quantization.groupsize to the same value."
            )

        self._gpt_shared_state_queue = gpt_all.get("_shared_kv_states", [])
        self._gpt_shared_state_cursor = 0
        try:
            super().get_layer_initialization(
                trainer, gpt_all, config, logging, is_attn=False
            )
        finally:
            self._gpt_shared_state_queue = None
            self._gpt_shared_state_cursor = 0

        calibration_cache = self._collect_expert_calibration(gpt_all)
        self._gsq_eta.record_setup(layer_index, time.monotonic() - setup_started)
        original_train_layer = trainer.train_layer
        trainer_class = trainer.__class__

        dense_training_required = bool(trainer.quantizers)
        dense_gptq_loss = getattr(trainer, "gptq_avg_loss", None)

        def train_layer_streamed(
            layer_name,
            train_all,
            val_all,
            logging_arg,
            layer_idx=None,
            num_layers=None,
        ):
            self._freeze_current_layer()
            # PROTECTED RUN BOUNDARY:
            # Grouping is enabled only for actual Gumbel training, never calibration/GPTQ.
            previous_grouping_state = getattr(
                self, "_gsq_run_grouping_active", False
            )
            self._gsq_run_grouping_active = True
            if dense_training_required:
                dense_train_started = time.monotonic()
                original_train_layer(
                    layer_name,
                    train_all,
                    val_all,
                    logging_arg,
                    layer_idx=layer_idx,
                    num_layers=num_layers,
                )
                self._gsq_eta.record_dense_train(
                    layer_idx, time.monotonic() - dense_train_started
                )

            expert_gptq_losses = []
            expert_gptq_durations = []
            expert_train_durations = []
            for expert_id in range(self.num_experts):
                if self.rank == 0 and (expert_id == 0 or (expert_id + 1) % 8 == 0):
                    print(
                        f"[GSQ] Layer {layer_idx + 1}/{num_layers} | "
                        f"Expert {expert_id + 1}/{self.num_experts} | "
                        "phase=GPTQ/Hessian initialization",
                        flush=True,
                    )
                expert_started = time.monotonic()
                expert_trainer = trainer_class(self, config, self.dtype)
                expert_gptq_started = time.monotonic()
                # PROTECTED: do not group any route or GEMM during GPTQ/Hessian initialization.
                self._gsq_run_grouping_active = False
                try:
                    expert_trainer_loss = self._initialize_one_expert_gptq(
                        expert_trainer,
                        config,
                        logging_arg,
                        expert_id,
                        calibration_cache,
                    )
                finally:
                    self._gsq_run_grouping_active = True
                expert_gptq_seconds = time.monotonic() - expert_gptq_started
                expert_gptq_durations.append(expert_gptq_seconds)
                if expert_trainer_loss is not None:
                    expert_gptq_losses.append(expert_trainer_loss)

                expert_train_started = time.monotonic()
                expert_trainer.train_layer(
                    layer_name,
                    train_all,
                    val_all,
                    logging_arg,
                    layer_idx=layer_idx,
                    num_layers=num_layers,
                )
                expert_train_seconds = time.monotonic() - expert_train_started
                expert_train_durations.append(expert_train_seconds)
                del expert_trainer

                cleanup_seconds = 0.0
                cleanup_due = (expert_id + 1) % 8 == 0 or expert_id + 1 == self.num_experts
                if cleanup_due:
                    cleanup_started = time.monotonic()
                    gc.collect()
                    torch.cuda.empty_cache()
                    cleanup_seconds = time.monotonic() - cleanup_started

                self._gsq_eta.record_expert(
                    layer_idx,
                    expert_id,
                    time.monotonic() - expert_started,
                )
                if self.rank == 0 and (
                    expert_id == 0
                    or (expert_id + 1) % 8 == 0
                    or expert_id + 1 == self.num_experts
                ):
                    window_count = len(expert_gptq_durations)
                    average_gptq = sum(expert_gptq_durations) / window_count
                    average_train = sum(expert_train_durations) / window_count
                    print(
                        f"[GSQ] Layer {layer_idx + 1}/{num_layers} | "
                        f"Experts processed={expert_id + 1}/{self.num_experts} | "
                        f"avg GPTQ/Hessian={average_gptq:.2f}s | "
                        f"avg Gumbel={average_train:.2f}s | "
                        f"group cleanup={cleanup_seconds:.2f}s",
                        flush=True,
                    )
                    self._report_gsq_architecture_eta(layer_idx)

            losses = []
            if dense_gptq_loss is not None:
                losses.append(dense_gptq_loss)
            losses.extend(expert_gptq_losses)
            if losses:
                trainer.gptq_avg_loss = sum(losses) / len(losses)

            self._expert_calibration_cache = None
            self._reference_cache_clear()
            self._gsq_train_input_prefetch_cache = None
            self._gsq_active_batch_key = None
            self._gsq_run_grouping_active = previous_grouping_state

        trainer.train_layer = train_layer_streamed

    def _restore_tensor(self, name, tensor):
        if name.endswith(".weight_packed"):
            base = name[: -len(".weight_packed")]
            packed = {
                "weight_packed": tensor,
                "weight_scale": self._current_file[f"{base}.weight_scale"],
                "weight_shape": self._current_file[f"{base}.weight_shape"],
            }
            tensor = self.compressor.decompress(
                packed,
                self.quantization_config.config_groups.group_0,
            )["weight"]
            name = base + ".weight"
        if name.endswith(".weight_scale") or name.endswith(".weight_shape") or name.endswith("inv_freq"):
            return
        expert_match = self._EXPERT_NAME.match(name.rsplit(".weight", 1)[0])
        if expert_match:
            layer_prefix, expert_id, projection = expert_match.groups()
            self._write_fused_expert_slice(layer_prefix, int(expert_id), projection, tensor)
            return
        model_name = name.replace(".language_model", "")
        set_module_tensor_to_device(
            self.model,
            model_name,
            self.device,
            value=tensor.to(self.device),
            dtype=tensor.dtype,
        )

    def _write_fused_expert_slice(self, layer_prefix, expert_idx, proj_kind, tensor_value):
        model_prefix = layer_prefix.replace(".language_model", "")
        experts_path = f"{model_prefix}.experts"
        self._ensure_fused_expert_param_materialized(
            f"{experts_path}.gate_up_proj"
        )
        self._ensure_fused_expert_param_materialized(
            f"{experts_path}.down_proj"
        )
        experts = self.model.get_submodule(experts_path)
        intermediate = self.fused_expert_intermediate_size
        with torch.no_grad():
            value = tensor_value.to(device=self.device, dtype=experts.gate_up_proj.dtype)
            if proj_kind == "gate_proj":
                experts.gate_up_proj.data[expert_idx, :intermediate, :].copy_(value)
            elif proj_kind == "up_proj":
                experts.gate_up_proj.data[expert_idx, intermediate : 2 * intermediate, :].copy_(value)
            elif proj_kind == "down_proj":
                experts.down_proj.data[expert_idx, :, :].copy_(value)
            else:
                raise ValueError(f"Unsupported fused expert projection: {proj_kind}")

    def load_from_disc(self, layer_name):
        """Restore disk-backed tensors while retaining quantized weights already applied in memory."""
        prefixes = self._layer_prefixes(layer_name)
        saved_prefixes = set(
            getattr(self, "_gsq_in_memory_saved_prefixes", set())
        )
        file_prefixes = list(prefixes["non_mlp"])
        files = []
        skipped_prefixes = 0

        for prefix in file_prefixes:
            if prefix in saved_prefixes:
                skipped_prefixes += 1
                continue
            files.append((
                prefix,
                os.path.join(
                    self.save_dir,
                    prefix.replace(".", "_") + ".safetensors",
                ),
            ))

        layer = self.get_layer_module(self.current_layer_idx)
        if bool(getattr(layer, "enable_moe_block", False)):
            base = f"{self.layer_prefix}.{self.current_layer_idx}.experts"
            for expert_id in range(self.num_experts):
                prefix = f"{base}.{expert_id}"
                if prefix in saved_prefixes:
                    skipped_prefixes += 1
                    continue
                files.append((
                    prefix,
                    os.path.join(
                        self.save_dir,
                        prefix.replace(".", "_") + ".safetensors",
                    ),
                ))

        for prefix, path in files:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing GSQ layer shard: {path}")
            self._current_file = safe_load_file(path, device="cpu")
            for name, tensor in self._current_file.items():
                self._restore_tensor(name, tensor)
            self._current_file = None

        layer_prefix = f"{self.layer_prefix}.{self.current_layer_idx}."
        self._gsq_in_memory_saved_prefixes = {
            prefix
            for prefix in saved_prefixes
            if not prefix.startswith(layer_prefix)
        }

        if skipped_prefixes and self.rank == 0:
            print(
                "[GSQ_ASYNC_SAVE] "
                f"status=loaded_from_memory layer={self.current_layer_idx} "
                f"skipped_disk_prefixes={skipped_prefixes}",
                flush=True,
            )

        torch.cuda.empty_cache()
