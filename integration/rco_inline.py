#!/usr/bin/env python3
"""Run RCO FastOBQ one decoder layer at a time inside the GSQ model lifecycle."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn


class _RCOModelBody(nn.Module):
    """Expose the Gemma 4 text model under RCO's canonical module namespace."""

    def __init__(self, language_model: nn.Module) -> None:
        super().__init__()
        self.language_model = language_model


class _RCOModelView(nn.Module):
    """Provide RCO paths while sharing every parameter with the active GSQ model."""

    def __init__(self, gsq_model: nn.Module) -> None:
        super().__init__()
        language_model = getattr(gsq_model.model, "language_model", None)
        if language_model is None:
            language_model = gsq_model.model
        if not hasattr(gsq_model, "lm_head"):
            raise RuntimeError("The active GSQ Gemma 4 model does not expose lm_head.")

        self.model = _RCOModelBody(language_model)
        self.lm_head = gsq_model.lm_head
        self.config = gsq_model.config
        if hasattr(gsq_model, "seqlen"):
            self.seqlen = gsq_model.seqlen
        object.__setattr__(self, "_gsq_model", gsq_model)

    def forward(self, *args, **kwargs):
        """Delegate full-model forwards to the original GSQ model."""
        return self._gsq_model(*args, **kwargs)

    @property
    def dtype(self) -> torch.dtype:
        """Expose the dtype expected by RCO without copying model parameters."""
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return torch.get_default_dtype()

    def tie_weights(self) -> None:
        """Delegate weight tying to the original GSQ model when requested."""
        tie_weights = getattr(self._gsq_model, "tie_weights", None)
        if callable(tie_weights):
            tie_weights()


class RCOInlineRunner:
    """Keep an independent C4 activation stream while quantizing resident GSQ layers."""

    def __init__(self, wrapper: Any, run_id: str) -> None:
        self.wrapper = wrapper
        if int(getattr(wrapper, "world_size", 1)) != 1:
            raise RuntimeError("Inline RCO currently requires the single-process GSQ runtime.")
        if os.environ.get("RCO_EXPERTS_ONLY", "0") != "1":
            raise RuntimeError("Inline RCO requires RCO_EXPERTS_ONLY=1.")
        self.gsq_model = wrapper.model
        self.model = _RCOModelView(self.gsq_model)
        self.run_id = str(run_id)
        self.root = Path(os.environ.get("GSQ_RCO_ROOT", "")).expanduser().resolve()
        self.rco_root = Path(os.environ.get("RCO_ROOT", self.root / "vendor" / "RCO")).expanduser().resolve()
        if not self.root.is_dir():
            raise RuntimeError("GSQ_RCO_ROOT must point to the GSQ-RCO repository root.")
        if not (self.rco_root / "src" / "quant" / "quantizer.py").is_file():
            raise FileNotFoundError(f"RCO source checkout is incomplete: {self.rco_root}")

        for entry in (self.root, self.rco_root, self.rco_root / "src"):
            value = str(entry)
            if value not in sys.path:
                sys.path.insert(0, value)

        from common import to
        self._to = to
        import quant.model_utils as model_utils
        from data import get_data
        from quant.gemma4_support import Gemma4Quantizer, patch_model_utils, unfuse_gemma4_block
        from transformers import AutoTokenizer

        patch_model_utils(model_utils)
        self._input_collector = model_utils.InputCollector
        self._forward_interrupt = model_utils.ForwardInterrupt
        self._get_data = get_data
        self._unfuse_block = unfuse_gemma4_block

        self.model_path = Path(str(getattr(self.model.config, "_name_or_path", "") or wrapper.ckpt_path)).expanduser().resolve()
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"RCO inline source model is missing config.json: {self.model_path}")
        self.model.config._name_or_path = str(self.model_path)

        self.device = torch.device(wrapper.device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("RCO inline FastOBQ requires the active GSQ HIP/CUDA device.")

        self.calibration_dataset = os.environ.get("RCO_CALIBRATION_DATA", "c4")
        self.calibration_tokens = self._positive_int("RCO_CALIBRATION_TOKENS", 32768)
        self.sequence_length = self._positive_int("RCO_SEQUENCE_LENGTH", 512)
        self.bitwidth_options = self._int_list("RCO_BITWIDTHS", "3,4,5,8")
        self.calibration_bitwidth = self._positive_int("RCO_CALIBRATION_BITWIDTH", 4)
        if self.calibration_bitwidth not in self.bitwidth_options:
            raise ValueError("RCO_CALIBRATION_BITWIDTH must be included in RCO_BITWIDTHS.")
        if self.calibration_bitwidth not in (4, 8):
            raise ValueError("The Gemma 4 RCO replay adapter supports 4-bit or 8-bit calibration weights.")

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            use_fast=False,
            trust_remote_code=True,
        )
        calibration_data = self._get_data(
            self.calibration_dataset,
            self.calibration_tokens,
            self.sequence_length,
            tokenizer,
            train=True,
        )
        if not calibration_data:
            raise RuntimeError("RCO calibration loader returned no C4 sequences.")
        self.data_loader = [([], {"input_ids": item}) for item in calibration_data]

        save_root = Path(
            os.environ.get(
                "RCO_SAVE_DIR",
                "/server/models/gemma4-gsq-rco/rco",
            )
        ).expanduser().resolve()
        model_name = os.environ.get("MODEL_NAME", self.model_path.name)
        self.database_dir = save_root / model_name / f"{self.calibration_bitwidth}bit"
        self.database_dir.mkdir(parents=True, exist_ok=True)

        obq_kwargs = {
            "rel_damp": float(os.environ.get("RCO_REL_DAMP", "0.01")),
            "block_size": self._positive_int("RCO_BLOCK_SIZE", 128),
            "perchannel": True,
            "group_size": self._positive_int("RCO_GROUP_SIZE", 64),
            "sym": True,
            "act_order": False,
        }
        self.language_model_path = Gemma4Quantizer._resolve_language_model_path(
            self.model
        )
        language_prefix = (
            f"{self.language_model_path}."
            if self.language_model_path
            else ""
        )
        self.block_modules = f"{language_prefix}layers"
        self.embed_tokens_module = f"{language_prefix}embed_tokens"
        self.quantizer = Gemma4Quantizer(
            self.model,
            self.data_loader,
            quantizable_modules=r".*\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$",
            pre_block_modules=[self.embed_tokens_module],
            save_dir=str(self.database_dir),
            block_modules=self.block_modules,
            obq_kwargs=obq_kwargs,
            device=self.device,
            cpu_offload_modules=True,
            cpu_offload_activations=True,
            verbose=True,
        )
        self.quantizer._calibration_bitwidth = self.calibration_bitwidth
        self.quantizer._rtn_bitwidth_options = list(self.bitwidth_options)
        self.quantizer._rco_resume_enabled = os.environ.get("RCO_RESUME", "0") == "1"
        self.quantizer._rtn_started_at = datetime.now(timezone.utc)
        self.quantizer._rtn_started_clock = time.perf_counter()
        self.quantizer._rtn_replay_records = []
        self.quantizer._rtn_fallback_records = []
        self.quantizer._gsq_rco_quality = None
        self.quantizer._gsq_rco_quality_records = []
        self.quantizer._rtn_max_layers = None
        self.quantizer._rco_experts_completed = 0
        self.quantizer._rco_experts_started = time.perf_counter()
        rco_blocks = self.quantizer._get_submodule(self.quantizer.block_modules)
        if len(rco_blocks) != int(self.wrapper.num_layers):
            raise RuntimeError(
                "Resolved RCO text-model path does not match the GSQ decoder layout: "
                f"path={self.language_model_path or '<root>'!r} "
                f"rco_layers={len(rco_blocks)} gsq_layers={self.wrapper.num_layers}."
            )
        print(
            f"[RCO INLINE] model_path={self.language_model_path or '<root>'} "
            f"block_modules={self.quantizer.block_modules} layers={len(rco_blocks)}",
            flush=True,
        )
        self.quantizer._rco_expert_layers = [
            index
            for index, layer in enumerate(rco_blocks)
            if bool(getattr(layer, "enable_moe_block", False))
        ]
        self.quantizer._rco_experts_total = (
            len(self.quantizer._rco_expert_layers) * self.wrapper.num_experts
        )
        self.input_args: list[tuple[torch.Tensor, ...]] = []
        self.metadata: list[dict] = []
        self.shared_states: list[dict] = []
        self.completed_layers: list[int] = []
        self.prepared = False
        self.finalized = False

        self.quantizer._ensure_resume_manifest(
            self.bitwidth_options,
            self.calibration_bitwidth,
        )
        print(
            "[RCO INLINE] configured "
            f"run_id={self.run_id} database={self.database_dir} "
            f"calibration={self.calibration_dataset} tokens={self.calibration_tokens} "
            f"sequence_length={self.sequence_length} bitwidths={self.bitwidth_options}",
            flush=True,
        )

    @staticmethod
    def _positive_int(name: str, default: int) -> int:
        try:
            value = int(os.environ.get(name, str(default)))
        except ValueError as error:
            raise ValueError(f"{name} must be a positive integer.") from error
        if value < 1:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    @staticmethod
    def _int_list(name: str, default: str) -> list[int]:
        try:
            values = [int(item.strip()) for item in os.environ.get(name, default).split(",") if item.strip()]
        except ValueError as error:
            raise ValueError(f"{name} must be a comma-separated list of integers.") from error
        if not values or len(set(values)) != len(values) or any(value < 2 or value > 8 for value in values):
            raise ValueError(f"{name} must contain unique bitwidths in the range 2..8.")
        return values

    def prepare(self) -> None:
        """Capture a separate RCO C4 stream before GSQ offloads the token embeddings."""
        if self.prepared:
            raise RuntimeError("RCO inline preparation was requested more than once.")

        blocks = self.quantizer._get_submodule(self.quantizer.block_modules)
        if not blocks:
            raise RuntimeError("RCO inline could not locate Gemma 4 decoder layers.")
        first_block = blocks[0]
        if any(parameter.device.type == "meta" for parameter in first_block.parameters()):
            raise RuntimeError("Gemma 4 layer 0 must be resident before RCO inline calibration capture.")

        language_model = self.quantizer._language_model()
        language_prefix = (
            f"{self.language_model_path}."
            if self.language_model_path
            else ""
        )
        pre_block_names = list(self.quantizer.pre_block_modules)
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
        for name in dict.fromkeys(pre_block_names):
            try:
                pre_blocks.append(self.quantizer._get_submodule(name))
            except AttributeError:
                if name in self.quantizer.pre_block_modules:
                    raise
        for module in pre_blocks:
            module.to(self.device)

        config_objects = [self.model.config]
        text_config = getattr(self.model.config, "text_config", None)
        if text_config is not None:
            config_objects.append(text_config)
        cache_values = [(cfg, getattr(cfg, "use_cache", None)) for cfg in config_objects]
        for cfg, value in cache_values:
            if value is not None:
                cfg.use_cache = False

        collector = self._input_collector(
            first_block,
            cpu_offload=self.quantizer.cpu_offload_activations,
        )
        blocks[0] = collector
        sample_input_ids = []
        try:
            with torch.no_grad():
                for input_args, input_kwargs in self.data_loader:
                    if "input_ids" not in input_kwargs:
                        raise ValueError("Gemma 4 RCO inline calibration requires input_ids.")
                    input_ids = input_kwargs["input_ids"].detach().cpu()
                    sample_input_ids.append(input_ids)
                    try:
                        self.gsq_model(
                            *self._to(input_args, device=self.device),
                            **self._to(input_kwargs, device=self.device),
                        )
                    except self._forward_interrupt:
                        pass
        finally:
            blocks[0] = collector.module
            for cfg, value in cache_values:
                if value is not None:
                    cfg.use_cache = value

        if (
            not collector.input_args
            or len(collector.input_args) != len(self.data_loader)
            or len(sample_input_ids) != len(self.data_loader)
        ):
            raise RuntimeError(
                "RCO inline input capture count does not match the C4 calibration sequence count."
            )

        for sample_index, (captured_args, input_ids) in enumerate(
            zip(collector.input_args, sample_input_ids)
        ):
            if not captured_args or not isinstance(captured_args[0], torch.Tensor):
                raise RuntimeError(f"RCO inline captured invalid hidden states at sample {sample_index}.")
            hidden_states = captured_args[0].detach().to(device="cpu").contiguous()
            self.input_args.append((hidden_states,))
            metadata = self.quantizer._prepare_layer_metadata(
                input_ids.to(self.device),
                hidden_states.to(self.device),
            )
            position_ids, position_embeddings, attention_masks, per_layer_inputs = metadata
            self.metadata.append(
                {
                    "position_ids": position_ids.detach().cpu(),
                    "position_embeddings": {
                        key: tuple(value.detach().cpu() for value in pair)
                        for key, pair in position_embeddings.items()
                    },
                    "attention_masks": {
                        key: value.detach().cpu() if value is not None else None
                        for key, value in attention_masks.items()
                    },
                    "per_layer_inputs": (
                        per_layer_inputs.detach().cpu()
                        if per_layer_inputs is not None
                        else None
                    ),
                }
            )
            self.shared_states.append({})

        self.prepared = True
        print(
            f"[RCO INLINE] C4 input stream ready: sequences={len(self.input_args)} "
            f"hidden_state_dtype={self.input_args[0][0].dtype}",
            flush=True,
        )

    def process_layer(self, layer_id: int) -> None:
        """Quantize the current GSQ layer's experts, replay 4-bit RCO, and restore GSQ modules."""
        if not self.prepared or self.finalized:
            raise RuntimeError("RCO inline runner is not prepared or has already been finalized.")
        expected_layer = len(self.completed_layers)
        if int(layer_id) != expected_layer:
            raise RuntimeError(
                f"RCO inline layer order mismatch: received {layer_id}, expected {expected_layer}."
            )

        block_name = f"{self.quantizer.block_modules}.{layer_id}"
        block = self.model.get_submodule(block_name)
        if any(parameter.device.type == "meta" for parameter in block.parameters()):
            raise RuntimeError(
                f"RCO inline layer {layer_id} was offloaded before its FastOBQ pass."
            )

        started = time.perf_counter()
        original_experts = None
        is_moe = bool(getattr(block, "enable_moe_block", False))
        try:
            if is_moe:
                original_experts = block.experts
                if not self._unfuse_block(block):
                    raise RuntimeError(f"Could not unfuse resident Gemma 4 MoE layer {layer_id}.")

                completed_experts = set()
                if self.quantizer._rco_resume_enabled:
                    completed_experts = self.quantizer._prepare_resumed_experts(
                        block,
                        layer_id,
                        self.bitwidth_options,
                        self.calibration_bitwidth,
                        self.device,
                    )

                activation_cache = self.quantizer._capture_expert_activations(
                    block,
                    layer_id,
                    self.input_args,
                    self.metadata,
                    self.shared_states,
                    skip_expert_ids=completed_experts,
                )
                self.quantizer._quantize_cached_experts(
                    block,
                    layer_id,
                    activation_cache,
                    self.bitwidth_options,
                    self.calibration_bitwidth,
                    skip_expert_ids=completed_experts,
                )

            self.quantizer._replay_quantized_block(
                block,
                layer_id,
                self.input_args,
                self.metadata,
                self.shared_states,
            )
        finally:
            if original_experts is not None:
                block.experts = original_experts

        self.completed_layers.append(int(layer_id))
        elapsed = time.perf_counter() - started
        print(
            f"[RCO INLINE] layer={layer_id + 1}/{self.wrapper.num_layers} "
            f"kind={'moe' if is_moe else 'dense'} "
            f"sequences_replayed={len(self.input_args)} elapsed={elapsed:.1f}s",
            flush=True,
        )

    def finalize(self, success: bool) -> None:
        """Write the RCO completion report only after every decoder layer was replayed."""
        if self.finalized:
            return
        self.finalized = True

        if not success:
            print(
                f"[RCO INLINE] GSQ exited without success; completed_layers={len(self.completed_layers)} "
                f"of {self.wrapper.num_layers}. No PASS report was written.",
                flush=True,
            )
            return

        expected = list(range(self.wrapper.num_layers))
        if self.completed_layers != expected:
            raise RuntimeError(
                "RCO inline did not process every GSQ layer: "
                f"completed={self.completed_layers}, expected={expected}."
            )
        replayed_layers = sorted(
            {
                int(record["decoder_layer"])
                for record in self.quantizer._rtn_replay_records
            }
        )
        if replayed_layers != expected:
            raise RuntimeError(
                f"RCO inline replay report is incomplete: {replayed_layers}."
            )

        self.quantizer._write_rtn_fallback_report(
            self.bitwidth_options,
            self.calibration_bitwidth,
        )
        print(
            f"[RCO INLINE] PASS layers={len(self.completed_layers)} "
            f"replay_records={len(self.quantizer._rtn_replay_records)} "
            f"database={self.database_dir}",
            flush=True,
        )
