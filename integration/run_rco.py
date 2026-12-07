#!/usr/bin/env python3
"""Run official RCO quantization or search with the Gemma 4 A4B adapter."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .fp32_gsq_patch import patch_rco_search_deltas
except ImportError:
    from fp32_gsq_patch import patch_rco_search_deltas


def _patch_grouping(grouping_module) -> None:
    import re
    from grouping import LayerGroup

    original_build = grouping_module.build_layer_groups
    original_moe = grouping_module.build_moe_per_expert_groups

    def build_layer_groups(layer_names, group_patterns):
        if not any(".language_model.layers." in name for name in layer_names):
            return original_build(layer_names, group_patterns)
        if not group_patterns:
            return [LayerGroup(i, [name], name) for i, name in enumerate(layer_names)]

        block_pattern = re.compile(r"model\.language_model\.layers\.(\d+)\.")
        grouped = {}
        ungrouped = []
        for name in layer_names:
            match = block_pattern.search(name)
            if not match:
                ungrouped.append(name)
                continue
            block_id = int(match.group(1))
            suffix = name[match.end():]
            for group_id, patterns in enumerate(group_patterns):
                if any(pattern in suffix for pattern in patterns):
                    grouped.setdefault((block_id, group_id), []).append(name)
                    break
            else:
                ungrouped.append(name)

        output = []
        next_id = 0
        for (block_id, group_id), names in sorted(grouped.items()):
            output.append(LayerGroup(
                group_id=next_id,
                layer_names=sorted(names),
                pattern=f"block_{block_id}:{','.join(group_patterns[group_id])}",
            ))
            next_id += 1
        for name in ungrouped:
            output.append(LayerGroup(next_id, [name], name))
            next_id += 1
        return output

    def build_moe_per_expert_groups(layer_names, extra_group_patterns=None):
        if not any(".language_model.layers." in name for name in layer_names):
            return original_moe(layer_names, extra_group_patterns)
        expert_pattern = re.compile(
            r"model\.language_model\.layers\.(\d+)\.experts\.(\d+)\."
        )
        expert_groups = {}
        non_experts = []
        for name in layer_names:
            match = expert_pattern.search(name)
            if match:
                key = (int(match.group(1)), int(match.group(2)))
                expert_groups.setdefault(key, []).append(name)
            else:
                non_experts.append(name)

        groups = []
        group_id = 0
        for (layer_id, expert_id), names in sorted(expert_groups.items()):
            groups.append(LayerGroup(
                group_id=group_id,
                layer_names=sorted(names),
                pattern=f"layer_{layer_id}_expert_{expert_id}",
            ))
            group_id += 1
        rest = build_layer_groups(non_experts, extra_group_patterns or [])
        for group in rest:
            groups.append(LayerGroup(
                group_id=group_id,
                layer_names=group.layer_names,
                pattern=group.pattern,
            ))
            group_id += 1
        return groups

    grouping_module.build_layer_groups = build_layer_groups
    grouping_module.build_moe_per_expert_groups = build_moe_per_expert_groups


def patch_rco_quantizer_source(source: str) -> str:
    """Patch upstream RCO to use streamed Gemma 4 weights and timed data loading."""
    old_loader = (
        "    model = AutoModelForCausalLM.from_pretrained(\n"
        "        args.model_name_or_path,\n"
        "        trust_remote_code=True,\n"
        "        torch_dtype=args.dtype,\n"
        "        low_cpu_mem_usage=args.low_cpu_mem_usage,\n"
        "        attn_implementation=args.attn_implementation,\n"
        "    )\n"
    )
    new_loader = (
        "    from integration.rco_streaming import load_gemma4_streamed_model\n"
        "    model = load_gemma4_streamed_model(\n"
        "        args.model_name_or_path, dtype=args.dtype, device=device,\n"
        "        attn_implementation=args.attn_implementation\n"
        "    )\n"
    )
    if new_loader not in source:
        if old_loader not in source:
            raise SystemExit(
                "Unsupported upstream RCO run_quantize.py: could not locate "
                "the full-model loader anchor for Gemma 4 streaming."
            )
        source = source.replace(old_loader, new_loader, 1)

    # Use a numeric IPv4 endpoint for PyTorch TCPStore; env:// may resolve localhost
    # through an address-family lookup that attempts an unavailable IPv6 socket.
    old_dist_init = '        dist.init_process_group(backend="nccl", init_method="env://")\n'
    new_dist_init = (
        '        dist.init_process_group(\n'
        '            backend="nccl",\n'
        '            init_method="tcp://127.0.0.1:" + os.environ["MASTER_PORT"],\n'
        '            rank=int(os.environ["RANK"]),\n'
        '            world_size=int(os.environ["WORLD_SIZE"]),\n'
        '        )\n'
    )
    if new_dist_init not in source:
        if old_dist_init not in source:
            raise SystemExit(
                "Unsupported upstream RCO run_quantize.py: could not locate "
                "the distributed initialization anchor for IPv4 TCPStore."
            )
        source = source.replace(old_dist_init, new_dist_init, 1)
    source = source.replace(
        "    print(model)\n",
        '    print("[RCO STREAM] Gemma 4 layer-at-a-time checkpoint loader active.")\n',
        1,
    )

    old_tokenizer = (
        "    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=False)\n"
        "    # Load calibration data\n"
        "    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings\n"
        "    calibration_data = get_data(\n"
        "        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True\n"
        "    )\n"
    )
    new_tokenizer = (
        "    from integration.rco_streaming import log_rco_timing\n"
        "    stage_wall = time.perf_counter()\n"
        "    stage_cpu = time.process_time()\n"
        "    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=False)\n"
        "    log_rco_timing(\"tokenizer_load\", stage_wall, stage_cpu, device=device)\n"
        "    # Load calibration data\n"
        "    text_config = getattr(model.config, \"text_config\", None)\n"
        "    if text_config is None:\n"
        "        text_config = model.config\n"
        "    args.calibration_sequence_length = args.calibration_sequence_length or text_config.max_position_embeddings\n"
        "    stage_wall = time.perf_counter()\n"
        "    stage_cpu = time.process_time()\n"
        "    calibration_data = get_data(\n"
        "        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True\n"
        "    )\n"
        "    log_rco_timing(\"calibration_data_load\", stage_wall, stage_cpu, device=device, details=f\"sequences={len(calibration_data)} tokens={args.calibration_tokens} sequence_length={args.calibration_sequence_length}\")\n"
    )
    old_tokenizer_previously_patched = (
        "    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=False)\n"
        "    # Load calibration data\n"
        "    text_config = getattr(model.config, \"text_config\", None)\n"
        "    if text_config is None:\n"
        "        text_config = model.config\n"
        "    args.calibration_sequence_length = args.calibration_sequence_length or text_config.max_position_embeddings\n"
        "    calibration_data = get_data(\n"
        "        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True\n"
        "    )\n"
    )
    if new_tokenizer not in source:
        if old_tokenizer in source:
            source = source.replace(old_tokenizer, new_tokenizer, 1)
        elif old_tokenizer_previously_patched in source:
            source = source.replace(old_tokenizer_previously_patched, new_tokenizer, 1)
        else:
            raise SystemExit(
                "Unsupported upstream RCO run_quantize.py: could not locate "
                "the tokenizer/calibration-data timing anchors."
            )

    old_prepare = (
        "    # Take slice (if running on multiple workers)\n"
        "    if dist_utils.is_dist_available_and_initialized():\n"
        "        num_seq_per_rank = len(calibration_data) // world_size\n"
        "        calibration_data = calibration_data[rank * num_seq_per_rank : (rank + 1) * num_seq_per_rank]\n"
        "    calibration_data = [([], {\"input_ids\": input_ids}) for input_ids in calibration_data]\n"
        "    dist.barrier()\n"
    )
    new_prepare = (
        "    stage_wall = time.perf_counter()\n"
        "    stage_cpu = time.process_time()\n"
        "    # Take slice (if running on multiple workers)\n"
        "    if dist_utils.is_dist_available_and_initialized():\n"
        "        num_seq_per_rank = len(calibration_data) // world_size\n"
        "        calibration_data = calibration_data[rank * num_seq_per_rank : (rank + 1) * num_seq_per_rank]\n"
        "    calibration_data = [([], {\"input_ids\": input_ids}) for input_ids in calibration_data]\n"
        "    dist.barrier()\n"
        "    log_rco_timing(\"calibration_data_prepare\", stage_wall, stage_cpu, device=device, details=f\"sequences={len(calibration_data)}\")\n"
    )
    if new_prepare not in source:
        if old_prepare not in source:
            raise SystemExit(
                "Unsupported upstream RCO run_quantize.py: could not locate "
                "the calibration-data preparation anchor."
            )
        source = source.replace(old_prepare, new_prepare, 1)

    old_init_start = "    quantizer = Quantizer(\n"
    new_init_start = (
        "    stage_wall = time.perf_counter()\n"
        "    stage_cpu = time.process_time()\n"
        "    quantizer = Quantizer(\n"
    )
    if new_init_start not in source:
        if old_init_start not in source:
            raise SystemExit("Unsupported upstream RCO run_quantize.py: missing quantizer init anchor.")
        source = source.replace(old_init_start, new_init_start, 1)

    old_init_end = (
        "        verbose=args.verbose,\n"
        "    )\n"
        "    # Prepare save dir\n"
    )
    new_init_end = (
        "        verbose=args.verbose,\n"
        "    )\n"
        "    log_rco_timing(\"quantizer_init\", stage_wall, stage_cpu, device=device)\n"
        "    # Prepare save dir\n"
    )
    if new_init_end not in source:
        if old_init_end not in source:
            raise SystemExit("Unsupported upstream RCO run_quantize.py: missing quantizer init end anchor.")
        source = source.replace(old_init_end, new_init_end, 1)

    return source

def _force_ipv4_process_group() -> None:
    """Force process-group and available TCPStore creation onto IPv4 loopback."""
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    original_init_process_group = dist.init_process_group

    # PyTorch does not expose TCPStore from the same module in every release.
    original_tcp_store = getattr(dist, "TCPStore", None)
    if original_tcp_store is None:
        original_tcp_store = getattr(c10d, "TCPStore", None)

    def init_process_group(*args, **kwargs):
        positional = list(args)

        def get_argument(name, index, default=None):
            if len(positional) > index:
                return positional[index]
            return kwargs.get(name, default)

        def set_argument(name, index, value):
            if len(positional) > index:
                positional[index] = value
                kwargs.pop(name, None)
            else:
                kwargs[name] = value

        store = get_argument("store", 5)
        init_method = get_argument("init_method", 1)
        if store is None:
            port = os.environ.get("MASTER_PORT", "29500")
            if init_method in (None, "env://"):
                set_argument("init_method", 1, f"tcp://127.0.0.1:{port}")
                set_argument("rank", 4, int(os.environ.get("RANK", "0")))
                set_argument("world_size", 3, int(os.environ.get("WORLD_SIZE", "1")))
            elif isinstance(init_method, str) and init_method.startswith("tcp://localhost:"):
                set_argument(
                    "init_method",
                    1,
                    init_method.replace("tcp://localhost:", "tcp://127.0.0.1:", 1),
                )

        effective_init_method = get_argument("init_method", 1)
        print(
            "[RCO DISTRIBUTED] init_process_group "
            f"backend={get_argument('backend', 0)!r} "
            f"init_method={effective_init_method!r} "
            f"rank={get_argument('rank', 4)!r} "
            f"world_size={get_argument('world_size', 3)!r} "
            f"explicit_store={store is not None}",
            flush=True,
        )
        return original_init_process_group(*positional, **kwargs)

    dist.init_process_group = init_process_group

    if original_tcp_store is not None:
        def tcp_store_ipv4(*args, **kwargs):
            positional = list(args)
            host = positional[0] if positional else kwargs.get("host_name")
            if host in {"localhost", "::1"}:
                host = "127.0.0.1"
                if positional:
                    positional[0] = host
                    kwargs.pop("host_name", None)
                else:
                    kwargs["host_name"] = host
            port = positional[1] if len(positional) > 1 else kwargs.get("port")
            print(
                f"[RCO DISTRIBUTED] TCPStore host={host!r} port={port!r}",
                flush=True,
            )
            return original_tcp_store(*positional, **kwargs)

        # Patch only aliases that this PyTorch version actually exports.
        if hasattr(dist, "TCPStore"):
            dist.TCPStore = tcp_store_ipv4
        if hasattr(c10d, "TCPStore"):
            c10d.TCPStore = tcp_store_ipv4
    else:
        print(
            "[RCO DISTRIBUTED] TCPStore Python alias unavailable; "
            "using IPv4 init_method enforcement only",
            flush=True,
        )

    print(
        f"[RCO DISTRIBUTED] IPv4 enforcement active; "
        f"MASTER_ADDR={os.environ['MASTER_ADDR']} "
        f"MASTER_PORT={os.environ.get('MASTER_PORT', '29500')}",
        flush=True,
    )


def main() -> int:
    _force_ipv4_process_group()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rco-root", type=Path, required=True)
    parser.add_argument("command", choices=("quantize", "search"))
    known, remainder = parser.parse_known_args()

    root = known.rco_root.resolve()
    src = root / "src"
    if not (root / "run_quantize.py").is_file() or not (src / "quant").is_dir():
        raise SystemExit(f"{root} is not a supported IST-DASLab/RCO checkout.")

    sys.path.insert(0, str(src))
    sys.path.insert(0, str(root))
    sys.argv = [str(root / ("run_quantize.py" if known.command == "quantize" else "rco_search_quant.py"))] + remainder

    import quant.model_utils as model_utils
    from quant.gemma4_support import (
        Gemma4Quantizer,
        patch_model_utils,
        unfuse_gemma4_block,
    )

    patch_model_utils(model_utils)

    if known.command == "quantize":
        import quant.quantizer as quantizer_module
        quantizer_module.Quantizer = Gemma4Quantizer

        target = root / "run_quantize.py"
        source = target.read_text(encoding="utf-8")
        patched_source = patch_rco_quantizer_source(source)
        if patched_source != source:
            target.write_text(patched_source, encoding="utf-8")
        runpy.run_path(str(target), run_name="__main__")
        return 0

    import grouping as grouping_module
    import models as models_module
    import torch
    import unfuse as unfuse_module

    _patch_grouping(grouping_module)

    search_quant_source = root / "src" / "search" / "quant.py"
    original_search_quant = search_quant_source.read_text(encoding="utf-8")
    patched_search_quant = patch_rco_search_deltas(original_search_quant)
    if patched_search_quant != original_search_quant:
        search_quant_source.write_text(patched_search_quant, encoding="utf-8")
        print("Applied FP32 RCO search-delta precision patch", flush=True)

    original_load_model = models_module.load_model

    def load_model_with_single_gpu_offload(
        model_path,
        dtype="float32",
        device_map="balanced",
        max_memory=None,
        offload_folder=None,
    ):
        if (
            torch.cuda.device_count() == 1
            and device_map not in (None, "single")
            and max_memory is None
        ):
            gpu_gb = float(os.environ.get("RCO_GPU_MEMORY_GB", "12"))
            cpu_gb = float(os.environ.get("RCO_CPU_MEMORY_GB", "20"))
            max_memory = {
                0: int(gpu_gb * 1024**3),
                "cpu": int(cpu_gb * 1024**3),
            }
        return original_load_model(
            model_path,
            dtype=dtype,
            device_map=device_map,
            max_memory=max_memory,
            offload_folder=offload_folder,
        )

    models_module.load_model = load_model_with_single_gpu_offload

    def unfuse_gemma4_model(model):
        if getattr(model.config, "model_type", None) != "gemma4":
            return unfuse_module._original_unfuse_moe_experts(model)
        replaced = []
        for layer_id, block in enumerate(model.model.language_model.layers):
            if unfuse_gemma4_block(block):
                replaced.append(f"model.language_model.layers.{layer_id}.experts")
        return replaced

    if not hasattr(unfuse_module, "_original_unfuse_moe_experts"):
        unfuse_module._original_unfuse_moe_experts = unfuse_module.unfuse_moe_experts
    unfuse_module.unfuse_moe_experts = unfuse_gemma4_model

    runpy.run_path(str(root / "rco_search_quant.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
