"""Idempotent, dtype-selectable runtime patches for the pinned upstream GSQ checkout."""

from __future__ import annotations

import re
from pathlib import Path


_GSQ_DTYPE_ALIASES = {
    "fp32": "float32",
    "float32": "float32",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
}


def normalize_gsq_dtype(value: str) -> str:
    """Return the PyTorch dtype name for a supported GSQ precision alias."""
    normalized = str(value).strip().lower()
    try:
        return _GSQ_DTYPE_ALIASES[normalized]
    except KeyError:
        raise ValueError(
            "GSQ_DTYPE must be one of fp32, bf16, or fp16; "
            f"got {value!r}"
        ) from None


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    if new in source:
        return source
    if old not in source:
        raise RuntimeError(f"Missing patch anchor: {label}")
    return source.replace(old, new, 1)


def patch_activation_cache(source: str) -> str:
    start = source.index("def create_dict(")
    end = source.index("\ndef _cleanup_act_cache_mmap", start)
    current = source[start:end]
    if "element_size = torch.empty((), dtype=dtype).element_size()" in current:
        return source
    replacement = '''def create_dict(num_samples, seqlen, hidden_size, dtype, mmap_dir=None, mmap_threshold_bytes=2 * 1024 ** 3):
    element_size = torch.empty((), dtype=dtype).element_size()
    nbytes = num_samples * seqlen * hidden_size * element_size
    if mmap_dir is not None and nbytes > mmap_threshold_bytes:
        import numpy as np
        os.makedirs(mmap_dir, exist_ok=True)
        path = os.path.join(mmap_dir, f"act_{os.getpid()}_{num_samples}x{seqlen}x{hidden_size}.bin")
        arr = np.memmap(
            path,
            dtype="uint8",
            mode="w+",
            shape=(num_samples, seqlen, hidden_size * element_size),
        )
        inps = torch.from_numpy(arr).view(dtype)
        return {"input": inps, "_mmap_path": path}
    inps = torch.zeros((num_samples, seqlen, hidden_size), dtype=dtype, device="cpu")
    return {"input": inps}
'''
    return source[:start] + replacement.rstrip() + source[end:]


def patch_config_defaults(source: str) -> str:
    source = _replace_once(
        source,
        '    dtype: str = "bfloat16"',
        '    dtype: str = "float32"',
        "GSQ model dtype default",
    )
    source = _replace_once(
        source,
        '    logits_dtype: str = "bfloat16"',
        '    logits_dtype: str = "float32"',
        "GSQ logits dtype default",
    )
    return source


def patch_config_dtype_env(source: str) -> str:
    """Override model and Gumbel-logit dtype from GSQ_DTYPE after YAML parsing."""
    if 'raw_dtype = os.environ.get("GSQ_DTYPE"' in source:
        return source

    marker = "def _apply_env_overrides(cfg):\n"
    start = source.find(marker)
    end = source.find("\ndef load_config(", start)
    if start < 0 or end < 0:
        raise RuntimeError("Could not locate _apply_env_overrides() in GSQ config.py")

    function = source[start:end].rstrip()
    function += '''

    raw_dtype = os.environ.get("GSQ_DTYPE", "fp32").strip().lower()
    dtype_map = {
        "fp32": "float32",
        "float32": "float32",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
    }
    try:
        selected_dtype = dtype_map[raw_dtype]
    except KeyError:
        raise ValueError(
            "GSQ_DTYPE must be one of fp32, bf16, or fp16; "
            f"got {raw_dtype!r}"
        ) from None
    cfg.model.dtype = selected_dtype
    cfg.quantization.logits_dtype = selected_dtype
'''
    return source[:start] + function + "\n\n" + source[end + 1:]


def patch_base_loading(source: str) -> str:
    source = _replace_once(
        source,
        'with safe_open(shard, framework="pt", device=str(self.device)) as f:',
        'with safe_open(shard, framework="pt", device="cpu") as f:',
        "load source tensors on CPU before explicit dtype conversion",
    )
    source = _replace_once(
        source,
        '                    set_module_tensor_to_device(self.model, model_name, self.device, value=t, dtype=t.dtype)\n',
        '                    target_dtype = self.dtype if t.is_floating_point() else t.dtype\n'
        '                    set_module_tensor_to_device(self.model, model_name, self.device, value=t, dtype=target_dtype)\n',
        "cast floating checkpoint tensors to configured model dtype",
    )
    return source


def patch_router_cache(source: str) -> str:
    """Select the router-cache dtype from GSQ_DTYPE instead of hard-coding FP32."""
    helper = '''


def _gsq_runtime_dtype():
    value = os.environ.get("GSQ_DTYPE", "fp32").strip().lower()
    dtype_map = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    try:
        return dtype_map[value]
    except KeyError:
        raise ValueError(
            "GSQ_DTYPE must be one of fp32, bf16, or fp16; "
            f"got {value!r}"
        ) from None
'''
    if "def _gsq_runtime_dtype():" not in source:
        if "import torch\n" not in source:
            raise RuntimeError("Could not locate torch import in router_cache.py")
        import_os = "" if "import os\n" in source else "import os\n"
        source = source.replace(
            "import torch\n",
            "import torch\n" + import_os + helper + "\n",
            1,
        )
    elif "import os\n" not in source:
        source = source.replace("import torch\n", "import torch\nimport os\n", 1)

    pattern = re.compile(
        r"weight_dtype\s*=\s*torch\.(?:bfloat16|float16|float32)"
    )
    source, count = pattern.subn("weight_dtype=_gsq_runtime_dtype()", source)
    if count == 0 and source.count("weight_dtype=_gsq_runtime_dtype()") == 2:
        return source
    if count != 2:
        raise RuntimeError(
            "Expected two router-cache weight_dtype defaults; "
            f"replaced {count}"
        )
    return source




def patch_async_checkpoint_saving(source: str) -> str:
    """Stage immutable checkpoint snapshots in pinned RAM and serialize them asynchronously."""
    start = source.index("    def save_to_disc(")
    end = source.index("    def save_attention_to_disc(", start)
    current = source[start:end]
    if "def _gsq_save_worker(self):" in source and "[GSQ_ASYNC_SAVE]" in current:
        return source

    methods = '''    def _gsq_ensure_save_worker(self):
        import os
        import queue
        import threading

        if getattr(self, "_gsq_save_queue", None) is not None:
            return

        max_gib = float(os.environ.get("GSQ_ASYNC_SAVE_MAX_GIB", "8.0"))
        if max_gib <= 0:
            raise ValueError("GSQ_ASYNC_SAVE_MAX_GIB must be positive")

        self._gsq_save_queue = queue.Queue()
        self._gsq_save_lock = threading.Lock()
        self._gsq_save_condition = threading.Condition(self._gsq_save_lock)
        self._gsq_save_pending = 0
        self._gsq_save_pending_bytes = 0
        self._gsq_save_max_bytes = int(max_gib * (1024 ** 3))
        self._gsq_save_error = None

        copy_enabled = (
            torch.cuda.is_available()
            and str(self.device).startswith("cuda")
        )
        self._gsq_save_copy_stream = (
            torch.cuda.Stream(device=self.device) if copy_enabled else None
        )

        self._gsq_save_thread = threading.Thread(
            target=self._gsq_save_worker,
            name="gsq-checkpoint-writer",
            daemon=True,
        )
        self._gsq_save_thread.start()

    def _gsq_apply_checkpoint_pairs(self, prefix, pairs):
        """Apply quantized tensors to the live layer before asynchronous persistence."""
        import re

        saved_prefixes = getattr(self, "_gsq_in_memory_saved_prefixes", None)
        if saved_prefixes is None:
            saved_prefixes = set()
            self._gsq_in_memory_saved_prefixes = saved_prefixes

        expert_pattern = getattr(self, "_EXPERT_NAME", None)
        for name, pair in pairs.items():
            weight = pair[0].detach()
            full_name = f"{prefix}.{name}"
            expert_match = (
                expert_pattern.match(full_name)
                if expert_pattern is not None
                else None
            )

            if expert_match is not None and hasattr(self, "_write_fused_expert_slice"):
                layer_prefix, expert_id, projection = expert_match.groups()
                self._write_fused_expert_slice(
                    layer_prefix,
                    int(expert_id),
                    projection,
                    weight,
                )
                continue

            module_name = full_name.replace(".language_model", "")
            module = self.model.get_submodule(module_name)
            target = getattr(module, "weight", None)
            if target is None:
                raise RuntimeError(
                    f"Cannot apply quantized checkpoint tensor in memory: {full_name}"
                )

            with torch.no_grad():
                if target.device.type == "meta":
                    from accelerate.utils import set_module_tensor_to_device

                    set_module_tensor_to_device(
                        self.model,
                        module_name,
                        self.device,
                        value=weight.to(device=self.device, dtype=target.dtype),
                        dtype=target.dtype,
                    )
                else:
                    target.copy_(
                        weight.to(device=target.device, dtype=target.dtype)
                    )

        saved_prefixes.add(prefix)

    def _gsq_reserve_save_bytes(self, amount):
        """Bound pinned-RAM staging while allowing one oversized checkpoint task."""
        import time

        amount = max(0, int(amount))
        condition = self._gsq_save_condition
        announced = False
        with condition:
            while (
                self._gsq_save_pending_bytes > 0
                and self._gsq_save_pending_bytes + amount > self._gsq_save_max_bytes
            ):
                if not announced and self.rank == 0:
                    print(
                        "[GSQ_ASYNC_SAVE] status=ram_backpressure "
                        f"pending_gib={self._gsq_save_pending_bytes / (1024 ** 3):.2f} "
                        f"next_gib={amount / (1024 ** 3):.2f} "
                        f"limit_gib={self._gsq_save_max_bytes / (1024 ** 3):.2f}",
                        flush=True,
                    )
                    announced = True
                condition.wait(timeout=0.25)

            if amount > self._gsq_save_max_bytes and self.rank == 0:
                print(
                    "[GSQ_ASYNC_SAVE] status=oversized_task "
                    f"task_gib={amount / (1024 ** 3):.2f} "
                    f"limit_gib={self._gsq_save_max_bytes / (1024 ** 3):.2f}",
                    flush=True,
                )
            self._gsq_save_pending_bytes += amount

    def _gsq_release_save_bytes(self, amount):
        condition = self._gsq_save_condition
        with condition:
            self._gsq_save_pending_bytes = max(
                0, self._gsq_save_pending_bytes - int(amount)
            )
            condition.notify_all()

    def _gsq_save_worker(self):
        import os
        import threading
        import time
        import traceback

        while True:
            task = self._gsq_save_queue.get()
            if task is None:
                self._gsq_save_queue.task_done()
                return

            prefix, cpu_pairs, copy_done, task_bytes, queued_at = task
            temporary_path = None
            copy_wait_ms = 0.0
            compress_ms = 0.0
            write_ms = 0.0
            try:
                copy_started = time.perf_counter()
                if copy_done is not None:
                    copy_done.synchronize()
                copy_wait_ms = (time.perf_counter() - copy_started) * 1000.0

                os.makedirs(self.save_dir, exist_ok=True)
                to_save = {}
                compress_started = time.perf_counter()
                for name, weight_cpu, scale_cpu in cpu_pairs:
                    compressed = self._compress_weight(
                        weight_cpu.contiguous(),
                        scale_cpu.contiguous(),
                    )
                    base = f"{prefix}.{name}"
                    to_save[base + ".weight_packed"] = compressed["weight_packed"]
                    to_save[base + ".weight_scale"] = scale_cpu
                    to_save[base + ".weight_shape"] = compressed["weight_shape"]
                compress_ms = (time.perf_counter() - compress_started) * 1000.0

                safe = prefix.replace(".", "_")
                path = os.path.join(self.save_dir, f"{safe}.safetensors")
                temporary_path = (
                    f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
                )
                write_started = time.perf_counter()
                safe_save_file(to_save, temporary_path)
                os.replace(temporary_path, path)
                temporary_path = None
                write_ms = (time.perf_counter() - write_started) * 1000.0

                print(
                    "[GSQ_ASYNC_SAVE] "
                    f"status=written prefix={prefix} "
                    f"bytes={task_bytes} "
                    f"copy_wait_ms={copy_wait_ms:.1f} "
                    f"compress_ms={compress_ms:.1f} "
                    f"write_ms={write_ms:.1f} "
                    f"total_ms={(time.perf_counter() - queued_at) * 1000.0:.1f} "
                    f"pending={self._gsq_save_pending} "
                    f"pending_gib={self._gsq_save_pending_bytes / (1024 ** 3):.2f}",
                    flush=True,
                )
            except Exception as error:
                with self._gsq_save_lock:
                    if self._gsq_save_error is None:
                        self._gsq_save_error = error
                traceback.print_exc()
            finally:
                if temporary_path is not None:
                    try:
                        os.unlink(temporary_path)
                    except OSError:
                        pass
                with self._gsq_save_condition:
                    self._gsq_save_pending -= 1
                    self._gsq_save_pending_bytes = max(
                        0, self._gsq_save_pending_bytes - int(task_bytes)
                    )
                    self._gsq_save_condition.notify_all()
                self._gsq_save_queue.task_done()

    def flush_pending_saves(self):
        """Wait for staged checkpoints and propagate background writer failures."""
        queue = getattr(self, "_gsq_save_queue", None)
        if queue is None:
            return

        queue.join()
        error = getattr(self, "_gsq_save_error", None)
        if error is not None:
            raise RuntimeError(
                f"Background GSQ checkpoint writer failed: {error}"
            ) from error

        if self.rank == 0:
            print("[GSQ_ASYNC_SAVE] status=flushed pending=0 pending_gib=0.00", flush=True)

    def save_to_disc(self, pfx, pairs):
        """Apply quantized weights in memory and queue a pinned-RAM checkpoint snapshot."""
        self._gsq_ensure_save_worker()
        if self._gsq_save_error is not None:
            raise RuntimeError(
                f"Background GSQ checkpoint writer failed: {self._gsq_save_error}"
            ) from self._gsq_save_error

        self._gsq_apply_checkpoint_pairs(pfx, pairs)

        staging_bytes = 0
        for pair in pairs.values():
            scale_source = pair[1][0] if isinstance(pair[1], tuple) else pair[1]
            staging_bytes += pair[0].numel() * pair[0].element_size()
            staging_bytes += scale_source.numel() * scale_source.element_size()
        self._gsq_reserve_save_bytes(staging_bytes)

        cpu_pairs = []
        copy_done = None
        try:
            copy_enabled = self._gsq_save_copy_stream is not None
            if copy_enabled:
                current_stream = torch.cuda.current_stream(self.device)
                ready_event = torch.cuda.Event()
                ready_event.record(current_stream)
                copy_stream = self._gsq_save_copy_stream

                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ready_event)
                    for name, pair in pairs.items():
                        weight_source = pair[0].detach()
                        scale_source = (
                            pair[1][0]
                            if isinstance(pair[1], tuple)
                            else pair[1]
                        ).detach()

                        weight_cpu = torch.empty(
                            tuple(weight_source.shape),
                            dtype=weight_source.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                        scale_cpu = torch.empty(
                            tuple(scale_source.shape),
                            dtype=scale_source.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                        weight_cpu.copy_(weight_source, non_blocking=True)
                        scale_cpu.copy_(scale_source, non_blocking=True)
                        weight_source.record_stream(copy_stream)
                        scale_source.record_stream(copy_stream)
                        cpu_pairs.append((name, weight_cpu, scale_cpu))

                    copy_done = torch.cuda.Event()
                    copy_done.record(copy_stream)
            else:
                for name, pair in pairs.items():
                    scale_source = pair[1][0] if isinstance(pair[1], tuple) else pair[1]
                    cpu_pairs.append((
                        name,
                        pair[0].detach().cpu().contiguous(),
                        scale_source.detach().cpu().contiguous(),
                    ))

            queued_at = time.perf_counter()
            with self._gsq_save_lock:
                self._gsq_save_pending += 1
            try:
                self._gsq_save_queue.put(
                    (pfx, cpu_pairs, copy_done, staging_bytes, queued_at)
                )
            except Exception:
                with self._gsq_save_condition:
                    self._gsq_save_pending -= 1
                    self._gsq_save_pending_bytes = max(
                        0, self._gsq_save_pending_bytes - staging_bytes
                    )
                    self._gsq_save_condition.notify_all()
                raise
        except Exception:
            with self._gsq_save_condition:
                self._gsq_save_pending_bytes = max(
                    0, self._gsq_save_pending_bytes - staging_bytes
                )
                self._gsq_save_condition.notify_all()
            raise

        if self.rank == 0:
            print(
                "[GSQ_ASYNC_SAVE] "
                f"status=staged prefix={pfx} "
                f"bytes={staging_bytes} "
                f"pending={self._gsq_save_pending} "
                f"pending_gib={self._gsq_save_pending_bytes / (1024 ** 3):.2f}",
                flush=True,
            )

'''
    return source[:start] + methods + source[end:]


def patch_step_timing_base(source: str) -> str:
    start = source.index("    def calculate_mse(")
    end = source.index("    def forward_with_quantized(", start)
    current = source[start:end]
    if "step_timing=None" in current:
        return source
    method = '''    def calculate_mse(
        self,
        batch,
        quantized_weights,
        self_attn,
        validation=False,
        accumulation_steps=1,
        step_timing=None,
    ):
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            phase_start = time.perf_counter()
        with torch.no_grad():
            out_fp = self.forward_with_quantized(batch, None, self_attn)
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["reference_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        out_q = self.forward_with_quantized(batch, quantized_weights, self_attn)
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["quantized_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        mse = self.loss_fn(out_q, out_fp)
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["loss"] += time.perf_counter() - phase_start

        if not validation:
            if step_timing is not None:
                phase_start = time.perf_counter()
            (mse / accumulation_steps).backward()
            if step_timing is not None:
                torch.cuda.current_stream(self.device).synchronize()
                step_timing["backward"] += time.perf_counter() - phase_start

        return mse.item()

'''
    return source[:start] + method + source[end:]


def patch_step_timing_trainer(source: str) -> str:
    if "GSQ_STEP_TIMING" in source:
        return source
    if "import os\n" not in source:
        source = source.replace("import math\n", "import math\nimport os\n", 1)
    start = source.index("    def train_step(")
    end = source.index("    def _build_weights(", start)
    method = '''    def train_step(self, batch, temperature, scale, microbatch_size):
        timing_enabled = os.environ.get("GSQ_STEP_TIMING", "0") == "1"
        timings = None
        if timing_enabled:
            timings = {
                "zero_grad": 0.0,
                "quantizer_forward": 0.0,
                "reference_forward": 0.0,
                "quantized_forward": 0.0,
                "loss": 0.0,                "backward": 0.0,
                "optimizer_step": 0.0,
            }
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.current_stream(self.device).synchronize()
            phase_start = time.perf_counter()

        self.optimizer.zero_grad(set_to_none=True)
        if timings is not None:
            torch.cuda.current_stream(self.device).synchronize()
            timings["zero_grad"] += time.perf_counter() - phase_start

        batch_size, seq_len, hidden_dim = batch.shape
        accumulation_steps = max(1, batch_size // microbatch_size)
        total_loss = 0.0

        for i in range(accumulation_steps):
            micro_batch = batch[i * microbatch_size:(i + 1) * microbatch_size]
            quantized_weights = {}

            if timings is not None:
                phase_start = time.perf_counter()
            for tensor_name, quantizer in self.quantizers.items():
                if self.use_dist and self.model.is_moe:
                    prefix, leaf = tensor_name.rsplit(".", 1)
                    if prefix not in quantized_weights:
                        quantized_weights[prefix] = {}
                    quantized_weights[prefix][leaf] = quantizer.forward(temperature, scale)
                else:
                    quantized_weights[tensor_name] = quantizer.forward(temperature, scale)
            if timings is not None:
                torch.cuda.current_stream(self.device).synchronize()
                timings["quantizer_forward"] += time.perf_counter() - phase_start

            owns_batch_key = getattr(
                self.model, "_gsq_active_batch_key", None
            ) is None
            if owns_batch_key:
                cache_storage = micro_batch.untyped_storage()
                self.model._gsq_active_batch_key = (
                    str(micro_batch.device),
                    int(cache_storage.data_ptr()),
                    int(micro_batch.storage_offset()),
                    tuple(micro_batch.shape),
                    str(micro_batch.dtype),
                )
            try:
                soft_loss = self.model.calculate_mse(
                    micro_batch.to(self.device),
                    quantized_weights,
                    self.train_attn,
                    accumulation_steps=accumulation_steps,
                    step_timing=timings,
                )
            finally:
                if owns_batch_key:
                    self.model._gsq_active_batch_key = None
            total_loss += soft_loss / accumulation_steps

        if timings is not None:
            phase_start = time.perf_counter()
        self.scheduler.step()
        if not self.model.is_moe and self.use_dist:
            self.average_grads()
        self.optimizer.step()
        if timings is not None:
            torch.cuda.current_stream(self.device).synchronize()
            timings["optimizer_step"] += time.perf_counter() - phase_start

        quantized_weights.clear()
        if self.use_dist:
            pg = dist.group.WORLD
            if isinstance(total_loss, torch.Tensor):
                t = total_loss.detach().to(device=self.device, dtype=torch.float32)
            else:
                t = torch.tensor(total_loss, device=self.device, dtype=torch.float32)
            if self.model.is_moe:
                dist.all_reduce(t, op=dist.ReduceOp.SUM, group=pg)
            else:
                dist.all_reduce(t, op=dist.ReduceOp.AVG, group=pg)
            total_loss = t

        if timings is not None:
            step_idx = int(getattr(self, "_step_timing_counter", 0)) + 1
            self._step_timing_counter = step_idx
            limit = int(os.environ.get("GSQ_STEP_TIMING_LIMIT", "3"))
            if step_idx <= limit:
                expert_id = "dense"
                for name in self.quantizers:
                    if ".experts." in name:
                        expert_id = name.split(".experts.", 1)[1].split(".", 1)[0]
                        break
                free_vram, total_vram = torch.cuda.mem_get_info(self.device)
                peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                peak_reserved = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
                values = {key: value * 1000.0 for key, value in timings.items()}
                total_ms = sum(values.values())
                print(
                    f"[GSQ_STEP_TIMING] layer={self.model.current_layer_idx} "
                    f"expert={expert_id} step={step_idx} "
                    f"zero_grad_ms={values['zero_grad']:.2f} "
                    f"quantizer_forward_ms={values['quantizer_forward']:.2f} "
                    f"reference_forward_ms={values['reference_forward']:.2f} "
                    f"quantized_forward_ms={values['quantized_forward']:.2f} "
                    f"loss_ms={values['loss']:.2f} backward_ms={values['backward']:.2f} "
                    f"optimizer_step_ms={values['optimizer_step']:.2f} total_ms={total_ms:.2f} "
                    f"peak_alloc_gib={peak_alloc:.3f} peak_reserved_gib={peak_reserved:.3f} "
                    f"free_vram_gib={free_vram / (1024 ** 3):.3f} "
                    f"total_vram_gib={total_vram / (1024 ** 3):.3f}",
                    flush=True,
                )

        return total_loss

'''
    return source[:start] + method + source[end:]


def patch_gemma_adapter(source: str) -> str:
    if "def _expert_ids_to_train(self)" not in source:
        marker = "    def get_layer_initialization(self, trainer, gpt_all, config, logging, is_attn=False):\n"
        methods = '''    def _log_expert_routing(self, route_batches):
        """Record calibration-token counts for every routed expert."""
        import json
        counts = torch.zeros(self.num_experts, dtype=torch.long)
        for routes in route_batches:
            counts += torch.bincount(
                routes.reshape(-1).long(), minlength=self.num_experts
            )[:self.num_experts]
        values = counts.tolist()
        zero = [index for index, count in enumerate(values) if count == 0]
        ordered = sorted(values)
        if self.rank == 0:
            print(
                f"[Routing] layer={self.current_layer_idx} min={ordered[0]} "
                f"median={ordered[len(ordered) // 2]} max={ordered[-1]} "
                f"zero_experts={zero}",
                flush=True,
            )
            runtime = os.environ.get("GSQ_RUNTIME")
            if runtime:
                os.makedirs(runtime, exist_ok=True)
                path = os.path.join(runtime, f"routing_layer{self.current_layer_idx}.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(
                        {"layer": self.current_layer_idx, "tokens_per_expert": values, "zero_experts": zero},
                        handle,
                    )

    def _expert_ids_to_train(self):
        """Restrict expert training for isolated diagnostics when explicitly requested."""
        raw = os.environ.get("GSQ_EXPERT_IDS", "").strip()
        if not raw:
            return range(self.num_experts)
        ids = [int(value.strip()) for value in raw.split(",") if value.strip()]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("GSQ_EXPERT_IDS must contain unique expert IDs")
        if any(value < 0 or value >= self.num_experts for value in ids):
            raise ValueError(f"GSQ_EXPERT_IDS must be in [0, {self.num_experts - 1}]")
        return ids

'''
        if marker not in source:
            raise RuntimeError("Missing Gemma adapter insertion point")
        source = source.replace(marker, methods + marker, 1)
    if "self._log_expert_routing(route_batches)" not in source:
        source = _replace_once(
            source,
            "        self._expert_calibration_cache = (hidden_batches, route_batches)\n",
            "        self._log_expert_routing(route_batches)\n        self._expert_calibration_cache = (hidden_batches, route_batches)\n",
            "Gemma routing diagnostics",
        )
    if "for expert_id in self._expert_ids_to_train():" not in source:
        loss_matches = list(re.finditer(
            r"(?m)^[ \t]*expert_gptq_losses = \[\][ \t]*$", source
        ))
        if len(loss_matches) != 1:
            raise RuntimeError(
                "Missing or ambiguous patch anchor: streamed expert loss accumulator; "
                f"expected one accumulator, found {len(loss_matches)}"
            )
        loss_anchor = loss_matches[0].end()
        loop_pattern = re.compile(
            r"(?m)^(?P<indent>[ \t]*)for expert_id in range\(self\.num_experts\):[ \t]*$"
        )
        match = loop_pattern.search(source, loss_anchor)
        if match is None:
            raise RuntimeError(
                "Missing patch anchor: selectable expert training loop after loss accumulator"
            )
        replacement = f"{match.group('indent')}for expert_id in self._expert_ids_to_train():"
        source = source[:match.start()] + replacement + source[match.end():]
    source = _replace_once(
        source,
        "            dtype=tensor.dtype,\n",
        "            dtype=self.dtype if tensor.is_floating_point() else tensor.dtype,\n",
        "Gemma checkpoint restore dtype",
    )
    return source


def patch_gemma_calculate_mse(source: str) -> str:
    if "import time\n" not in source:
        if "import torch\n" not in source:
            raise RuntimeError("Gemma adapter torch import anchor not found")
        source = source.replace("import torch\n", "import torch\nimport time\n", 1)

    start = source.index("    def calculate_mse(")
    end = source.index("    def _virtual_expert_linear(", start)
    current = source[start:end]
    if "step_timing=None" in current and "_single_expert_reference(layer, batch)" in current:
        return source

    method = '''    def calculate_mse(
        self,
        batch,
        quantized_weights,
        self_attn=False,
        validation=False,
        accumulation_steps=1,
        step_timing=None,
    ):
        if self_attn:
            return super().calculate_mse(
                batch,
                quantized_weights,
                self_attn=True,
                validation=validation,
                accumulation_steps=accumulation_steps,
                step_timing=step_timing,
            )

        layer = self.get_layer_module(self.current_layer_idx)
        weight_names = tuple(quantized_weights) if isinstance(quantized_weights, dict) else ()
        is_dense_moe = (
            bool(getattr(layer, "enable_moe_block", False))
            and any(".mlp." in name for name in weight_names)
            and not any(".experts." in name for name in weight_names)
        )

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            phase_start = time.perf_counter()

        if is_dense_moe:
            # Populate the per-sample reference cache during dense training.
            # The original MoE branch is shared by the reference and quantized
            # dense outputs, so it only needs to be evaluated once.
            _, base_sum, _, _, _, reference = self._single_expert_reference(
                layer, batch
            )
        else:
            with torch.no_grad():
                reference = self._feedforward(batch, None)

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["reference_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        if is_dense_moe:
            dense_output = self._dense_mlp(layer, batch, quantized_weights)
            dense_output = layer.post_feedforward_layernorm_1(dense_output)
            reference_expert = (
                layer.post_feedforward_layernorm_2(base_sum).reshape_as(batch)
            )
            quantized = (
                batch
                + layer.post_feedforward_layernorm(dense_output + reference_expert)            ) * layer.layer_scalar
        else:
            quantized = self._feedforward(batch, quantized_weights)

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["quantized_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        loss = self.loss_fn(quantized, reference)
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["loss"] += time.perf_counter() - phase_start

        if not validation:
            if step_timing is not None:
                phase_start = time.perf_counter()
            (loss / accumulation_steps).backward()
            if step_timing is not None:
                torch.cuda.current_stream(self.device).synchronize()
                step_timing["backward"] += time.perf_counter() - phase_start
        return loss.detach()

'''
    return source[:start] + method + source[end:]


def patch_gemma_sparse_expert_mse(source: str) -> str:
    if "def _calculate_single_expert_mse(" in source and "return_components=False" in source:
        return source

    old_signature = "    def _expert_moe(self, layer, residual, weights=None):\n"
    new_signature = "    def _expert_moe(self, layer, residual, weights=None, return_components=False):\n"
    if old_signature not in source:
        raise RuntimeError("Gemma expert-MoE signature anchor not found")
    source = source.replace(old_signature, new_signature, 1)

    old_return = "        return layer.post_feedforward_layernorm_2(output).reshape_as(residual)\n"
    new_return = "        if return_components:\n            return output, expert_input, top_weights, top_indices\n        return layer.post_feedforward_layernorm_2(output).reshape_as(residual)\n"
    if old_return not in source:
        raise RuntimeError("Gemma expert-MoE output anchor not found")
    source = source.replace(old_return, new_return, 1)

    helper = '''    def _calculate_single_expert_mse(
        self,
        batch,
        quantized_weights,
        expert_id,
        validation=False,
        accumulation_steps=1,
        step_timing=None,
    ):
        layer = self.get_layer_module(self.current_layer_idx)
        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            phase_start = time.perf_counter()

        dense_output, base_sum, expert_input, top_weights, top_indices, reference = (
            self._single_expert_reference(layer, batch)
        )

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["reference_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        route_matches = top_indices == expert_id
        token_idx = torch.nonzero(
            route_matches.any(dim=-1), as_tuple=False
        ).flatten()

        if token_idx.numel() == 0:
            zero_loss = batch.new_zeros(())
            for value in quantized_weights.values():
                tensor = value[0] if isinstance(value, tuple) else value
                zero_loss = zero_loss + tensor.sum() * 0.0
            if step_timing is not None:
                torch.cuda.current_stream(self.device).synchronize()
                step_timing["quantized_forward"] += time.perf_counter() - phase_start
            if not validation:
                (zero_loss / accumulation_steps).backward()
            return zero_loss.detach()

        route_slots = route_matches.index_select(0, token_idx).to(torch.int64).argmax(dim=-1)
        route_weights = top_weights[token_idx, route_slots].to(expert_input.dtype)
        expert_x = expert_input.index_select(0, token_idx)
        experts = layer.experts
        intermediate = self.fused_expert_intermediate_size
        prefix = f"{self.get_current_layer()}.experts.{expert_id}"

        gate_fallback = experts.gate_up_proj[expert_id, :intermediate, :]
        up_fallback = experts.gate_up_proj[expert_id, intermediate : 2 * intermediate, :]
        down_fallback = experts.down_proj[expert_id, :, :]
        gate_weight = self._weight(quantized_weights, f"{prefix}.gate_proj", gate_fallback)
        up_weight = self._weight(quantized_weights, f"{prefix}.up_proj", up_fallback)
        down_weight = self._weight(quantized_weights, f"{prefix}.down_proj", down_fallback)

        with torch.no_grad():
            reference_gate = F.linear(expert_x, gate_fallback)
            reference_up = F.linear(expert_x, up_fallback)
            reference_hidden = experts.act_fn(reference_gate) * reference_up
            reference_output = F.linear(reference_hidden, down_fallback)

        quantized_gate = F.linear(expert_x, gate_weight)
        quantized_up = F.linear(expert_x, up_weight)
        quantized_hidden = experts.act_fn(quantized_gate) * quantized_up
        quantized_output = F.linear(quantized_hidden, down_weight)

        delta = (quantized_output - reference_output) * route_weights.unsqueeze(-1)
        adjusted_sum = base_sum.index_add(0, token_idx, delta)
        adjusted_expert = layer.post_feedforward_layernorm_2(adjusted_sum).reshape_as(batch)
        quantized = (
            batch + layer.post_feedforward_layernorm(dense_output + adjusted_expert)
        ) * layer.layer_scalar

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["quantized_forward"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()

        hidden_size = reference.shape[-1]
        reference_rows = reference.reshape(-1, hidden_size).index_select(0, token_idx)
        quantized_rows = quantized.reshape(-1, hidden_size).index_select(0, token_idx)
        loss = (quantized_rows - reference_rows).square().sum() / reference.numel()

        if step_timing is not None:
            torch.cuda.current_stream(self.device).synchronize()
            step_timing["loss"] += time.perf_counter() - phase_start

        if not validation:
            if step_timing is not None:
                phase_start = time.perf_counter()
            (loss / accumulation_steps).backward()
            if step_timing is not None:
                torch.cuda.current_stream(self.device).synchronize()
                step_timing["backward"] += time.perf_counter() - phase_start
        return loss.detach()

'''
    marker = "    def calculate_mse(\n"
    if marker not in source:
        raise RuntimeError("Gemma calculate_mse insertion anchor not found")
    source = source.replace(marker, helper + marker, 1)

    method_start = source.index(marker)
    method_end = source.index("    def _virtual_expert_linear(", method_start)
    method = source[method_start:method_end]
    dispatch_anchor = "        if self_attn:\n"
    dispatch = '''        expert_ids = {
            key.split(".experts.", 1)[1].split(".", 1)[0]
            for key in quantized_weights
            if ".experts." in key
        }
        if not self_attn and len(expert_ids) == 1 and len(quantized_weights) == 3:
            expert_id = int(next(iter(expert_ids)))
            return self._calculate_single_expert_mse(
                batch,
                quantized_weights,
                expert_id,
                validation=validation,
                accumulation_steps=accumulation_steps,
                step_timing=step_timing,
            )

'''
    if dispatch_anchor not in method:
        raise RuntimeError("Gemma calculate_mse dispatch anchor not found")
    method = method.replace(dispatch_anchor, dispatch + dispatch_anchor, 1)
    return source[:method_start] + method + source[method_end:]

def patch_gemma_sparse_expert_load(source: str) -> str:
    old = '''            base = f"{self.layer_prefix}.{self.current_layer_idx}.experts"
            for expert_id in range(self.num_experts):
'''
    new = '''            base = f"{self.layer_prefix}.{self.current_layer_idx}.experts"
            for expert_id in self._expert_ids_to_train():
'''
    if new in source:
        return source
    if old not in source:
        raise RuntimeError("Gemma expert checkpoint reload anchor not found")
    return source.replace(old, new, 1)


def patch_gemma_reference_timing(source: str) -> str:
    """Measure reference-cache host dispatch time with one final device synchronization."""
    start = source.index("    def _single_expert_reference(self, layer, batch):")
    end = source.index("    def _freeze_current_layer(", start)
    current = source[start:end]
    if "[GSQ_REFERENCE_TIMING]" in current:
        return source

    method = '''    def _single_expert_reference(self, layer, batch):
        """Return cached reference parts and report host dispatch timing on demand."""
        timing_enabled = os.environ.get("GSQ_STEP_TIMING", "0") == "1"
        timings = {}
        total_started = time.perf_counter()

        def mark(name, phase_started):
            if not timing_enabled:
                return time.perf_counter()
            now = time.perf_counter()
            timings[name] = timings.get(name, 0.0) + (now - phase_started) * 1000.0
            return now

        def report(cache_state):
            if not timing_enabled:
                return
            if batch.is_cuda:
                torch.cuda.current_stream(batch.device).synchronize()
            total_wall_ms = (time.perf_counter() - total_started) * 1000.0
            fields = " ".join(
                f"{name}_host_ms={timings.get(name, 0.0):.2f}"
                for name in (
                    "key", "dense_mlp", "dense_norm", "expert_moe",
                    "cache_store", "cache_restore", "expert_input",
                    "reference_assembly", "verify",
                )
            )
            print(
                f"[GSQ_REFERENCE_TIMING] layer={self.current_layer_idx} "
                f"cache={cache_state} shape={tuple(batch.shape)} "
                f"{fields} total_wall_ms={total_wall_ms:.2f} "
                f"entries={len(self._reference_cache)} "
                f"bytes={self._reference_cache_bytes}",
                flush=True,
            )

        with torch.no_grad():
            if not self._reference_cache_enabled():
                phase_started = time.perf_counter()
                dense_output = self._dense_mlp(layer, batch, None)
                phase_started = mark("dense_mlp", phase_started)
                dense_output = layer.post_feedforward_layernorm_1(dense_output)
                phase_started = mark("dense_norm", phase_started)
                base_sum, expert_input, top_weights, top_indices = self._expert_moe(
                    layer, batch, None, return_components=True
                )
                phase_started = mark("expert_moe", phase_started)
                reference = self._reference_from_parts(
                    layer, batch, dense_output, base_sum
                )
                mark("reference_assembly", phase_started)
                report("disabled")
                return dense_output, base_sum, expert_input, top_weights, top_indices, reference

            phase_started = time.perf_counter()
            key = self._reference_cache_key(batch)
            phase_started = mark("key", phase_started)
            entry = self._reference_cache.get(key)
            if entry is not None:
                phase_started = time.perf_counter()
                device = batch.device
                dense_output = entry[0].to(device)
                base_sum = entry[1].to(device)
                top_weights = entry[2].to(device)
                top_indices = entry[3].to(device)
                phase_started = mark("cache_restore", phase_started)

                flat = batch.reshape(-1, batch.shape[-1])
                expert_input = layer.pre_feedforward_layernorm_2(flat)
                phase_started = mark("expert_input", phase_started)
                reference = self._reference_from_parts(
                    layer, batch, dense_output, base_sum
                )
                phase_started = mark("reference_assembly", phase_started)

                if (
                    os.environ.get("GSQ_REFERENCE_CACHE_VERIFY", "0") == "1"
                    and self._reference_cache_verified < 8
                ):
                    verify_started = time.perf_counter()
                    fresh = self._compute_reference_parts(layer, batch)
                    fresh_reference = self._reference_from_parts(
                        layer, batch, fresh[0], fresh[1]
                    )
                    diff = (
                        fresh_reference.float() - reference.float()
                    ).abs().max().item()
                    self._reference_cache_verified += 1
                    print(
                        f"[GSQ] reference-cache verify: max_abs_diff={diff:.3e} "
                        f"(reference max_abs={fresh_reference.float().abs().max().item():.3e})",
                        flush=True,
                    )
                    mark("verify", verify_started)
                report("hit")
                return dense_output, base_sum, expert_input, top_weights, top_indices, reference

            phase_started = time.perf_counter()
            dense_output = self._dense_mlp(layer, batch, None)
            phase_started = mark("dense_mlp", phase_started)
            dense_output = layer.post_feedforward_layernorm_1(dense_output)
            phase_started = mark("dense_norm", phase_started)
            base_sum, expert_input, top_weights, top_indices = self._expert_moe(
                layer, batch, None, return_components=True
            )
            phase_started = mark("expert_moe", phase_started)

            tensors = (dense_output, base_sum, top_weights, top_indices)
            size = sum(t.numel() * t.element_size() for t in tensors)
            limit = int(float(os.environ.get("GSQ_REFERENCE_CACHE_GB", "8")) * (1024 ** 3))
            if self._reference_cache_bytes + size <= limit:
                self._reference_cache[key] = tuple(t.detach() for t in tensors)
                self._reference_cache_bytes += size
                if not getattr(self, "_gsq_reference_cache_gpu_logged", False):
                    self._gsq_reference_cache_gpu_logged = True
                    print(
                        "[GSQ_REFERENCE_CACHE] storage=gpu "
                        f"device={batch.device} "
                        f"entries={len(self._reference_cache)} "
                        f"cache_gib={self._reference_cache_bytes / (1024 ** 3):.3f}",
                        flush=True,
                    )
                phase_started = mark("cache_store", phase_started)
            elif not self._reference_cache_full_warned:
                self._reference_cache_full_warned = True
                print(
                    "[GSQ] reference cache full "
                    f"({self._reference_cache_bytes / 1024 ** 3:.2f} GiB); remaining "
                    "samples are recomputed each step. Raise GSQ_REFERENCE_CACHE_GB "
                    "only when sufficient GPU VRAM is available.",
                    flush=True,
                )
                phase_started = mark("cache_store", phase_started)

            reference = self._reference_from_parts(
                layer, batch, dense_output, base_sum
            )
            mark("reference_assembly", phase_started)
            report("miss")
            return dense_output, base_sum, expert_input, top_weights, top_indices, reference

'''
    return source[:start] + method + source[end:]

def patch_gemma_expert_moe_timing(source: str) -> str:
    """Measure MoE dispatch stages and group routes with compact GPU metadata."""
    start = source.index("    def _expert_moe(self, layer, residual, weights=None, return_components=False):")
    end = source.index("    def _feedforward(", start)
    current = source[start:end]
    if "[GSQ_GROUPED_EXPERT_GEMM]" in current:
        return source

    method = '''    def _expert_moe(self, layer, residual, weights=None, return_components=False):
        timing_enabled = os.environ.get("GSQ_STEP_TIMING", "0") == "1"
        timings = {}
        total_started = time.perf_counter() if timing_enabled else None

        def mark(name, phase_started):
            if not timing_enabled:
                return None
            now = time.perf_counter()
            timings[name] = timings.get(name, 0.0) + (now - phase_started) * 1000.0
            return now

        def report(active_experts, token_counts):
            if not timing_enabled:
                return
            if residual.is_cuda:
                torch.cuda.current_stream(residual.device).synchronize()
            total_wall_ms = (time.perf_counter() - total_started) * 1000.0
            names = (
                "pre_norm", "router", "grouping", "expert_gather",
                "gate_gemm", "up_gemm", "activation", "down_gemm", "grouped_gemm",
                "route_weight", "aggregation", "post_norm",
            )
            fields = " ".join(
                f"{name}_host_ms={timings.get(name, 0.0):.2f}" for name in names
            )
            max_tokens = max(token_counts, default=0)
            valid_slots = sum(token_counts)
            padded_slots = active_experts * max_tokens
            padding_efficiency = (
                100.0 * valid_slots / padded_slots if padded_slots else 100.0
            )
            print(
                f"[GSQ_MOE_TIMING] layer={self.current_layer_idx} "
                f"shape={tuple(residual.shape)} active_experts={active_experts} "
                f"tokens_per_expert={token_counts} max_tokens_per_expert={max_tokens} "
                f"grouped_padding_efficiency_pct={padding_efficiency:.2f} syncs=1 "
                f"{fields} total_wall_ms={total_wall_ms:.2f}",
                flush=True,
            )

        prefix = self.get_current_layer()
        flat = residual.reshape(-1, residual.shape[-1])
        phase_started = time.perf_counter() if timing_enabled else None
        expert_input = layer.pre_feedforward_layernorm_2(flat)
        if timing_enabled:
            phase_started = mark("pre_norm", phase_started)

        _, top_weights, top_indices = layer.router(flat)
        if timing_enabled:
            phase_started = mark("router", phase_started)

        token_ids = torch.arange(
            flat.shape[0], device=flat.device
        ).repeat_interleave(top_indices.shape[-1])
        expert_ids = top_indices.reshape(-1)
        route_weights = top_weights.reshape(-1).to(expert_input.dtype)

        # Group compact route metadata on the CPU to avoid a GPU sort followed by
        # a device-to-host synchronization of the sorted route IDs.
        if timing_enabled:
            phase_started = time.perf_counter()
        expert_segments = []
        token_counts = []
        if (
            os.environ.get("GSQ_CPU_ROUTE_GROUPING", "1") == "1"
            and getattr(self, "_gsq_run_grouping_active", False)
        ):
            expert_ids_host = expert_ids.detach().to(
                device="cpu", dtype=torch.int64
            ).tolist()
            route_order_host = sorted(
                range(len(expert_ids_host)),
                key=expert_ids_host.__getitem__,
            )
            sorted_expert_ids_host = [
                expert_ids_host[position] for position in route_order_host
            ]
            route_order = torch.tensor(
                route_order_host, device=expert_ids.device, dtype=torch.long
            )
        else:
            route_order = torch.argsort(expert_ids, stable=True)
            sorted_expert_ids = expert_ids.index_select(0, route_order)
            sorted_expert_ids_host = sorted_expert_ids.detach().cpu().tolist()

        segment_start = 0
        current_expert = None
        for position, expert_id in enumerate(sorted_expert_ids_host):
            if current_expert is None:
                current_expert = expert_id
            elif expert_id != current_expert:
                expert_segments.append((current_expert, segment_start, position))
                token_counts.append(position - segment_start)
                segment_start = position
                current_expert = expert_id
        if current_expert is not None:
            expert_segments.append(
                (current_expert, segment_start, len(sorted_expert_ids_host))
            )
            token_counts.append(len(sorted_expert_ids_host) - segment_start)

        if timing_enabled:
            phase_started = mark("grouping", phase_started)

        output = torch.zeros_like(expert_input)
        intermediate = self.fused_expert_intermediate_size
        fused = layer.experts

        # PROTECTED: preserve the established global grouped-GEMM behavior.
        # DO NOT bind this switch to _gsq_run_grouping_active or the GPTQ phase gate.
        # Only CPU route sorting is restricted to the Gumbel training phase.
        grouped_expert_gemm = os.environ.get("GSQ_GROUPED_EXPERT_GEMM", "1") == "1"
        if grouped_expert_gemm:
            # Bucket experts by the next power-of-two token capacity.
            buckets = {}
            for expert_id, segment_start, segment_end in expert_segments:
                token_count = segment_end - segment_start
                bucket_size = 1 << (token_count - 1).bit_length()
                buckets.setdefault(bucket_size, []).append(
                    (expert_id, segment_start, segment_end)
                )

            for bucket_size, segments in sorted(buckets.items()):
                phase_started = time.perf_counter() if timing_enabled else None
                input_batches = []
                fused_weight_batches = []
                down_weight_batches = []
                route_positions_batches = []
                token_indices_batches = []
                route_weight_batches = []
                valid_counts = []

                for expert_id, segment_start, segment_end in segments:
                    route_positions = route_order[segment_start:segment_end]
                    token_idx = token_ids.index_select(0, route_positions)
                    x = expert_input.index_select(0, token_idx)
                    expert_prefix = f"{prefix}.experts.{expert_id}"

                    gate_fallback = fused.gate_up_proj[expert_id, :intermediate, :]
                    up_fallback = fused.gate_up_proj[expert_id, intermediate : 2 * intermediate, :]
                    down_fallback = fused.down_proj[expert_id, :, :]
                    gate_weight = self._weight(
                        weights, f"{expert_prefix}.gate_proj", gate_fallback
                    )
                    up_weight = self._weight(
                        weights, f"{expert_prefix}.up_proj", up_fallback
                    )
                    down_weight = self._weight(
                        weights, f"{expert_prefix}.down_proj", down_fallback
                    )

                    padded_x = x.new_zeros((bucket_size, x.shape[-1]))
                    padded_x[:x.shape[0]] = x
                    input_batches.append(padded_x)
                    fused_weight_batches.append(torch.cat((gate_weight, up_weight), dim=0))
                    down_weight_batches.append(down_weight)
                    route_positions_batches.append(route_positions)
                    token_indices_batches.append(token_idx)
                    route_weight_batches.append(
                        route_weights.index_select(0, route_positions)
                    )
                    valid_counts.append(x.shape[0])

                input_batch = torch.stack(input_batches, dim=0)
                fused_weight_batch = torch.stack(fused_weight_batches, dim=0)
                down_weight_batch = torch.stack(down_weight_batches, dim=0)

                # One batched GEMM computes gate and up projections together.
                fused_projection = torch.bmm(
                    input_batch, fused_weight_batch.transpose(1, 2)
                )
                gate, up = fused_projection.split(intermediate, dim=-1)
                hidden = fused.act_fn(gate) * up

                # One batched GEMM computes all expert down projections.
                expert_outputs = torch.bmm(
                    hidden, down_weight_batch.transpose(1, 2)
                )
                if timing_enabled:
                    phase_started = mark("grouped_gemm", phase_started)

                for index, valid_count in enumerate(valid_counts):
                    expert_output = expert_outputs[index, :valid_count]
                    token_idx = token_indices_batches[index]
                    selected_route_weights = route_weight_batches[index]
                    expert_output = expert_output * selected_route_weights.unsqueeze(-1)
                    output.index_add_(0, token_idx, expert_output.to(output.dtype))
                if timing_enabled:
                    phase_started = mark("aggregation", phase_started)
        else:
            for expert_id, segment_start, segment_end in expert_segments:
                phase_started = time.perf_counter() if timing_enabled else None
                route_positions = route_order[segment_start:segment_end]
                token_idx = token_ids.index_select(0, route_positions)
                x = expert_input.index_select(0, token_idx)
                expert_prefix = f"{prefix}.experts.{expert_id}"

                gate_fallback = fused.gate_up_proj[expert_id, :intermediate, :]
                up_fallback = fused.gate_up_proj[expert_id, intermediate : 2 * intermediate, :]
                down_fallback = fused.down_proj[expert_id, :, :]

                gate_weight = self._weight(weights, f"{expert_prefix}.gate_proj", gate_fallback)
                up_weight = self._weight(weights, f"{expert_prefix}.up_proj", up_fallback)
                down_weight = self._weight(weights, f"{expert_prefix}.down_proj", down_fallback)
                if timing_enabled:
                    phase_started = mark("expert_gather", phase_started)

                gate = F.linear(x, gate_weight)
                if timing_enabled:
                    phase_started = mark("gate_gemm", phase_started)
                up = F.linear(x, up_weight)
                if timing_enabled:
                    phase_started = mark("up_gemm", phase_started)

                hidden = fused.act_fn(gate) * up
                if timing_enabled:
                    phase_started = mark("activation", phase_started)

                expert_output = F.linear(hidden, down_weight)
                if timing_enabled:
                    phase_started = mark("down_gemm", phase_started)

                selected_route_weights = route_weights.index_select(0, route_positions)
                expert_output = expert_output * selected_route_weights.unsqueeze(-1)
                if timing_enabled:
                    phase_started = mark("route_weight", phase_started)
                output.index_add_(0, token_idx, expert_output.to(output.dtype))
                if timing_enabled:
                    phase_started = mark("aggregation", phase_started)

        if return_components:
            report(len(expert_segments), token_counts)
            return output, expert_input, top_weights, top_indices

        result = layer.post_feedforward_layernorm_2(output).reshape_as(residual)
        if timing_enabled:
            mark("post_norm", phase_started)
        report(len(expert_segments), token_counts)
        return result

'''
    return source[:start] + method + source[end:]
def patch_gumbel_backward_timing(source: str) -> str:
    """Reuse the forward Gumbel softmax and reduce scale gradients by group."""
    if (
        "ctx.save_for_backward(quant_logits, scales, soft_quant)" in source
        and "ctx.groupsize = int(groupsize)" in source
    ):
        return source
    if "import os\n" not in source:
        source = source.replace("import torch\n", "import torch\nimport os\n", 1)
        if "import os\n" not in source:
            raise RuntimeError("Gumbel quantizer os import anchor not found")

    source = _replace_once(
        source,
        "        self.bits = bits\n",
        "        self.bits = bits\n        self.groupsize = int(groupsize)\n",
        "Gumbel quantizer group size",
    )
    source = _replace_once(
        source,
        "            self.device\n        )\n",
        "            self.device,\n            self.groupsize\n        )\n",
        "Gumbel autograd group-size argument",
    )
    source = _replace_once(
        source,
        "    def forward(ctx, quant_logits, scales, shift_values, valid_shift_mask, idx, init, temperature, scale, device):\n",
        "    def forward(ctx, quant_logits, scales, shift_values, valid_shift_mask, idx, init, temperature, scale, device, groupsize):\n",
        "Gumbel autograd forward signature",
    )
    source = _replace_once(
        source,
        "        ctx.device = device\n",
        "        ctx.device = device\n        ctx.groupsize = int(groupsize)\n",
        "Gumbel autograd group-size context",
    )

    if "ctx.save_for_backward(quant_logits, scales, soft_quant)" not in source:
        saved_anchor = "        ctx.save_for_backward(quant_logits, scales)\n"
        if saved_anchor not in source:
            raise RuntimeError("Missing Gumbel forward saved-tensors anchor")
        source = source.replace(saved_anchor, "", 1)
        source = source.replace(
            "        ctx.cuda_fwd_rng_state = torch.cuda.get_rng_state(device=device)\n",
            "",
            1,
        )
        source = _replace_once(
            source,
            "        soft_quant = F.softmax((masked_logits * ctx.scale + noise) / ctx.temperature, dim=0).to(init.dtype)\n",
            "        soft_quant = F.softmax((masked_logits * ctx.scale + noise) / ctx.temperature, dim=0).to(init.dtype)\n"
            "        ctx.save_for_backward(quant_logits, scales, soft_quant)\n",
            "Gumbel forward softmax cache",
        )

    source = _replace_once(
        source,
        "        quant_logits, scales = ctx.saved_tensors\n",
        "        quant_logits, scales, soft_quant = ctx.saved_tensors\n",
        "Gumbel backward saved tensors",
    )

    old_recompute = """        with torch.random.fork_rng(devices=[device]):
            torch.cuda.set_rng_state(ctx.cuda_fwd_rng_state, device=device)
            eps = 1e-8
            masked_logits = quant_logits.masked_fill(~valid_shift_mask, -1e9)
            u = torch.rand_like(masked_logits)
            noise = -torch.log(-torch.log(u + eps) + eps)
            soft_quant = F.softmax((masked_logits * ctx.scale + noise) / ctx.temperature, dim=0).to(init.dtype)
            soft_output = (soft_quant * shift_values.view(-1, 1, 1)).sum(dim=0)
"""
    if old_recompute not in source:
        raise RuntimeError("Missing Gumbel backward softmax recomputation block")
    source = source.replace(
        old_recompute,
        "        soft_output = (soft_quant * shift_values.view(-1, 1, 1)).sum(dim=0)\n",
        1,
    )

    old_scale_grad = """        grad_scales = torch.zeros_like(scales)
        expand_idx = idx.unsqueeze(0).expand_as(g_scale_per_col)
        grad_scales.scatter_add_(1, expand_idx, g_scale_per_col.to(scales.dtype))
"""
    new_scale_grad = """        if g_scale_per_col.shape[1] == scales.shape[1] * ctx.groupsize:
            grad_scales = (
                g_scale_per_col.to(scales.dtype)
                .reshape(scales.shape[0], scales.shape[1], ctx.groupsize)
                .sum(dim=-1)
            )
        else:
            grad_scales = torch.zeros_like(scales)
            expand_idx = idx.unsqueeze(0).expand_as(g_scale_per_col)
            grad_scales.scatter_add_(
                1, expand_idx, g_scale_per_col.to(scales.dtype)
            )
"""
    source = _replace_once(
        source,
        old_scale_grad,
        new_scale_grad,
        "Gumbel grouped scale-gradient reduction",
    )

    if "GSQ_QUANT_BACKWARD_TIMING" not in source:
        start = source.index("    def backward(ctx, grad_output):")
        return_anchor = "        return grad_quant_logits.float(), grad_scales,"
        return_index = source.index(return_anchor, start)
        method = source[start:return_index]

        method = method.replace(
            "    def backward(ctx, grad_output):\n",
            "    def backward(ctx, grad_output):\n"
            "        timing_enabled = os.environ.get(\"GSQ_STEP_TIMING\", \"0\") == \"1\"\n"
            "        if timing_enabled:\n"
            "            import time as _gsq_time\n"
            "            torch.cuda.current_stream(ctx.device).synchronize()\n"
            "            _gsq_t0 = _gsq_time.perf_counter()\n",
            1,
        )
        soft_anchor = (
            "        soft_output = (soft_quant * shift_values.view(-1, 1, 1)).sum(dim=0)\n"
        )
        if soft_anchor not in method:
            raise RuntimeError("Gumbel backward cached-soft-output anchor not found")
        method = method.replace(
            soft_anchor,
            soft_anchor
            + "        if timing_enabled:\n"
            + "            torch.cuda.current_stream(device).synchronize()\n"
            + "            _gsq_soft_output_ms = (_gsq_time.perf_counter() - _gsq_t0) * 1000.0\n"
            + "            _gsq_t0 = _gsq_time.perf_counter()\n",
            1,
        )
        scale_anchor = "        g_soft_output = grad_output * scale_per_col\n"
        if scale_anchor not in method:
            raise RuntimeError("Gumbel grouped scale-gradient timing anchor not found")
        method = method.replace(
            scale_anchor,
            "        if timing_enabled:\n"
            "            torch.cuda.current_stream(device).synchronize()\n"
            "            _gsq_scale_grad_ms = (_gsq_time.perf_counter() - _gsq_t0) * 1000.0\n"
            "            _gsq_t0 = _gsq_time.perf_counter()\n"
            + scale_anchor,
            1,
        )
        method += (
            "        if timing_enabled:\n"
            "            torch.cuda.current_stream(device).synchronize()\n"
            "            _gsq_logits_grad_ms = (_gsq_time.perf_counter() - _gsq_t0) * 1000.0\n"
            "            print(\n"
            "                f\"[GSQ_QUANT_BACKWARD_TIMING] shape={tuple(quant_logits.shape)} \"\n"
            "                f\"saved_soft_output_ms={_gsq_soft_output_ms:.2f} \"\n"
            "                f\"scale_grad_ms={_gsq_scale_grad_ms:.2f} \"\n"
            "                f\"logits_grad_ms={_gsq_logits_grad_ms:.2f}\",\n"
            "                flush=True,\n"
            "            )\n"
        )
        source = source[:start] + method + source[return_index:]

    source = _replace_once(
        source,
        "        return grad_quant_logits.float(), grad_scales, None, None, None, None, None, None, None\n",
        "        return grad_quant_logits.float(), grad_scales, None, None, None, None, None, None, None, None\n",
        "Gumbel backward return arity",
    )
    return source


def patch_rco_search_deltas(source: str) -> str:
    replacements = (
        (
            "delta = (-W_ref.float()).to(dtype=torch.bfloat16, device=delta_device)",
            "delta = (-W_ref.float()).to(dtype=torch.float32, device=delta_device)",
        ),
        (
            "delta = (W_bw.float() - W_ref.float()).to(dtype=torch.bfloat16, device=delta_device)",
            "delta = (W_bw.float() - W_ref.float()).to(dtype=torch.float32, device=delta_device)",
        ),
    )
    for old, new in replacements:
        source = _replace_once(source, old, new, "RCO FP32 search delta")
    return source






def patch_gsq_training_batching(source: str) -> str:
    """Run Gumbel updates on four samples per optimizer step without changing calibration."""
    start = source.index("    def train_layer(")
    end = source.index("    def train_step(", start)
    method = source[start:end]

    old_batch = "        batch_size = self.config.data.batch_size // self.world_size\n"
    new_batch = '''        data_batch_size = max(
            1, self.config.data.batch_size // max(1, self.world_size)
        )
        training_batch_size = int(os.environ.get("GSQ_TRAIN_BATCH_SIZE", "8"))
        if training_batch_size < 1:
            raise ValueError("GSQ_TRAIN_BATCH_SIZE must be a positive integer")
        batch_size = min(num_samples, max(data_batch_size, training_batch_size))
'''
    if "[GSQ_TRAIN_BATCHING]" not in method:
        count = method.count(old_batch)
        if count != 1:
            raise RuntimeError(
                "Missing or ambiguous GSQ train-layer batch-size anchor: "
                f"found {count}"
            )
        method = method.replace(old_batch, new_batch, 1)

    old_micro = "        micro = max(1, self.config.training.device_microbatch_size)\n"
    new_micro = '''        requested_microbatch = int(
            os.environ.get("GSQ_TRAIN_MICROBATCH_SIZE", "8")
        )
        if requested_microbatch < 1:
            raise ValueError("GSQ_TRAIN_MICROBATCH_SIZE must be a positive integer")
        micro = min(batch_size, requested_microbatch)
        if self.global_rank == 0:
            print(
                "[GSQ_TRAIN_BATCHING] "
                f"layer={layer_idx} samples={num_samples} "
                f"optimizer_batch={batch_size} gpu_microbatch={micro} "
                f"steps_per_epoch={(num_samples + batch_size - 1) // batch_size}",
                flush=True,
            )
'''
    if "[GSQ_TRAIN_BATCHING]" not in method:
        count = method.count(old_micro)
        if count != 1:
            raise RuntimeError(
                "Missing or ambiguous GSQ train-layer microbatch anchor: "
                f"found {count}"
            )
        method = method.replace(old_micro, new_micro, 1)

    return source[:start] + method + source[end:]


def patch_gsq_batch_prefetch(source: str) -> str:
    """Keep training inputs GPU-resident and prefetch batches that exceed the cache budget."""
    start = source.index("    def get_random_batch_indices(")
    end = source.index("    def average_grads(", start)
    current = source[start:end]
    if "[GSQ_BATCH_PREFETCH]" in current:
        return source

    method = '''    def get_random_batch_indices(self, x, num_samples, batch_size):
        import os

        num_batches = num_samples // batch_size
        if num_batches <= 0:
            return

        permutation = torch.randperm(num_batches).tolist()
        fraction = float(os.environ.get("GSQ_TRAIN_GPU_CACHE_FRACTION", "1.0"))
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("GSQ_TRAIN_GPU_CACHE_FRACTION must be between 0 and 1")

        cache_limit_gib = float(os.environ.get("GSQ_TRAIN_GPU_CACHE_GB", "4.0"))
        if cache_limit_gib < 0:
            raise ValueError("GSQ_TRAIN_GPU_CACHE_GB must not be negative")
        bytes_per_batch = batch_size * x[0].numel() * x.element_size()
        memory_limited_batches = (
            int(cache_limit_gib * (1024 ** 3) // bytes_per_batch)
            if bytes_per_batch
            else 0
        )
        prepared_batches = min(
            int(num_batches * fraction),
            memory_limited_batches,
        )
        if fraction > 0 and num_batches and memory_limited_batches > 0:
            prepared_batches = max(1, prepared_batches)
        prepared_batches = min(num_batches, prepared_batches)

        device = torch.device(self.device)
        source_storage = int(x.untyped_storage().data_ptr())
        cache_key = (
            int(getattr(self.model, "current_layer_idx", -1)),
            source_storage,
            tuple(x.shape),
            str(x.dtype),
            str(device),
            int(batch_size),
            int(prepared_batches),
        )

        gpu_cache = None
        if torch.cuda.is_available() and device.type == "cuda":
            cache_entry = getattr(
                self.model, "_gsq_train_input_prefetch_cache", None
            )
            if cache_entry is None or cache_entry["key"] != cache_key:
                cached_samples = prepared_batches * batch_size
                gpu_cache = (
                    x[:cached_samples].to(device)
                    if cached_samples
                    else None
                )
                cache_entry = {
                    "key": cache_key,
                    "tensor": gpu_cache,
                    "bytes": cached_samples * x[0].numel() * x.element_size(),
                }
                self.model._gsq_train_input_prefetch_cache = cache_entry
                if self.global_rank == 0:
                    print(
                        "[GSQ_BATCH_PREFETCH] "
                        f"layer={getattr(self.model, 'current_layer_idx', -1)} "
                        f"batches={num_batches} "
                        f"gpu_resident={prepared_batches} "
                        f"fraction={prepared_batches / num_batches:.3f} "
                        f"gpu_cache_gib={cache_entry['bytes'] / (1024 ** 3):.3f} "
                        f"async_chunk=4",
                        flush=True,
                    )
            else:
                gpu_cache = cache_entry["tensor"]

        if not torch.cuda.is_available() or device.type != "cuda":
            for batch_index in permutation:
                batch = x[
                    batch_index * batch_size:(batch_index + 1) * batch_size
                ]
                self.model._gsq_active_batch_key = (
                    "gsq_train_batch",
                    source_storage,
                    int(batch_index),
                    tuple(x.shape[1:]),
                    str(x.dtype),
                )
                try:
                    yield batch
                finally:
                    self.model._gsq_active_batch_key = None
            return

        remaining_ids = [
            batch_index for batch_index in permutation
            if batch_index >= prepared_batches
        ]
        if not remaining_ids:
            # All batches are already resident; yield them instead of returning an empty epoch.
            current_stream = torch.cuda.current_stream(device)
            for batch_index in permutation:
                start_index = batch_index * batch_size
                batch = gpu_cache[start_index:start_index + batch_size]
                batch.record_stream(current_stream)
                self.model._gsq_active_batch_key = (
                    "gsq_train_batch",
                    source_storage,
                    int(batch_index),
                    tuple(x.shape[1:]),
                    str(x.dtype),
                )
                try:
                    yield batch
                finally:
                    self.model._gsq_active_batch_key = None
            self.model._gsq_active_batch_key = None
            return

        chunk_size = max(
            1, int(os.environ.get("GSQ_TRAIN_PREFETCH_BATCHES", "4"))
        )
        chunks = [
            remaining_ids[index:index + chunk_size]
            for index in range(0, len(remaining_ids), chunk_size)
        ]
        sample_shape = tuple(x.shape[1:])
        slot_shape = (chunk_size * batch_size, *sample_shape)
        host_slots = [
            torch.empty(slot_shape, dtype=x.dtype, pin_memory=True)
            for _ in range(2)
        ]
        device_slots = [
            torch.empty(slot_shape, dtype=x.dtype, device=device)
            for _ in range(2)
        ]
        copy_stream = torch.cuda.Stream(device=device)
        copy_events = [None, None]
        last_use_events = [None, None]

        def prepare_chunk(chunk_ids, slot):
            previous_copy = copy_events[slot]
            if previous_copy is not None:
                # The earlier DMA is complete before its pinned source is reused.
                previous_copy.synchronize()

            sample_indices = [
                batch_index * batch_size + offset
                for batch_index in chunk_ids
                for offset in range(batch_size)
            ]
            index_tensor = torch.tensor(sample_indices, dtype=torch.long)
            gathered = x.index_select(0, index_tensor)
            valid_samples = len(sample_indices)
            host_slots[slot][:valid_samples].copy_(gathered)
            del gathered, index_tensor

            with torch.cuda.stream(copy_stream):
                previous_use = last_use_events[slot]
                if previous_use is not None:
                    copy_stream.wait_event(previous_use)
                device_slots[slot][:valid_samples].copy_(
                    host_slots[slot][:valid_samples],
                    non_blocking=True,
                )
                event = torch.cuda.Event()
                event.record(copy_stream)
            copy_events[slot] = event

        prepare_chunk(chunks[0], 0)
        if len(chunks) > 1:
            prepare_chunk(chunks[1], 1)

        current_stream = torch.cuda.current_stream(device)
        remaining_position = 0
        active_chunk = -1
        active_slot = 0

        for batch_index in permutation:
            if batch_index < prepared_batches:
                start_index = batch_index * batch_size
                batch = gpu_cache[start_index:start_index + batch_size]
                batch.record_stream(current_stream)
                self.model._gsq_active_batch_key = (
                    "gsq_train_batch",
                    source_storage,
                    int(batch_index),
                    tuple(x.shape[1:]),
                    str(x.dtype),
                )
                try:
                    yield batch
                finally:
                    self.model._gsq_active_batch_key = None
                continue

            chunk_index = remaining_position // chunk_size
            slot = chunk_index % 2
            if chunk_index != active_chunk:
                active_chunk = chunk_index
                active_slot = slot
                current_stream.wait_event(copy_events[slot])

            local_index = remaining_position % chunk_size
            start_index = local_index * batch_size
            end_index = start_index + batch_size
            batch = device_slots[slot][start_index:end_index]
            batch.record_stream(current_stream)

            self.model._gsq_active_batch_key = (
                "gsq_train_batch",
                source_storage,
                int(batch_index),
                tuple(x.shape[1:]),
                str(x.dtype),
            )
            try:
                yield batch
            finally:
                self.model._gsq_active_batch_key = None

            remaining_position += 1
            if remaining_position % chunk_size == 0:
                completed_use = torch.cuda.Event()
                completed_use.record(current_stream)
                last_use_events[slot] = completed_use
                next_chunk = chunk_index + 2
                if next_chunk < len(chunks):
                    prepare_chunk(chunks[next_chunk], slot)

        self.model._gsq_active_batch_key = None

'''
    return source[:start] + method + source[end:]


def apply_fp32_runtime(gsq_root: Path) -> None:
    root = Path(gsq_root)
    targets = (
        (root / "main.py", patch_activation_cache),
        (root / "src" / "config.py", patch_config_defaults),
        (root / "src" / "config.py", patch_config_dtype_env),
        (root / "src" / "models" / "base.py", patch_base_loading),
        (root / "src" / "models" / "base.py", patch_step_timing_base),
        (root / "src" / "models" / "base.py", patch_async_checkpoint_saving),
        (root / "src" / "moe" / "router_cache.py", patch_router_cache),
        (root / "src" / "trainer.py", patch_step_timing_trainer),
        (root / "src" / "trainer.py", patch_gsq_training_batching),
        (root / "src" / "trainer.py", patch_gsq_batch_prefetch),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_adapter),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_calculate_mse),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_sparse_expert_mse),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_sparse_expert_load),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_reference_timing),
        (root / "src" / "models" / "gemma4_a4b.py", patch_gemma_expert_moe_timing),
        (root / "src" / "quantization" / "gumbel_quantizer_int.py", patch_gumbel_backward_timing),
    )
    for path, patch in targets:
        if not path.is_file():
            raise FileNotFoundError(path)
        original = path.read_text(encoding="utf-8")
        updated = patch(original)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            print(f"Applied {patch.__name__}: {path}")
        else:
            print(f"Already applied {patch.__name__}: {path}")