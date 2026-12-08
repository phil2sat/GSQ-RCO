#!/usr/bin/env python3
"""Install the Gemma 4 A4B GSQ adapter and runtime progress patches."""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

try:
    from .fp32_gsq_patch import apply_fp32_runtime
except ImportError:
    from fp32_gsq_patch import apply_fp32_runtime


_GSQ_UPSTREAM_FILES = (
    "main.py",
    "src/config.py",
    "src/models/base.py",
    "src/models/gemma4.py",
    "src/moe/router_cache.py",
    "src/quantization/gumbel_quantizer_int.py",
    "src/trainer.py",
    "src/utils/progress_reporter.py",
)


def _restore_upstream_sources(gsq_root: Path) -> None:
    """Restore files owned by this installer before applying integration patches."""
    root = Path(gsq_root).resolve()
    probe = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        details = probe.stderr.strip() or "HEAD is unavailable"
        raise SystemExit(
            f"GSQ integration requires a valid Git checkout at {root}: {details}"
        )

    for relative_path in _GSQ_UPSTREAM_FILES:
        result = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{relative_path}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            details = result.stderr.strip() or "git show failed"
            raise SystemExit(
                f"Could not restore upstream GSQ source {relative_path}: {details}"
            )
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(result.stdout, encoding="utf-8")


def _assignment_targets_name(node: ast.AST, name: str) -> bool:
    """Check whether an assignment node writes to the requested variable."""
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return False
    return any(isinstance(target, ast.Name) and target.id == name for target in targets)


def _set_step_report_interval(source: str) -> str:
    """Replace the complete Python assignment, including multiline expressions."""
    module = ast.parse(source)
    train_layer = None
    for class_node in module.body:
        if not isinstance(class_node, ast.ClassDef):
            continue
        for child in class_node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == "train_layer":
                train_layer = child
                break
        if train_layer is not None:
            break
    if train_layer is None:
        raise SystemExit("Could not locate QuantizationTrainer.train_layer().")

    interval_nodes = [
        node
        for node in ast.walk(train_layer)
        if _assignment_targets_name(node, "step_report_interval")
    ]
    steps_nodes = [
        node
        for node in ast.walk(train_layer)
        if _assignment_targets_name(node, "steps_per_epoch")
    ]
    if len(interval_nodes) > 1:
        raise SystemExit(
            "Found multiple step_report_interval assignments in train_layer(); expected one."
        )

    expression = (
        "max(1, steps_per_epoch // "
        "max(1, self.config.logging.step_report_divisor))"
    )
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    if interval_nodes:
        node = interval_nodes[0]
        start = offsets[node.lineno - 1]
        end = offsets[node.end_lineno]
        indent = re.match(r"[ \t]*", lines[node.lineno - 1]).group(0)
        replacement = f"{indent}step_report_interval = {expression}\n"
        source = source[:start] + replacement + source[end:]
    else:
        if len(steps_nodes) != 1:
            raise SystemExit(
                "Could not locate a unique steps_per_epoch assignment in train_layer()."
            )
        node = steps_nodes[0]
        end = offsets[node.end_lineno]
        indent = re.match(r"[ \t]*", lines[node.lineno - 1]).group(0)
        insertion = f"{indent}step_report_interval = {expression}\n"
        source = source[:end] + insertion + source[end:]

    ast.parse(source)
    return source


def patch_layer_scalar_save(source: str) -> str:
    """Fix upstream's layer-scalar save path without changing other prefixes."""
    old = '''            if "layer_scalar" in pfx:
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
    new = '''            if "layer_scalar" in pfx:
                current_layer = self.get_layer_module(self.current_layer_idx)
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
    if new in source:
        return source
    if old not in source:
        raise SystemExit("Could not locate the upstream Gemma 4 layer_scalar save block.")
    return source.replace(old, new, 1)


def _replace_function(source: str, function_name: str, next_function: str, replacement: str) -> str:
    """Replace one top-level function while preserving the following source."""
    if replacement.strip() in source:
        return source
    pattern = rf"(?ms)^def {re.escape(function_name)}\(.*?(?=^def {re.escape(next_function)}\()"
    match = re.search(pattern, source)
    if match is None:
        raise SystemExit(f"Could not locate the upstream {function_name}() function.")
    return source[:match.start()] + replacement.rstrip() + "\n\n" + source[match.end():]


def patch_progress_reporter(source: str) -> str:
    """Add a live progress ticker and distinguish active from completed layers."""
    if "import sys\n" not in source:
        source = source.replace(
            "import os\n",
            "import os\nimport sys\nimport atexit\nimport threading\nimport time\n",
            1,
        )
    elif "import atexit\n" not in source:
        source = source.replace("import sys\n", "import sys\nimport atexit\n", 1)
    if "_OUTPUT_LOCK = threading.Lock()" not in source:
        source = source.replace(
            '_SEP = "─" * 60',
            '_SEP = "─" * 60\n_OUTPUT_LOCK = threading.Lock()',
            1,
        )
    if "_ACTIVE_PROGRESS = None" not in source:
        source = source.replace(
            "_OUTPUT_LOCK = threading.Lock()",
            "_OUTPUT_LOCK = threading.Lock()\n_ACTIVE_PROGRESS = None",
            1,
        )
    source = source.replace("_TTY_PROGRESS_WIDTH = 0\n", "")
    marker = "\ndef report_layer("
    live_progress = '''

class LiveProgress:
    """Render a stable, fixed-column progress line."""

    def __init__(self, label, total, unit="steps", report_interval=10):
        self.label = str(label)
        self.total = max(1, int(total))
        self.unit = unit
        self.report_step = max(1, int(report_interval))
        self.started = None
        self.has_update = False
        self.completed = 0
        self.current = "starting"
        self.last_reported = 0
        self.lock = threading.Lock()
        self.output_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.finished = False
        self.owns_stream = False
        self.stream = self._open_progress_stream()
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.terminal_width = self._terminal_width()

    def _open_progress_stream(self):
        """Prefer the controlling terminal so transient updates stay out of log files."""
        if sys.stdout.isatty():
            return sys.stdout
        try:
            stream = open("/dev/tty", "w", encoding="utf-8", buffering=1)
            if os.isatty(stream.fileno()):
                self.owns_stream = True
                return stream
            stream.close()
        except OSError:
            pass
        return sys.stdout

    def _terminal_width(self):
        try:
            return max(1, os.get_terminal_size(self.stream.fileno()).columns - 1)
        except (AttributeError, OSError):
            return 100

    @staticmethod
    def _format_duration(seconds):
        if seconds is None:
            return "--:--:--"
        value = max(0, int(seconds))
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def start(self):
        global _ACTIVE_PROGRESS
        atexit.register(self._cleanup)
        with _OUTPUT_LOCK:
            _ACTIVE_PROGRESS = self
        if self.interactive:
            self.thread.start()
        return self

    def update(self, completed, detail=""):
        should_report = False
        with self.lock:
            self.completed = min(self.total, max(0, int(completed)))
            if self.completed > 0 and not self.has_update:
                self.started = time.monotonic()
                self.has_update = True
            if detail:
                self.current = str(detail)
            if (
                self.completed == self.total
                or self.completed - self.last_reported >= self.report_step
            ):
                self.last_reported = self.completed
                should_report = True
        if should_report:
            self._emit()

    def set_current(self, description):
        with self.lock:
            self.current = str(description)

    def _render(self, completed, current):
        """Build a line with fixed columns and exactly one terminal row of width."""
        width = self.terminal_width
        label_width = 16
        bar_max_width = 16
        rate_width = 12
        count_width = 11
        percent_width = 6
        timing_width = 17
        fixed_width = (
            4 + label_width + 1 + 1
            + percent_width + 1
            + count_width + 1
            + rate_width + 1
            + timing_width + 1
        )
        bar_width = max(1, min(bar_max_width, width - fixed_width))
        detail_width = max(0, width - fixed_width - bar_width)

        elapsed_seconds = max(time.monotonic() - (self.started or time.monotonic()), 0.001)
        rate = completed / elapsed_seconds
        remaining = (
            (self.total - completed) / rate
            if completed > 0 and rate > 0
            else None
        )
        percentage = min(100.0, 100.0 * completed / self.total)
        elapsed = self._format_duration(elapsed_seconds)
        eta = self._format_duration(remaining)

        label = f"{self.label[:label_width]:<{label_width}}"
        filled = min(bar_width, int(bar_width * percentage / 100.0))
        bar = "━" * filled + "─" * (bar_width - filled)
        percent_text = f"{percentage:5.1f}%"
        count_text = f"{completed:05d}/{self.total:05d}"
        rate_unit = (
            "step/s" if self.unit == "steps"
            else "sample/s" if self.unit == "samples"
            else "batch/s"
        )
        rate_text = f"{rate:>4.2f} {rate_unit}"
        timing_text = f"{elapsed}<{eta}"
        detail_text = str(current).replace("\\n", " ").strip()
        detail_text = detail_text[:detail_width].ljust(detail_width)

        plain_line = (
            f"GSQ {label} {bar} {percent_text} {count_text} "
            f"{rate_text:>{rate_width}} {timing_text} {detail_text}"
        )
        plain_line = plain_line[:width].ljust(width)

        if not self.interactive:
            return plain_line

        # Apply color only after layout so ANSI sequences never affect column widths.
        label_end = 4 + label_width
        bar_start = label_end + 1
        bar_end = bar_start + bar_width
        return (
            plain_line[:4]
            + "\\x1b[1;36m" + plain_line[4:label_end] + "\\x1b[0m"
            + plain_line[label_end:bar_start]
            + "\\x1b[32m" + plain_line[bar_start:bar_end] + "\\x1b[0m"
            + plain_line[bar_end:]
        )

    def _emit(self, final=False):
        with self.lock:
            completed = self.completed
            current = self.current
        if not self.has_update:
            return
        line = self._render(completed, current)

        with self.output_lock:
            if self.interactive:
                self.stream.write("\\r\\x1b[2K" + line)
                if final:
                    self.stream.write("\\n")
                self.stream.flush()
            else:
                print(f"[GSQ] {line}", file=self.stream, flush=True)

    def _heartbeat(self):
        while not self.stop_event.wait(1.0):
            if self.has_update:
                self._emit()

    def finish(self, status="DONE"):
        global _ACTIVE_PROGRESS
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join()
        with self.lock:
            self.current = status
        self._emit(final=True)
        self.finished = True
        with _OUTPUT_LOCK:
            if _ACTIVE_PROGRESS is self:
                _ACTIVE_PROGRESS = None
        if self.owns_stream:
            self.stream.close()

    def close(self, status="DONE"):
        self.finish(status=status)

    def _cleanup(self):
        global _ACTIVE_PROGRESS
        self.stop_event.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join()
        if self.interactive and self.has_update and not self.finished:
            with self.output_lock:
                self.stream.write("\\r\\x1b[2K\\n")
                self.stream.flush()
        with _OUTPUT_LOCK:
            if _ACTIVE_PROGRESS is self:
                _ACTIVE_PROGRESS = None
        if self.owns_stream and not self.stream.closed:
            self.stream.close()


'''
    if "class LiveProgress:" in source:
        legacy_pattern = re.compile(
            r"(?ms)^class LiveProgress:.*?(?=^def _close_progress_line\(\):)"
        )
        source, replaced = legacy_pattern.subn(
            lambda _match: live_progress.strip() + "\n\n",
            source,
            count=1,
        )
        if replaced != 1:
            raise SystemExit("Could not replace the existing GSQ progress renderer.")
    else:
        if marker not in source:
            raise SystemExit("Could not locate the upstream progress reporter insertion point.")
        source = source.replace(marker, live_progress + "def report_layer(", 1)

    layer_functions = '''def report_layer(layer_idx, num_layers, stage, elapsed_total=None, **kw):
    if not _ENABLED:
        return
    _close_progress_line()
    print(_SEP, flush=True)
    print(
        f"  [GSQ] Layer {layer_idx + 1}/{num_layers} | STATUS: ACTIVE | Stage: {stage}",
        flush=True,
    )
    for key, val in kw.items():
        print(f"  {key}: {val}", flush=True)
    print(_SEP, flush=True)


def report_layer_complete(layer_idx, num_layers):
    if not _ENABLED:
        return
    _close_progress_line()
    completed = min(layer_idx + 1, num_layers)
    pct = _pct(completed, num_layers)
    print(
        f"  [GSQ] Layer {layer_idx + 1}/{num_layers} | STATUS: SAVED",
        flush=True,
    )
    print(
        f"  [GSQ] Completed layers: {completed}/{num_layers} ({pct:.1f}%)",
        flush=True,
    )


'''
    source = _replace_function(
        source, "report_layer", "report_gptq_calib", layer_functions
    )

    close_helper = '''def _close_progress_line():
    global _ACTIVE_PROGRESS
    with _OUTPUT_LOCK:
        progress = _ACTIVE_PROGRESS
    if progress is not None and progress.interactive and not progress.finished:
        progress.finish(status="INTERRUPTED")


'''
    if "def _close_progress_line():" in source:
        source = _replace_function(
            source,
            "_close_progress_line",
            "report_layer",
            close_helper,
        )
    else:
        marker = "\ndef report_layer("
        if marker not in source:
            raise SystemExit("Could not locate the report_layer() insertion point.")
        source = source.replace(marker, close_helper + "def report_layer(", 1)
    throughput_old = '''        remaining = num_layers - (layer_idx + 1)
        est_remaining = avg_layer_time * remaining
        parts.append(f"    avg sec/layer: {avg_layer_time:.1f}s  "
                     f"est. remaining: {_fmt_time(est_remaining)}")'''
    throughput_new = '''        parts.append(f"    avg sec/layer: {avg_layer_time:.1f}s")'''
    if throughput_old in source:
        source = source.replace(throughput_old, throughput_new, 1)

    layer_eta_old = '''    eta = _eta(elapsed_total, layer_idx + 1, num_layers)
'''
    if layer_eta_old in source:
        source = source.replace(layer_eta_old, "", 1)
    layer_eta_line_old = '''        f"  Elapsed: {_fmt_time(elapsed_total)}  ETA: {_fmt_time(eta)}",'''
    if layer_eta_line_old in source:
        source = source.replace(
            layer_eta_line_old,
            '''        f"  Elapsed: {_fmt_time(elapsed_total)}",''',
            1,
        )

    throughput_old = '''    if avg_layer_time is not None:
        remaining = num_layers - (layer_idx + 1)
        est_remaining = avg_layer_time * remaining
        parts.append(f"    avg sec/layer: {avg_layer_time:.1f}s  "
                     f"est. remaining: {_fmt_time(est_remaining)}")'''
    throughput_new = '''    if avg_layer_time is not None:
        parts.append(f"    avg sec/layer: {avg_layer_time:.1f}s")'''
    if throughput_old in source:
        source = source.replace(throughput_old, throughput_new, 1)

    return source


def patch_gsq_main_progress(source: str) -> str:
    """Use the requested layer limit and report completion after all layer work."""
    old_import = '''from src.utils.progress_reporter import (
    report_layer, report_gptq_done, report_throughput, report_pipeline,
)'''
    new_import = '''from src.utils.progress_reporter import (
    report_layer, report_layer_complete, report_gptq_done,
    report_throughput, report_pipeline,
)'''
    if new_import not in source:
        if old_import not in source:
            raise SystemExit("Could not locate the upstream progress_reporter import block.")
        source = source.replace(old_import, new_import, 1)

    layer_start_marker = "                layer_start = time.time()\n                elapsed_total = layer_start - run_start"
    layer_start_replacement = layer_start_marker + "\n                if hasattr(model, 'gsq_eta_begin_layer'):\n                    model.gsq_eta_begin_layer(layer_idx)"
    if layer_start_replacement not in source:
        if layer_start_marker not in source:
            raise SystemExit("Could not locate the upstream layer timing start.")
        source = source.replace(layer_start_marker, layer_start_replacement, 1)

    old_count = "        num_layers = model.num_layers if hasattr(model, 'num_layers') else 0"
    new_count = old_count + "\n        progress_total_layers = min(num_layers, max_layers) if max_layers is not None else num_layers"
    if new_count not in source:
        if old_count not in source:
            raise SystemExit("Could not locate the upstream model layer-count assignment.")
        source = source.replace(old_count, new_count, 1)

    source = source.replace(
        "report_layer(layer_idx, num_layers,",
        "report_layer(layer_idx, progress_total_layers,",
    )

    # Keep trainer labels aligned with the selected layer limit.
    source = source.replace(
        "layer_idx=layer_idx, num_layers=num_layers)",
        "layer_idx=layer_idx, num_layers=progress_total_layers)",
    )
    throughput_pattern = re.compile(
        r"(?m)^([ \t]*)layer_idx, num_layers, layer_time, gptq_time, train_time,"
    )
    if "layer_idx, progress_total_layers, layer_time, gptq_time, train_time," not in source:
        source, count = throughput_pattern.subn(
            r"\1layer_idx, progress_total_layers, layer_time, gptq_time, train_time,",
            source,
            count=1,
        )
        if count != 1:
            raise SystemExit("Could not locate the upstream throughput report call.")

    # Checkpoint writes run during layer activation propagation. Mark a layer resumable
    # only after the writer has atomically committed every queued shard.
    progress_block = '''                if GLOBAL_RANK == 0:
                    report_pipeline("Writing progress.json (resume state)")
                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)
'''
    if progress_block not in source:
        raise SystemExit("Could not locate the upstream progress.json write block.")
    source = source.replace(progress_block, "", 1)

    gpt_activation_anchor = "            model.get_layer_activations(gpt_all)"
    progress_after_gpt = '''            model.get_layer_activations(gpt_all)

            if needs_training and not is_already_done:
                if hasattr(model, "flush_pending_saves"):
                    model.flush_pending_saves()
                if GLOBAL_RANK == 0:
                    report_pipeline("Writing progress.json (resume state)")
                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)
'''
    if progress_after_gpt not in source:
        if gpt_activation_anchor not in source:
            raise SystemExit("Could not locate the GPTQ activation refresh boundary.")
        source = source.replace(gpt_activation_anchor, progress_after_gpt, 1)

    # Keep one run identifier across GSQ checkpoints and inline RCO artifacts.
    generator_old = (
        "def generate_run_id():\n"
        "    ts = time.strftime(\"%Y%m%d-%H%M%S\")\n"
        "    short = uuid.uuid4().hex[:6]\n"
        "    return f\"{ts}_{short}\"\n"
    )
    generator_new = (
        "def generate_run_id():\n"
        "    configured_run_id = os.environ.get(\"GSQ_RUN_ID\", \"\").strip()\n"
        "    if configured_run_id:\n"
        "        if configured_run_id in {\".\", \"..\"} or os.path.basename(configured_run_id) != configured_run_id:\n"
        "            raise ValueError(\"GSQ_RUN_ID must be a single safe path component.\")\n"
        "        return configured_run_id\n"
        "    ts = time.strftime(\"%Y%m%d-%H%M%S\")\n"
        "    short = uuid.uuid4().hex[:6]\n"
        "    return f\"{ts}_{short}\"\n"
    )
    if "configured_run_id = os.environ.get(\"GSQ_RUN_ID\"" not in source:
        if generator_old not in source:
            raise SystemExit("Could not locate upstream generate_run_id() for the shared run ID patch.")
        source = source.replace(generator_old, generator_new, 1)

    # Capture the independent RCO C4 stream while embeddings and layer zero are resident.
    prepare_anchor = "        model.get_inputs(val_all, val_loader)\n"
    prepare_block = (
        prepare_anchor
        + "        if os.environ.get(\"RCO_INLINE_GSQ\", \"0\") == \"1\":\n"
        + "            if not hasattr(model, \"rco_prepare_inline\"):\n"
        + "                raise RuntimeError(\"The Gemma 4 GSQ adapter does not provide inline RCO support.\")\n"
        + "            model.rco_prepare_inline(run_id)\n"
    )
    if "model.rco_prepare_inline(run_id)" not in source:
        if prepare_anchor not in source:
            raise SystemExit("Could not locate GSQ input-capture boundary for inline RCO preparation.")
        source = source.replace(prepare_anchor, prepare_block, 1)

    # Run FastOBQ before the current GSQ layer is offloaded and before the next-layer activations advance.
    gpt_activation_anchor = "            model.get_layer_activations(gpt_all)"
    rco_layer_block = (
        "            if os.environ.get(\"RCO_INLINE_GSQ\", \"0\") == \"1\":\n"
        "                if not hasattr(model, \"rco_process_layer\"):\n"
        "                    raise RuntimeError(\"The Gemma 4 GSQ adapter does not provide inline RCO layer processing.\")\n"
        "                model.rco_process_layer(layer_idx)\n"
        + gpt_activation_anchor
    )
    if "model.rco_process_layer(layer_idx)" not in source:
        if gpt_activation_anchor not in source:
            raise SystemExit("Could not locate GSQ per-layer GPT activation boundary for inline RCO.")
        source = source.replace(gpt_activation_anchor, rco_layer_block, 1)

    # Flush the RCO report before GSQ hard-exits the Python process.
    main_finally_anchor = "    finally:\n        try:\n            del train_loader\n"
    main_finally_block = (
        "    finally:\n"
        "        if \"model\" in locals() and hasattr(model, \"rco_finalize_inline\"):\n"
        "            try:\n"
        "                model.rco_finalize_inline(success=(exit_code == 0))\n"
        "            except Exception:\n"
        "                exit_code = 1\n"
        "                if GLOBAL_RANK == 0 and logger is not None:\n"
        "                    logger.logger.exception(\"Inline RCO finalization failed.\")\n"
        "        try:\n"
        "            del train_loader\n"
    )
    if "model.rco_finalize_inline(success=(exit_code == 0))" not in source:
        if main_finally_anchor not in source:
            raise SystemExit("Could not locate upstream main() finalization block for inline RCO.")
        source = source.replace(main_finally_anchor, main_finally_block, 1)

    # Mark the layer complete immediately after the actual offload operation.
    completion_marker = 'if hasattr(model, "gsq_eta_finish_layer"):'
    if completion_marker not in source:
        offload_pattern = re.compile(
            r"(?m)^(?P<indent>[ \t]*)model\.offload_to_meta\([^\n]*\)[ \t]*(?:#.*)?$"
        )
        offload_matches = list(offload_pattern.finditer(source))
        if len(offload_matches) != 1:
            raise SystemExit(
                "Could not locate a unique upstream layer offload boundary; "
                f"found {len(offload_matches)} matching call(s)."
            )
        match = offload_matches[0]
        indent = match.group("indent")
        completion_block = (
            "\n\n"
            + indent + "if needs_training and not is_already_done and GLOBAL_RANK == 0:\n"
            + indent + "    report_layer_complete(layer_idx, progress_total_layers)\n"
            + indent + "    if hasattr(model, \"gsq_eta_finish_layer\"):\n"
            + indent + "        model.gsq_eta_finish_layer(layer_idx)\n"
        )
        source = source[:match.end()] + completion_block + source[match.end():]
    return source


def patch_gsq_trainer_progress(source: str) -> str:
    """Track validation batches and optimizer steps while expensive work is running."""
    source = "\n".join(line.rstrip() for line in source.splitlines()) + "\n"

    layer_label_marker = "        step = 0"
    layer_label = """        layer_progress_label = (
            f"L{layer_idx + 1}/{num_layers}"
            if layer_idx is not None and num_layers is not None
            else str(layer_name)
        )
"""
    if layer_label not in source:
        if layer_label_marker not in source:
            raise SystemExit("Could not locate the upstream trainer step initialization.")
        source = source.replace(layer_label_marker, layer_label + layer_label_marker, 1)

    old_import = "from src.utils.progress_reporter import report_gumbel_epoch, report_gumbel_step, report_pipeline"
    new_import = "from src.utils.progress_reporter import LiveProgress, report_gumbel_epoch, report_pipeline"
    if new_import not in source:
        if old_import not in source:
            raise SystemExit("Could not locate the upstream trainer progress import.")
        source = source.replace(old_import, new_import, 1)

    source = _set_step_report_interval(source)

    initial_pattern = re.compile(
        r"(?ms)^            if epoch == 0:\n.*?"
        r"(?=^            epoch_losses = \[\])"
    )
    if "            if epoch == 0:" in source:
        source, count = initial_pattern.subn("", source, count=1)
        if count != 1:
            raise SystemExit("Could not remove the redundant initial validation loop.")

    training_start_marker = "            epoch_losses = []\n            epoch_start = time.time()"
    training_start_replacement = """            epoch_losses = []
            epoch_start = time.time()
            training_progress = (
                LiveProgress(
                    f"{layer_progress_label} Gumbel E{epoch + 1}/{num_epochs}",
                    steps_per_epoch * batch_size,
                    unit="samples",
                    report_interval=step_report_interval * batch_size,
                ).start()
                if self.global_rank == 0
                else None
            )"""
    if training_start_replacement not in source:
        if training_start_marker not in source:
            raise SystemExit("Could not locate the upstream Gumbel epoch training loop.")
        source = source.replace(training_start_marker, training_start_replacement, 1)

    step_pattern = re.compile(
        r"(?m)^                if self\.global_rank == 0:\n"
        r"                    report_gumbel_step\(step, num_training_steps, loss,\n"
        r"\s+interval=step_report_interval\)"
    )
    if "training_progress.update(" not in source:
        source, count = step_pattern.subn(
            '''                if training_progress is not None:
                    completed_steps = len(epoch_losses)
                    completed_samples = min(
                        num_samples, completed_steps * batch_size
                    )
                    if (
                        completed_steps % step_report_interval == 0
                        or completed_steps == steps_per_epoch
                    ):
                        training_progress.update(
                            completed_samples,
                            detail=(
                                f"updates={completed_steps}/{steps_per_epoch} "
                                f"loss={float(loss):.2e}"
                            ),
                        )
                    else:
                        training_progress.update(completed_samples)''',
            source,
            count=1,
        )
        if count != 1:
            raise SystemExit("Could not locate the upstream Gumbel optimizer-step report.")

    final_pattern = re.compile(
        r"(?ms)^            num_batches = .*?"
        r"(?=^            avg_train_loss = )"
    )
    if "Layer {layer_name} | Validation epoch" not in source:
        final_match = final_pattern.search(source)
        if final_match is None:
            raise SystemExit("Could not locate the upstream final validation loop.")
        final_validation = '''            num_batches = (val_all['input'].shape[0] + batch_size - 1) // batch_size
            if training_progress is not None:
                training_progress.close()
            validation_progress = (
                LiveProgress(
                    f"{layer_progress_label} Validation E{epoch + 1}/{num_epochs}",
                    num_batches,
                    unit="batches",
                    report_interval=1,
                ).start()
                if self.global_rank == 0
                else None
            )
            try:
                with torch.no_grad():
                    for batch_idx in range(num_batches):
                        start_idx = batch_idx * batch_size
                        end_idx = min(
                            (batch_idx + 1) * batch_size,
                            val_all['input'].shape[0],
                        )
                        val_soft_loss, val_hard_loss = self.validation_step(
                            val_all['input'][start_idx:end_idx],
                            temperature,
                            scale,
                            micro,
                        )
                        val_soft_losses.append(val_soft_loss)
                        val_hard_losses.append(val_hard_loss)
                        if validation_progress is not None:
                            validation_progress.update(
                                batch_idx + 1,
                                detail="validation batch complete",
                            )
            finally:
                if validation_progress is not None:
                    validation_progress.close()


'''
        source = (
            source[:final_match.start()]
            + final_validation
            + source[final_match.end():]
        )
    epoch_cache_flush = "            torch.cuda.synchronize(self.device)\n            torch.cuda.empty_cache()"
    if epoch_cache_flush in source:
        source = source.replace(
            epoch_cache_flush,
            "            torch.cuda.synchronize(self.device)",
            1,
        )
    return source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsq", type=Path, required=True, help="Path to the official IST-DASLab/GSQ checkout.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to gsq_gemma4_a4b.py.")
    args = parser.parse_args()

    root = args.gsq.resolve()
    main_py = root / "main.py"
    if not main_py.is_file() or not (root / "src" / "models" / "gemma4.py").is_file():
        raise SystemExit(f"{root} is not a supported IST-DASLab/GSQ checkout.")

    _restore_upstream_sources(root)

    target = root / "src" / "models" / "gemma4_a4b.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.adapter, target)

    eta_source = args.adapter.resolve().with_name("gsq_eta.py")
    if not eta_source.is_file():
        raise SystemExit(f"Missing GSQ architecture ETA module: {eta_source}")
    shutil.copy2(eta_source, root / "src" / "utils" / "gsq_eta.py")

    rco_inline_source = args.adapter.resolve().with_name("rco_inline.py")
    if not rco_inline_source.is_file():
        raise SystemExit(f"Missing inline RCO layer runner: {rco_inline_source}")
    shutil.copy2(rco_inline_source, root / "src" / "utils" / "rco_inline.py")

    gemma4_py = root / "src" / "models" / "gemma4.py"
    gemma4_source = gemma4_py.read_text(encoding="utf-8")
    patched_gemma4_source = patch_layer_scalar_save(gemma4_source)
    if patched_gemma4_source != gemma4_source:
        gemma4_py.write_text(patched_gemma4_source, encoding="utf-8")

    apply_fp32_runtime(root)

    main_source = main_py.read_text(encoding="utf-8")
    model_marker = "elif 'gemma-4-31b' in name_lower:"
    model_insertion = (
        "elif ('gemma-4-26b' in name_lower or 'gemma-4-a4b' in name_lower "
        "or ('gemma-4' in name_lower and 'a4b' in name_lower)):\n"
        "        from src.models.gemma4_a4b import Gemma4A4BWrapper\n"
        "        return Gemma4A4BWrapper(model_name, tokenizer, batch_size, seqlen, device, dtype)\n"
    )
    if "from src.models.gemma4_a4b import Gemma4A4BWrapper" not in main_source:
        if model_marker not in main_source:
            raise SystemExit("Could not locate the upstream Gemma 4 model dispatch anchor in main.py.")
        main_source = main_source.replace(model_marker, model_insertion + "    " + model_marker, 1)
    patched_main = patch_gsq_main_progress(main_source)
    if patched_main != main_source:
        main_py.write_text(patched_main, encoding="utf-8")

    reporter_py = root / "src" / "utils" / "progress_reporter.py"
    trainer_py = root / "src" / "trainer.py"
    if not reporter_py.is_file() or not trainer_py.is_file():
        raise SystemExit("The GSQ checkout is missing its progress reporter or trainer.")

    reporter_source = reporter_py.read_text(encoding="utf-8")
    patched_reporter = patch_progress_reporter(reporter_source)
    if patched_reporter != reporter_source:
        reporter_py.write_text(patched_reporter, encoding="utf-8")

    trainer_source = trainer_py.read_text(encoding="utf-8")
    patched_trainer = patch_gsq_trainer_progress(trainer_source)
    if patched_trainer != trainer_source:
        trainer_py.write_text(patched_trainer, encoding="utf-8")

    print(f"Installed GSQ Gemma 4 A4B adapter: {target}")
    print("Installed live GSQ progress reporting: layer state, step speed, elapsed time, and ETA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
