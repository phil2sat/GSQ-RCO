#!/usr/bin/env python3
"""Install the Gemma 4 A4B GSQ adapter and runtime progress patches."""

from __future__ import annotations

import argparse
import re
import shutil
import threading
import time
from pathlib import Path

try:
    from .fp32_gsq_patch import apply_fp32_runtime
except ImportError:
    from fp32_gsq_patch import apply_fp32_runtime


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
        source = source.replace("import os\n", "import os\nimport sys\nimport threading\nimport time\n", 1)
    if "_OUTPUT_LOCK = threading.Lock()" not in source:
        source = source.replace('_SEP = "─" * 60', '_SEP = "─" * 60\n_OUTPUT_LOCK = threading.Lock()\n_TTY_PROGRESS_WIDTH = 0', 1)
    if "class LiveProgress:" not in source:
        marker = "\ndef report_layer("
        live_progress = '''

class LiveProgress:
    """Render a live progress bar with throughput, elapsed time, and ETA."""

    def __init__(self, label, total, unit="steps", report_interval=10):
        self.label = str(label)
        self.total = max(1, int(total))
        self.unit = unit
        self.report_interval = max(1, int(report_interval))
        self.completed = 0
        self.detail = ""
        self.started_at = time.monotonic()
        self.last_update_at = self.started_at
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._closed = False

    def start(self):
        self._render(force=True)
        self._thread = threading.Thread(
            target=self._ticker,
            name="gsq-progress",
            daemon=True,
        )
        self._thread.start()
        return self

    def update(self, completed, detail=""):
        with self._lock:
            self.completed = min(self.total, max(0, int(completed)))
            self.detail = str(detail)
            self.last_update_at = time.monotonic()
            should_report = (
                self.completed == 0
                or self.completed % self.report_interval == 0
                or self.completed == self.total
            )
        if should_report:
            self._render(force=True)

    def close(self, status="DONE"):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._render(force=True, complete=True, status=status)

    def _ticker(self):
        wait_seconds = 1.0 if sys.stdout.isatty() else 5.0
        while not self._stop.wait(wait_seconds):
            self._render(force=True)

    def _render(self, force=False, complete=False, status="RUNNING"):
        global _TTY_PROGRESS_WIDTH
        if not _ENABLED:
            return

        now = time.monotonic()
        with self._lock:
            completed = self.completed
            detail = self.detail
            last_update_at = self.last_update_at
        elapsed = max(0.0, now - self.started_at)
        active_completed = completed if complete else min(completed, self.total - 1)
        pct = _pct(active_completed, self.total)
        rate = completed / elapsed if elapsed > 0 and completed > 0 else None
        eta = (
            (self.total - active_completed) / rate
            if rate is not None and rate > 0 and not complete
            else (0.0 if complete and completed >= self.total else None)
        )
        width = 20
        filled = min(width, int(width * pct / 100.0))
        bar = "█" * filled + "░" * (width - filled)
        rate_unit = "step/s" if self.unit == "steps" else "batch/s"
        rate_text = f"{rate:.2f} {rate_unit}" if rate is not None else f"-- {rate_unit}"
        eta_text = _fmt_time(eta)
        if complete:
            activity = status if completed >= self.total else "INCOMPLETE"
        elif completed >= self.total:
            activity = "Finalizing phase"
        else:
            active_item = completed + 1
            singular_unit = {"steps": "Step", "batches": "Batch"}.get(
                self.unit, self.unit.rstrip("s").capitalize()
            )
            activity = (
                f"{singular_unit} {active_item} +"
                f"{_fmt_time(now - last_update_at)}"
            )
        detail_text = f" | {detail}" if detail else ""
        line = (
            f"  [GSQ] {self.label} | {bar} {pct:4.1f}% "
            f"{active_completed:,}/{self.total:,} | {rate_text} "
            f"| t={_fmt_time(elapsed)} | ETA={eta_text} "
            f"| {activity}{detail_text}"
        )

        with _OUTPUT_LOCK:
            if sys.stdout.isatty():
                padding = max(0, _TTY_PROGRESS_WIDTH - len(line))
                sys.stdout.write("\\r" + line + (" " * padding))
                if complete:
                    sys.stdout.write("\\n")
                    _TTY_PROGRESS_WIDTH = 0
                else:
                    _TTY_PROGRESS_WIDTH = len(line)
                sys.stdout.flush()
            else:
                print(line, flush=True)


'''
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

    if "def _close_progress_line():" not in source:
        marker = "\ndef report_layer("
        close_function = '''

def _close_progress_line():
    global _TTY_PROGRESS_WIDTH
    if sys.stdout.isatty() and _TTY_PROGRESS_WIDTH:
        with _OUTPUT_LOCK:
            sys.stdout.write("\\n")
            sys.stdout.flush()
            _TTY_PROGRESS_WIDTH = 0


'''
        if marker not in source:
            raise SystemExit("Could not locate the report_layer() insertion point.")
        source = source.replace(marker, close_function + "def report_layer(", 1)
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

    # A layer is complete only after activation refresh and model offload have finished.
    save_block = '''                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)
                    report_layer_complete(layer_idx, progress_total_layers)'''
    plain_save_block = '''                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)'''
    if save_block in source:
        source = source.replace(save_block, plain_save_block, 1)

    offload_block = '''            model.offload_to_meta(current_layer)

            if max_layers is not None and count >= max_layers:'''
    completed_offload_block = '''            model.offload_to_meta(current_layer)

            if needs_training and not is_already_done and GLOBAL_RANK == 0:
                report_layer_complete(layer_idx, progress_total_layers)

            if max_layers is not None and count >= max_layers:'''
    if completed_offload_block not in source:
        if offload_block not in source:
            raise SystemExit("Could not locate the upstream layer offload boundary.")
        source = source.replace(offload_block, completed_offload_block, 1)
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

    old_interval = "        step_report_interval = max(1, steps_per_epoch // self.config.logging.step_report_divisor)"
    new_interval = """        step_report_interval = max(
            1,
            min(10, steps_per_epoch // max(1, self.config.logging.step_report_divisor)),
        )"""
    if new_interval not in source:
        if old_interval not in source:
            raise SystemExit("Could not locate the upstream Gumbel step-report interval.")
        source = source.replace(old_interval, new_interval, 1)

    initial_pattern = re.compile(
        r"(?ms)^                num_batches = .*?"
        r"(?=^            epoch_losses = \[\])"
    )
    if "Layer {layer_name} | Initial validation" not in source:
        initial_match = initial_pattern.search(source)
        if initial_match is None:
            raise SystemExit("Could not locate the upstream initial validation loop.")
        initial_validation = '''                num_batches = (val_all['input'].shape[0] + batch_size - 1) // batch_size
                validation_progress = (
                    LiveProgress(
                        f"{layer_progress_label} Initial validation",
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
            source[:initial_match.start()]
            + initial_validation
            + source[initial_match.end():]
        )

    training_start_marker = "            epoch_losses = []\n            epoch_start = time.time()"
    training_start_replacement = """            epoch_losses = []
            epoch_start = time.time()
            training_progress = (
                LiveProgress(
                    f"{layer_progress_label} Gumbel E{epoch + 1}/{num_epochs}",
                    steps_per_epoch,
                    unit="steps",
                    report_interval=step_report_interval,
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
                    training_progress.update(
                        len(epoch_losses),
                        detail=f"loss={loss:.2e}",
                    )''',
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

    target = root / "src" / "models" / "gemma4_a4b.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.adapter, target)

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
