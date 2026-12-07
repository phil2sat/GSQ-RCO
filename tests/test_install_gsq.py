import ast
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from integration.install_gsq import (
    _restore_upstream_sources,
    _set_step_report_interval,
    patch_gsq_main_progress,
    patch_gsq_trainer_progress,
    patch_layer_scalar_save,
    patch_progress_reporter,
)


class UpstreamSourceRecoveryTests(unittest.TestCase):
    def test_restores_all_installer_owned_files_from_git_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            requested = []

            def fake_run(command, **kwargs):
                requested.append(command)
                if "rev-parse" in command:
                    return subprocess.CompletedProcess(command, 0, stdout="HEAD\n", stderr="")
                relative_path = command[-1].split("HEAD:", 1)[1]
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout=f"# pristine {relative_path}\n",
                    stderr="",
                )

            with patch("integration.install_gsq.subprocess.run", side_effect=fake_run):
                _restore_upstream_sources(root)

            self.assertEqual(len(requested), 9)
            self.assertEqual(
                (root / "src" / "trainer.py").read_text(encoding="utf-8"),
                "# pristine src/trainer.py\n",
            )


class StepReportIntervalAstTests(unittest.TestCase):
    def test_replaces_complete_multiline_assignment(self):
        source = """class QuantizationTrainer:
    def train_layer(self):
        steps_per_epoch = 16
        step_report_interval = max(
            1,
            steps_per_epoch // self.config.logging.step_report_divisor,
        )
        return step_report_interval
"""
        patched = _set_step_report_interval(source)
        ast.parse(patched)
        self.assertIn(
            "step_report_interval = max(1, steps_per_epoch // max(1, self.config.logging.step_report_divisor))",
            patched,
        )
        self.assertNotIn("\n            1,\n", patched)
        self.assertEqual(_set_step_report_interval(patched), patched)

    def test_inserts_assignment_when_missing(self):
        source = """class QuantizationTrainer:
    def train_layer(self):
        steps_per_epoch = 16
        return steps_per_epoch
"""
        patched = _set_step_report_interval(source)
        ast.parse(patched)
        self.assertIn(
            "steps_per_epoch = 16\n"
            "        step_report_interval = max(1, steps_per_epoch // max(1, self.config.logging.step_report_divisor))",
            patched,
        )



class UpstreamGsqSnapshotTests(unittest.TestCase):
    FIXTURES = Path(__file__).parent / "fixtures"

    def test_patches_full_upstream_trainer_and_remains_valid_python(self):
        source = (self.FIXTURES / "gsq_trainer.py").read_text(encoding="utf-8")
        patched = patch_gsq_trainer_progress(source)
        ast.parse(patched)
        self.assertIn("training_progress.update(", patched)
        self.assertNotIn("if epoch == 0:", patched)
        self.assertEqual(patch_gsq_trainer_progress(patched), patched)

    def test_patches_full_upstream_main_and_remains_valid_python(self):
        source = (self.FIXTURES / "gsq_main.py").read_text(encoding="utf-8")
        patched = patch_gsq_main_progress(source)
        ast.parse(patched)
        self.assertIn("report_layer_complete(layer_idx, progress_total_layers)", patched)
        self.assertEqual(patch_gsq_main_progress(patched), patched)


class PatchLayerScalarSaveTests(unittest.TestCase):
    def test_initializes_current_layer_only_in_scalar_branch(self):
        source = '''            if "layer_scalar" in pfx:
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
        patched = patch_layer_scalar_save(source)
        self.assertIn(
            '                current_layer = self.get_layer_module(self.current_layer_idx)\n',
            patched,
        )
        self.assertTrue(patched.index("current_layer =") < patched.index("to_save[pfx]"))

    def test_patch_is_idempotent(self):
        source = '''            if "layer_scalar" in pfx:
                current_layer = self.get_layer_module(self.current_layer_idx)
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
        self.assertEqual(patch_layer_scalar_save(source), source)


class PatchProgressReporterTests(unittest.TestCase):
    def test_live_progress_does_not_emit_empty_starting_status(self):
        source = '''import os
_SEP = "─" * 60
_ENABLED = True

def _fmt_time(seconds):
    return str(seconds)

def _pct(current, total):
    return 0.0

def _eta(elapsed, current, total):
    return None

def report_layer(layer_idx, num_layers, stage, elapsed_total, **kw):
    pass

def report_gptq_calib(j, total, elapsed):
    pass
'''
        namespace = {}
        exec(compile(patch_progress_reporter(source), "<progress>", "exec"), namespace)
        output = StringIO()
        with redirect_stdout(output):
            progress = namespace["LiveProgress"]("Expert training", 10, report_interval=1).start()
            self.assertEqual(output.getvalue(), "")
            progress.update(1, detail="useful")
            progress.finish()
        self.assertNotIn("starting", output.getvalue().lower())
        self.assertIn("useful", output.getvalue())

    def test_active_layer_is_not_reported_as_completed(self):
        source = '''import os
_SEP = "─" * 60
_ENABLED = True

def _fmt_time(seconds):
    pass

def _pct(current, total):
    pass

def _eta(elapsed, current, total):
    pass

def report_layer(layer_idx, num_layers, stage, elapsed_total, **kw):
    pass

def report_gptq_calib(j, total, elapsed):
    pass
'''
        patched = patch_progress_reporter(source)
        active_report = patched.split("def report_gptq_calib", 1)[0]
        self.assertIn("STATUS: ACTIVE", active_report)
        self.assertNotIn("100.0%", active_report)
        self.assertIn("def report_layer_complete", active_report)
        self.assertIn("Completed layers:", active_report)
        self.assertIn("class LiveProgress:", patched)
        self.assertIn("step/s", patched)
        self.assertIn("import sys", patched)
        self.assertIn("import threading", patched)
        self.assertIn("_OUTPUT_LOCK = threading.Lock()", patched)

    def test_replaces_legacy_renderer_with_terminal_line_renderer(self):
        source = '''import os
import sys
import threading
import time
_SEP = "─" * 60
_OUTPUT_LOCK = threading.Lock()
_TTY_PROGRESS_WIDTH = 0

class LiveProgress:
    def __init__(self):
        pass

def _close_progress_line():
    global _TTY_PROGRESS_WIDTH
    if sys.stdout.isatty() and _TTY_PROGRESS_WIDTH:
        with _OUTPUT_LOCK:
            sys.stdout.write("\\n")
            sys.stdout.flush()
            _TTY_PROGRESS_WIDTH = 0

def report_layer(layer_idx, num_layers, stage, elapsed_total, **kw):
    pass

def report_gptq_calib(j, total, elapsed):
    pass
'''
        patched = patch_progress_reporter(source)
        self.assertIn('open("/dev/tty"', patched)
        self.assertIn('self.stream.write("\\r\\x1b[2K" + line)', patched)
        self.assertIn("if self.interactive:", patched)
        self.assertIn("_ACTIVE_PROGRESS = None", patched)
        self.assertNotIn("_TTY_PROGRESS_WIDTH", patched)
        self.assertNotIn("def __init__(self):", patched)

    def test_progress_line_keeps_columns_fixed_when_values_change(self):
        import time

        source = '''import os
_SEP = "─" * 60
_ENABLED = True

def _fmt_time(seconds):
    return str(seconds)

def _pct(current, total):
    return 0.0

def _eta(elapsed, current, total):
    return None

def report_layer(layer_idx, num_layers, stage, elapsed_total, **kw):
    pass

def report_gptq_calib(j, total, elapsed):
    pass
'''
        patched = patch_progress_reporter(source)
        namespace = {}
        exec(compile(patched, "<patched-progress-reporter>", "exec"), namespace)

        progress = namespace["LiveProgress"](
            "L1/1 Gumbel E1/1",
            total=512,
            unit="steps",
            report_interval=10,
        )
        progress.started = time.monotonic() - 70
        first = progress._render(9, "loss=4.42e-03")
        second = progress._render(10, "loss=5.1e-03")

        self.assertEqual(len(first), progress.terminal_width)
        self.assertEqual(len(second), progress.terminal_width)
        self.assertEqual(len(first), len(second))
        self.assertIn("00009/00512", first)
        self.assertIn("00010/00512", second)
        self.assertIn("step/s", first)
        self.assertEqual(progress.report_step, 10)

    def test_patch_is_idempotent(self):
        source = '''import os

def _fmt_time(seconds):
    pass

def _pct(current, total):
    pass

def _eta(elapsed, current, total):
    pass

def report_layer(layer_idx, num_layers, stage, elapsed_total, **kw):
    pass

def report_gptq_calib(j, total, elapsed):
    pass
'''
        once = patch_progress_reporter(source)
        self.assertEqual(patch_progress_reporter(once), once)


class PatchGsqMainProgressTests(unittest.TestCase):
    def test_uses_requested_layer_limit_and_completes_only_after_save(self):
        source = '''from src.utils.progress_reporter import (
    report_layer, report_gptq_done, report_throughput, report_pipeline,
)

def train_all_layers():
        num_layers = model.num_layers if hasattr(model, 'num_layers') else 0
                layer_start = time.time()
                elapsed_total = layer_start - run_start
        report_layer(layer_idx, num_layers, "Gumbel-Softmax", time.time())
        trainer.train_layer(layer, train_all, val_all, logger,
                            layer_idx=layer_idx, num_layers=num_layers)
        report_throughput(
            layer_idx, num_layers, layer_time, gptq_time, train_time,
        )
                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)
            model.offload_to_meta( current_layer )
            report_pipeline("Offload completed")

            if max_layers is not None and count >= max_layers:
                break

def get_model_wrapper():
    pass
'''
        patched = patch_gsq_main_progress(source)
        self.assertIn("progress_total_layers = min(num_layers, max_layers)", patched)
        self.assertIn("report_layer(layer_idx, progress_total_layers", patched)
        self.assertIn("num_layers=progress_total_layers)", patched)
        self.assertIn("report_layer_complete(layer_idx, progress_total_layers)", patched)
        self.assertLess(
            patched.index("model.offload_to_meta( current_layer )"),
            patched.index("report_layer_complete("),
        )

    def test_patch_is_idempotent(self):
        source = '''from src.utils.progress_reporter import (
    report_layer, report_gptq_done, report_throughput, report_pipeline,
)

def train_all_layers():
        num_layers = model.num_layers if hasattr(model, 'num_layers') else 0
                layer_start = time.time()
                elapsed_total = layer_start - run_start
        report_layer(layer_idx, num_layers, "Gumbel-Softmax", time.time())
        trainer.train_layer(layer, train_all, val_all, logger,
                            layer_idx=layer_idx, num_layers=num_layers)
        report_throughput(
            layer_idx, num_layers, layer_time, gptq_time, train_time,
        )
                    save_progress(config.training.checkpoint_dir, layer_idx,
                                  run_id=run_id, wandb_run_id=wandb_run_id)
            model.offload_to_meta( current_layer )
            report_pipeline("Offload completed")

            if max_layers is not None and count >= max_layers:
                break

def get_model_wrapper():
    pass
'''
        once = patch_gsq_main_progress(source)
        self.assertEqual(patch_gsq_main_progress(once), once)


class PatchGsqTrainerProgressTests(unittest.TestCase):
    def _source(self):
        return '''import time
from src.utils.progress_reporter import report_gumbel_epoch, report_gumbel_step, report_pipeline

class QuantizationTrainer:
    def train_layer(self):
        step = 0
        phase_start = time.time()
        steps_per_epoch = (num_samples + batch_size - 1) // batch_size
        step_report_interval = max(1, steps_per_epoch // self.config.logging.step_report_divisor)
        micro = 1
        for epoch in range(num_epochs):
            if epoch == 0:
                val_soft_losses, val_hard_losses = [], []
                num_batches = 8
                with torch.no_grad():
                    for batch_idx in range(num_batches):
                        start_idx = batch_idx*batch_size
                        end_idx = min((batch_idx+1)*batch_size,num_samples)
                        val_soft_loss, val_hard_loss = self.validation_step(
                            val_all['input'][start_idx:end_idx],
                            temperature,
                            scale,
                            micro
                        )
                        val_soft_losses.append(val_soft_loss)
                        val_hard_losses.append(val_hard_loss)

            epoch_losses = []
            epoch_start = time.time()
            for batch in self.get_random_batch_indices(train_all['input'], num_samples, batch_size):
                loss = self.train_step(batch, temperature, scale, micro)
                epoch_losses.append(loss)
                if self.global_rank == 0:
                    report_gumbel_step(step, num_training_steps, loss,
                                       interval=step_report_interval)
                step += 1
            val_soft_losses, val_hard_losses = [], []
            num_batches = 8
            with torch.no_grad():
                for batch_idx in range(num_batches):
                    start_idx = batch_idx*batch_size
                    end_idx = min((batch_idx+1)*batch_size,val_all['input'].shape[0])
                    val_soft_loss, val_hard_loss = self.validation_step(
                        val_all['input'][start_idx:end_idx],
                        temperature,
                        scale,
                        micro
                    )
                    val_soft_losses.append(val_soft_loss)
                    val_hard_losses.append(val_hard_loss)
            avg_train_loss = 1
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
'''
    def test_adds_live_progress_for_all_expensive_loops(self):
        patched = patch_gsq_trainer_progress(self._source())
        self.assertIn("LiveProgress", patched)
        self.assertNotIn("Initial validation", patched)
        self.assertNotIn("if epoch == 0:", patched)
        self.assertIn("Gumbel E", patched)
        self.assertIn("Validation E", patched)
        self.assertIn("steps_per_epoch // max(1, self.config.logging.step_report_divisor)", patched)
        self.assertNotIn("min(10, steps_per_epoch", patched)
        self.assertNotIn("report_gumbel_step(step, num_training_steps", patched)
        self.assertNotIn("torch.cuda.empty_cache()", patched)
        self.assertIn("torch.cuda.synchronize(self.device)", patched)

    def test_normalizes_variant_step_interval_assignment(self):
        source = self._source().replace(
            "        step_report_interval = max(1, steps_per_epoch // self.config.logging.step_report_divisor)",
            "        step_report_interval=steps_per_epoch//self.config.logging.step_report_divisor",
        )
        patched = patch_gsq_trainer_progress(source)
        self.assertIn(
            "step_report_interval = max(1, steps_per_epoch // max(1, self.config.logging.step_report_divisor))",
            patched,
        )

    def test_inserts_missing_step_interval_after_steps_per_epoch(self):
        source = self._source().replace(
            "        step_report_interval = max(1, steps_per_epoch // self.config.logging.step_report_divisor)\n",
            "",
        )
        patched = patch_gsq_trainer_progress(source)
        self.assertIn(
            "steps_per_epoch = (num_samples + batch_size - 1) // batch_size\n"
            "        step_report_interval = max(1, steps_per_epoch // max(1, self.config.logging.step_report_divisor))",
            patched,
        )

    def test_patch_is_idempotent(self):
        once = patch_gsq_trainer_progress(self._source())
        self.assertEqual(patch_gsq_trainer_progress(once), once)


if __name__ == "__main__":
    unittest.main()
