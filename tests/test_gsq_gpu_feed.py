from __future__ import annotations

import ast
import unittest
from pathlib import Path

from integration.fp32_gsq_patch import (
    patch_async_checkpoint_saving,
    patch_gsq_batch_prefetch,
    patch_gsq_training_batching,
)


ROOT = Path(__file__).resolve().parents[1]


class GsqGpuFeedTests(unittest.TestCase):
    def read(self, relative_path: str) -> str:
        return (ROOT / relative_path).read_text(encoding="utf-8")

    def test_modified_python_sources_parse(self) -> None:
        for relative_path in (
            "integration/fp32_gsq_patch.py",
            "integration/gsq_gemma4_a4b.py",
            "integration/install_gsq.py",
        ):
            with self.subTest(path=relative_path):
                ast.parse(self.read(relative_path), filename=relative_path)

    def test_gumbel_losses_do_not_force_a_scalar_read_per_step(self) -> None:
        patch_source = self.read("integration/fp32_gsq_patch.py")

        generic_start = patch_source.index("def patch_gemma_calculate_mse(")
        sparse_start = patch_source.index("def patch_gemma_sparse_expert_mse(")
        load_start = patch_source.index("def patch_gemma_sparse_expert_load(")

        generic_patch = patch_source[generic_start:sparse_start]
        sparse_patch = patch_source[sparse_start:load_start]
        trainer_start = patch_source.index("def patch_step_timing_trainer(")
        trainer_end = patch_source.index("def patch_gemma_adapter(", trainer_start)
        trainer_patch = patch_source[trainer_start:trainer_end]

        self.assertIn("return loss.detach()", generic_patch)
        self.assertIn("return loss.detach()", sparse_patch)
        self.assertIn("return zero_loss.detach()", sparse_patch)
        self.assertNotIn("return loss.item()", generic_patch)
        self.assertNotIn("return loss.item()", sparse_patch)
        self.assertNotIn("total_loss = t.item()", trainer_patch)

    def test_training_cache_key_uses_the_cpu_batch_identity(self) -> None:
        patch_source = self.read("integration/fp32_gsq_patch.py")
        adapter_source = self.read("integration/gsq_gemma4_a4b.py")

        self.assertIn("self.model._gsq_active_batch_key = (", patch_source)
        self.assertIn("owns_batch_key = getattr(", patch_source)
        self.assertIn("int(cache_storage.data_ptr())", patch_source)
        self.assertIn('active_key = getattr(self, "_gsq_active_batch_key", None)', adapter_source)
        self.assertIn("                active_key,\n", adapter_source)

    def test_reference_cache_stays_on_the_gpu_in_the_installed_runtime_patch(self) -> None:
        adapter_source = self.read("integration/gsq_gemma4_a4b.py")
        patch_source = self.read("integration/fp32_gsq_patch.py")
        reference_start = patch_source.index("def patch_gemma_reference_timing(")
        reference_end = patch_source.index("def patch_gemma_expert_moe_timing(", reference_start)
        runtime_reference_patch = patch_source[reference_start:reference_end]

        self.assertIn("kept resident on the GPU", adapter_source)
        self.assertIn(
            "self._reference_cache[key] = tuple(t.detach() for t in tensors)",
            adapter_source,
        )
        self.assertIn(
            "self._reference_cache[key] = tuple(t.detach() for t in tensors)",
            runtime_reference_patch,
        )
        self.assertIn("[GSQ_REFERENCE_CACHE] storage=gpu", runtime_reference_patch)
        self.assertIn("self._gsq_reference_cache_gpu_logged = False", adapter_source)
        self.assertNotIn(
            "self._reference_cache[key] = tuple(t.detach().cpu() for t in tensors)",
            runtime_reference_patch,
        )

    def test_eight_sample_gumbel_batching_is_installed_only_in_train_layer(self) -> None:
        upstream = """class QuantizationTrainer:
    def train_layer(self, layer_name, train_all, val_all, logging, layer_idx=None, num_layers=None):
        num_samples = train_all['input'].shape[0]
        batch_size = self.config.data.batch_size // self.world_size
        num_training_steps = (num_samples + batch_size - 1) // batch_size
        micro = max(1, self.config.training.device_microbatch_size)
        return batch_size, micro, num_training_steps

    def train_step(self, batch, temperature, scale, microbatch_size):
        pass
"""
        patched = patch_gsq_training_batching(upstream)
        ast.parse(patched)

        self.assertIn('GSQ_TRAIN_BATCH_SIZE", "8"', patched)
        self.assertIn('GSQ_TRAIN_MICROBATCH_SIZE", "8"', patched)
        self.assertIn("[GSQ_TRAIN_BATCHING]", patched)
        self.assertIn("micro = min(batch_size, requested_microbatch)", patched)

        runtime_source = self.read("integration/fp32_gsq_patch.py")
        self.assertIn(
            '(root / "src" / "trainer.py", patch_gsq_training_batching)',
            runtime_source,
        )

    def test_full_gpu_cache_yields_all_batches_instead_of_returning_empty_epoch(self) -> None:
        patch_source = self.read("integration/fp32_gsq_patch.py")
        start = patch_source.index("def patch_gsq_batch_prefetch(")
        end = patch_source.index("\ndef ", start + 5)
        prefetch_patch = patch_source[start:end]

        self.assertIn("if not remaining_ids:", prefetch_patch)
        self.assertIn(
            "# All batches are already resident; yield them instead of returning an empty epoch.",
            prefetch_patch,
        )
        self.assertIn("for batch_index in permutation:", prefetch_patch)
        self.assertIn("batch = gpu_cache[start_index:start_index + batch_size]", prefetch_patch)
        self.assertIn("yield batch", prefetch_patch)
        self.assertIn("self.model._gsq_active_batch_key = None", prefetch_patch)

    def test_quarter_gpu_cache_and_four_batch_prefetch_are_installed(self) -> None:
        upstream = """class QuantizationTrainer:
    def get_random_batch_indices(self, x, num_samples, batch_size):
        permutation = torch.randperm(num_samples // batch_size)
        for index in permutation:
            start = index * batch_size
            yield x[start:start + batch_size]

    def average_grads(self):
        pass
"""
        patched = patch_gsq_batch_prefetch(upstream)
        ast.parse(patched)

        self.assertIn('GSQ_TRAIN_GPU_CACHE_FRACTION", "1.0"', patched)
        self.assertIn('GSQ_TRAIN_GPU_CACHE_GB", "4.0"', patched)
        self.assertIn('GSQ_TRAIN_PREFETCH_BATCHES", "4"', patched)
        self.assertIn("torch.cuda.Stream(device=device)", patched)
        self.assertIn("copy_stream.wait_event(previous_use)", patched)
        self.assertIn("current_stream.wait_event(copy_events[slot])", patched)
        self.assertIn("self.model._gsq_train_input_prefetch_cache = cache_entry", patched)

        adapter_source = self.read("integration/gsq_gemma4_a4b.py")
        self.assertIn("self._gsq_train_input_prefetch_cache = None", adapter_source)
        self.assertIn("self._gsq_active_batch_key = None", adapter_source)

        runtime_source = self.read("integration/fp32_gsq_patch.py")
        self.assertIn("(root / " + '"src" / "trainer.py", patch_gsq_batch_prefetch)', runtime_source)

    def test_checkpoint_compression_and_disk_io_run_in_a_background_worker(self) -> None:
        upstream = """class BaseModelWrapper:
    def save_to_disc(self, pfx, pairs):
        os.makedirs(self.save_dir, exist_ok=True)
        to_save = {}
        for name, pair in pairs.items():
            scale = pair[1][0] if isinstance(pair[1], tuple) else pair[1]
            scale_cpu = scale.detach().cpu()
            compressed = self._compress_weight(pair[0].detach().cpu(), scale_cpu)
            base = f"{pfx}.{name}"
            to_save[base + ".weight_packed"] = compressed["weight_packed"]
            to_save[base + ".weight_scale"] = scale_cpu
            to_save[base + ".weight_shape"] = compressed["weight_shape"]
        safe = pfx.replace(".", "_")
        path = os.path.join(self.save_dir, f"{safe}.safetensors")
        safe_save_file(to_save, path)

    def save_attention_to_disc(self, pfx):
        pass
"""
        patched = patch_async_checkpoint_saving(upstream)
        ast.parse(patched)

        self.assertIn("name=\"gsq-checkpoint-writer\"", patched)
        self.assertIn("queue.Queue()", patched)
        self.assertNotIn("queue.Queue(maxsize=queue_size)", patched)
        self.assertIn("torch.cuda.Stream(device=self.device)", patched)
        self.assertIn("copy_stream.wait_event(ready_event)", patched)
        self.assertIn("weight_source.record_stream(copy_stream)", patched)
        self.assertIn("non_blocking=True", patched)
        self.assertIn("cpu_pairs, copy_done, staging_bytes, queued_at", patched)
        self.assertIn("GSQ_ASYNC_SAVE_MAX_GIB", patched)
        self.assertIn("def _gsq_apply_checkpoint_pairs(self, prefix, pairs):", patched)
        self.assertIn("target.copy_(", patched)
        self.assertIn("safe_save_file(to_save, temporary_path)", patched)
        self.assertIn("os.replace(temporary_path, path)", patched)
        self.assertIn("def flush_pending_saves(self):", patched)
        self.assertIn("queue.join()", patched)
        self.assertIn("[GSQ_ASYNC_SAVE]", patched)

        runtime_source = self.read("integration/fp32_gsq_patch.py")
        self.assertIn(
            '(root / "src" / "models" / "base.py", patch_async_checkpoint_saving)',
            runtime_source,
        )
        adapter_source = self.read("integration/gsq_gemma4_a4b.py")
        self.assertNotIn("self.flush_pending_saves()", adapter_source)
        self.assertIn("_gsq_in_memory_saved_prefixes", adapter_source)
        self.assertIn("status=loaded_from_memory", adapter_source)

        installer_source = self.read("integration/install_gsq.py")
        self.assertIn("model.get_layer_activations(gpt_all)", installer_source)
        self.assertIn("model.flush_pending_saves()", installer_source)
        progress_patch_start = installer_source.index("    progress_after_gpt =")
        progress_patch_end = installer_source.index(
            "    if progress_after_gpt not in source:",
            progress_patch_start,
        )
        progress_patch = installer_source[progress_patch_start:progress_patch_end]
        self.assertLess(
            progress_patch.index("model.get_layer_activations(gpt_all)"),
            progress_patch.index("model.flush_pending_saves()"),
        )
        self.assertLess(
            progress_patch.index("model.flush_pending_saves()"),
            progress_patch.index("save_progress(config.training.checkpoint_dir, layer_idx"),
        )

    def test_progress_loss_conversion_is_throttled(self) -> None:
        installer_source = self.read("integration/install_gsq.py")

        self.assertIn("completed_steps % step_report_interval == 0", installer_source)
        self.assertIn('f"updates={completed_steps}/{steps_per_epoch} "', installer_source)
        self.assertIn("completed_samples = min(", installer_source)
        self.assertIn('unit="samples"', installer_source)
        self.assertIn('"sample/s"', installer_source)
        self.assertIn("else:\n                        training_progress.update(completed_samples)", installer_source)

    def test_grouped_gemm_remains_global_and_cpu_grouping_remains_run_only(self) -> None:
        patch_source = self.read("integration/fp32_gsq_patch.py")
        moe_start = patch_source.index("def patch_gemma_expert_moe_timing(")
        quantizer_start = patch_source.index("def patch_gumbel_backward_timing(", moe_start)
        moe_patch = patch_source[moe_start:quantizer_start]

        self.assertIn(
            'grouped_expert_gemm = os.environ.get("GSQ_GROUPED_EXPERT_GEMM", "1") == "1"',
            moe_patch,
        )
        self.assertIn("PROTECTED: preserve the established global grouped-GEMM behavior.", moe_patch)
        self.assertIn('getattr(self, "_gsq_run_grouping_active", False)', moe_patch)


if __name__ == "__main__":
    unittest.main()
