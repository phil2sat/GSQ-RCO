from __future__ import annotations

import ast
import unittest
from pathlib import Path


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
        self.assertIn("int(cache_storage.data_ptr())", patch_source)
        self.assertIn('active_key = getattr(self, "_gsq_active_batch_key", None)', adapter_source)
        self.assertIn("                active_key,\n", adapter_source)

    def test_reference_cache_stays_on_the_gpu(self) -> None:
        adapter_source = self.read("integration/gsq_gemma4_a4b.py")

        self.assertIn("kept resident on the GPU", adapter_source)
        self.assertIn(
            "self._reference_cache[key] = tuple(t.detach() for t in tensors)",
            adapter_source,
        )
        self.assertNotIn(
            "self._reference_cache[key] = tuple(t.detach().cpu() for t in tensors)",
            adapter_source,
        )

    def test_progress_loss_conversion_is_throttled(self) -> None:
        installer_source = self.read("integration/install_gsq.py")

        self.assertIn("completed_steps % step_report_interval == 0", installer_source)
        self.assertIn('detail=f"loss={float(loss):.2e}"', installer_source)
        self.assertIn("else:\n                        training_progress.update(completed_steps)", installer_source)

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
