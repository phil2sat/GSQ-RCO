import ast
import unittest
from pathlib import Path

from integration.fp32_gsq_patch import (
    patch_gemma_adapter,
    patch_gemma_calculate_mse,
    patch_gemma_sparse_expert_load,
    patch_gemma_sparse_expert_mse,
    patch_gemma_reference_timing,
    patch_gemma_expert_moe_timing,
    patch_gumbel_backward_timing,
)


ROOT = Path(__file__).resolve().parents[1]


class GemmaDenseMoeReusePatchTests(unittest.TestCase):
    def test_full_adapter_patch_sequence_is_valid_and_reuses_reference_moe(self):
        source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
            encoding="utf-8"
        )
        for patch in (
            patch_gemma_adapter,
            patch_gemma_calculate_mse,
            patch_gemma_sparse_expert_mse,
            patch_gemma_sparse_expert_load,
            patch_gemma_reference_timing,
        ):
            source = patch(source)

        ast.parse(source)
        calculate_mse = source.split("    def calculate_mse(", 1)[1].split(
            "    def _virtual_expert_linear(", 1
        )[0]

        self.assertIn("_single_expert_reference(", calculate_mse)
        self.assertIn(
            "dense_output = self._dense_mlp(layer, batch, quantized_weights)",
            calculate_mse,
        )
        self.assertIn("reference_expert = (", calculate_mse)
        self.assertIn("len(expert_ids) == 1", calculate_mse)
        self.assertIn("return self._calculate_single_expert_mse(", calculate_mse)

    def test_expert_moe_timing_patch_is_valid_and_idempotent(self):
        source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
            encoding="utf-8"
        )
        patched = patch_gemma_sparse_expert_mse(source)
        patched = patch_gemma_expert_moe_timing(patched)
        ast.parse(patched)
        method = patched.split(
            "    def _expert_moe(", 1
        )[1].split("    def _feedforward(", 1)[0]
        self.assertIn("[GSQ_MOE_TIMING]", method)
        self.assertIn("gate_gemm", method)
        self.assertIn("up_gemm", method)
        self.assertIn("down_gemm", method)
        self.assertIn("tokens_per_expert", method)
        self.assertIn("total_wall_ms", method)
        self.assertIn("_host_ms", method)
        self.assertIn("GSQ_CPU_ROUTE_GROUPING", method)
        self.assertIn('os.environ.get("GSQ_CPU_ROUTE_GROUPING", "1")', method)
        self.assertIn('getattr(self, "_gsq_run_grouping_active", False)', method)
        adapter_source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("self._gsq_run_grouping_active = False", adapter_source)
        self.assertIn("self._gsq_run_grouping_active = True", adapter_source)
        self.assertIn("PROTECTED RUN BOUNDARY:", adapter_source)
        self.assertIn("do not group any route or GEMM during GPTQ/Hessian initialization", adapter_source)
        self.assertIn("finally:", adapter_source)
        self.assertIn("expert_trainer_loss = self._initialize_one_expert_gptq(", adapter_source)

        self.assertIn("expert_ids.detach().to(", method)
        self.assertIn("route_order_host = sorted(", method)
        self.assertIn("torch.argsort(expert_ids, stable=True)", method)
        self.assertIn('os.environ.get("GSQ_GROUPED_EXPERT_GEMM", "1")', method)
        gemm_condition = method.split("grouped_expert_gemm =", 1)[1].split("if grouped_expert_gemm:", 1)[0]
        self.assertNotIn("_gsq_run_grouping_active", gemm_condition)
        self.assertIn("DO NOT bind this switch to _gsq_run_grouping_active", method)
        self.assertIn("grouped_padding_efficiency_pct", method)
        self.assertIn("GSQ_GROUPED_EXPERT_GEMM", method)
        self.assertIn("torch.bmm(", method)
        self.assertIn("fused_weight_batch.transpose(1, 2)", method)
        self.assertIn("down_weight_batch.transpose(1, 2)", method)
        self.assertIn("bucket_size = 1 << (token_count - 1).bit_length()", method)
        self.assertIn("if grouped_expert_gemm:", method)
        self.assertIn("else:", method)
        self.assertIn("max_tokens_per_expert", method)
        self.assertNotIn("torch.unique_consecutive(", method)
        self.assertIn("token_ids.index_select(0, route_positions)", method)
        self.assertIn("route_weights.index_select(0, route_positions)", method)
        self.assertNotIn("expert_ids == expert_id", method)
        self.assertNotIn("token_ids[selected]", method)
        self.assertNotIn("route_weights[selected]", method)
        self.assertNotIn(".item()", method)
        self.assertEqual(method.count(".synchronize()"), 1)
        self.assertIn('os.environ.get("GSQ_STEP_TIMING", "0")', method)
        self.assertEqual(patch_gemma_expert_moe_timing(patched), patched)

    def test_reference_timing_patch_is_valid_and_idempotent(self):
        source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
            encoding="utf-8"
        )
        patched = patch_gemma_reference_timing(source)
        ast.parse(patched)
        self.assertIn("[GSQ_REFERENCE_TIMING]", patched)
        self.assertIn('report("hit")', patched)
        self.assertIn('report("miss")', patched)
        self.assertIn('f"{name}_host_ms=', patched)
        self.assertIn("total_wall_ms", patched)
        self.assertNotIn("def synchronize()", patched)
        self.assertIn('"dense_mlp", "dense_norm", "expert_moe"', patched)
        self.assertEqual(patch_gemma_reference_timing(patched), patched)


class GumbelBackwardOptimizationPatchTests(unittest.TestCase):
    def test_upstream_quantizer_patch_is_valid_and_reuses_forward_softmax(self):
        source = (
            ROOT / "tests" / "fixtures" / "gumbel_quantizer_int.py"
        ).read_text(encoding="utf-8")
        patched = patch_gumbel_backward_timing(source)

        ast.parse(patched)
        backward = patched.split(
            "    def backward(ctx, grad_output):", 1
        )[1]

        self.assertEqual(patched.count("ctx.save_for_backward("), 1)
        self.assertIn(
            "ctx.save_for_backward(quant_logits, scales, soft_quant)",
            patched,
        )
        self.assertNotIn("soft_quant = F.softmax", backward)
        self.assertNotIn("torch.random.fork_rng", backward)
        self.assertNotIn("ctx.cuda_fwd_rng_state", patched)
        self.assertIn(
            ".reshape(scales.shape[0], scales.shape[1], ctx.groupsize)",
            backward,
        )
        self.assertIn("GSQ_QUANT_BACKWARD_TIMING", backward)

        module = ast.parse(patched)
        function = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef) and node.name == "backward"
        )
        returns = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Return)
        ]
        self.assertEqual(len(returns), 1)
        self.assertIsInstance(returns[0].value, ast.Tuple)
        self.assertEqual(len(returns[0].value.elts), 10)

    def test_gumbel_patch_is_idempotent(self):
        source = (
            ROOT / "tests" / "fixtures" / "gumbel_quantizer_int.py"
        ).read_text(encoding="utf-8")
        patched = patch_gumbel_backward_timing(source)
        self.assertEqual(patch_gumbel_backward_timing(patched), patched)


if __name__ == "__main__":
    unittest.main()
