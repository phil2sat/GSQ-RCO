import unittest

from integration.fp32_gsq_patch import patch_gemma_sparse_expert_mse


SOURCE = '''import torch
class Wrapper:
    def _expert_moe(self, layer, residual, weights=None):
        output = torch.zeros_like(residual)
        return layer.post_feedforward_layernorm_2(output).reshape_as(residual)

    def calculate_mse(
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
        return 0.0

    def _virtual_expert_linear(self):
        pass
'''


class GemmaSparseExpertPatchTests(unittest.TestCase):
    def test_patch_compiles_and_dispatches_single_expert(self):
        patched = patch_gemma_sparse_expert_mse(SOURCE)
        compile(patched, 'gemma4_a4b.py', 'exec')
        self.assertIn('return_components=False', patched)
        self.assertIn('def _calculate_single_expert_mse(', patched)
        self.assertIn('len(expert_ids) == 1', patched)
        self.assertIn('index_add(0, token_idx, delta)', patched)
        self.assertIn('quantized_rows - reference_rows', patched)
        self.assertEqual(patch_gemma_sparse_expert_mse(patched), patched)


if __name__ == '__main__':
    unittest.main()
