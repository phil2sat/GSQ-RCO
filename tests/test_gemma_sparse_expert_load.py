import unittest

from integration.fp32_gsq_patch import patch_gemma_sparse_expert_load


SOURCE = '''class Wrapper:
    def load_from_disc(self, layer_name):
        if True:
            base = f"{self.layer_prefix}.{self.current_layer_idx}.experts"
            for expert_id in range(self.num_experts):
                prefix = f"{base}.{expert_id}"
'''


class GemmaSparseExpertLoadTests(unittest.TestCase):
    def test_reload_uses_selected_experts_and_is_idempotent(self):
        patched = patch_gemma_sparse_expert_load(SOURCE)
        compile(patched, 'gemma4_a4b.py', 'exec')
        self.assertIn('for expert_id in self._expert_ids_to_train():', patched)
        self.assertNotIn('for expert_id in range(self.num_experts):', patched)
        self.assertEqual(patch_gemma_sparse_expert_load(patched), patched)


if __name__ == '__main__':
    unittest.main()
