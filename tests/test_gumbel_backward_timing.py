import unittest
from pathlib import Path

from integration.fp32_gsq_patch import patch_gumbel_backward_timing


class GumbelBackwardTimingTests(unittest.TestCase):
    def test_patch_compiles_and_is_idempotent(self):
        source = Path('vendor/GSQ/src/quantization/gumbel_quantizer_int.py').read_text(encoding='utf-8')
        patched = patch_gumbel_backward_timing(source)
        compile(patched, 'gumbel_quantizer_int.py', 'exec')
        self.assertIn('GSQ_QUANT_BACKWARD_TIMING', patched)
        self.assertIn('import os\n', patched)
        self.assertIn('rng_soft_ms', patched)
        self.assertIn('scale_grad_ms', patched)
        self.assertIn('logits_grad_ms', patched)
        self.assertEqual(patch_gumbel_backward_timing(patched), patched)


if __name__ == '__main__':
    unittest.main()
