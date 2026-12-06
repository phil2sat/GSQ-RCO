import unittest

from integration.fp32_gsq_patch import patch_gemma_calculate_mse


SOURCE = '''import torch
class Wrapper:
    def calculate_mse(self, batch, quantized_weights, self_attn=False, validation=False, accumulation_steps=1):
        if self_attn:
            return super().calculate_mse(batch, quantized_weights, self_attn=True, validation=validation, accumulation_steps=accumulation_steps)
        with torch.no_grad():
            reference = self._feedforward(batch, None)
        quantized = self._feedforward(batch, quantized_weights)
        loss = self.loss_fn(quantized, reference)
        if not validation:
            (loss / accumulation_steps).backward()
        return loss.item()

    def _virtual_expert_linear(self):
        pass
'''


class GemmaTimingPatchTests(unittest.TestCase):
    def test_adds_gemma_timing_and_forwards_attention_timing(self):
        patched = patch_gemma_calculate_mse(SOURCE)
        compile(patched, 'gemma4_a4b.py', 'exec')
        self.assertIn('step_timing=None', patched)
        self.assertIn('step_timing=step_timing', patched)
        self.assertIn('reference_forward', patched)
        self.assertIn('quantized_forward', patched)
        self.assertIn('backward', patched)
        self.assertEqual(patch_gemma_calculate_mse(patched), patched)


if __name__ == '__main__':
    unittest.main()
