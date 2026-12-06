import unittest

from integration.fp32_gsq_patch import (
    patch_activation_cache,
    patch_base_loading,
    patch_config_defaults,
    patch_router_cache,
    patch_rco_search_deltas,
    patch_step_timing_base,
    patch_step_timing_trainer,
)


class FP32PatchTests(unittest.TestCase):
    def test_activation_cache_uses_runtime_element_size(self):
        source = '''def create_dict(num_samples, seqlen, hidden_size, dtype, mmap_dir=None, mmap_threshold_bytes=2 * 1024 ** 3):
    nbytes = num_samples * seqlen * hidden_size * 2
    if mmap_dir is not None and nbytes > mmap_threshold_bytes:
        import numpy as np
        os.makedirs(mmap_dir, exist_ok=True)
        path = os.path.join(mmap_dir, "act.bin")
        arr = np.memmap(path, dtype="uint16", mode="w+", shape=(num_samples, seqlen, hidden_size))
        inps = torch.from_numpy(arr).view(dtype)
        return {"input": inps, "_mmap_path": path}
    inps = torch.zeros((num_samples, seqlen, hidden_size), dtype=dtype, device="cpu")
    return {"input": inps}


def _cleanup_act_cache_mmap(*dicts):
    pass
'''
        patched = patch_activation_cache(source)
        self.assertIn('element_size = torch.empty((), dtype=dtype).element_size()', patched)
        self.assertIn('hidden_size * element_size', patched)
        self.assertEqual(patch_activation_cache(patched), patched)

    def test_base_loading_casts_floating_weights(self):
        source = '''with safe_open(shard, framework="pt", device=str(self.device)) as f:
                    set_module_tensor_to_device(self.model, model_name, self.device, value=t, dtype=t.dtype)
'''
        patched = patch_base_loading(source)
        self.assertIn('device="cpu"', patched)
        self.assertIn('target_dtype = self.dtype if t.is_floating_point() else t.dtype', patched)

    def test_router_cache_defaults_are_fp32(self):
        source = 'weight_dtype=torch.bfloat16\nweight_dtype=torch.bfloat16\n'
        patched = patch_router_cache(source)
        self.assertEqual(patched.count('weight_dtype=torch.float32'), 2)
        self.assertEqual(patch_router_cache(patched), patched)

    def test_config_defaults_are_fp32(self):
        source = '    dtype: str = "bfloat16"\n    logits_dtype: str = "bfloat16"\n'
        patched = patch_config_defaults(source)
        self.assertEqual(patched.count('"float32"'), 2)

    def test_rco_search_deltas_are_fp32(self):
        source = (
            'delta = (-W_ref.float()).to(dtype=torch.bfloat16, device=delta_device)\n'
            'delta = (W_bw.float() - W_ref.float()).to(dtype=torch.bfloat16, device=delta_device)\n'
        )
        patched = patch_rco_search_deltas(source)
        self.assertEqual(patched.count('dtype=torch.float32'), 2)
        self.assertEqual(patch_rco_search_deltas(patched), patched)

    def test_timing_patches_compile_and_are_idempotent(self):
        trainer = '''import math
import time
class T:
    def train_step(self, batch, temperature, scale, microbatch_size):
        self.optimizer.zero_grad(set_to_none=True)
        return 0
    def _build_weights(self):
        pass
'''
        base = '''import time
class B:
    def calculate_mse(self, batch, quantized_weights, self_attn, validation=False, accumulation_steps=1):
        with torch.no_grad():
            out_fp = self.forward_with_quantized(batch, None, self_attn)
        out_q = self.forward_with_quantized(batch, quantized_weights, self_attn)
        mse = self.loss_fn(out_q, out_fp)
        if not validation:
            (mse / accumulation_steps).backward()
        return mse.item()
    def forward_with_quantized(self):
        pass
'''
        trainer_patched = patch_step_timing_trainer(trainer)
        base_patched = patch_step_timing_base(base)
        compile(trainer_patched, '<trainer>', 'exec')
        compile(base_patched, '<base>', 'exec')
        self.assertEqual(patch_step_timing_trainer(trainer_patched), trainer_patched)
        self.assertEqual(patch_step_timing_base(base_patched), base_patched)


if __name__ == '__main__':
    unittest.main()
