import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch


from integration.fp32_gsq_patch import (
    normalize_gsq_dtype,
    patch_config_dtype_env,
    patch_gemma_adapter,
    patch_router_cache,
)



class PatchGemmaAdapterTests(unittest.TestCase):
    SOURCE = """import os
import torch

class Gemma4A4BWrapper:
    def _collect_expert_calibration(self):
        self._expert_calibration_cache = (hidden_batches, route_batches)

    def get_layer_initialization(self, trainer, gpt_all, config, logging, is_attn=False):
        pass

    def train_layer_streamed(self):
            expert_gptq_losses = []
            expert_gptq_durations = []
            expert_train_durations = []
            for expert_id in range(self.num_experts):
                pass

    def save_expert_checkpoints(self):
            for expert_id in range(self.num_experts):
                pass

    def restore_checkpoint_tensor(self):
            set_module_tensor_to_device(
                model,
                name,
                device,
                value=tensor,
                dtype=tensor.dtype,
            )
"""

    def test_patches_expert_loop_with_intervening_timing_lists(self):
        patched = patch_gemma_adapter(self.SOURCE)
        self.assertIn("expert_gptq_durations = []", patched)
        self.assertIn("expert_train_durations = []", patched)
        self.assertIn("for expert_id in self._expert_ids_to_train():", patched)
        self.assertEqual(patched.count("for expert_id in range(self.num_experts):"), 1)
        self.assertIn("def save_expert_checkpoints(self):", patched)
        self.assertIn("self._log_expert_routing(route_batches)", patched)
        self.assertIn(
            "dtype=self.dtype if tensor.is_floating_point() else tensor.dtype,",
            patched,
        )

    def test_patch_is_idempotent(self):
        once = patch_gemma_adapter(self.SOURCE)
        self.assertEqual(patch_gemma_adapter(once), once)


class NormalizeGsqDtypeTests(unittest.TestCase):
    def test_accepts_all_precision_aliases(self):
        expected = {
            "fp32": "float32",
            "float32": "float32",
            "bf16": "bfloat16",
            "bfloat16": "bfloat16",
            "fp16": "float16",
            "float16": "float16",
        }
        for value, dtype_name in expected.items():
            with self.subTest(value=value):
                self.assertEqual(normalize_gsq_dtype(value), dtype_name)

    def test_rejects_unsupported_precision(self):
        with self.assertRaisesRegex(ValueError, "GSQ_DTYPE"):
            normalize_gsq_dtype("int8")


class PatchConfigDtypeEnvTests(unittest.TestCase):
    SOURCE = '''import os

def _apply_env_overrides(cfg):
    if "GSQ_MODEL_NAME" in os.environ:
        cfg.model.name = os.environ["GSQ_MODEL_NAME"]

def load_config(path):
    pass
'''

    def _run_override(self, selected):
        patched = patch_config_dtype_env(self.SOURCE)
        namespace = {"os": os}
        exec(compile(patched, "<patched-config>", "exec"), namespace)
        config = SimpleNamespace(
            model=SimpleNamespace(name="model", dtype="float32"),
            quantization=SimpleNamespace(logits_dtype="float32"),
        )
        with patch.dict(os.environ, {"GSQ_DTYPE": selected}, clear=False):
            namespace["_apply_env_overrides"](config)
        return config

    def test_overrides_model_and_logits_dtype(self):
        cases = {
            "fp32": "float32",
            "bf16": "bfloat16",
            "fp16": "float16",
        }
        for selected, expected in cases.items():
            with self.subTest(selected=selected):
                config = self._run_override(selected)
                self.assertEqual(config.model.dtype, expected)
                self.assertEqual(config.quantization.logits_dtype, expected)

    def test_defaults_to_fp32(self):
        patched = patch_config_dtype_env(self.SOURCE)
        namespace = {"os": os}
        exec(compile(patched, "<patched-config>", "exec"), namespace)
        config = SimpleNamespace(
            model=SimpleNamespace(dtype="float16"),
            quantization=SimpleNamespace(logits_dtype="float16"),
        )
        with patch.dict(os.environ, {}, clear=True):
            namespace["_apply_env_overrides"](config)
        self.assertEqual(config.model.dtype, "float32")
        self.assertEqual(config.quantization.logits_dtype, "float32")

    def test_rejects_unsupported_precision(self):
        patched = patch_config_dtype_env(self.SOURCE)
        namespace = {"os": os}
        exec(compile(patched, "<patched-config>", "exec"), namespace)
        config = SimpleNamespace(
            model=SimpleNamespace(dtype="float32"),
            quantization=SimpleNamespace(logits_dtype="float32"),
        )
        with patch.dict(os.environ, {"GSQ_DTYPE": "int8"}, clear=False):
            with self.assertRaisesRegex(ValueError, "GSQ_DTYPE"):
                namespace["_apply_env_overrides"](config)

    def test_patch_is_idempotent(self):
        once = patch_config_dtype_env(self.SOURCE)
        self.assertEqual(patch_config_dtype_env(once), once)


class PatchRouterCacheDtypeTests(unittest.TestCase):
    TORCH_STUB = types.ModuleType("torch")
    TORCH_STUB.float32 = object()
    TORCH_STUB.bfloat16 = object()
    TORCH_STUB.float16 = object()

    SOURCE = '''import torch

def build_routing(weight_dtype=torch.bfloat16):
    return weight_dtype

class RouterCache:
    def __init__(self, weight_dtype=torch.bfloat16):
        self.weight_dtype = weight_dtype
'''

    def test_router_cache_defaults_follow_environment(self):
        patched = patch_router_cache(self.SOURCE)
        for selected, expected in (
            ("fp32", self.TORCH_STUB.float32),
            ("bf16", self.TORCH_STUB.bfloat16),
            ("fp16", self.TORCH_STUB.float16),
        ):
            with self.subTest(selected=selected):
                namespace = {}
                with patch.dict(sys.modules, {"torch": self.TORCH_STUB}):
                    with patch.dict(os.environ, {"GSQ_DTYPE": selected}, clear=False):
                        exec(compile(patched, "<patched-router-cache>", "exec"), namespace)
                self.assertIs(
                    namespace["RouterCache"].__init__.__defaults__[0],
                    expected,
                )
                self.assertIs(
                    namespace["build_routing"].__defaults__[0],
                    expected,
                )

    def test_router_patch_supports_each_upstream_default_dtype(self):
        for default_dtype in ("bfloat16", "float16", "float32"):
            with self.subTest(default_dtype=default_dtype):
                source = self.SOURCE.replace("torch.bfloat16", f"torch.{default_dtype}")
                patched = patch_router_cache(source)
                self.assertEqual(patched.count("weight_dtype=_gsq_runtime_dtype()"), 2)

    def test_patch_is_idempotent(self):
        once = patch_router_cache(self.SOURCE)
        self.assertEqual(patch_router_cache(once), once)




if __name__ == "__main__":
    unittest.main()
