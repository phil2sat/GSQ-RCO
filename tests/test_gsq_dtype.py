import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from integration.fp32_gsq_patch import (
    normalize_gsq_dtype,
    patch_config_dtype_env,
    patch_router_cache,
)


class NormalizeGsqdtypeTests(unittest.TestCase):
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
            ("fp32", torch.float32),
            ("bf16", torch.bfloat16),
            ("fp16", torch.float16),
        ):
            with self.subTest(selected=selected):
                namespace = {}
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

    def test_patch_is_idempotent(self):
        once = patch_router_cache(self.SOURCE)
        self.assertEqual(patch_router_cache(once), once)


if __name__ == "__main__":
    unittest.main()
