"""Tests for Gemma 4 module paths used by standalone RCO and inline GSQ-RCO."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def load_path_helpers():
    """Load the path resolver without importing the optional RCO runtime."""
    source = (ROOT / "integration" / "rco_gemma4.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    helper_names = {
        "_get_path_module",
        "_resolve_gemma4_language_model_path",
        "_is_gemma4_model",
    }
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in helper_names
    ]
    if {node.name for node in helpers} != helper_names:
        raise AssertionError("Gemma 4 module-path helpers are incomplete.")
    module = ast.Module(body=helpers, type_ignores=[])
    namespace = {"nn": SimpleNamespace(Module=object)}
    exec(compile(module, "integration/rco_gemma4.py", "exec"), namespace)
    return namespace


class FakeTextModel:
    def __init__(self):
        self.layers = [object(), object()]
        self.rotary_emb = object()
        self.embed_tokens = object()


class FakeRootModel:
    def __init__(self, nested):
        self.model = nested


class Gemma4ModulePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_path_helpers()

    def test_resolves_gsq_text_only_root_to_model_path(self):
        text_model = FakeTextModel()
        root_model = FakeRootModel(text_model)

        path = self.helpers["_resolve_gemma4_language_model_path"](root_model)

        self.assertEqual(path, "model")
        self.assertIs(
            self.helpers["_get_path_module"](root_model, path),
            text_model,
        )

    def test_resolves_full_hugging_face_model_to_nested_language_model_path(self):
        text_model = FakeTextModel()
        language_container = SimpleNamespace(language_model=text_model)
        root_model = FakeRootModel(language_container)

        path = self.helpers["_resolve_gemma4_language_model_path"](root_model)

        self.assertEqual(path, "model.language_model")
        self.assertIs(
            self.helpers["_get_path_module"](root_model, path),
            text_model,
        )

    def test_resolves_text_model_when_it_is_the_root(self):
        text_model = FakeTextModel()

        path = self.helpers["_resolve_gemma4_language_model_path"](text_model)

        self.assertEqual(path, "")
        self.assertIs(
            self.helpers["_get_path_module"](text_model, path),
            text_model,
        )

    def test_rejects_models_without_gemma4_text_modules(self):
        with self.assertRaisesRegex(AttributeError, "Could not locate Gemma 4 text model"):
            self.helpers["_resolve_gemma4_language_model_path"](SimpleNamespace(model=object()))

    def test_inline_runner_uses_the_resolved_decoder_and_embedding_paths(self):
        source = (ROOT / "integration" / "rco_inline.py").read_text(encoding="utf-8")

        self.assertIn(
            "Gemma4Quantizer._resolve_language_model_path(",
            source,
        )
        self.assertIn('self.block_modules = f"{language_prefix}layers"', source)
        self.assertIn('self.embed_tokens_module = f"{language_prefix}embed_tokens"', source)
        self.assertIn("Resolved RCO text-model path does not match the GSQ decoder layout", source)
        self.assertIn('pre_block_names.append(f"{language_prefix}rotary_emb")', source)

    def test_inline_runner_retains_the_rco_tensor_transfer_helper(self):
        source = (ROOT / "integration" / "rco_inline.py").read_text(encoding="utf-8")

        self.assertIn("from common import to", source)
        self.assertIn("self._to = to", source)
        self.assertIn("*self._to(input_args, device=self.device)", source)
        self.assertIn("**self._to(input_kwargs, device=self.device)", source)
        self.assertNotIn("*to(input_args, device=self.device)", source)
        self.assertNotIn("**to(input_kwargs, device=self.device)", source)

    def test_quantizer_uses_the_same_resolver_for_metadata_and_pre_blocks(self):
        source = (ROOT / "integration" / "rco_gemma4.py").read_text(encoding="utf-8")

        self.assertIn("def _resolve_language_model_path(model) -> str:", source)
        self.assertIn("return _resolve_gemma4_language_model_path(model)", source)
        self.assertIn("return _get_path_module(self.model, self._language_model_path())", source)
        self.assertIn('pre_block_names.append(f"{language_prefix}rotary_emb")', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
