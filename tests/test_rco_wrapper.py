import ast
import unittest

from integration.run_rco import patch_rco_quantizer_source


class PatchRcoQuantizerSourceTests(unittest.TestCase):
    def test_patches_nested_gemma4_text_config(self):
        source = (
            "def load_length(model, args):\n"
            "    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings\n"
        )
        patched = patch_rco_quantizer_source(source)
        ast.parse(patched)
        self.assertIn('    text_config = getattr(model.config, "text_config", None)\n', patched)
        self.assertIn('        text_config = model.config\n', patched)
        self.assertIn('text_config.max_position_embeddings', patched)

    def test_patch_is_idempotent(self):
        source = (
            "def load_length(model, args):\n"
            "    text_config = getattr(model.config, \"text_config\", None)\n"
            "    if text_config is None:\n"
            "        text_config = model.config\n"
            "    args.calibration_sequence_length = args.calibration_sequence_length or text_config.max_position_embeddings\n"
        )
        self.assertEqual(patch_rco_quantizer_source(source), source)

    def test_rejects_unknown_upstream_source(self):
        with self.assertRaises(SystemExit):
            patch_rco_quantizer_source('def unrelated():\n    pass\n')


if __name__ == '__main__':
    unittest.main()
