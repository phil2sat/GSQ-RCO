import unittest

from integration.install_gsq import patch_layer_scalar_save


class PatchLayerScalarSaveTests(unittest.TestCase):
    def test_initializes_current_layer_only_in_scalar_branch(self):
        source = '''            if "layer_scalar" in pfx:
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''

        patched = patch_layer_scalar_save(source)

        self.assertIn(
            '                current_layer = self.get_layer_module(self.current_layer_idx)\n',
            patched,
        )
        self.assertTrue(patched.index("current_layer =") < patched.index("to_save[pfx]"))

    def test_patch_is_idempotent(self):
        source = '''            if "layer_scalar" in pfx:
                current_layer = self.get_layer_module(self.current_layer_idx)
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''

        self.assertEqual(patch_layer_scalar_save(source), source)


if __name__ == "__main__":
    unittest.main()
