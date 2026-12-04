"""Focused final-package controls; no fixtures, models, NumPy or inference."""
import unittest
import verify_package as v


class PackageTests(unittest.TestCase):
    def test_complete_public_package(self):
        self.assertTrue(v.verify()['passed'])

    def test_escape_rejected(self):
        for name in ('../private/file.npz', '../../model.json'):
            with self.assertRaises(ValueError):
                v.safe_path(name)

    def test_reference_code_and_labels_unchanged(self):
        manifest = v.read(v.HERE/'artifact_manifest.json')
        for name, expected in manifest['frozen_reused_files'].items():
            self.assertEqual(v.sha(v.HERE/name), expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
