import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.verify_iab_release import verify_inventory


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "README.md").write_bytes(b"synthetic release\n")
        self.manifest = {"files": [{"path": "README.md", "bytes": 18,
                                    "sha256": hashlib.sha256(b"synthetic release\n").hexdigest()}]}
        self.write_manifest()

    def write_manifest(self):
        (self.root / "FILE_MANIFEST.json").write_text(json.dumps(self.manifest))

    def test_valid_inventory(self):
        verify_inventory(self.root)

    def test_changed_file_fails(self):
        (self.root / "README.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_inventory(self.root)

    def test_unlisted_private_file_fails(self):
        (self.root / "private-input.jsonl").write_text("synthetic")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify_inventory(self.root)

    def test_path_traversal_fails(self):
        self.manifest["files"][0]["path"] = "../outside"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            verify_inventory(self.root)

    def test_duplicate_entry_fails(self):
        self.manifest["files"] *= 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_inventory(self.root)


if __name__ == "__main__":
    unittest.main()
