import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .scan_weights import cached_snapshot
else:
    from scan_weights import cached_snapshot


class CacheTest(unittest.TestCase):
    def test_moved_ref_and_partial_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, HF_HUB_CACHE=tmp):
            root = Path(tmp) / "models--demo--scan"
            (root / "refs").mkdir(parents=True)
            (root / "refs" / "main").write_text("new", encoding="ascii")
            old = root / "snapshots" / "old"
            new = root / "snapshots" / "new"
            for path in (old, new):
                path.mkdir(parents=True)
                (path / "config.json").write_bytes(b"{}")
            lookup = lambda: cached_snapshot("demo/scan", "model.pt", "config.json")
            self.assertIsNone(lookup())
            (old / "model.pt").write_bytes(b"old")
            self.assertEqual(lookup(), old)
            (new / "model.pt").touch()
            self.assertEqual(lookup(), old)
            (new / "model.pt").write_bytes(b"new")
            self.assertEqual(lookup(), new)
            self.assertIsNone(cached_snapshot("demo/other", "model.pt"))


if __name__ == "__main__":
    unittest.main()
