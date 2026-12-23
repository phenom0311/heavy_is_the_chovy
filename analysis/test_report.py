import unittest
from analysis.report_app import instrument, WEB


class Tests(unittest.TestCase):
    def test_hooks(self):
        source = (WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn("finishReport(data.summary)", instrument(source))
        with self.assertRaises(RuntimeError):
            instrument(source.replace("indexVideo(data);", ""))
