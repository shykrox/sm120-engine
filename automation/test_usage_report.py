#!/usr/bin/env python3
"""Unit tests for automation/usage_report.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usage_report as ur


class UsageReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "workspace"
        (self.root / "weights").mkdir(parents=True)
        (self.root / "logs").mkdir()
        (self.root / "weights" / "a.bin").write_bytes(b"x" * 100)
        (self.root / "logs" / "b.txt").write_bytes(b"y" * 25)
        (self.root / "top.txt").write_bytes(b"z" * 10)
        (self.root / "link.bin").symlink_to(self.root / "weights" / "a.bin")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_deterministic_report_ignores_symlink_target_size(self) -> None:
        report = ur.generate_usage_report([self.root], top_n=5)
        self.assertEqual(report["total_bytes"], 135)
        self.assertEqual(report["total_files"], 3)
        entry = report["roots"][0]
        self.assertEqual(entry["symlink_count"], 1)
        self.assertEqual(entry["top_entries"][0]["name"], "weights")
        self.assertEqual(entry["top_entries"][0]["bytes"], 100)
        self.assertEqual(entry["top_files"][0]["path"], "weights/a.bin")

        text = ur.format_text_report(report)
        self.assertIn("Total across 1 root(s): 135 B", text)

    def test_cli_json_and_fail_closed_existing_out(self) -> None:
        out_file = self.base / "report.json"
        rc = ur.main(["--root", str(self.root), "--json", "--out", str(out_file)])
        self.assertEqual(rc, 0)
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["total_bytes"], 135)

        rc_dup = ur.main(["--root", str(self.root), "--json", "--out", str(out_file)])
        self.assertEqual(rc_dup, 1)

    def test_fail_closed_invalid_roots(self) -> None:
        with self.assertRaises(ur.UsageReportError):
            ur.generate_usage_report([Path("relative/path")])
        with self.assertRaises(ur.UsageReportError):
            ur.generate_usage_report([self.root, self.root])
        sym = self.base / "sym_root"
        sym.symlink_to(self.root)
        with self.assertRaises(ur.UsageReportError):
            ur.generate_usage_report([sym])


if __name__ == "__main__":
    unittest.main()
