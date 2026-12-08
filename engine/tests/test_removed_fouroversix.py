"""The removed adaptive mode must never be accepted by the launch wrapper."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class RemovedFourOverSix(unittest.TestCase):
    def test_removed_option_is_rejected_before_launch(self):
        for option in ("--fouroversix", "--fouroversix=1"):
            with self.subTest(option=option):
                run = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "engine/tools/run_cuda.py"), option],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("--fouroversix has been removed", run.stderr)


if __name__ == "__main__":
    unittest.main()
