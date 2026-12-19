from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = M4_ROOT.parent / "contracts" / "CONTRACT_v0.1.md"
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from fixtures.generate_fixtures import generate_fixtures


class TestContractConformance(unittest.TestCase):
    def test_contract_exists(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing contract: {CONTRACT_PATH}")
        content = CONTRACT_PATH.read_text(encoding="utf-8")
        self.assertIn("KAIROS Contract v0.1", content)
        self.assertIn("m4-platform", content)

    def test_all_generated_fixtures_pass_witness_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            files = generate_fixtures(Path(tmpdir), rows=10, cols=14, cell_m=40.0, dt_min=4.0)
            self.assertGreaterEqual(len(files), 10)
            proc = subprocess.run(
                [sys.executable, str(M4_ROOT / "tools" / "witness_validate.py"), *[str(p) for p in files]],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"witness-validate failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
