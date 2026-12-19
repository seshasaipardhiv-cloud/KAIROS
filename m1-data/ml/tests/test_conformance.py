from __future__ import annotations

import unittest
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ML_ROOT.parents[1] / "contracts" / "CONTRACT_v0.1.md"


class TestMLConformance(unittest.TestCase):
    def test_contract_and_governance_files_present(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing {CONTRACT_PATH}")
        for name in ("KILL_CRITERIA.md", "PRIOR_ART.md", "INTERFACE.md", "QUESTIONS.md"):
            self.assertTrue((ML_ROOT / name).is_file(), f"Missing {name}")
        prior = (ML_ROOT / "PRIOR_ART.md").read_text(encoding="utf-8")
        self.assertIn("not found in reviewed sources", prior)
        self.assertIn("https://arxiv.org/abs/", prior)


if __name__ == "__main__":
    unittest.main()
