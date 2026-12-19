from pathlib import Path
import unittest


CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "CONTRACT_v0.1.md"


class TestContractConformance(unittest.TestCase):
    def test_contract_exists(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing contract: {CONTRACT_PATH}")
        content = CONTRACT_PATH.read_text(encoding="utf-8")
        self.assertIn("KAIROS Contract v0.1", content)
        self.assertIn("m4-platform", content)


if __name__ == "__main__":
    unittest.main()
