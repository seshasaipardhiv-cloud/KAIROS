from pathlib import Path
import sys
import unittest


CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "CONTRACT_v0.1.md"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from rng import noise


class TestContractConformance(unittest.TestCase):
    def test_contract_exists(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing contract: {CONTRACT_PATH}")
        content = CONTRACT_PATH.read_text(encoding="utf-8")
        self.assertIn("KAIROS Contract v0.1", content)
        self.assertIn("m2-physics", content)

    def test_rng_result_matches_contract_uint64_shape(self) -> None:
        result = noise(0, 0, 0, 0)
        self.assertIsInstance(result, int)
        self.assertGreaterEqual(result, 0)
        self.assertLess(result, 1 << 64)


if __name__ == "__main__":
    unittest.main()
