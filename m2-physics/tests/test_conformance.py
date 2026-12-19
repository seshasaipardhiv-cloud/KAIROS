from pathlib import Path
import hashlib
import json
import sys
import unittest
import zipfile


CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "CONTRACT_v0.1.md"
MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from npz import read_npz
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

    def test_fixture_traces_match_contract_shapes_and_hash(self) -> None:
        traces = sorted((MODULE_ROOT / "fixtures").glob("*/Trace.npz"))
        self.assertEqual(len(traces), 3)
        for path in traces:
            with self.subTest(path=path):
                arrays = read_npz(path)
                state_t = arrays["state_t"]
                arrival = arrays["arrival_min"]
                units = arrays["units"]
                self.assertEqual(state_t.dtype, "|i1")
                self.assertEqual(arrival.dtype, "<f4")
                self.assertEqual(units.dtype, "<f4")
                self.assertEqual(state_t.shape[1:], arrival.shape)
                self.assertEqual(units.shape, (state_t.shape[0], units.shape[1], 5))
                with zipfile.ZipFile(path) as archive:
                    metadata = json.loads(archive.read("meta.json"))
                expected_hash = hashlib.sha256(state_t.data + arrival.data).hexdigest()
                self.assertEqual(metadata["run_hash"], expected_hash)
                self.assertIsInstance(metadata["seed"], int)
                self.assertTrue(metadata["config_hash"])
                self.assertTrue(
                    (path.parent / "landscape_meta.json").is_file()
                )


if __name__ == "__main__":
    unittest.main()
