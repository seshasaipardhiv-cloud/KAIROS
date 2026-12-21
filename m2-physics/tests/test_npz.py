import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from npz import NpyArray, read_npz, write_npz


class TestNpzCodec(unittest.TestCase):
    def test_round_trip_little_endian_contract_arrays(self) -> None:
        arrays = {
            "elevation_m": NpyArray.from_values("<f4", (2, 2), [1, 2, 3, 4]),
            "fuel_id": NpyArray.from_values("<i2", (2, 2), [1, 2, 3, 4]),
            "valid_mask": NpyArray.from_values("|u1", (2, 2), [1, 1, 0, 1]),
            "t_min": NpyArray.from_values("<f8", (2,), [0, 10]),
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fixture.npz"
            write_npz(path, arrays)
            decoded = read_npz(path)

        self.assertEqual(set(decoded), set(arrays))
        for key, expected in arrays.items():
            with self.subTest(key=key):
                self.assertEqual(decoded[key].dtype, expected.dtype)
                self.assertEqual(decoded[key].shape, expected.shape)
                self.assertEqual(decoded[key].values(), expected.values())

    def test_archive_bytes_are_deterministic(self) -> None:
        arrays = {"x": NpyArray.from_values("<f4", (2,), [1.0, 2.0])}
        with tempfile.TemporaryDirectory() as temp_dir:
            first = Path(temp_dir) / "first.npz"
            second = Path(temp_dir) / "second.npz"
            write_npz(first, arrays)
            write_npz(second, arrays)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_rejects_non_little_endian_and_unsupported_dtype(self) -> None:
        with self.assertRaises(ValueError):
            NpyArray.from_values(">f4", (1,), [1.0])
        with self.assertRaises(ValueError):
            NpyArray.from_values("|b1", (1,), [True])


if __name__ == "__main__":
    unittest.main()
