import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from physics import directional_spread_m_min, head_spread


class TestFirePhysics(unittest.TestCase):
    def test_moisture_reduces_spread_and_extinction_stops_it(self) -> None:
        dry, _ = head_spread(1, 0.4, 0.05, 0.0, 0.0, 0.0, 0.0)
        damp, _ = head_spread(1, 0.4, 0.15, 0.0, 0.0, 0.0, 0.0)
        extinct, _ = head_spread(1, 0.4, 0.30, 0.0, 0.0, 0.0, 0.0)
        self.assertGreater(dry, damp)
        self.assertGreater(damp, 0.0)
        self.assertEqual(extinct, 0.0)

    def test_zero_forcing_is_circular(self) -> None:
        east = directional_spread_m_min(
            1, 0.4, 0.05, 0.0, 0.0, 0.0, 0.0, 90.0, 2.0
        )
        north = directional_spread_m_min(
            1, 0.4, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0
        )
        self.assertTrue(math.isclose(east, north, rel_tol=1e-14))

    def test_wind_and_slope_set_the_head_direction(self) -> None:
        wind_head, wind_bearing = head_spread(1, 0.4, 0.05, 4.0, 180.0, 0.0, 0.0)
        wind_back = directional_spread_m_min(
            1, 0.4, 0.05, 4.0, 180.0, 0.0, 0.0, 0.0, 2.0
        )
        self.assertEqual(wind_bearing, 180.0)
        self.assertGreater(wind_head, wind_back)

        uphill, uphill_bearing = head_spread(
            1, 0.4, 0.05, 0.0, 0.0, math.radians(30.0), 0.0
        )
        downhill = directional_spread_m_min(
            1, 0.4, 0.05, 0.0, 0.0, math.radians(30.0), 0.0, 0.0, 2.0
        )
        self.assertEqual(uphill_bearing, 180.0)
        self.assertGreater(uphill, downhill)

    def test_invalid_fuel_and_nonfinite_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            head_spread(99, 0.4, 0.05, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            head_spread(1, math.nan, 0.05, 0.0, 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
