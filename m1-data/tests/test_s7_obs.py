import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.contract import ContractViolationError, validate_observation
from witness_data.obs.operators import load_sensor_configs, observe


class TestS7ObservationOperators(unittest.TestCase):
    def test_aggregation_conserves_area(self) -> None:
        # 20x24 fine grid at 50m -> footprint 200m (4x4 fine cells per coarse cell)
        fine = np.zeros((20, 24), dtype=bool)
        fine[2:9, 4:15] = True
        cell_m = 50.0
        fine_area_m2 = float(fine.sum()) * (cell_m ** 2)

        cfg = {
            "name": "ideal_area_test",
            "footprint_m": 200.0,
            "cadence_min": 15.0,
            "latency_min": 5.0,
            "cloud_fraction": 0.0,
            "noise_std": 0.0,
            "detection_threshold": 0.0,
            "min_quality": 0.0,
            "tag": "simulated",
        }
        obs = observe(fine, t_min=30.0, sensor_cfg=cfg, cell_m=cell_m, seed=101)
        validate_observation(obs)
        self.assertEqual(obs.mask.shape, (5, 6))
        self.assertTrue(np.all(obs.mask == 1))
        coarse_area_m2 = float(np.nansum(obs.values)) * (cfg["footprint_m"] ** 2)
        self.assertAlmostEqual(coarse_area_m2, fine_area_m2, places=3)

    def test_non_divisible_grid_still_conserves_area(self) -> None:
        fine = np.zeros((17, 19), dtype=bool)
        fine[1:14, 3:17] = True
        cell_m = 60.0
        fine_area_m2 = float(fine.sum()) * (cell_m ** 2)
        cfg = {
            "name": "nondiv_test",
            "footprint_m": 240.0,
            "cadence_min": 15.0,
            "latency_min": 0.0,
            "cloud_fraction": 0.0,
            "noise_std": 0.0,
            "detection_threshold": 0.0,
            "min_quality": 0.0,
            "tag": "simulated",
        }
        obs = observe(fine, t_min=0.0, sensor_cfg=cfg, cell_m=cell_m, seed=7)
        # Sum of exact cell_area_weights * value equals exact fine active area
        rows_f, cols_f = fine.shape
        factor = int(round(cfg["footprint_m"] / cell_m))
        total_area = 0.0
        for r_c in range(obs.values.shape[0]):
            r0, r1 = r_c * factor, min((r_c + 1) * factor, rows_f)
            for c_c in range(obs.values.shape[1]):
                c0, c1 = c_c * factor, min((c_c + 1) * factor, cols_f)
                coarse_cell_area = (r1 - r0) * (c1 - c0) * (cell_m ** 2)
                total_area += float(obs.values[r_c, c_c]) * coarse_cell_area
        self.assertAlmostEqual(total_area, fine_area_m2, delta=0.01)

    def test_masked_cells_never_become_no_fire(self) -> None:
        fine = np.zeros((16, 16), dtype=bool)
        fine[4:12, 4:12] = True
        cfg = {
            "name": "cloudy_test",
            "footprint_m": 200.0,
            "cadence_min": 15.0,
            "latency_min": 10.0,
            "cloud_fraction": 0.5,
            "noise_std": 0.02,
            "detection_threshold": 0.05,
            "min_quality": 0.5,
            "tag": "simulated",
        }
        obs = observe(fine, t_min=45.0, sensor_cfg=cfg, cell_m=50.0, seed=12)
        validate_observation(obs)
        masked = obs.mask == 0
        self.assertGreater(int(masked.sum()), 0)
        self.assertTrue(np.all(np.isnan(obs.values[masked])))

        # Tampering masked cell to 0.0 (fake no-fire!) MUST fail contract validation
        obs.values[np.argwhere(masked)[0][0], np.argwhere(masked)[0][1]] = 0.0
        with self.assertRaises(ContractViolationError):
            validate_observation(obs)

    def test_all_three_sensor_configs_and_determinism(self) -> None:
        sensors = load_sensor_configs()
        self.assertIn("geostationary", sensors)
        self.assertIn("viirs_like", sensors)
        self.assertIn("perimeter_product", sensors)

        fine = np.zeros((40, 40), dtype=bool)
        fine[10:25, 12:28] = True
        for key, scfg in sensors.items():
            o1 = observe(fine, t_min=120.0, sensor_cfg=scfg, cell_m=60.0, seed=555)
            o2 = observe(fine, t_min=120.0, sensor_cfg=scfg, cell_m=60.0, seed=555)
            np.testing.assert_array_equal(o1.mask, o2.mask)
            np.testing.assert_allclose(o1.values, o2.values, equal_nan=True)
            np.testing.assert_allclose(o1.quality, o2.quality)
            expected_t = (120.0 // float(scfg["cadence_min"])) * float(scfg["cadence_min"])
            self.assertEqual(o1.t_min_acquired, expected_t)
            self.assertEqual(o1.latency_min, float(scfg["latency_min"]))
            with tempfile.TemporaryDirectory() as td:
                p = o1.save_json(Path(td) / f"{key}.json")
                payload = json.loads(p.read_text(encoding="utf-8"))
                self.assertEqual(payload["sensor"], scfg["name"])
                self.assertEqual(payload["shape"], list(o1.mask.shape))


if __name__ == "__main__":
    unittest.main()
