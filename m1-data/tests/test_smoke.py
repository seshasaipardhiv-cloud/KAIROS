import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.config import load_pipeline_config
from witness_data.synthetic import make_synthetic


class TestSmoke(unittest.TestCase):
    def test_default_config_loads_and_generates(self) -> None:
        cfg = load_pipeline_config(ROOT / "configs" / "default_grid.yaml")
        with tempfile.TemporaryDirectory() as td:
            res = make_synthetic(
                seed=cfg.seed,
                rows=cfg.grid.rows,
                cols=cfg.grid.cols,
                cell_m=cfg.grid.cell_m,
                dt_min=cfg.grid.dt_min,
                duration_steps=min(cfg.weather.duration_steps, 16),
                crs=cfg.grid.crs,
                out_dir=td,
            )
            self.assertTrue(res["landscape_path"].is_file())
            self.assertTrue(res["weather_path"].is_file())
            self.assertTrue(res["scenario_path"].is_file())


if __name__ == "__main__":
    unittest.main()
