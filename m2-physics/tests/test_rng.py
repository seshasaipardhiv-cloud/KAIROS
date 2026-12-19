import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from rng import lognormal, noise, normal, uniform


ROOT = Path(__file__).resolve().parents[1]


class TestCounterRng(unittest.TestCase):
    def test_static_vectors(self) -> None:
        vectors = json.loads((ROOT / "spec/rng_vectors.json").read_text())
        self.assertGreaterEqual(len(vectors), 1000)
        seeds = {row["seed"] for row in vectors}
        self.assertIn(0, seeds)
        self.assertIn((1 << 64) - 1, seeds)

        for row in vectors:
            args = (row["seed"], row["cell_id"], row["step"])
            actual = noise(*args, row["stream_id"])
            self.assertEqual(actual, row["uint64"])
            self.assertEqual(uniform(*args, row["stream_id"]).hex(), row["uniform_hex"])
            z = normal(*args, row["normal_streams"][0], row["normal_streams"][1])
            self.assertTrue(math.isclose(z, row["normal"], rel_tol=1e-14, abs_tol=1e-14))
            log_value = lognormal(
                row["lognormal_mu"],
                row["lognormal_sigma"],
                *args,
                row["normal_streams"][0],
                row["normal_streams"][1],
            )
            self.assertTrue(
                math.isclose(
                    log_value,
                    row["lognormal"],
                    rel_tol=1e-14,
                    abs_tol=1e-14,
                )
            )

    def test_counter_results_do_not_depend_on_request_order(self) -> None:
        tuples = [
            (0, 0, 0, 0),
            ((1 << 64) - 1, 17, 91, 4),
            (19, (1 << 64) - 1, 7, 2),
            (42, 33, (1 << 64) - 1, 8),
        ]
        forward = {item: noise(*item) for item in tuples}
        reverse = {item: noise(*item) for item in reversed(tuples)}
        self.assertEqual(forward, reverse)

    def test_uniform_is_open_interval(self) -> None:
        for value in (0, (1 << 64) - 1):
            u = uniform(value, value, value, value)
            self.assertGreater(u, 0.0)
            self.assertLess(u, 1.0)

    def test_lognormal_rejects_invalid_parameters(self) -> None:
        for mu, sigma in ((math.nan, 1.0), (0.0, math.inf), (0.0, -0.1)):
            with self.subTest(mu=mu, sigma=sigma):
                with self.assertRaises(ValueError):
                    lognormal(mu, sigma, 0, 0, 0, 1, 2)


if __name__ == "__main__":
    unittest.main()
