import json
import unittest
from pathlib import Path

from witness_m3.tuning import EVAL_SEEDS, PARAM_SPACE, TUNING_SEEDS, assert_seeds_disjoint

M3_ROOT = Path(__file__).resolve().parents[1]


class TestS9TuningDisjointSeeds(unittest.TestCase):
    def test_param_space_has_6_to_8_params(self) -> None:
        self.assertGreaterEqual(len(PARAM_SPACE), 6)
        self.assertLessEqual(len(PARAM_SPACE), 8)

    def test_seed_disjointness_guard_rejects_overlap(self) -> None:
        assert_seeds_disjoint(TUNING_SEEDS, EVAL_SEEDS)
        with self.assertRaises(ValueError):
            assert_seeds_disjoint([1, 2, 3], [3, 4, 5])

    def test_eval_seeds_never_appear_in_tuning_log(self) -> None:
        log_path = M3_ROOT / "results" / "tuning_log.json"
        if not log_path.is_file():
            self.skipTest(f"tuning_log.json not generated yet: {log_path}")
        log = json.loads(log_path.read_text(encoding="utf-8"))
        reserved_eval = set(log["eval_seeds_reserved"])
        tuning_seeds = set(log["tuning_seeds"])
        self.assertEqual(
            tuning_seeds.intersection(reserved_eval),
            set(),
            "Seed leakage: evaluation seeds found in top-level tuning_seeds!",
        )
        for entry in log["history"]:
            used = set(entry["seeds_used"])
            self.assertEqual(
                used.intersection(reserved_eval),
                set(),
                f"Seed leakage in tuning eval_idx={entry['eval_idx']}!",
            )


if __name__ == "__main__":
    unittest.main()
