import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.events.loaders import (
    load_event_dataset,
    make_synthetic_event_standins,
)
from witness_data.events.scoring import (
    score_event_track_a,
    split_events_disjoint,
    split_events_forward_in_time,
)


class TestS8EventsScoring(unittest.TestCase):
    def test_all_four_loaders_and_simulated_tags(self) -> None:
        events = make_synthetic_event_standins(seed=42, fine_shape=(24, 24), cell_m=60.0)
        datasets = {ev.dataset for ev in events}
        self.assertEqual(datasets, {"pyrostack", "gofer", "global_fire_atlas", "viirs"})
        for ev in events:
            self.assertTrue(ev.event_id)
            self.assertTrue(ev.license)
            self.assertGreater(ev.native_res_m, 0.0)
            self.assertEqual(ev.tag, "simulated")
            self.assertFalse(ev.is_upsampled)
            # Load via dataset dispatch helper from serialized dict
            reloaded = load_event_dataset(ev.dataset, ev.to_dict())
            self.assertEqual(reloaded.event_id, ev.event_id)
            self.assertEqual(reloaded.tag, "simulated")

    def test_anti_upsampling_assertion_rejects_upsampled_labels(self) -> None:
        events = make_synthetic_event_standins(seed=7, fine_shape=(24, 24), cell_m=60.0)
        ev = events[0]
        pred = np.zeros((24, 24), dtype=np.float32)

        # Case 1: explicit is_upsampled flag
        ev_bad1 = ev.with_overrides(is_upsampled=True)
        with self.assertRaises(ValueError):
            score_event_track_a(pred, ev_bad1, fine_cell_m=60.0)

        # Case 2: label_res_m finer than native_res_m
        ev_bad2 = ev.with_overrides(label_res_m=ev.native_res_m * 0.5)
        with self.assertRaises(ValueError):
            score_event_track_a(pred, ev_bad2, fine_cell_m=60.0)

    def test_track_a_metrics_and_masked_exclusion(self) -> None:
        events = make_synthetic_event_standins(seed=101, fine_shape=(24, 24), cell_m=60.0)
        ev = next(e for e in events if e.dataset == "pyrostack")
        # Perfect prediction matches underlying active fire truth
        perfect = ev.truth_fine_mask.astype(np.float32)
        sc = score_event_track_a(perfect, ev, fine_cell_m=60.0, threshold=0.2, seed=101)
        for k in ("pr_auc", "iou", "dice", "brier", "ece", "calibration_bins", "n_observed_cells", "n_masked_excluded", "tag"):
            self.assertIn(k, sc)
        self.assertGreater(sc["iou"], 0.85)
        self.assertGreater(sc["dice"], 0.90)
        self.assertGreater(sc["pr_auc"], 0.90)
        self.assertLess(sc["brier"], 0.05)
        self.assertEqual(sc["tag"], "simulated")

        # Anti-prediction (inverted) scores much worse than perfect
        inv = (1.0 - perfect).astype(np.float32)
        sc_bad = score_event_track_a(inv, ev, fine_cell_m=60.0, threshold=0.2, seed=101)
        self.assertLess(sc_bad["iou"], sc["iou"])
        self.assertGreater(sc_bad["brier"], sc["brier"])

    def test_event_disjoint_and_forward_in_time_splits(self) -> None:
        events = make_synthetic_event_standins(seed=9, fine_shape=(16, 16), cell_m=60.0)
        train_d, test_d = split_events_disjoint(events, test_fraction=0.5, seed=9)
        train_ids = {e.event_id for e in train_d}
        test_ids = {e.event_id for e in test_d}
        self.assertGreater(len(train_ids), 0)
        self.assertGreater(len(test_ids), 0)
        self.assertEqual(train_ids & test_ids, set())

        train_t, test_t = split_events_forward_in_time(events, test_fraction=0.5)
        self.assertGreater(len(train_t), 0)
        self.assertGreater(len(test_t), 0)
        self.assertLessEqual(max(e.t_min for e in train_t), min(e.t_min for e in test_t))


if __name__ == "__main__":
    unittest.main()
