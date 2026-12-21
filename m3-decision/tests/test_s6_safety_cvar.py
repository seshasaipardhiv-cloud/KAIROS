import unittest

import numpy as np

from witness_m3.safety import (
    SAFETY_DISCLAIMER,
    allowed_tactics_for_intensity,
    byram_regime,
    check_margin_of_safety,
    compute_cvar,
    is_tactic_allowed,
    load_safety_config,
    score_candidate_line_cvar,
)


class TestS6SafetyAndCVaR(unittest.TestCase):
    def setUp(self) -> None:
        self.safety = load_safety_config()

    def test_cvar_exact_tail_average(self) -> None:
        # 10 losses [0, 10, ..., 90]; CVaR at 0.80 averages top 20% = [80, 90] -> 85.0
        losses = [float(10 * i) for i in range(10)]
        self.assertAlmostEqual(compute_cvar(losses, 0.80), 85.0, places=6)
        self.assertAlmostEqual(compute_cvar(losses, 0.90), 90.0, places=6)
        self.assertGreaterEqual(compute_cvar(losses, 0.90), float(np.mean(losses)))

    def test_byram_gate_thresholds_and_tactics(self) -> None:
        # [VERIFY] ~346 and ~1730 kW/m
        self.assertEqual(byram_regime(200.0, self.safety), "low")
        self.assertEqual(byram_regime(346.0, self.safety), "moderate")
        self.assertEqual(byram_regime(1200.0, self.safety), "moderate")
        self.assertEqual(byram_regime(1730.0, self.safety), "extreme")
        self.assertTrue(is_tactic_allowed("DIRECT_ATTACK", 200.0, self.safety))
        self.assertFalse(is_tactic_allowed("DIRECT_ATTACK", 500.0, self.safety))
        self.assertIn("WITHDRAW", allowed_tactics_for_intensity(2000.0, self.safety))
        self.assertNotIn("SUPPRESS", allowed_tactics_for_intensity(2000.0, self.safety))

    def test_margin_of_safety(self) -> None:
        ok, slack = check_margin_of_safety(80.0, 100.0, self.safety, override_fraction=0.15)
        self.assertTrue(ok)
        self.assertAlmostEqual(slack, 5.0, places=6)
        ok2, slack2 = check_margin_of_safety(90.0, 100.0, self.safety, override_fraction=0.15)
        self.assertFalse(ok2)
        self.assertAlmostEqual(slack2, -5.0, places=6)

    def test_score_candidate_line_cvar_toggle(self) -> None:
        arr_safe = np.full((6, 6), np.inf, dtype=np.float32)
        arr_bad = np.full((6, 6), 50.0, dtype=np.float32)
        ensemble = [arr_safe] * 9 + [arr_bad]
        assets = [{"id": "a1", "cell": [5, 5], "value": 100.0}]
        on = score_candidate_line_cvar(
            candidate_cells=[(2, 2)],
            total_time_s=100.0,
            ensemble_arrivals=ensemble,
            assets=assets,
            dt_s=60.0,
            safety=self.safety,
            use_cvar=True,
        )
        off = score_candidate_line_cvar(
            candidate_cells=[(2, 2)],
            total_time_s=100.0,
            ensemble_arrivals=ensemble,
            assets=assets,
            dt_s=60.0,
            safety=self.safety,
            use_cvar=False,
        )
        self.assertGreater(on["score"], off["score"])
        self.assertAlmostEqual(on["breach_prob"], 0.1, places=6)
        self.assertEqual(on["disclaimer"], SAFETY_DISCLAIMER)


if __name__ == "__main__":
    unittest.main()
