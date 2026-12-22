"""Regression tests covering all strict edge-case audit fixes (#1-#23)."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.adversarial import build_stress_suite, generate_adversarial_scenarios, scenario_param_vector
from witness_ml.alphafire import build_alphafire_from_cfg, cvar_from_quantiles
from witness_ml.config import load_tier_config
from witness_ml.contract import validate_actions, validate_arrival_fields, validate_metrics, validate_scenario
from witness_ml.mappo import build_mappo_from_cfg, train_mappo
from witness_ml.representation import TOKEN_DIM, SetTransformerEncoder, build_tokens
from witness_ml.repro import estimate_model_flops, save_checkpoint, set_deterministic
from witness_ml.safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario
from witness_ml.world_model import LatentWorldModel, cem_latent_mpc_actions, collect_world_model_transitions


class TestAuditRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_tier_config("T0")

    def test_configs_expose_all_externalized_keys(self) -> None:
        for tier in ("T0", "T1"):
            cfg = load_tier_config(tier)
            self.assertIn("stress_count", cfg["splits"])
            self.assertIn("max_front_tokens", cfg["scenario"])
            self.assertIn("j_scale", cfg["scenario"])
            self.assertIn("max_move_cells_per_step", cfg["scenario"])
            self.assertIn("n_select", cfg["adversarial"])
            self.assertIn("eval_steps", cfg["eval"])

    def test_mappo_one_sample_and_zero_unit_scenarios(self) -> None:
        set_deterministic(11)
        cfg1 = copy.deepcopy(self.cfg)
        cfg1["mappo"]["updates"] = 1
        cfg1["mappo"]["episodes_per_update"] = 1
        cfg1["scenario"]["min_units"] = 1
        cfg1["scenario"]["max_units"] = 1
        l, w, sc = make_stub_scenario(1000, cfg1, overrides={"n_units": 1})
        arr = generate_stub_arrival_fields(sc, l, w)
        mp = build_mappo_from_cfg(cfg1)
        res = train_mappo(mp, [(l, w, sc, arr)], cfg1, torch.device("cpu"), seed=1, max_steps=1)
        self.assertTrue(all(np.isfinite(x) for x in res["update_losses"]))

        sc_empty = copy.deepcopy(sc)
        sc_empty["units"] = []
        res0 = train_mappo(mp, [(l, w, sc_empty, arr)], cfg1, torch.device("cpu"), seed=1, max_steps=2)
        self.assertEqual(res0["update_losses"], [0.0])

    def test_stub_1x1_grid_and_horizon_and_no_teleport(self) -> None:
        one_cfg = copy.deepcopy(self.cfg)
        one_cfg["grid"] = {"rows": 1, "cols": 1, "cell_m": 40.0, "dt_min": 5.0}
        one_cfg["scenario"]["horizon_steps"] = 3
        l1, w1, sc1 = make_stub_scenario(1000, one_cfg)
        self.assertEqual(validate_scenario(sc1), [])
        eng1 = StubWildfireEngine(l1, w1, sc1, one_cfg)
        st1 = eng1.init_state()
        self.assertEqual(int((st1.state == 1).sum()), 1)

        l, w, sc = make_stub_scenario(1000, self.cfg)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st_past = eng.init_state()
        st_past.tick = eng.horizon
        with self.assertRaises(ValueError):
            eng.step(st_past, [])

        # Teleportation prevented: unit at (0,0) targeting (15,19) is clamped and does not build line remotely
        st_tp = eng.init_state()
        st_tp.units[0].row, st_tp.units[0].col = 0, 0
        st_tp.state[15, 19] = 0
        l["water_mask"][15, 19] = 0
        l["road_mask"][15, 19] = 0
        st_after, evs = eng.step(st_tp, [{"unit_id": 0, "kind": "build_line", "cells": [[15, 19]], "amount": 0.0}])
        moved_d = float(np.hypot(st_after.units[0].row - 0, st_after.units[0].col - 0))
        self.assertLessEqual(moved_d, eng.max_move_cells_per_step + 1e-6)
        self.assertEqual(st_after.line_cells, 0)
        self.assertTrue(any(ev["kind"] == "move_clamped" for ev in evs))

    def test_contract_and_safety_strict_validation(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st = eng.init_state()
        bad_acts = [
            {"unit_id": 0, "kind": "build_line", "cells": [], "amount": 0.0},
            {"unit_id": 0, "kind": "drop", "cells": [], "amount": 1.0},
            {"unit_id": 0, "kind": "direct_attack", "cells": [], "amount": 1.0},
            {"unit_id": 0, "kind": "drop", "cells": [[st.units[0].row, st.units[0].col]], "amount": 0.0},
            {"unit_id": "0", "kind": "hold", "cells": [], "amount": 0.0},
            {"unit_id": 0, "kind": "move", "cells": [[0.5, 0]], "amount": 0.0},
            {"unit_id": 0, "kind": "drop", "cells": [[st.units[0].row, st.units[0].col]], "amount": True},
            {"unit_id": 99, "kind": "hold", "cells": [], "amount": 0.0},
        ]
        for act in bad_acts:
            safe, viol = enforce_safety_gates(eng, st, [act])
            self.assertEqual(viol, 1, f"Expected violation for {act}")
            self.assertEqual(safe[0]["kind"], "hold")

        # Water threshold alignment: drop requires 1.0 water
        st_low = st.copy()
        st_low.units[0].water = 0.7
        ur, uc = st_low.units[0].row, st_low.units[0].col
        if eng.landscape["water_mask"][ur, uc] == 0 and eng.landscape["road_mask"][ur, uc] == 0:
            _, viol_drop = enforce_safety_gates(eng, st_low, [{"unit_id": 0, "kind": "drop", "cells": [[ur, uc]], "amount": 0.5}])
            self.assertEqual(viol_drop, 1)

        # Metrics rejects negative values, bool line_cells, NaN J
        self.assertTrue(validate_metrics({
            "burned_ha": -1.0,
            "t_contain_min": -1.0,
            "water_units": -2.0,
            "line_cells": True,
            "travel_km": -3.0,
            "assets_lost": -4.0,
            "J": float("nan"),
            "run_hash": "abc",
        }))

        # ArrivalFields rejects inverted quantiles
        bad_arr = {
            "p20_min": np.full((16, 20), 100.0, dtype=np.float32),
            "p50_min": np.full((16, 20), 50.0, dtype=np.float32),
            "p80_min": np.full((16, 20), 10.0, dtype=np.float32),
            "burn_prob": np.full((16, 20), 0.5, dtype=np.float32),
        }
        self.assertTrue(validate_arrival_fields(bad_arr, (16, 20)))

    def test_representation_strict_bounds_and_strong_mask(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        arr = generate_stub_arrival_fields(sc, l, w)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st = eng.init_state()
        cands = build_candidate_segments(eng, st, arr, self.cfg["scenario"]["max_candidates"])
        with self.assertRaises(ValueError):
            build_tokens(eng, st, arr, cands, active_unit_idx=99)
        sc_many = copy.deepcopy(sc)
        sc_many["units"] = [{"type": "crew", "count": 1, "start_rc": [0, i]} for i in range(6)]
        eng_many = StubWildfireEngine(l, w, sc_many, self.cfg)
        st_many = eng_many.init_state()
        with self.assertRaises(ValueError):
            build_tokens(eng_many, st_many, arr, cands, active_unit_idx=0)

        set_deterministic(3)
        enc = SetTransformerEncoder(in_dim=TOKEN_DIM, d_model=32, n_heads=4, n_layers=1).eval()
        big_tok = torch.zeros(1, 4, TOKEN_DIM)
        big_tok[0, 0, :] = 0.5
        big_tok[0, 1, :] = 1.0e6
        with torch.no_grad():
            _, p_clean = enc(torch.tensor([[[0.5] * TOKEN_DIM]]), torch.tensor([[1.0]]))
            _, p_big = enc(big_tok, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
            h_zero, p_zero = enc(torch.zeros(1, 4, TOKEN_DIM), torch.zeros(1, 4))
        torch.testing.assert_close(p_clean, p_big, rtol=1e-4, atol=1e-4)
        self.assertTrue(torch.isfinite(h_zero).all() and torch.isfinite(p_zero).all())

    def test_alphafire_monotonic_quantiles_and_cvar_validation(self) -> None:
        set_deterministic(9)
        net = build_alphafire_from_cfg(self.cfg).eval()
        n_tok = int(self.cfg["scenario"]["max_front_tokens"]) + int(self.cfg["scenario"]["max_units"]) + int(self.cfg["scenario"]["max_candidates"])
        with torch.no_grad():
            _, q = net(torch.randn(5, n_tok, TOKEN_DIM), torch.ones(5, n_tok), torch.ones(5, int(self.cfg["scenario"]["max_candidates"])))
        q_np = q.numpy()
        self.assertTrue(np.all(np.diff(q_np, axis=1) >= -1e-6))

        for bad_alpha in (0.0, -0.5, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                cvar_from_quantiles(np.array([1.0, 2.0]), alpha=bad_alpha)
        with self.assertRaises(ValueError):
            cvar_from_quantiles(np.array([]), alpha=0.25)

    def test_adversarial_validation_and_richer_param_vector(self) -> None:
        with self.assertRaises(ValueError):
            generate_adversarial_scenarios(self.cfg, lambda e, a: 1.0, lambda e, a: 1.0, n_candidates=0, n_select=2)
        with self.assertRaises(ValueError):
            generate_adversarial_scenarios(self.cfg, lambda e, a: 1.0, lambda e, a: 1.0, n_candidates=4, n_select=0)

        l1, w1, sc1 = make_stub_scenario(1000, self.cfg, overrides={"wind_shift_step": 4, "wind_to_deg_before": 0.0, "wind_to_deg_after": 180.0})
        l2, w2, sc2 = make_stub_scenario(1000, self.cfg, overrides={"wind_shift_step": 12, "wind_to_deg_before": 0.0, "wind_to_deg_after": 180.0})
        v1 = scenario_param_vector(sc1, w1, l1)
        v2 = scenario_param_vector(sc2, w2, l2)
        self.assertGreater(float(np.linalg.norm(v1 - v2)), 0.1)

    def test_flops_includes_attention_and_checkpoint_has_cuda_key(self) -> None:
        net = build_alphafire_from_cfg(self.cfg)
        n_tok = int(self.cfg["scenario"]["max_front_tokens"]) + int(self.cfg["scenario"]["max_units"]) + int(self.cfg["scenario"]["max_candidates"])
        inp = (torch.randn(1, n_tok, TOKEN_DIM), torch.ones(1, n_tok), torch.ones(1, int(self.cfg["scenario"]["max_candidates"])))
        lin_only = 0
        handles = []
        for m in net.modules():
            if isinstance(m, nn.Linear):
                def _hk(mod, _i, out):
                    nonlocal lin_only
                    lin_only += 2 * out.numel() * int(mod.in_features)
                handles.append(m.register_forward_hook(_hk))
        with torch.no_grad():
            net(*inp)
        for h in handles:
            h.remove()
        total = estimate_model_flops(net, inp)
        self.assertGreater(total, lin_only)

        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as td:
            ck = save_checkpoint(Path(td) / "ck.pt", net, opt, epoch=1, metrics={}, seed=1, cfg_hash="h")
            payload = torch.load(ck, map_location="cpu", weights_only=False)
            self.assertIn("cuda_rng_state", payload)

    def test_world_model_sequence_cem_and_far_unit_move_waypoint(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        arr = generate_stub_arrival_fields(sc, l, w)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st = eng.init_state()
        # Force unit far from ignition to verify move waypoint is offered and feasible
        b_rc = np.argwhere(st.state == 1)
        if b_rc.size > 0:
            far_r = 0 if b_rc[0, 0] > eng.rows // 2 else eng.rows - 1
            far_c = 0 if b_rc[0, 1] > eng.cols // 2 else eng.cols - 1
            st.units[0].row, st.units[0].col = far_r, far_c
            cands = build_candidate_segments(eng, st, arr, self.cfg["scenario"]["max_candidates"])
            feas = action_feasibility_mask(eng, st, 0, cands)
            move_ok = any(c["kind"] == "move" and feas[i] for i, c in enumerate(cands))
            if float(np.hypot(b_rc[0, 0] - far_r, b_rc[0, 1] - far_c)) > eng.max_move_cells_per_step:
                self.assertTrue(move_ok)

        wm = LatentWorldModel(latent_dim=self.cfg["model"]["latent_dim"], hidden_dim=self.cfg["model"]["hidden_dim"])
        acts, viol, _fb = cem_latent_mpc_actions(wm, eng, st, arr, self.cfg, torch.device("cpu"), seed=5)
        self.assertEqual(viol, 0)
        self.assertEqual(len(acts), len(st.units))

    def test_stress_multi_ignition_all_on_burnable_cells(self) -> None:
        suite = build_stress_suite(self.cfg)
        land, _wea, scen, _arr = suite["stress_multi_ignition"]
        self.assertEqual(len(scen["ignitions"]), 3)
        for ig in scen["ignitions"]:
            r, c = ig["row"], ig["col"]
            self.assertEqual(int(land["road_mask"][r, c]), 0)
            self.assertEqual(int(land["water_mask"][r, c]), 0)
            self.assertEqual(int(land["valid_mask"][r, c]), 1)

    def test_burned_ha_monotonic_trace_and_no_false_contain(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st = eng.init_state()
        b_rc = np.argwhere(st.state == 1)
        self.assertGreater(b_rc.size, 0)
        br, bc = int(b_rc[0][0]), int(b_rc[0][1])
        m0 = eng.compute_metrics(st)
        st.units[0].row, st.units[0].col = br, bc
        st1, _ = eng.step(st, [{"unit_id": 0, "kind": "direct_attack", "cells": [[br, bc]], "amount": 1.0}])
        m1 = eng.compute_metrics(st1)
        self.assertGreaterEqual(m1["burned_ha"], m0["burned_ha"])
        self.assertGreaterEqual(m1["assets_lost"], m0["assets_lost"])
        tr = eng.build_trace_arrays(st1)
        self.assertEqual(tr["units"].shape, (2, len(st1.units), 5))
        self.assertEqual(tr["state_t"].dtype, np.dtype("<i1"))

        # Blocked tick-0 ignition must NOT falsely report containment
        bad_sc = copy.deepcopy(sc)
        rr = int(np.argwhere(l["road_mask"] == 1)[0][0])
        bad_sc["ignitions"] = [{"row": rr, "col": 0, "t_min": 0.0}]
        eng_b = StubWildfireEngine(l, w, bad_sc, self.cfg)
        sb1, _ = eng_b.step(eng_b.init_state(), [])
        self.assertIsNone(sb1.t_contain_min)

    def test_arrival_barrier_and_trust_widening(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        # Build vertical full-height water wall dividing grid in half
        wall_c = eng_c = l["water_mask"].shape[1] // 2
        l["water_mask"][:, wall_c] = 1
        l["road_mask"][:, wall_c] = 0
        sc["ignitions"] = [{"row": l["water_mask"].shape[0] // 2, "col": 1, "t_min": 0.0}]
        l["water_mask"][sc["ignitions"][0]["row"], 1] = 0
        l["trust"][:] = 0.95
        a_hi = generate_stub_arrival_fields(sc, l, w)
        self.assertTrue(np.all(np.isinf(a_hi["p50_min"][:, wall_c + 1 :])))
        l["trust"][:] = 0.20
        a_lo = generate_stub_arrival_fields(sc, l, w)
        fin = np.isfinite(a_hi["p50_min"]) & (a_hi["p50_min"] > 0.0)
        self.assertGreater(float(np.mean(a_lo["p80_min"][fin] - a_lo["p20_min"][fin])), float(np.mean(a_hi["p80_min"][fin] - a_hi["p20_min"][fin])))

    def test_safety_max_cands_2_multicell_and_road_move(self) -> None:
        l, w, sc = make_stub_scenario(1000, self.cfg)
        arr = generate_stub_arrival_fields(sc, l, w)
        eng = StubWildfireEngine(l, w, sc, self.cfg)
        st = eng.init_state()
        b_rc = np.argwhere(st.state == 1)
        if b_rc.size > 0:
            st.units[0].row = 0 if b_rc[0, 0] > eng.rows // 2 else eng.rows - 1
            st.units[0].col = 0 if b_rc[0, 1] > eng.cols // 2 else eng.cols - 1
            c2 = build_candidate_segments(eng, st, arr, max_candidates=2)
            self.assertEqual(len(c2), 2)
            self.assertTrue(any(c["kind"] == "hold" for c in c2))

        # Road move is allowed; multi-cell remote build_line is blocked
        road_rc = np.argwhere(l["road_mask"] == 1)[0]
        st.units[0].row, st.units[0].col = int(road_rc[0]), int(road_rc[1])
        next_c = min(int(road_rc[1]) + 1, eng.cols - 1)
        if l["water_mask"][int(road_rc[0]), next_c] == 0:
            _, viol_mv = enforce_safety_gates(eng, st, [{"unit_id": 0, "kind": "move", "cells": [[int(road_rc[0]), next_c]], "amount": 0.0}])
            self.assertEqual(viol_mv, 0)
        far_r = 0 if st.units[0].row > eng.rows // 2 else eng.rows - 1
        far_c = 0 if st.units[0].col > eng.cols // 2 else eng.cols - 1
        if float(np.hypot(far_r - st.units[0].row, far_c - st.units[0].col)) > eng.max_move_cells_per_step:
            _, viol_mc = enforce_safety_gates(eng, st, [{"unit_id": 0, "kind": "build_line", "cells": [[st.units[0].row, st.units[0].col], [far_r, far_c]], "amount": 0.0}])
            self.assertEqual(viol_mc, 1)

    def test_mappo_multiepoch_adv_seed_collision_and_strict_contract(self) -> None:
        cfg_mp = copy.deepcopy(self.cfg)
        cfg_mp["mappo"]["updates"] = 2
        cfg_mp["mappo"]["episodes_per_update"] = 2
        cfg_mp["mappo"]["ppo_epochs"] = 4
        cfg_mp["mappo"]["minibatch_size"] = 8
        scens = []
        for s in (1000, 1001):
            l, w, sc = make_stub_scenario(s, cfg_mp)
            scens.append((l, w, sc, generate_stub_arrival_fields(sc, l, w)))
        mp = build_mappo_from_cfg(cfg_mp)
        info = train_mappo(mp, scens, cfg_mp, torch.device("cpu"), seed=7, max_steps=3)
        self.assertTrue(all(np.isfinite(x) for x in info["update_losses"]))
        # Off-policy probes run cleanly in world model collector
        trajs = collect_world_model_transitions(scens, cfg_mp, max_steps=3, eps_explore=0.5)
        self.assertEqual(len(trajs), 2)

        with self.assertRaises(ValueError):
            generate_adversarial_scenarios(self.cfg, lambda e, a: 1.0, lambda e, a: 1.0, seed=1000 - 11, n_candidates=2, n_select=1)

        bad_m = {"burned_ha": 0.0, "t_contain_min": None, "water_units": 0.0, "line_cells": 0, "travel_km": 0.0, "assets_lost": 0.0, "J": 0.0, "run_hash": "not_sha256"}
        self.assertTrue(validate_metrics(bad_m))
        _, _, sc_bad = make_stub_scenario(1000, self.cfg)
        sc_bad["ignitions"].append(dict(sc_bad["ignitions"][0]))
        self.assertTrue(validate_scenario(sc_bad))

    def test_security_and_claims_scanners_hardened(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import check_claims as cc
        import verify_no_network as vnn

        with tempfile.TemporaryDirectory() as td:
            p_py = Path(td) / "bad.py"
            p_py.write_text('import importlib\nimportlib.import_module("requests")\nimport subprocess\nsubprocess.run(["curl", "https://example.com"])\n', encoding="utf-8")
            self.assertGreaterEqual(len(vnn.check_source_tree(Path(td))), 2)

            p_md = Path(td) / "PRIOR_ART.md"
            p_md.write_text("1. Doe (2025). *Safety under Guarantees*. [x](y)\nWe are the first with zero risk.\n", encoding="utf-8")
            viols = cc.scan_paths([p_md])
            self.assertEqual(len(viols), 2)


if __name__ == "__main__":
    unittest.main()
