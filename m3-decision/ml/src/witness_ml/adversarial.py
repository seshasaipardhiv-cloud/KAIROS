"""S5 Model 10 — Adversarial scenario designer (minimax regret + diversity regularization)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .contract import validate_scenario
from .repro import uniform01
from .stubs.stub_arrival import generate_stub_arrival_fields
from .stubs.stub_engine import StubWildfireEngine, make_stub_scenario


def scenario_param_vector(scenario: dict[str, Any], weather: dict[str, np.ndarray], landscape: dict[str, np.ndarray]) -> np.ndarray:
    """Compact normalized scenario descriptor including wind shift & secondary ignitions for diversity."""
    g = scenario["config"]["grid"]
    rows, cols = max(int(g["rows"]) - 1, 1), max(int(g["cols"]) - 1, 1)
    dt_min = float(g["dt_min"])
    horizon = max(int(weather["t_min"].size), 1)
    horizon_min = max(horizon * dt_min, 1.0)
    igs = scenario["ignitions"]
    ig0 = igs[0]
    if len(igs) > 1:
        sec_r = float(np.mean([float(x["row"]) for x in igs[1:]])) / rows
        sec_c = float(np.mean([float(x["col"]) for x in igs[1:]])) / cols
        sec_t = float(np.mean([float(x["t_min"]) for x in igs[1:]])) / horizon_min
    else:
        sec_r, sec_c, sec_t = float(ig0["row"]) / rows, float(ig0["col"]) / cols, 0.0

    # Detect largest circular step change in wind_to_deg as wind_shift_step proxy
    wd = np.asarray(weather["wind_to_deg"], dtype=np.float64)
    if wd.size >= 2:
        diffs = np.abs(((np.diff(wd) + 180.0) % 360.0) - 180.0)
        shift_step_norm = float(np.argmax(diffs) + 1) / float(horizon) if float(np.max(diffs)) > 1e-3 else 0.0
    else:
        shift_step_norm = 0.0

    w_mean = float(np.mean(weather["wind_speed_ms"])) / 40.0
    w_spd_std = float(np.std(weather["wind_speed_ms"])) / 20.0
    w_dir_std = float(np.std(weather["wind_to_deg"])) / 180.0
    moist = float(np.mean(landscape["m_dead"]))
    u_frac = float(len(scenario["units"])) / 8.0
    return np.array(
        [
            float(ig0["row"]) / rows,
            float(ig0["col"]) / cols,
            float(len(igs)) / 4.0,
            sec_r,
            sec_c,
            sec_t,
            w_mean,
            w_spd_std,
            w_dir_std,
            shift_step_norm,
            moist,
            u_frac,
        ],
        dtype=np.float64,
    )


def build_stress_suite(cfg: dict[str, Any]) -> dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]]:
    """Hand-crafted held-out stress scenarios: severe wind shift, fewer units, multi-ignition."""
    g = cfg["grid"]
    rows, cols = int(g["rows"]), int(g["cols"])
    dt_min = float(g["dt_min"])
    s0 = int(cfg["splits"]["stress_seed_start"])

    specs = {
        "stress_wind_shift": (
            s0,
            {"wind_to_deg_before": 45.0, "wind_to_deg_after": 225.0, "wind_shift_step": max(2, int(cfg["scenario"]["horizon_steps"]) // 3), "wind_speed_ms": 14.0},
        ),
        "stress_fewer_units": (
            s0 + 1,
            {"n_units": max(1, int(cfg["scenario"].get("min_units", 1))), "moisture_base": 0.05},
        ),
        "stress_multi_ignition": (
            s0 + 2,
            {
                "ignitions": [
                    {"row": max(1, rows // 4), "col": max(1, cols // 4), "t_min": 0.0},
                    {"row": max(1, (3 * rows) // 4), "col": max(1, cols // 3), "t_min": dt_min},
                    {"row": max(1, rows // 2), "col": max(1, cols // 2), "t_min": dt_min * 2.0},
                ],
                "moisture_base": 0.06,
            },
        ),
    }
    suite = {}
    for name, (seed, ov) in specs.items():
        # Build base landscape first so requested ignitions never land on road/water/invalid cells
        base_land, _base_wea, _base_scen = make_stub_scenario(seed, cfg)
        if "ignitions" in ov:
            blocked = (base_land["road_mask"] == 1) | (base_land["water_mask"] == 1) | (base_land["valid_mask"] == 0)
            open_rc = np.argwhere(~blocked)
            fixed_igs = []
            used_rc: set[tuple[int, int]] = set()
            for ig in ov["ignitions"]:
                r, c = int(ig["row"]), int(ig["col"])
                if blocked[r, c] or (r, c) in used_rc:
                    if open_rc.size > 0:
                        dists = (open_rc[:, 0] - r) ** 2 + (open_rc[:, 1] - c) ** 2
                        for oi in np.argsort(dists):
                            cand_rc = (int(open_rc[oi, 0]), int(open_rc[oi, 1]))
                            if cand_rc not in used_rc:
                                r, c = cand_rc
                                break
                used_rc.add((r, c))
                fixed_igs.append({"row": r, "col": c, "t_min": float(ig["t_min"])})
            ov = {**ov, "ignitions": fixed_igs}
        land, wea, scen = make_stub_scenario(seed, cfg, overrides={"id": name, **ov})
        errs = validate_scenario(scen)
        if errs:
            raise ValueError(f"Stress scenario '{name}' failed contract: {errs}")
        for ig in scen["ignitions"]:
            r, c = int(ig["row"]), int(ig["col"])
            if land["road_mask"][r, c] == 1 or land["water_mask"][r, c] == 1 or land["valid_mask"][r, c] == 0:
                raise ValueError(f"Stress scenario '{name}' ignition ({r},{c}) landed on non-burnable cell")
        arr = generate_stub_arrival_fields(scen, land, wea)
        suite[name] = (land, wea, scen, arr)
    return suite


def generate_adversarial_scenarios(
    cfg: dict[str, Any],
    policy_eval_fn: Callable[[StubWildfireEngine, dict[str, np.ndarray]], float],
    reference_eval_fn: Callable[[StubWildfireEngine, dict[str, np.ndarray]], float],
    seed: int = 0,
    n_candidates: int | None = None,
    n_select: int | None = None,
    diversity_weight: float | None = None,
) -> dict[str, Any]:
    """Generate contract-validated scenarios maximizing minimax regret + pairwise diversity."""
    adv_cfg = cfg["adversarial"]
    k_cand = int(adv_cfg["candidates_per_iter"] if n_candidates is None else n_candidates)
    k_sel = int(adv_cfg["n_select"] if n_select is None else n_select)
    if k_cand <= 0:
        raise ValueError(f"n_candidates must be positive, got {k_cand}")
    if k_sel <= 0:
        raise ValueError(f"n_select must be positive, got {k_sel}")
    div_w = float(adv_cfg["diversity_weight"] if diversity_weight is None else diversity_weight)
    horizon = int(cfg["scenario"]["horizon_steps"])
    g = cfg["grid"]
    rows, cols = int(g["rows"]), int(g["cols"])
    min_u = int(cfg["scenario"]["min_units"])
    max_u = int(cfg["scenario"]["max_units"])

    # Verify generated adversarial seeds stay disjoint from all train/val/eval/stress splits
    sp = cfg.get("splits", {})
    reserved: set[int] = set()
    for s_key, c_key in (
        ("train_seed_start", "train_count"),
        ("val_seed_start", "val_count"),
        ("eval_seed_start", "eval_count"),
        ("stress_seed_start", "stress_count"),
    ):
        if s_key in sp and c_key in sp:
            s0 = int(sp[s_key])
            reserved.update(range(s0, s0 + int(sp[c_key])))

    pool = []
    valid_count = 0
    for ci in range(k_cand):
        sc_seed = int(seed) + ci * 73 + 11
        if sc_seed in reserved:
            raise ValueError(f"Adversarial seed {sc_seed} collides with reserved train/val/eval/stress split seed")
        w_before = 360.0 * uniform01(sc_seed, 1, ci, 701)
        w_after = (w_before + 60.0 + 180.0 * uniform01(sc_seed, 2, ci, 702)) % 360.0
        shift_step = max(1, min(max(1, horizon - 2), int(horizon * (0.2 + 0.6 * uniform01(sc_seed, 3, ci, 703)))))
        moist = float(0.03 + 0.14 * uniform01(sc_seed, 4, ci, 704))
        n_ig = 1 + int(uniform01(sc_seed, 5, ci, 705) * 3)
        n_u = max(min_u, min(max_u, min_u + int(uniform01(sc_seed, 6, ci, 706) * (max_u - min_u + 1))))
        units = []
        for ui in range(n_u):
            units.append(
                {
                    "type": "engine" if ui % 2 == 0 else "crew",
                    "count": 1,
                    "start_rc": [
                        int(uniform01(sc_seed, 10 + ui, ci, 707) * rows) % rows,
                        int(uniform01(sc_seed, 20 + ui, ci, 708) * cols) % cols,
                    ],
                }
            )
        ov = {
            "id": f"adv_s{sc_seed}",
            "wind_to_deg_before": w_before,
            "wind_to_deg_after": w_after,
            "wind_shift_step": shift_step,
            "wind_speed_ms": float(5.0 + 14.0 * uniform01(sc_seed, 7, ci, 709)),
            "moisture_base": moist,
            "n_ignitions": n_ig,
            "units": units,
        }
        land, wea, scen = make_stub_scenario(sc_seed, cfg, overrides=ov)
        if validate_scenario(scen):
            continue
        valid_count += 1
        arr = generate_stub_arrival_fields(scen, land, wea)
        eng = StubWildfireEngine(land, wea, scen, cfg)
        j_pol = float(policy_eval_fn(eng, arr))
        j_ref = float(reference_eval_fn(eng, arr))
        regret = j_pol - j_ref
        pvec = scenario_param_vector(scen, wea, land)
        pool.append({"tuple": (land, wea, scen, arr), "regret": regret, "vec": pvec, "id": scen["id"]})

    # Greedy submodular selection combining normalized regret + minimum pairwise L2 distance
    selected = []
    # Prefer positive-regret scenarios when available; never fabricate regret
    pos_pool = [p for p in pool if p["regret"] > 0.0]
    remaining = list(pos_pool if len(pos_pool) >= k_sel else pool)
    reg_vals = np.asarray([x["regret"] for x in pool], dtype=np.float64) if pool else np.zeros(1)
    reg_scale = max(float(np.std(reg_vals)), 1.0)
    for _ in range(min(k_sel, len(remaining))):
        if not selected:
            best_i = max(range(len(remaining)), key=lambda i: remaining[i]["regret"])
        else:
            sel_vecs = np.stack([x["vec"] for x in selected], axis=0)

            def score_idx(i: int) -> float:
                dists = np.linalg.norm(sel_vecs - remaining[i]["vec"][None, :], axis=1)
                return float((remaining[i]["regret"] / reg_scale) + div_w * float(np.min(dists)))

            best_i = max(range(len(remaining)), key=score_idx)
        selected.append(remaining.pop(best_i))

    # Mean pairwise distance among selected scenarios
    if len(selected) >= 2:
        vecs = np.stack([x["vec"] for x in selected], axis=0)
        dists = [
            float(np.linalg.norm(vecs[i] - vecs[j]))
            for i in range(len(vecs))
            for j in range(i + 1, len(vecs))
        ]
        diversity_score = float(np.mean(dists))
    else:
        diversity_score = 0.0

    return {
        "selected": [x["tuple"] for x in selected],
        "selected_ids": [x["id"] for x in selected],
        "regrets": [round(float(x["regret"]), 4) for x in selected],
        "contract_valid_rate": float(valid_count / max(k_cand, 1)),
        "diversity_score": round(diversity_score, 6),
    }
