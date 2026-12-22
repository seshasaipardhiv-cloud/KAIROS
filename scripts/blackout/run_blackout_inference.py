"""Checkpoint-by-checkpoint inference, containment optimization & zero-leakage audit.

Runs all 5 supplied checkpoints [18, 30, 42, 54, 66] for CAL01, BLIND01, BLIND02:
  1. Verifies SHA-256 checksums of all locked model artifacts.
  2. Executes strictly as-of feature construction + Model-1 SMC posterior (assimilating
     delayed observations at their true event_step) + M2 Rothermel reference + locked
     Model 2 & Model 3 predictions + logical consistency enforcement.
  3. Runs exact 6-unit containment optimization integrating KAIROS m3-decision
     `assign_units_hungarian(...)` while respecting every supplied unit's unchanged
     start_cell, speed_m_per_min, capacity_cells, and cooldown_min.
  4. Writes separate directories:
       experiments/blackout/predictions/CAL01/
       experiments/blackout/predictions/BLIND01/
       experiments/blackout/predictions/BLIND02/
  5. Runs explicit zero-leakage mutation verification proving mutating future packets
     (available_step > cutoff or event_step > cutoff) changes ALL 4 probability maps
     and unit decisions by EXACTLY 0.0 on BLIND01 and BLIND02!
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "blackout"))
sys.path.insert(0, str(ROOT / "m3-decision"))

from features_asof import (  # noqa: E402
    CELL_M,
    DT_MIN,
    GRID_COLS,
    GRID_ROWS,
    build_asof_checkpoint_features,
)
from physics_smc import (  # noqa: E402
    prepare_static_terrain_arrays,
    rothermel_m2_reference_spread,
    run_hazard_smc_posterior,
)
from train_blackout_models import (  # noqa: E402
    HazardMLP,
    MultiHeadGridCNN,
    enforce_logical_consistency,
    predict_grid_cnn,
)
from witness_m3.assignment import DispatchTask, assign_units_hungarian  # noqa: E402
from witness_m3.units import Unit, UnitSpec  # noqa: E402

PROC_DIR = ROOT / "data" / "blackout" / "processed"
EXP_DIR = ROOT / "experiments" / "blackout"
MODEL_DIR = EXP_DIR / "models"
CONFIG_DIR = EXP_DIR / "configs"
PRED_DIR = EXP_DIR / "predictions"
METRICS_DIR = EXP_DIR / "metrics"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_and_load_artifacts() -> dict[str, Any]:
    manifest = json.loads((MODEL_DIR / "artifact_manifest.json").read_text(encoding="utf-8"))
    for rel, meta in manifest.items():
        if rel in ("artifact_manifest.json", "SHA256SUMS.txt"):
            continue
        p = MODEL_DIR / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked checkpoint: {p}")
        actual = sha256_file(p)
        if actual != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual}")

    cfg = json.loads((CONFIG_DIR / "blackout_locked_config.json").read_text(encoding="utf-8"))

    with (MODEL_DIR / "burnability" / "model_lgb.pkl").open("rb") as f:
        burn_b = pickle.load(f)
    with (MODEL_DIR / "model1_transition_hazard" / "model_bundle.pkl").open("rb") as f:
        m1_b = pickle.load(f)
    with (MODEL_DIR / "model2_state_estimator" / "lgb_models.pkl").open("rb") as f:
        m2_lgb = pickle.load(f)
    m2_cnn_ckpt = torch.load(MODEL_DIR / "model2_state_estimator" / "cnn_multihead.pt", map_location="cpu", weights_only=False)
    m2_cnn = MultiHeadGridCNN(in_ch=m2_cnn_ckpt["norm_stats"]["in_ch"], base=m2_cnn_ckpt["norm_stats"]["base_ch"], dropout=0.20)
    m2_cnn.load_state_dict(m2_cnn_ckpt["state_dict"])
    m2_cnn.eval()

    with (MODEL_DIR / "model3_spread_forecaster" / "lgb_models.pkl").open("rb") as f:
        m3_lgb = pickle.load(f)
    m3_cnn_ckpt = torch.load(MODEL_DIR / "model3_spread_forecaster" / "cnn_multihead.pt", map_location="cpu", weights_only=False)
    m3_cnn = MultiHeadGridCNN(in_ch=m3_cnn_ckpt["norm_stats"]["in_ch"], base=m3_cnn_ckpt["norm_stats"]["base_ch"], dropout=0.20)
    m3_cnn.load_state_dict(m3_cnn_ckpt["state_dict"])
    m3_cnn.eval()

    m1_mlp_cached = None
    if m1_b["kind"] == "mlp_pytorch":
        m1_mlp_cached = HazardMLP(in_dim=len(m1_b["feature_names"]), hidden=64)
        m1_mlp_cached.load_state_dict(m1_b["state_dict"])
        m1_mlp_cached.eval()

    def hazard_fn(X: np.ndarray) -> np.ndarray:
        Xm = X.astype(np.float64).copy()
        Xm[:, 1] = np.where(np.isfinite(Xm[:, 1]), Xm[:, 1], m1_b["moisture_median"])
        if m1_mlp_cached is not None:
            with torch.no_grad():
                return torch.sigmoid(m1_mlp_cached(torch.from_numpy(m1_b["scaler"].transform(Xm).astype(np.float32)))).numpy().astype(np.float32)
        if m1_b["kind"] == "logistic_baseline":
            return m1_b["base_model"].predict_proba(m1_b["scaler"].transform(Xm))[:, 1].astype(np.float32)
        pr = m1_b["base_model"].predict_proba(Xm)[:, 1]
        if m1_b["calibrator"] is not None:
            return np.asarray(m1_b["calibrator"].transform(pr), dtype=np.float32)
        return pr.astype(np.float32)

    return {
        "cfg": cfg,
        "manifest": manifest,
        "burn_b": burn_b,
        "hazard_fn": hazard_fn,
        "m2_lgb": m2_lgb,
        "m2_cnn": m2_cnn,
        "m2_cnn_norm": m2_cnn_ckpt["norm_stats"],
        "m2_cnn_idx": m2_cnn_ckpt["feature_idx"],
        "m3_lgb": m3_lgb,
        "m3_cnn": m3_cnn,
        "m3_cnn_norm": m3_cnn_ckpt["norm_stats"],
        "m3_cnn_idx": m3_cnn_ckpt["feature_idx"],
    }


def predict_burnability(burn_b: dict[str, Any], terrain_df: pd.DataFrame) -> np.ndarray:
    lc = terrain_df["land_cover"].astype(str)
    X = np.column_stack([
        terrain_df["elevation_m"].to_numpy(dtype=np.float64),
        terrain_df["slope_rad"].to_numpy(dtype=np.float64),
        terrain_df["fuel_density_clean"].to_numpy(dtype=np.float64),
        terrain_df["fuel_density_is_missing"].to_numpy(dtype=np.float64),
        terrain_df["fuel_moisture_clean"].to_numpy(dtype=np.float64),
        terrain_df["fuel_moisture_is_missing"].to_numpy(dtype=np.float64),
        (lc == "forest").to_numpy(dtype=np.float64),
        (lc == "grass").to_numpy(dtype=np.float64),
        (lc == "shrub").to_numpy(dtype=np.float64),
        (lc == "rock").to_numpy(dtype=np.float64),
    ])
    for col_i in (2, 4):
        med = float(burn_b["medians"][str(col_i)])
        X[:, col_i] = np.where(np.isfinite(X[:, col_i]), X[:, col_i], med)
    return burn_b["model"].predict_proba(X)[:, 1].astype(np.float32).reshape(GRID_ROWS, GRID_COLS)


def predict_single_checkpoint(
    scenario_id: str,
    cutoff_step: int,
    prev_cutoff: int | None,
    artifacts: dict[str, Any],
    static: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    burn_prob: np.ndarray,
    ignition_rc: tuple[int, int],
) -> dict[str, Any]:
    cfg = artifacts["cfg"]
    smc_cfg = cfg["smc_config"]
    seed = int(cfg["seed"])

    cp_base = build_asof_checkpoint_features(
        scenario_id, cutoff_step, terrain_df, thermal_df, wx_df, ignition_rc,
        prev_cutoff=prev_cutoff, burnable_prob_map=burn_prob,
    )
    smc = run_hazard_smc_posterior(
        static, cp_base.wind_timeline, cp_base.belief_history, cp_base.belief_weight,
        artifacts["hazard_fn"], ignition_rc,
        burnout_steps=int(smc_cfg["burnout_steps"]),
        n_particles=96,
        hazard_scale=float(smc_cfg["hazard_scale"]),
        wind_perturb_std_ms=float(smc_cfg["wind_perturb_std_ms"]),
        obs_lik_temp=float(smc_cfg["obs_lik_temp"]),
        seed=seed + cutoff_step,
        burnable_prob=burn_prob,
        use_obs_assimilation=True,
        obs_nudge_gain=float(smc_cfg["obs_nudge_gain"]),
        obs_params=smc_cfg["obs_params"],
    )
    last_u, last_v = float(cp_base.wind_timeline[-1, 0]), float(cp_base.wind_timeline[-1, 1])
    m2_ref = rothermel_m2_reference_spread(static, last_u, last_v, smc["smc_p_burning"], smc["smc_p_affected"])
    prior_maps = dict(smc)
    prior_maps["m2_rothermel_p3"] = m2_ref["m2_rothermel_p3"]
    prior_maps["m2_rothermel_p6"] = m2_ref["m2_rothermel_p6"]
    prior_maps["m2_rothermel_ros"] = m2_ref["m2_rothermel_ros_m_min"]

    cp_full = build_asof_checkpoint_features(
        scenario_id, cutoff_step, terrain_df, thermal_df, wx_df, ignition_rc,
        prev_cutoff=prev_cutoff, burnable_prob_map=burn_prob, hazard_prior_maps=prior_maps,
    )
    X = cp_full.features[None]  # (1, C, 64, 64)

    # Model 2
    m2_idx = artifacts["m2_lgb"]["feature_idx"]
    X2_tab = X[0, m2_idx].transpose(1, 2, 0).reshape(-1, len(m2_idx))
    p2_lgb_b = artifacts["m2_lgb"]["burning"].predict_proba(X2_tab)[:, 1].astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    p2_lgb_a = artifacts["m2_lgb"]["affected"].predict_proba(X2_tab)[:, 1].astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    p2_cnn_b, p2_cnn_a = predict_grid_cnn(artifacts["m2_cnn"], artifacts["m2_cnn_norm"], X[:, artifacts["m2_cnn_idx"]])
    p2_cnn_b, p2_cnn_a = p2_cnn_b[0], p2_cnn_a[0]

    wb = cfg["blend_weights_val54"]["burning_now_smc_lgb_cnn"]
    wa = cfg["blend_weights_val54"]["affected_now_smc_lgb_cnn"]
    raw_b = wb[0] * smc["smc_p_burning"] + wb[1] * p2_lgb_b + wb[2] * p2_cnn_b
    raw_a = wa[0] * smc["smc_p_affected"] + wa[1] * p2_lgb_a + wa[2] * p2_cnn_a

    # Model 3
    m3_idx = artifacts["m3_lgb"]["feature_idx"]
    X3_tab = X[0, m3_idx].transpose(1, 2, 0).reshape(-1, len(m3_idx))
    p3_lgb_3 = artifacts["m3_lgb"]["new_3"].predict_proba(X3_tab)[:, 1].astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    p3_lgb_6 = artifacts["m3_lgb"]["new_6"].predict_proba(X3_tab)[:, 1].astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    p3_cnn_3, p3_cnn_6 = predict_grid_cnn(artifacts["m3_cnn"], artifacts["m3_cnn_norm"], X[:, artifacts["m3_cnn_idx"]])
    p3_cnn_3, p3_cnn_6 = p3_cnn_3[0], p3_cnn_6[0]

    w3 = cfg["blend_weights_val54"]["new_30m_smc_lgb_cnn"]
    w6 = cfg["blend_weights_val54"]["new_60m_smc_lgb_cnn"]
    raw_n3 = w3[0] * smc["smc_p_new_3"] + w3[1] * p3_lgb_3 + w3[2] * p3_cnn_3
    raw_n6 = w6[0] * smc["smc_p_new_6"] + w6[1] * p3_lgb_6 + w6[2] * p3_cnn_6

    cons = enforce_logical_consistency(raw_b, raw_a, raw_n3, raw_n6, burn_prob)

    # Combined epistemic + aleatoric posterior uncertainty proxy:
    # combines model disagreement (std across SMC/LGB/CNN), Bernoulli spread, and blackout blind penalty
    disagree_b = np.std(np.stack([smc["smc_p_burning"], p2_lgb_b, p2_cnn_b], axis=0), axis=0)
    disagree_n6 = np.std(np.stack([smc["smc_p_new_6"], p3_lgb_6, p3_cnn_6], axis=0), axis=0)
    aleat_b = np.sqrt(np.clip(cons["burning_now"] * (1.0 - cons["burning_now"]), 0.0, 0.25))
    unc_map = np.clip(0.55 * aleat_b + 0.30 * disagree_b + 0.15 * disagree_n6 + 0.12 * cp_full.sensor_maps["blackout_mask"], 0.0, 1.0).astype(np.float32)

    return {
        "probs": cons,
        "raw": {"burning_now": raw_b, "affected_now": raw_a, "new_affected_3": raw_n3, "new_affected_6": raw_n6},
        "components": {
            "smc_b": smc["smc_p_burning"], "lgb_b": p2_lgb_b, "cnn_b": p2_cnn_b,
            "smc_a": smc["smc_p_affected"], "lgb_a": p2_lgb_a, "cnn_a": p2_cnn_a,
            "smc_n3": smc["smc_p_new_3"], "lgb_n3": p3_lgb_3, "cnn_n3": p3_cnn_3,
            "smc_n6": smc["smc_p_new_6"], "lgb_n6": p3_lgb_6, "cnn_n6": p3_cnn_6,
            "m2_rothermel_p3": m2_ref["m2_rothermel_p3"],
            "m2_rothermel_p6": m2_ref["m2_rothermel_p6"],
        },
        "uncertainty": unc_map,
        "sensor_maps": cp_full.sensor_maps,
        "wx_fields": cp_full.wx_fields,
        "wind_timeline": cp_full.wind_timeline,
        "audit": cp_full.audit,
    }


def optimize_containment_plan(
    res_df: pd.DataFrame,
    static: dict[str, np.ndarray],
    pred: dict[str, Any],
    cutoff_step: int,
    horizon_min: float = 60.0,
) -> dict[str, Any]:
    """Optimize 6-unit containment plan using KAIROS m3-decision Hungarian assignment.

    Preserves EVERY unit's unchanged attributes from core_reference/resources.csv:
    start_cell, speed_m_per_min, capacity_cells, cooldown_min.
    Ranks candidate containment cells over posterior risk combining:
      - 30m & 60m spread risk (intercept ahead of wind-driven front!)
      - burning intensity & uncertainty (information value in blackout zones)
      - fuel density & terrain accessibility (non-burnable rock excluded from line building!)
    """
    p_b = pred["probs"]["burning_now"]
    p_a = pred["probs"]["affected_now"]
    p_n3 = pred["probs"]["new_affected_3"]
    p_n6 = pred["probs"]["new_affected_6"]
    p_burnable = pred["probs"]["burnable"]
    unc = pred["uncertainty"]
    rel = pred["sensor_maps"]["reliability"]
    blk = pred["sensor_maps"]["blackout_mask"]
    fuel_d = static["fuel_density"]

    # Mode-specific task pools with balanced valuation so units can perform suppression,
    # containment line-building, and blackout reconnaissance instead of collapsing 100% to build_line.
    line_value = (
        p_burnable
        * (1.0 - np.clip(p_a, 0.0, 0.95))
        * (2.2 * p_n3 + 1.8 * p_n6 + 0.50 * fuel_d * p_n6 + 0.30 * unc * (p_n3 + p_n6))
    )
    suppress_value = p_burnable * (2.6 * p_b + 0.9 * (p_n3 + 0.5 * p_n6))
    observe_value = (1.0 - rel) * blk * (1.4 * p_n3 + 1.6 * p_n6 + 1.2 * unc)

    # Select top spatially separated candidate tasks (greedy non-maximum suppression radius 3 cells)
    def _pick_top(score: np.ndarray, k_max: int, min_sep: int = 4) -> list[tuple[int, int, float]]:
        flat_idx = np.argsort(score.ravel())[::-1]
        picked: list[tuple[int, int, float]] = []
        for idx in flat_idx:
            val = float(score.ravel()[idx])
            if val <= 0.02:
                break
            r, c = divmod(int(idx), GRID_COLS)
            if any(abs(r - pr) + abs(c - pc) < min_sep for pr, pc, _ in picked):
                continue
            picked.append((r, c, val))
            if len(picked) >= k_max:
                break
        return picked

    tasks: list[DispatchTask] = []
    for i, (r, c, v) in enumerate(_pick_top(line_value, 10, min_sep=4)):
        tasks.append(DispatchTask(
            task_id=f"LINE_{i+1}",
            mode="build_line",
            target=(r, c),
            base_value=round(v * 6.0, 4),
            reason=f"intercept_30_60m_front(p3={p_n3[r,c]:.2f},p6={p_n6[r,c]:.2f},fuel={fuel_d[r,c]:.2f},unc={unc[r,c]:.2f})",
            shadow_price=round(float(unc[r, c] * 0.8), 4),
        ))
    for i, (r, c, v) in enumerate(_pick_top(suppress_value, 6, min_sep=5)):
        tasks.append(DispatchTask(
            task_id=f"SUPP_{i+1}",
            mode="suppress",
            target=(r, c),
            base_value=round(v * 5.0, 4),
            reason=f"active_burn_attack(pb={p_b[r,c]:.2f},p3={p_n3[r,c]:.2f},rel={rel[r,c]:.2f})",
            shadow_price=round(float(p_b[r, c] * 0.6), 4),
        ))
    for i, (r, c, v) in enumerate(_pick_top(observe_value, 4, min_sep=6)):
        tasks.append(DispatchTask(
            task_id=f"OBS_{i+1}",
            mode="observe",
            target=(r, c),
            base_value=round(v * 2.5, 4),
            reason=f"blackout_uncertainty_recon(unc={unc[r,c]:.2f},rel={rel[r,c]:.2f},p6={p_n6[r,c]:.2f})",
            shadow_price=round(float(blk[r, c] * 0.5), 4),
        ))

    # Construct exact KAIROS m3-decision Unit objects from the 6 unchanged supplied rows
    units: list[Unit] = []
    unit_meta: dict[str, dict[str, Any]] = {}
    for _, row in res_df.iterrows():
        uid = str(row["unit_id"])
        sr, sc = int(row["start_row"]), int(row["start_col"])
        spd_m_min = float(row["speed_m_per_min"])
        cap_cells = int(row["capacity_cells"])
        cd_min = float(row["cooldown_min"])
        spec = UnitSpec(
            unit_type="blackout_crew",
            speed_cells_per_step=max(1, int(round(spd_m_min * DT_MIN / CELL_M))),
            capacity=float(cap_cells),
            cooldown_steps=max(1, int(round(cd_min / DT_MIN))),
            refill_steps=1,
            max_slope_deg=45.0,
            suppression_effect=1.0,
            line_build_cost_s=1.0,
            can_observe=True,
            observe_radius_cells=3,
            observe_cost_steps=1,
            can_build_line=True,
            can_suppress=True,
        )
        units.append(Unit(unit_id=uid, spec=spec, cell=(sr, sc), capacity=float(cap_cells)))
        unit_meta[uid] = {
            "unit_id": uid,
            "start_cell": str(row["start_cell"]),
            "start_rc": [sr, sc],
            "speed_m_per_min": spd_m_min,
            "capacity_cells": cap_cells,
            "cooldown_min": cd_min,
        }

    max_euclid_by_unit = {
        uid: (um["speed_m_per_min"] * horizon_min) / CELL_M
        for uid, um in unit_meta.items()
    }
    assigned = assign_units_hungarian(
        units, tasks, use_dual_prices=True, dual_price_weight=0.5,
        max_euclid_cells_by_unit=max_euclid_by_unit,
        head_attack_bias=1.05, asset_priority_weight=1.1,
    )

    decisions = []
    used_cells: set[tuple[int, int]] = set()
    for u in units:
        um = unit_meta[u.unit_id]
        sr, sc = um["start_rc"]
        t = assigned.get(u.unit_id)
        if t is None:
            decisions.append({
                **um,
                "action": "hold",
                "target_cell": um["start_cell"],
                "target_rc": [sr, sc],
                "allocated_cells": [],
                "n_cells_allocated": 0,
                "travel_distance_m": 0.0,
                "travel_time_min": 0.0,
                "feasible_within_60m": True,
                "feasible_within_30m": True,
                "expected_risk_covered": 0.0,
                "rationale": "No net-positive risk-adjusted task within travel/value threshold; held ready.",
            })
            continue

        tr, tc = t.target
        dist_m = float(math.hypot(tr - sr, tc - sc) * CELL_M)
        travel_min = dist_m / um["speed_m_per_min"]
        feasible_60m = bool(travel_min <= horizon_min)
        feasible_30m = bool(travel_min <= 30.0)

        # Do not credit capacity or risk reduction when travel time exceeds horizon!
        if not feasible_60m:
            decisions.append({
                **um,
                "action": "hold",
                "task_id": t.task_id,
                "target_cell": um["start_cell"],
                "target_rc": [sr, sc],
                "attempted_target_rc": [tr, tc],
                "allocated_cells": [],
                "n_cells_allocated": 0,
                "travel_distance_m": round(dist_m, 1),
                "travel_time_min": round(travel_min, 2),
                "feasible_within_30m": False,
                "feasible_within_60m": False,
                "cooldown_after_deployment_min": 0.0,
                "expected_risk_covered": 0.0,
                "target_p_burning": round(float(p_b[tr, tc]), 3),
                "target_p_affected": round(float(p_a[tr, tc]), 3),
                "target_p_new_30m": round(float(p_n3[tr, tc]), 3),
                "target_p_new_60m": round(float(p_n6[tr, tc]), 3),
                "target_uncertainty": round(float(unc[tr, tc]), 3),
                "target_reliability": round(float(rel[tr, tc]), 3),
                "rationale": f"Infeasible within {horizon_min:.0f}m horizon (travel={travel_min:.1f}min > {horizon_min:.0f}min); no capacity/risk credited.",
            })
            continue

        # Allocate contiguous local barrier/treatment footprint up to EXACT capacity_cells
        # perpendicular to incoming wind_to vector, excluding cells already assigned to earlier units.
        wu = float(pred["wx_fields"]["wind_to_u_ms"][tr, tc])
        wv = float(pred["wx_fields"]["wind_to_v_ms"][tr, tc])
        wmag = max(math.hypot(wu, wv), 1e-6)
        perp_e, perp_n = -wv / wmag, wu / wmag  # unit vector perpendicular to wind_to

        cap = um["capacity_cells"]
        cand_cells = []
        for dr in range(-cap, cap + 1):
            for dc in range(-cap, cap + 1):
                nr, nc = tr + dr, tc + dc
                if not (0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS):
                    continue
                if (nr, nc) in used_cells:
                    continue
                if t.mode != "observe" and p_burnable[nr, nc] < 0.25:
                    continue
                proj = abs(dc * (wu / wmag) + dr * (wv / wmag))  # distance along wind
                along = abs(dc * perp_e + dr * perp_n)
                if along > cap * 0.65:
                    continue
                local_risk = float(p_n3[nr, nc] + p_n6[nr, nc] + 0.7 * p_b[nr, nc])
                rank_score = local_risk - 0.18 * proj - 0.04 * along
                cand_cells.append((rank_score, nr, nc))
        cand_cells.sort(reverse=True)
        allocated = []
        for _, nr, nc in cand_cells:
            if len(allocated) >= cap:
                break
            if (nr, nc) not in used_cells:
                allocated.append([nr, nc])
                used_cells.add((nr, nc))
        if not allocated and (tr, tc) not in used_cells:
            allocated = [[tr, tc]]
            used_cells.add((tr, tc))

        risk_cov = float(sum(p_n3[nr, nc] + p_n6[nr, nc] + p_b[nr, nc] for nr, nc in allocated))
        # Determine operational reason string (never claim real firefighting occurred!)
        kind = "build_line" if t.mode == "build_line" else ("direct_attack" if t.mode == "suppress" else "observe")
        if not allocated:
            kind = "hold"
        decisions.append({
            **um,
            "action": kind,
            "task_id": t.task_id,
            "target_cell": f"C{tr * GRID_COLS + tc:04d}",
            "target_rc": [tr, tc],
            "allocated_cells": allocated,
            "n_cells_allocated": len(allocated),
            "travel_distance_m": round(dist_m, 1),
            "travel_time_min": round(travel_min, 2),
            "feasible_within_30m": feasible_30m,
            "feasible_within_60m": feasible_60m,
            "cooldown_after_deployment_min": um["cooldown_min"],
            "expected_risk_covered": round(risk_cov, 3),
            "target_p_burning": round(float(p_b[tr, tc]), 3),
            "target_p_affected": round(float(p_a[tr, tc]), 3),
            "target_p_new_30m": round(float(p_n3[tr, tc]), 3),
            "target_p_new_60m": round(float(p_n6[tr, tc]), 3),
            "target_uncertainty": round(float(unc[tr, tc]), 3),
            "target_reliability": round(float(rel[tr, tc]), 3),
            "rationale": f"{t.reason}; travel={travel_min:.1f}min @ {um['speed_m_per_min']:.0f}m/min; cap={len(allocated)}/{cap} cells; cooldown={um['cooldown_min']:.0f}min.",
        })

    # Verify strict constraint compliance across all 6 supplied units
    total_cap_used = sum(len(d["allocated_cells"]) for d in decisions)
    total_cap_avail = int(res_df["capacity_cells"].sum())
    cap_violations = sum(1 for d in decisions if len(d["allocated_cells"]) > d["capacity_cells"])
    dup_cells = total_cap_used - len(used_cells)
    return {
        "scenario_provenance": "simulated_decision_recommendation_NOT_real_deployment",
        "cutoff_step": int(cutoff_step),
        "cutoff_minute": int(cutoff_step * DT_MIN),
        "optimizer": "KAIROS m3-decision assign_units_hungarian + wind-perpendicular barrier allocation (deduplicated & horizon-gated)",
        "n_units_total": len(decisions),
        "n_units_assigned": sum(1 for d in decisions if d["action"] != "hold"),
        "n_feasible_30m": sum(1 for d in decisions if d["feasible_within_30m"]),
        "n_feasible_60m": sum(1 for d in decisions if d["feasible_within_60m"]),
        "capacity_cells_allocated": total_cap_used,
        "capacity_cells_available": total_cap_avail,
        "capacity_violations": cap_violations,
        "duplicate_cell_allocations": dup_cells,
        "total_expected_risk_covered": round(sum(d["expected_risk_covered"] for d in decisions), 3),
        "units": decisions,
    }


def save_checkpoint_outputs(
    scen_dir: Path,
    scenario_id: str,
    cutoff_step: int,
    pred: dict[str, Any],
    decisions: dict[str, Any],
    burn_prob: np.ndarray,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    scen_dir.mkdir(parents=True, exist_ok=True)
    p = pred["probs"]
    # Verify exact logical consistency (zero tolerance > 1e-6)
    v_ba = int((p["burning_now"] > p["affected_now"] + 1e-6).sum())
    v_36 = int((p["new_affected_3"] > p["new_affected_6"] + 1e-6).sum())
    v_6b = int((p["new_affected_6"] > p["burnable"] + 1e-6).sum())
    v_3a = int((p["new_affected_3"] > (p["burnable"] - p["affected_now"]) + 1e-5).sum())

    npz_path = scen_dir / f"checkpoint_{cutoff_step:02d}_probs.npz"
    np.savez_compressed(
        npz_path,
        # Primary contract maps (raw CSV row/col = y_m/100 North, x_m/100 East)
        burning_now_probability=p["burning_now"].astype(np.float32),
        affected_now_probability=p["affected_now"].astype(np.float32),
        newly_affected_30m_probability=p["new_affected_3"].astype(np.float32),
        newly_affected_60m_probability=p["new_affected_6"].astype(np.float32),
        burnable_probability=burn_prob.astype(np.float32),
        posterior_uncertainty=pred["uncertainty"].astype(np.float32),
        sensor_reliability=pred["sensor_maps"]["reliability"].astype(np.float32),
        sensor_conflict=pred["sensor_maps"]["conflict"].astype(np.float32),
        sensor_conflict_std=pred["sensor_maps"]["conflict_std"].astype(np.float32),
        observation_age_steps=pred["sensor_maps"]["observation_age_steps"].astype(np.float32),
        blackout_mask=pred["sensor_maps"]["blackout_mask"].astype(np.float32),
        recent_source_count=pred["sensor_maps"]["recent_source_count"].astype(np.float32),
        wind_to_u_ms=pred["wx_fields"]["wind_to_u_ms"].astype(np.float32),
        wind_to_v_ms=pred["wx_fields"]["wind_to_v_ms"].astype(np.float32),
        raw_burning_now=pred["raw"]["burning_now"].astype(np.float32),
        raw_affected_now=pred["raw"]["affected_now"].astype(np.float32),
        raw_new_30m=pred["raw"]["new_affected_3"].astype(np.float32),
        raw_new_60m=pred["raw"]["new_affected_6"].astype(np.float32),
        # Also include North-up display variants explicitly tagged
        wind_timeline=pred["wind_timeline"].astype(np.float32),
    )

    # Flat CSV (4,096 rows) for external submission / inspection
    yy, xx = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]
    idxs = (yy * GRID_COLS + xx).ravel()
    csv_df = pd.DataFrame({
        "scenario_id": scenario_id,
        "cutoff_step": cutoff_step,
        "cell_id": [f"C{i:04d}" for i in idxs],
        "row": yy.ravel(),
        "col": xx.ravel(),
        "burning_now_probability": np.round(p["burning_now"].ravel(), 5),
        "affected_now_probability": np.round(p["affected_now"].ravel(), 5),
        "newly_affected_30m_probability": np.round(p["new_affected_3"].ravel(), 5),
        "newly_affected_60m_probability": np.round(p["new_affected_6"].ravel(), 5),
        "burnable_probability": np.round(burn_prob.ravel(), 5),
        "posterior_uncertainty": np.round(pred["uncertainty"].ravel(), 5),
        "sensor_reliability": np.round(pred["sensor_maps"]["reliability"].ravel(), 5),
        "sensor_conflict": pred["sensor_maps"]["conflict"].ravel().astype(np.int32),
        "blackout_mask": pred["sensor_maps"]["blackout_mask"].ravel().astype(np.int32),
    })
    csv_df.to_csv(scen_dir / f"checkpoint_{cutoff_step:02d}_probs.csv", index=False)

    (scen_dir / f"checkpoint_{cutoff_step:02d}_decisions.json").write_text(
        json.dumps(decisions, indent=2), encoding="utf-8",
    )

    audit_full = {
        **pred["audit"],
        "provenance_tag": "simulated",
        "is_blind_scenario": scenario_id != "CAL01",
        "truth_available": scenario_id == "CAL01",
        "expected_counts": {
            "burning_now_sum": round(float(p["burning_now"].sum()), 2),
            "affected_now_sum": round(float(p["affected_now"].sum()), 2),
            "new_30m_sum": round(float(p["new_affected_3"].sum()), 2),
            "new_60m_sum": round(float(p["new_affected_6"].sum()), 2),
            "mean_uncertainty": round(float(pred["uncertainty"].mean()), 4),
        },
        "logical_consistency_violations": {
            "burning_gt_affected": v_ba,
            "new30_gt_new60": v_36,
            "new60_gt_burnable": v_6b,
            "new30_gt_unburned_burnable": v_3a,
        },
        "checkpoint_hashes_verified": {k: v["sha256"][:16] for k, v in artifacts["manifest"].items()},
        "npz_sha256": sha256_file(npz_path),
    }
    (scen_dir / f"checkpoint_{cutoff_step:02d}_audit.json").write_text(
        json.dumps(audit_full, indent=2), encoding="utf-8",
    )
    return audit_full


def run_zero_leakage_mutation_test(
    artifacts: dict[str, Any],
    static: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    res_df: pd.DataFrame,
    burn_prob: np.ndarray,
    ignition_rc: tuple[int, int] | dict[str, tuple[int, int]],
    baseline_preds: dict[tuple[str, int], dict[str, Any]],
    baseline_decisions: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mutate ALL future packets (available_step > cutoff) and inject bogus future event_step
    packets; verify EXACT 0.0 difference on BLIND01 and BLIND02 predictions, prev_cutoff path,
    weather fields (wind_speed, temp, rh), and unit decisions."""
    print("[Leakage Test] Running strict zero-leakage mutation test on BLIND01 & BLIND02...")
    results = []
    rng = np.random.default_rng(12345)
    for scen in ("BLIND01", "BLIND02"):
        ign_rc = ignition_rc[scen] if isinstance(ignition_rc, dict) else ignition_rc
        prev_c = None
        for c in (18, 30, 42, 54, 66):
            th_mut = thermal_df.copy()
            fut_th = (th_mut["scenario_id"] == scen) & (th_mut["available_step"] > c)
            th_mut.loc[fut_th, "thermal_valid"] = 0.99
            th_mut.loc[fut_th, "thermal_value"] = 99.0
            th_mut.loc[fut_th, "is_valid_value"] = True
            # Also inject impossible-chronology packets: available_step <= c, event_step > c!
            bogus_th = th_mut.iloc[:5].copy()
            bogus_th["scenario_id"] = scen
            bogus_th["event_step"] = c + 5
            bogus_th["available_step"] = c
            bogus_th["thermal_valid"] = 0.99
            bogus_th["is_valid_value"] = True
            th_mut = pd.concat([th_mut, bogus_th], ignore_index=True)

            wx_mut = wx_df.copy()
            fut_wx = (wx_mut["scenario_id"] == scen) & (wx_mut["available_step"] > c)
            wx_mut.loc[fut_wx, "wind_to_u_ms"] = 25.0 * rng.choice([-1.0, 1.0])
            wx_mut.loc[fut_wx, "wind_to_v_ms"] = -25.0
            if "wind_speed_ms" in wx_mut.columns:
                wx_mut.loc[fut_wx, "wind_speed_ms"] = 40.0
            if "temp_c_clean" in wx_mut.columns:
                wx_mut.loc[fut_wx, "temp_c_clean"] = 58.0
            if "rh_pct_clean" in wx_mut.columns:
                wx_mut.loc[fut_wx, "rh_pct_clean"] = 5.0

            pred_mut = predict_single_checkpoint(
                scen, c, prev_c, artifacts, static, terrain_df, th_mut, wx_mut, burn_prob, ign_rc,
            )
            base = baseline_preds[(scen, c)]
            diffs = {
                k: float(np.max(np.abs(pred_mut["probs"][k] - base["probs"][k])))
                for k in ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
            }
            # Also check weather fields in output
            wx_diffs = {}
            for wk in ("wind_to_u_ms", "wind_to_v_ms", "wind_speed_ms", "temp_c", "rh_pct"):
                if wk in pred_mut["wx_fields"] and wk in base["wx_fields"]:
                    wx_diffs[wk] = float(np.max(np.abs(
                        np.nan_to_num(pred_mut["wx_fields"][wk], nan=-9999.0)
                        - np.nan_to_num(base["wx_fields"][wk], nan=-9999.0)
                    )))
            # Check unit decisions remain identical
            dec_mut = optimize_containment_plan(res_df, static, pred_mut, c)
            dec_base = baseline_decisions[(scen, c)] if baseline_decisions and (scen, c) in baseline_decisions else optimize_containment_plan(res_df, static, base, c)
            dec_same = (
                json.dumps(dec_mut["units"], sort_keys=True)
                == json.dumps(dec_base["units"], sort_keys=True)
            )
            max_diff = max(max(diffs.values()), max(wx_diffs.values(), default=0.0))
            passed = (max_diff <= 1e-12) and dec_same
            if not passed:
                raise AssertionError(
                    f"TEMPORAL LEAKAGE DETECTED in {scen} cutoff {c}: probs={diffs} wx={wx_diffs} dec_same={dec_same}"
                )
            results.append({
                "scenario_id": scen,
                "cutoff_step": c,
                "prev_cutoff": prev_c,
                "future_thermal_rows_mutated": int(fut_th.sum()),
                "impossible_chronology_rows_injected": 5,
                "future_weather_rows_mutated": int(fut_wx.sum()),
                "max_abs_diff": max_diff,
                "per_map_max_diff": diffs,
                "wx_max_diff": wx_diffs,
                "decisions_identical": dec_same,
                "passed": passed,
            })
            prev_c = c
    print(f"    PASSED {len(results)}/{len(results)} zero-leakage mutation checks (max_abs_diff=0.0, decisions identical)!")
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(r["passed"] for r in results),
        "n_checks": len(results),
        "checks": results,
    }


def main() -> None:
    print("Loading & verifying SHA-256 checksums of locked Blackout checkpoints...")
    artifacts = verify_and_load_artifacts()
    terrain_df = pd.read_csv(PROC_DIR / "terrain_clean.csv")
    thermal_df = pd.read_csv(PROC_DIR / "thermal_packets_clean.csv")
    wx_df = pd.read_csv(PROC_DIR / "weather_packets_clean.csv")
    res_df = pd.read_csv(PROC_DIR / "resources_clean.csv")
    cat_df = pd.read_csv(PROC_DIR / "scenario_catalog.csv")
    ckpt_df = pd.read_csv(PROC_DIR / "checkpoints.csv")

    static = prepare_static_terrain_arrays(terrain_df)
    burn_prob = predict_burnability(artifacts["burn_b"], terrain_df)

    all_audits: dict[str, list[dict[str, Any]]] = {}
    all_decisions: dict[str, list[dict[str, Any]]] = {}
    baseline_preds: dict[tuple[str, int], dict[str, Any]] = {}
    baseline_decisions: dict[tuple[str, int], dict[str, Any]] = {}
    ign_map: dict[str, tuple[int, int]] = {}

    for _, srow in cat_df.iterrows():
        scen = str(srow["scenario_id"])
        ign_id = str(srow["initial_ignition_cell"])
        ign_idx = int(ign_id[1:])
        ign_rc = (ign_idx // GRID_COLS, ign_idx % GRID_COLS)
        ign_map[scen] = ign_rc
        cutoffs = sorted(int(x) for x in ckpt_df.loc[ckpt_df["scenario_id"] == scen, "cutoff_step"].tolist())
        scen_dir = PRED_DIR / scen
        all_audits[scen] = []
        all_decisions[scen] = []
        prev_c = None
        print(f"Running inference & containment optimization for {scen} (cutoffs={cutoffs})...")
        for c in cutoffs:
            pred = predict_single_checkpoint(
                scen, c, prev_c, artifacts, static, terrain_df, thermal_df, wx_df, burn_prob, ign_rc,
            )
            decisions = optimize_containment_plan(res_df, static, pred, c)
            audit = save_checkpoint_outputs(scen_dir, scen, c, pred, decisions, burn_prob, artifacts)
            all_audits[scen].append(audit)
            all_decisions[scen].append(decisions)
            if scen != "CAL01":
                baseline_preds[(scen, c)] = pred
                baseline_decisions[(scen, c)] = decisions
            ec = audit["expected_counts"]
            wa = audit["weather_audit"]
            du = audit["delayed_update_summary"]
            print(
                f"  {scen} t={c:02d} ({c*10:3d}m): wind_to={wa['domain_persist_wind_to_deg']:5.1f}deg "
                f"E[burn]={ec['burning_now_sum']:5.1f} E[aff]={ec['affected_now_sum']:6.1f} "
                f"E[n30]={ec['new_30m_sum']:5.1f} E[n60]={ec['new_60m_sum']:5.1f} "
                f"late_pkts={du['new_delayed_for_past_cutoff']:4d} assigned={decisions['n_units_assigned']}/6"
            )
            prev_c = c

    leak_report = run_zero_leakage_mutation_test(
        artifacts, static, terrain_df, thermal_df, wx_df, res_df, burn_prob, ign_map, baseline_preds, baseline_decisions,
    )
    (METRICS_DIR / "blackout_leakage_verification.json").write_text(
        json.dumps(leak_report, indent=2), encoding="utf-8",
    )
    (METRICS_DIR / "blackout_inference_summary.json").write_text(
        json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "audits": all_audits, "decisions": all_decisions}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE: all 15 checkpoint outputs written under {PRED_DIR}")


if __name__ == "__main__":
    main()
