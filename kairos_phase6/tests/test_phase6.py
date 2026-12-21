"""Phase 6 regression & evaluation-integrity tests (leakage, splits, PF, conformal)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kairos_phase6.pf_recovery import run_arm


def test_phase5_2_splits_remain_disjoint_and_frozen() -> None:
    cat = pd.read_csv(ROOT / "experiments" / "phase5_2" / "metrics" / "real_events_catalog.csv")
    pt = cat[cat["dataset_id"] == "pt_firesprd_v2"]
    tr = set(pt[pt["split"] == "train"]["event_id"])
    ca = set(pt[pt["split"] == "cal"]["event_id"])
    ev = set(pt[pt["split"] == "eval"]["event_id"])
    assert len(tr & ca) == 0 and len(tr & ev) == 0 and len(ca & ev) == 0
    assert len(cat) == cat["event_id"].nunique()


def test_phase6_results_and_bundle_consistent() -> None:
    p6_path = ROOT / "experiments" / "phase6" / "metrics" / "phase6_results.json"
    d6_path = ROOT / "m4-platform" / "dist" / "phase6_data.json"
    assert p6_path.is_file() and d6_path.is_file()
    p6 = json.loads(p6_path.read_text(encoding="utf-8"))
    d6 = json.loads(d6_path.read_text(encoding="utf-8"))
    assert p6["gates"]["G1_baseline_reproduction"]["data"]["reproduced_exact"] is True
    assert d6["g6_gpu"]["gpu_training_verified"] is False
    assert "NOT REAL-TIME OPERATIONAL" in d6["status_dimensions"]["operational_status"]


def test_pf_recovery_arm_deterministic_and_finite() -> None:
    r1 = run_arm(
        "smoke_rejuv", assimilate=True, n_members=16, obs_sigma=0.35,
        resample_thr=0.35, rejuv_ws_std=0.20, rejuv_wd_std=7.5, arrival_prob_thr=0.50,
    )
    r2 = run_arm(
        "smoke_rejuv", assimilate=True, n_members=16, obs_sigma=0.35,
        resample_thr=0.35, rejuv_ws_std=0.20, rejuv_wd_std=7.5, arrival_prob_thr=0.50,
    )
    assert r1["active_iou_mean"] == r2["active_iou_mean"]
    assert r1["arrival_mae_min_mean"] == r2["arrival_mae_min_mean"]
    assert 0.0 <= r1["active_iou_mean"] <= 1.0
    assert np.isfinite(r1["arrival_mae_min_mean"])
    assert 0.0 < r1["diversity_unique_frac_mean"] <= 1.0
