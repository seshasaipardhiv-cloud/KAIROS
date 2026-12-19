#!/usr/bin/env python3
"""CLI for S9-S10: train baseline/GBDT models, calibrate in-fold, run split-conformal, generate cards & risk map."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.config import load_pipeline_config
from witness_data.contract import load_npz_dict
from witness_data.predict.calibration import (
    calibrate_in_fold,
    emit_risk_arrival_fields,
    generate_model_card,
    split_conformal_risk_control,
)
from witness_data.predict.features import build_feature_matrix
from witness_data.predict.models import physics_hazard_index, train_and_evaluate_cv
from witness_data.predict.splits import spatial_block_splits, whole_event_splits
from witness_data.synthetic import make_synthetic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train calibrated wildfire risk models and emit ArrivalFields risk map.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default_grid.yaml"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--cards", default=str(ROOT / "docs" / "model_cards"))
    parser.add_argument("--calibration", choices=("isotonic", "platt"), default="isotonic")
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.config)
    grid = cfg.grid
    out = Path(args.out)
    cards_dir = Path(args.cards)
    out.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Generate 4 independent synthetic events (explicitly tagged simulated) for event-disjoint calibration & CV
    X_list, y_list, e_list = [], [], []
    last_land = None
    last_wea = None
    feature_names: list[str] = []
    feature_meta: dict = {}
    with tempfile.TemporaryDirectory() as td:
        for i in range(4):
            ev_dir = Path(td) / f"ev_{i}"
            make_synthetic(
                seed=cfg.seed + i * 101,
                rows=grid.rows,
                cols=grid.cols,
                cell_m=grid.cell_m,
                dt_min=grid.dt_min,
                duration_steps=max(16, cfg.weather.duration_steps // 4),
                crs=grid.crs,
                out_dir=ev_dir,
            )
            land = load_npz_dict(ev_dir / "Landscape.npz")
            wea = load_npz_dict(ev_dir / "Weather.npz")
            X_ev, names, fmeta = build_feature_matrix(land, wea, cell_m=grid.cell_m, weather_step=4, cutoff_step=8)
            hazard, _ = physics_hazard_index(land, wea, weather_step=4)
            rng = np.random.Generator(np.random.PCG64(cfg.seed + i * 101))
            y_ev = (hazard.ravel() + rng.normal(0.0, 0.03, size=hazard.size) > float(np.median(hazard))).astype(np.int32)
            X_list.append(X_ev)
            y_list.append(y_ev)
            e_list.append(np.full(y_ev.size, f"syn_ev_{i}", dtype=object))
            last_land, last_wea = land, wea
            feature_names, feature_meta = names, fmeta

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    e_all = np.concatenate(e_list)
    ev_folds = whole_event_splits(e_all)

    # Train both baseline & GBDT on identical event-disjoint folds
    cv_res = train_and_evaluate_cv(X_all, y_all, ev_folds, feature_names, feature_meta, seed=cfg.seed)

    # Also verify spatial-block CV helper runs cleanly using configured block dims
    _sp_folds = spatial_block_splits(grid.shape, cfg.spatial_cv.block_rows, cfg.spatial_cv.block_cols)

    cards_written: list[Path] = []
    for mkey in ("logistic_baseline", "gradient_boosting"):
        mres = cv_res["models"][mkey]
        cal = calibrate_in_fold(mres["oof_prob"], y_all, ev_folds, method=args.calibration)
        # Event-disjoint split-conformal: calibrate on events 0,1,2 and test on event 3
        cal_mask = e_all != "syn_ev_3"
        te_mask = e_all == "syn_ev_3"
        conf = split_conformal_risk_control(
            cal["cal_prob"][cal_mask],
            y_all[cal_mask],
            e_all[cal_mask],
            cal["cal_prob"][te_mask],
            y_all[te_mask],
            e_all[te_mask],
            alpha=args.alpha,
        )
        metrics = {
            "pr_auc": mres["pr_auc"],
            "roc_auc": mres["roc_auc"],
            "brier_before_cal": cal["brier_before"],
            "brier_after_cal": cal["brier_after"],
            "ece_before_cal": cal["ece_before"],
            "ece_after_cal": cal["ece_after"],
            "n_events": 4,
            "n_samples": int(y_all.size),
        }
        card = generate_model_card(
            out_path=cards_dir / f"{mkey}.md",
            model_name=f"WITNESS M1 {mkey}",
            metrics=metrics,
            conformal=conf,
            tag="simulated",
            calibration_method=args.calibration,
            feature_names=feature_names,
            extra_notes=(
                "Trained and evaluated strictly on offline synthetic events (`tag=simulated`). "
                "Identical whole-event CV folds used for logistic baseline and gradient boosting comparison."
            ),
        )
        cards_written.append(card)
        if mkey == "gradient_boosting":
            # Emit Landscape-aligned ArrivalFields-compatible risk map for event 3
            te_map = cal["cal_prob"][te_mask].reshape(grid.shape)
            emit_risk_arrival_fields(
                out_dir=out,
                burn_prob=te_map,
                model_name=mkey,
                calibration_method=args.calibration,
                tag="derived",
            )

    print(f"Wrote risk map to {out / 'RiskArrivalFields.npz'} and {len(cards_written)} model cards to {cards_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
