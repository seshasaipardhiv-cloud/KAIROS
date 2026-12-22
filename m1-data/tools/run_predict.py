#!/usr/bin/env python3
"""CLI for S9-S10: leak-free train, in-fold calibration, event-disjoint conformal, model cards & risk map."""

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
    fit_calibrator,
    generate_model_card,
    split_conformal_risk_control,
)
from witness_data.predict.features import build_feature_matrix
from witness_data.predict.models import (
    make_model_pipeline,
    physics_hazard_index,
    train_and_evaluate_cv,
)
from witness_data.predict.splits import whole_event_splits
from witness_data.synthetic import make_synthetic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train calibrated wildfire risk models and emit ArrivalFields risk map.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default_grid.yaml"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--cards", default=str(ROOT / "docs" / "model_cards"))
    parser.add_argument("--calibration", choices=("isotonic", "platt"), default="isotonic")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--n-events", type=int, default=4)
    args = parser.parse_args(argv)

    if args.n_events < 3:
        raise ValueError("--n-events must be >= 3 (at least 2 dev/cal events + 1 strictly held-out test event)")
    if not (0.0 < float(args.alpha) < 1.0):
        raise ValueError(f"--alpha must be in (0, 1), got {args.alpha}")

    cfg = load_pipeline_config(args.config)
    grid = cfg.grid
    out = Path(args.out)
    cards_dir = Path(args.cards)
    out.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Derive weather_step and cutoff_step dynamically from configured duration_steps (never hardcoded)
    ev_steps = max(4, cfg.weather.duration_steps // 4)
    weather_step = min(ev_steps - 1, max(0, ev_steps // 4))
    cutoff_step = min(ev_steps - 1, max(weather_step, ev_steps // 2))

    X_list, y_list, e_list = [], [], []
    feature_names: list[str] = []
    feature_meta: dict = {}
    with tempfile.TemporaryDirectory() as td:
        for i in range(args.n_events):
            ev_dir = Path(td) / f"ev_{i}"
            make_synthetic(
                seed=cfg.seed + i * 101,
                rows=grid.rows,
                cols=grid.cols,
                cell_m=grid.cell_m,
                dt_min=grid.dt_min,
                duration_steps=ev_steps,
                crs=grid.crs,
                out_dir=ev_dir,
            )
            land = load_npz_dict(ev_dir / "Landscape.npz")
            wea = load_npz_dict(ev_dir / "Weather.npz")
            X_ev, names, fmeta = build_feature_matrix(
                land,
                wea,
                cell_m=grid.cell_m,
                weather_step=weather_step,
                cutoff_step=cutoff_step,
            )
            hazard, _ = physics_hazard_index(land, wea, weather_step=weather_step)
            rng = np.random.Generator(np.random.PCG64(cfg.seed + i * 101))
            y_ev = (hazard.ravel() + rng.normal(0.0, 0.03, size=hazard.size) > float(np.median(hazard))).astype(np.int32)
            X_list.append(X_ev)
            y_list.append(y_ev)
            e_list.append(np.full(y_ev.size, f"syn_ev_{i}", dtype=object))
            feature_names, feature_meta = names, fmeta

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    e_all = np.concatenate(e_list)

    # STRICT HOLD-OUT: isolate final test event BEFORE any model fitting or calibration!
    held_out_id = f"syn_ev_{args.n_events - 1}"
    dev_mask = e_all != held_out_id
    test_mask = e_all == held_out_id

    X_dev, y_dev, e_dev = X_all[dev_mask], y_all[dev_mask], e_all[dev_mask]
    X_test, y_test, e_test = X_all[test_mask], y_all[test_mask], e_all[test_mask]

    # Whole-event CV strictly on dev/calibration events (never touches held_out_id)
    dev_folds = whole_event_splits(e_dev)
    cv_res = train_and_evaluate_cv(X_dev, y_dev, dev_folds, feature_names, feature_meta, seed=cfg.seed)

    cards_written: list[Path] = []
    for mkey in ("logistic_baseline", "gradient_boosting"):
        mres = cv_res["models"][mkey]
        # In-fold calibration strictly within dev events
        cal = calibrate_in_fold(mres["oof_prob"], y_dev, dev_folds, method=args.calibration)

        # Fit final base model on ALL dev events + calibrator on dev OOF probs; predict held-out test event
        final_pipe = make_model_pipeline(mkey, seed=cfg.seed)
        final_pipe.fit(X_dev, y_dev)
        test_raw_prob = final_pipe.predict_proba(X_test)[:, 1]
        final_cal = fit_calibrator(mres["oof_prob"], y_dev, method=args.calibration, seed=cfg.seed)
        test_cal_prob = final_cal(test_raw_prob).astype(np.float32)

        # Zero leakage: cal probs never saw held_out_id in base training or calibration
        conf = split_conformal_risk_control(
            cal["cal_prob"],
            y_dev,
            e_dev,
            test_cal_prob,
            y_test,
            e_test,
            alpha=args.alpha,
        )
        metrics = {
            "pr_auc": mres["pr_auc"],
            "roc_auc": mres["roc_auc"],
            "brier_before_cal": cal["brier_before"],
            "brier_after_cal": cal["brier_after"],
            "ece_before_cal": cal["ece_before"],
            "ece_after_cal": cal["ece_after"],
            "n_dev_events": int(args.n_events - 1),
            "n_test_events": 1,
            "n_dev_samples": int(y_dev.size),
            "n_test_samples": int(y_test.size),
            "weather_step": int(weather_step),
            "cutoff_step": int(cutoff_step),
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
                "Trained and calibrated strictly on offline synthetic dev events (`tag=simulated`). "
                f"Event `{held_out_id}` was strictly held out prior to model training, calibration, "
                "and split-conformal evaluation. Identical whole-event CV folds used for baseline vs GBDT."
            ),
        )
        cards_written.append(card)
        if mkey == "gradient_boosting":
            # Tag matches training data provenance ('simulated')
            emit_risk_arrival_fields(
                out_dir=out,
                burn_prob=test_cal_prob.reshape(grid.shape),
                model_name=mkey,
                calibration_method=args.calibration,
                tag="simulated",
            )

    print(f"Wrote risk map to {out / 'RiskArrivalFields.npz'} and {len(cards_written)} model cards to {cards_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
