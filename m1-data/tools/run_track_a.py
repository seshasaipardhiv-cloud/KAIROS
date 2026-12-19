#!/usr/bin/env python3
"""CLI for S8 Track A data-only scoring using synthetic offline event stand-ins (tag=simulated)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.config import load_pipeline_config
from witness_data.events.loaders import make_synthetic_event_standins
from witness_data.events.scoring import score_event_track_a, split_events_disjoint, split_events_forward_in_time
from witness_data.hashing import write_json_canonical


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run S8 Track A observation-space scoring.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default_grid.yaml"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.config)
    events = make_synthetic_event_standins(cfg.seed, cfg.grid.shape, cfg.grid.cell_m)
    scores = [
        score_event_track_a(ev.truth_fine_mask.astype(np.float32), ev, fine_cell_m=cfg.grid.cell_m, seed=cfg.seed)
        for ev in events
        if ev.truth_fine_mask is not None
    ]
    tr_d, te_d = split_events_disjoint(events, test_fraction=0.5, seed=cfg.seed)
    tr_t, te_t = split_events_forward_in_time(events, test_fraction=0.5)
    payload = {
        "schema": "witness_m1_track_a_v1",
        "tag": "simulated",
        "note": "Offline synthetic event stand-ins tagged simulated; no real satellite data fetched.",
        "event_disjoint_split": {"train": [e.event_id for e in tr_d], "test": [e.event_id for e in te_d]},
        "forward_in_time_split": {"train": [e.event_id for e in tr_t], "test": [e.event_id for e in te_t]},
        "scores": scores,
    }
    out_path = write_json_canonical(Path(args.out) / "track_a_scores.json", payload)
    print(f"Wrote Track A scores ({len(scores)} simulated events) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
