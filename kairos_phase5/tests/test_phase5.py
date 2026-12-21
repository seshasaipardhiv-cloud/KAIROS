"""Unit & integration tests for KAIROS Phase 5 (L1-L7, zero-leakage, safety, Shapley)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kairos_phase5.event_contract import (  # noqa: E402
    ObservationPacket,
    blackout_scenario_to_unified_event,
    validate_event_record,
)
from kairos_phase5.multievent_corpus import (  # noqa: E402
    build_causal_sequence_tensor,
    generate_single_event,
)
from kairos_phase5.temporal_models import ConvLSTM4Head, TempAttnCNN4Head, enforce_consistency_4  # noqa: E402
from rigor.conformal_posterior import conformal_arrival_intervals  # noqa: E402
from rigor.credit import compute_unit_credit  # noqa: E402
from rigor.reachability import compute_unit_reachability  # noqa: E402


def test_event_three_timestamp_semantics_and_zero_leakage() -> None:
    ev = generate_single_event("TEST_EV", "eval", "R1_grass_windy", seed=999_001)
    assert validate_event_record(ev) == []
    for p in ev.packets:
        assert p.observation_time_min <= p.arrival_time_min <= p.availability_time_min

    # Mutate all packets available strictly AFTER cutoff_step=14 (140 min)
    cutoff = 14
    seq0, _, aud0 = build_causal_sequence_tensor(ev, cutoff)
    ev.packets = [
        ObservationPacket(
            **{
                **p.__dict__,
                "value": 0.99 if p.availability_time_min > cutoff * ev.dt_min else p.value,
                "valid": True if p.availability_time_min > cutoff * ev.dt_min else p.valid,
            }
        )
        for p in ev.packets
    ]
    seq1, _, aud1 = build_causal_sequence_tensor(ev, cutoff)
    assert np.max(np.abs(seq1 - seq0)) == 0.0
    assert aud0["packets_future_excluded"] == aud1["packets_future_excluded"] > 0


def test_blind_adapter_never_exposes_truth() -> None:
    proc = ROOT / "data" / "blackout" / "processed"
    if not (proc / "terrain_clean.csv").exists():
        pytest.skip("Local Blackout processed CSVs absent")
    tdf = pd.read_csv(proc / "terrain_clean.csv")
    thdf = pd.read_csv(proc / "thermal_packets_clean.csv")
    wxdf = pd.read_csv(proc / "weather_packets_clean.csv")
    ev = blackout_scenario_to_unified_event("BLIND01", tdf, thdf, wxdf, max_packets=500)
    assert ev.split == "external_blind"
    assert ev.ground_truth_available is False
    assert ev.truth_state_t is None
    assert validate_event_record(ev) == []


def test_temporal_architectures_and_consistency() -> None:
    import torch

    x = torch.randn(2, 6, 20, 32, 32)
    for model in (ConvLSTM4Head(), TempAttnCNN4Head()):
        y = model(x)
        assert y.shape == (2, 4, 32, 32)
        p = torch.sigmoid(y).detach().numpy()
        nb = np.zeros((32, 32), dtype=np.uint8)
        nb[0, 0] = 1
        pc = enforce_consistency_4(p, nb)
        assert np.all(pc[:, 0] <= pc[:, 1] + 1e-6)
        assert np.all(pc[:, 2] <= pc[:, 3] + 1e-6)
        assert np.all(pc[:, :, 0, 0] == 0.0)


def test_conformal_disjoint_and_shapley_efficiency() -> None:
    with pytest.raises(ValueError):
        conformal_arrival_intervals(
            [np.zeros((4, 4))], [np.ones((4, 4))], [np.zeros((4, 4))], ["E1"],
            [np.zeros((4, 4))], [np.ones((4, 4))], [np.zeros((4, 4))], ["E1"],
            alpha=0.1,
        )
    res = compute_unit_credit(
        [0, 1, 2], [1, 2],
        lambda coal, sd: 10.0 - 2.0 * len(coal) - (1.0 if 0 in coal else 0.0),
        method="auto",
    )
    assert abs(res["efficiency_residual"]) < 1e-9


def test_reachability_safety_margin() -> None:
    fire_arr = np.full((8, 8), 5.0, dtype=np.float32)
    fire_arr[0, 0] = 100.0
    slope = np.zeros((8, 8), dtype=np.float32)
    barrier = np.zeros((8, 8), dtype=np.uint8)
    res = compute_unit_reachability(
        (0, 0), fire_arr, slope, barrier,
        cell_m=100.0, unit_speed_mps=2.0, safety_margin_min=5.0,
    )
    assert bool(res["reachable_mask"][0, 0]) is True
    assert bool(res["reachable_mask"][0, 1]) is False
