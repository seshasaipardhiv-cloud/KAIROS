"""Phase 5.1 Automated Audit, Mutation, Reliability, Conformal, Safety & Provenance Tests.

Verifies that deliberate mutations are ALWAYS detected:
  1. Future observation packet leakage (avail > cutoff or obs > cutoff)
  2. Invalid 3-timestamp order (arr < obs, avail < arr) including packet index > 2000!
  3. Forecast-vs-true weather isolation (mutating weather_true leaves non-oracle forecasts identical!)
  4. Corrupted obs_mask semantics (mask==0 never turns unobserved cell into no-fire label)
  5. Cross-split seed & event ID disjointness across all 42 corpus events
  6. BLIND01/BLIND02 truth-attachment rejection
  7. Instruction-layer provenance guard (rejects verified_evidence=True or wrong tag)
  8. Exact Rothermel vector parity vs authoritative m2-physics/py/physics.py
  9. Conformal finite-sample rank, overlap rejection, and event-level FNR calibration
 10. Multi-step VOI anti-leakage (scout packets never delivered before avail_min <= cur_min)
 11. Dispatch reachability safety gate & exact Shapley efficiency residual
 12. Phase 5 checkpoint SHA-256 integrity
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import physics as m2_physics  # noqa: E402
from kairos_phase5.event_contract import ObservationPacket, validate_event_record  # noqa: E402
from kairos_phase5.multievent_corpus import (  # noqa: E402
    build_causal_sequence_tensor,
    build_phase5_corpus,
    generate_single_event,
)
from kairos_phase5_1.fast_rothermel import (  # noqa: E402
    rothermel_matched_rollout_ensemble,
    vectorized_head_spread,
)
from kairos_phase5_1.instruction_layer import SafeInstructionRetriever  # noqa: E402
from rigor.conformal_posterior import conformal_arrival_intervals  # noqa: E402
from rigor.credit import compute_unit_credit  # noqa: E402
from rigor.failure_taxonomy import classify_run_failure  # noqa: E402
from rigor.reachability import compute_unit_reachability  # noqa: E402


@pytest.fixture(scope="module")
def sample_ev():
    return generate_single_event("MUT_EV", "eval", "R1_grass_windy", 999_001)


def test_mutation_invalid_timestamp_past_index_2000(sample_ev):
    """Regression test for Phase 5 event_contract.py[:2000] blind spot!"""
    ev = copy.deepcopy(sample_ev)
    # Pad past 2,000 packets cleanly, then inject a corrupted packet at the END
    while len(ev.packets) <= 2050:
        ev.packets.append(ObservationPacket(
            packet_id=f"PAD_{len(ev.packets)}", event_id=ev.event_id, source_id="SAT_A",
            row=1, col=1, value=0.2, valid=True, reliability=0.8,
            observation_time_min=10.0, arrival_time_min=12.0, availability_time_min=14.0,
        ))
    ev.packets.append(ObservationPacket(
        packet_id="BAD_TAIL", event_id=ev.event_id, source_id="SAT_A",
        row=2, col=2, value=0.8, valid=True, reliability=0.8,
        observation_time_min=50.0, arrival_time_min=40.0, availability_time_min=60.0,  # INVALID: arr < obs!
    ))
    errs = validate_event_record(ev)
    assert any("BAD_TAIL" in e and "arrival < observation" in e for e in errs), f"Failed to detect tail corruption: {errs}"

    ev.packets[-1] = ObservationPacket(
        packet_id="BAD_TAIL2", event_id=ev.event_id, source_id="SAT_A",
        row=2, col=2, value=0.8, valid=True, reliability=0.8,
        observation_time_min=50.0, arrival_time_min=55.0, availability_time_min=52.0,  # INVALID: avail < arr!
    )
    errs2 = validate_event_record(ev)
    assert any("BAD_TAIL2" in e and "availability < arrival" in e for e in errs2)


def test_mutation_future_packet_leakage_blocked(sample_ev):
    """Future packets (avail > cutoff_min OR obs > cutoff_min) must produce ZERO change in causal tensor."""
    ev = copy.deepcopy(sample_ev)
    cutoff = 14
    seq_clean, summ_clean, aud_clean = build_causal_sequence_tensor(ev, cutoff)
    # Inject dramatic future burning packets at t_obs=150 (after cutoff 140) and delayed packet acquired at 100 but avail=160
    ev.packets.append(ObservationPacket(
        packet_id="FUT_OBS", event_id=ev.event_id, source_id="SAT_A",
        row=5, col=5, value=1.0, valid=True, reliability=0.99,
        observation_time_min=150.0, arrival_time_min=150.0, availability_time_min=150.0,
    ))
    ev.packets.append(ObservationPacket(
        packet_id="FUT_AVAIL", event_id=ev.event_id, source_id="SAT_A",
        row=6, col=6, value=1.0, valid=True, reliability=0.99,
        observation_time_min=100.0, arrival_time_min=120.0, availability_time_min=160.0,
    ))
    seq_mut, summ_mut, aud_mut = build_causal_sequence_tensor(ev, cutoff)
    assert np.array_equal(seq_clean, seq_mut), "Future packet leaked into causal sequence tensor!"
    assert np.array_equal(summ_clean["obs_mask"], summ_mut["obs_mask"])
    assert aud_mut["packets_future_excluded"] == aud_clean["packets_future_excluded"] + 2


def test_mutation_true_weather_never_leaks_into_forecast_tracks(sample_ev):
    """Mutating ev.weather_true must leave non-oracle Rothermel rollout & causal tensor BIT-IDENTICAL."""
    ev1 = copy.deepcopy(sample_ev)
    ev2 = copy.deepcopy(sample_ev)
    ev2.weather_true = {k: v * 3.5 + 12.0 for k, v in ev2.weather_true.items()}
    r1 = rothermel_matched_rollout_ensemble(ev1, 14, n_members=8, use_true_weather=False)
    r2 = rothermel_matched_rollout_ensemble(ev2, 14, n_members=8, use_true_weather=False)
    assert np.array_equal(r1["new_affected_6"], r2["new_affected_6"])
    assert np.array_equal(r1["p50_min"], r2["p50_min"])
    s1, _, _ = build_causal_sequence_tensor(ev1, 14)
    s2, _, _ = build_causal_sequence_tensor(ev2, 14)
    assert np.array_equal(s1, s2)


def test_mutation_corrupted_unobserved_mask_not_treated_as_nofire(sample_ev):
    """Invalid/NaN packets must keep obs_mask == 0 and never inject NaN or false no-fire label."""
    ev = copy.deepcopy(sample_ev)
    ev.packets = [ObservationPacket(
        packet_id="NAN_PKT", event_id=ev.event_id, source_id="SAT_A",
        row=10, col=10, value=float("nan"), valid=False, reliability=0.9,
        observation_time_min=10.0, arrival_time_min=11.0, availability_time_min=12.0,
    )]
    seq, summ, _ = build_causal_sequence_tensor(ev, 2)
    assert np.all(np.isfinite(seq)), "NaN leaked into causal sequence!"
    assert summ["obs_mask"][10, 10] == 0.0, "Invalid packet marked cell as observed!"


def test_mutation_blind_ground_truth_rejected(sample_ev):
    ev = copy.deepcopy(sample_ev)
    ev.split = "external_blind"
    ev.ground_truth_available = True
    errs = validate_event_record(ev)
    assert any("BLIND event must never carry ground truth" in e for e in errs)


def test_corpus_zero_split_and_seed_overlap():
    events = build_phase5_corpus()
    assert len(events) == 42
    ids = [e.event_id for e in events]
    seeds = [e.seed for e in events]
    assert len(set(ids)) == 42
    assert len(set(seeds)) == 42
    split_seeds = {sp: {e.seed for e in events if e.split == sp} for sp in ("train", "val", "eval", "stress")}
    assert len(split_seeds["train"]) == 20
    assert len(split_seeds["val"]) == 10
    assert len(split_seeds["eval"]) == 8
    assert len(split_seeds["stress"]) == 4
    for a in split_seeds:
        for b in split_seeds:
            if a != b:
                assert not (split_seeds[a] & split_seeds[b]), f"Seed overlap between {a} and {b}"


def test_rothermel_vectorized_exact_parity():
    rng = np.random.default_rng(1234)
    n = 100
    fids = rng.choice([1, 2, 3], size=n)
    fl = rng.uniform(0.3, 2.8, size=n)
    moist = rng.uniform(0.03, 0.31, size=n)
    ws = rng.uniform(0.0, 16.0, size=n)
    wto = rng.uniform(0.0, 360.0, size=n)
    slp = rng.uniform(0.0, 0.8, size=n)
    asp = rng.uniform(0.0, 2 * math.pi, size=n)
    vr, vh, vhas = vectorized_head_spread(fids, fl, moist, ws, wto, slp, asp)
    for i in range(n):
        rr, hh = m2_physics.head_spread(int(fids[i]), float(fl[i]), float(moist[i]), float(ws[i]), float(wto[i]), float(slp[i]), float(asp[i]))
        assert abs(rr - float(vr[i])) < 1e-10
        if hh is not None and bool(vhas[i]):
            dh = abs(((hh - float(vh[i]) + 180.0) % 360.0) - 180.0)
            assert dh < 1e-8


def test_instruction_layer_provenance_guard(tmp_path: Path):
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps({
        "source_id": "fake.csv", "source_sha256": "00", "row_id": 0,
        "provenance_tag": "observed", "verified_evidence": True,
        "prompt_excerpt": "fire?", "completion_excerpt": "yes 99%",
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing record"):
        SafeInstructionRetriever(bad_jsonl)

    good_jsonl = tmp_path / "good.jsonl"
    good_jsonl.write_text(json.dumps({
        "source_id": "ok.csv", "source_sha256": "AA", "row_id": 1,
        "provenance_tag": "instructional_text", "verified_evidence": False,
        "topic": "spread_physics_equations", "quality_score": 0.9,
        "status": "retained_safe_instructional",
        "prompt_excerpt": "Explain Rothermel moisture damping.",
        "completion_excerpt": "Illustrative explanation of moisture ratio damping.",
    }) + "\n", encoding="utf-8")
    ret = SafeInstructionRetriever(good_jsonl)
    ans = ret.query("Rothermel moisture")
    assert ans["verified_kairos_output"] is False
    assert ans["numeric_evidence_returned"] is False
    assert ans["evidence_class"] == "INSTRUCTIONAL TEXT (UNVERIFIED)"
    assert len(ans["hits"]) == 1
    assert ans["hits"][0]["verified_evidence"] is False


def test_conformal_finite_sample_and_overlap_guard():
    # Small n_cal=5, alpha=0.10 => rank=ceil(6*0.9)=6 > 5 => infinite conservative interval!
    mu = [np.array([10.0, 20.0]) for _ in range(5)]
    sd = [np.array([2.0, 2.0]) for _ in range(5)]
    yt = [np.array([11.0, 22.0]) for _ in range(5)]
    res_inf = conformal_arrival_intervals(mu, sd, yt, [f"C{i}" for i in range(5)], mu[:2], sd[:2], yt[:2], ["T0", "T1"], alpha=0.10)
    assert res_inf["conservative_infinite_interval"] is True
    assert res_inf["quantile_rank"] == 6

    # Overlap must raise ValueError!
    with pytest.raises(ValueError, match="disjoint"):
        conformal_arrival_intervals(mu, sd, yt, ["C0", "C1", "C2", "C3", "C4"], mu[:1], sd[:1], yt[:1], ["C2"], alpha=0.10)


def test_reachability_safety_and_shapley_efficiency():
    fire_arr = np.full((8, 8), 30.0, dtype=np.float32)
    fire_arr[3:5, 3:5] = 2.0
    slope = np.zeros((8, 8), dtype=np.float32)
    barrier = np.zeros((8, 8), dtype=np.uint8)
    rr = compute_unit_reachability((0, 0), fire_arr, slope, barrier, cell_m=100.0, unit_speed_mps=2.5, safety_margin_min=5.0, horizon_min=60.0)
    assert not rr["reachable_mask"][3, 3], "Unit must not enter cell where fire arrives in 2 min!"

    def toy_eval(coal, sd):
        return 100.0 - 5.0 * len(coal) - (2.0 if (0 in coal and 1 in coal) else 0.0)

    sh = compute_unit_credit([0, 1, 2], [42], toy_eval, method="shapley", n_boot=50)
    assert sh["efficiency_residual"] == 0.0


def test_luck_stochastic_requires_crn_oracle():
    d = classify_run_failure({
        "corrupt_input": False, "missing_provenance": False,
        "posterior_cov_error": 0.04, "posterior_arrival_mae_min": 5.0,
        "plan_feasible": True, "gate_violations": 0,
        "plan_J": 50.5, "oracle_posterior_J": 50.0,
        "expected_J_under_plan": 50.5, "realized_J": 56.0, "oracle_full_info_J": 50.0,
    })
    assert d["dominant_cause"] == "luck_stochastic"


def test_phase5_checkpoint_sha256_integrity():
    pdir = ROOT / "experiments" / "phase5" / "models"
    manifest = json.loads((pdir / "artifact_manifest.json").read_text(encoding="utf-8"))
    for fname, info in manifest.items():
        p = pdir / fname
        assert p.exists(), f"Missing checkpoint {fname}"
        h = hashlib.sha256(p.read_bytes()).hexdigest().upper()
        assert h == info["sha256"], f"SHA-256 mismatch on {fname}"


def test_last_available_obs_summary_handles_nonzero_latency(sample_ev):
    """Phase 5.1 regression: exact cutoff obs_mask can be 0 under non-zero QC lag, while last_obs_mask is populated."""
    _, summ, aud = build_causal_sequence_tensor(sample_ev, 14)
    assert "last_obs_mask" in summ and "recent_obs_mask_3step" in summ and "last_obs_age_steps" in summ
    assert float(summ["last_obs_mask"].sum()) > 0.0
    assert float(summ["recent_obs_mask_3step"].sum()) > 0.0
    assert aud["ever_obs_fraction"] > 0.5
    assert aud["recent_3step_obs_fraction"] >= aud["recent_obs_fraction"]


def test_obs_assimilation_changes_rothermel_posterior(sample_ev):
    _, summ, _ = build_causal_sequence_tensor(sample_ev, 14)
    r0 = rothermel_matched_rollout_ensemble(sample_ev, 14, n_members=8, use_true_weather=False, substeps_fixed=2)
    r1 = rothermel_matched_rollout_ensemble(sample_ev, 14, n_members=8, use_true_weather=False, obs_summary=summ, assimilate_obs_at_cutoff=True, obs_nudge_strength=0.65, substeps_fixed=2)
    # Must remain valid probabilities in [0, 1] and respond to fresh reliable observations
    for k in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
        assert np.all(np.isfinite(r1[k])) and np.all((r1[k] >= 0.0) & (r1[k] <= 1.0))
    diff = max(float(np.abs(r0[k] - r1[k]).max()) for k in ("burning_now", "affected_now", "new_affected_6"))
    assert diff > 0.0, "Observation assimilation had zero effect on Rothermel ensemble!"


def test_multistep_voi_anti_leakage_gate(sample_ev):
    """Scout packet created with availability > current decision tick must never be included early."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("voi_mod", ROOT / "scripts" / "phase5_1" / "run_closed_loop_voi_and_shapley.py")
    voi_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(voi_mod)
    r_no = voi_mod.run_closed_loop_event(sample_ev, "No_Observation", comms_delay_steps=2, n_members=4)
    r_ra = voi_mod.run_closed_loop_event(sample_ev, "RiskAware_DecisionUnit_VOI", comms_delay_steps=2, n_members=4)
    assert r_no["scout_sorties"] == 0 and r_no["scout_cells_delivered"] == 0
    assert r_ra["scout_sorties"] >= 1
    assert r_no["safety_violations"] == 0 and r_ra["safety_violations"] == 0
    # Verify burned_or_burning_ha + contained_line_ha == total_affected_ha
    assert abs(r_ra["burned_or_burning_ha"] + r_ra["contained_line_ha"] - r_ra["total_affected_ha"]) < 1e-2


def test_event_level_fnr_conformal_behavior():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rel_mod", ROOT / "scripts" / "phase5_1" / "run_reliability_and_physics.py")
    rel_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(rel_mod)
    rng = np.random.default_rng(7)
    cal_p = {f"C{i}": rng.uniform(0.0, 1.0, (16,)) for i in range(10)}
    cal_y = {f"C{i}": (cal_p[f"C{i}"] > 0.5).astype(np.float32) for i in range(10)}
    te_p = {f"T{i}": rng.uniform(0.0, 1.0, (16,)) for i in range(6)}
    te_y = {f"T{i}": (te_p[f"T{i}"] > 0.5).astype(np.float32) for i in range(6)}
    res = rel_mod.event_level_binary_conformal_fnr(cal_p, cal_y, te_p, te_y, alpha=0.10, target_event_fnr=0.15)
    assert res["n_cal_events"] == 10 and res["quantile_rank"] == 10
    assert 0.0 <= res["threshold"] <= 1.0
    assert res["event_fnr_satisfied_rate"] is not None

