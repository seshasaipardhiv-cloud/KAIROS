"""Unified Event Dataset Contract (Phase 5, compatible with CONTRACT_v0.1 & THE BLACKOUT).

Enforces strict three-timestamp evidence semantics:
    observation_time_min <= arrival_time_min <= availability_time_min
An observation may NEVER influence an inference before `availability_time_min <= decision_time_min`.
Preserves exact provenance tags: observed | derived | forecast | simulated.
Unobserved cells (mask == 0) are NEVER treated as no-fire labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

ProvenanceTag = Literal["observed", "derived", "forecast", "simulated"]
BLACKOUT_TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
VALID_ACTIONS = ("move", "build_line", "drop", "direct_attack", "observe", "hold")


@dataclass(frozen=True)
class ObservationPacket:
    """Single sensor packet with strict 3-timestamp semantics."""
    packet_id: str
    event_id: str
    source_id: str
    row: int
    col: int
    value: float                  # normalized [0, 1] or NaN if invalid/missing
    valid: bool
    reliability: float            # [0, 1]
    observation_time_min: float   # physical event acquisition time
    arrival_time_min: float       # network ingestion arrival time (>= obs_time)
    availability_time_min: float  # QC-decoded availability time (>= arrival_time)
    provenance_tag: ProvenanceTag = "simulated"


@dataclass
class UnifiedEventRecord:
    """Canonical multi-event wildfire container shared across L1-L7."""
    event_id: str
    split: str                                 # train | val | eval | stress | external_cal | external_blind
    regime: str                                # biome/wind-shift regime identifier
    provenance_tag: ProvenanceTag              # explicit: never present simulated as observed
    rows: int
    cols: int
    cell_m: float
    dt_min: float
    n_steps: int
    orientation: str                           # "row0_north" (CONTRACT_v0.1) | "row0_south_ym_north" (Blackout raw)
    seed: int
    landscape: dict[str, np.ndarray]           # elevation_m, slope_rad, aspect_rad, fuel_id, fuel_load_kgm2, m_dead, non_burnable, asset_value
    weather_forecast: dict[str, np.ndarray]    # as-of available forecast (wind_speed_ms, wind_to_deg, u, v, rh_pct, temp_c)
    weather_true: dict[str, np.ndarray] | None # None for blind/real events lacking true weather
    ignition_rc: tuple[int, int]
    checkpoints: list[int]
    packets: list[ObservationPacket] = field(default_factory=list)
    ground_truth_available: bool = False
    # Optional truth tensors (T, rows, cols) when ground_truth_available is True; ALWAYS None for BLIND01/BLIND02!
    truth_state_t: np.ndarray | None = None
    truth_arrival_min: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def validate_event_record(ev: UnifiedEventRecord) -> list[str]:
    """Validate contract, orientation, target availability, and strict 3-timestamp invariants."""
    errors: list[str] = []
    if ev.rows <= 0 or ev.cols <= 0 or ev.cell_m <= 0 or ev.dt_min <= 0:
        errors.append("Invalid grid geometry")
    if ev.provenance_tag not in ("observed", "derived", "forecast", "simulated"):
        errors.append(f"Invalid provenance_tag: {ev.provenance_tag}")
    if ev.split == "external_blind" and (ev.ground_truth_available or ev.truth_state_t is not None):
        errors.append("BLIND event must never carry ground truth")
    if ev.ground_truth_available and ev.truth_state_t is None:
        errors.append("ground_truth_available=True requires truth_state_t")
    if ev.truth_state_t is not None and ev.truth_state_t.shape != (ev.n_steps, ev.rows, ev.cols):
        errors.append(f"truth_state_t shape mismatch: {ev.truth_state_t.shape}")
    for p in ev.packets:  # Phase 5.1 fix: validate ALL packets, not just first 2000!
        if p.arrival_time_min < p.observation_time_min - 1e-9:
            errors.append(f"Packet {p.packet_id}: arrival < observation")
            break
        if p.availability_time_min < p.arrival_time_min - 1e-9:
            errors.append(f"Packet {p.packet_id}: availability < arrival")
            break
    for k in ("elevation_m", "slope_rad", "fuel_load_kgm2", "m_dead", "non_burnable"):
        if k not in ev.landscape:
            errors.append(f"Missing landscape layer: {k}")
        elif ev.landscape[k].shape != (ev.rows, ev.cols):
            errors.append(f"Landscape layer {k} shape mismatch")
    return errors


def extract_four_targets(state_t: np.ndarray, cutoff_step: int, non_burnable: np.ndarray) -> dict[str, np.ndarray]:
    """Derive exact 4 Blackout targets from contract SimState sequence {0,1,2,3,4}.

    Preserves exact semantics:
      - burning_now: state[t] == 1
      - affected_now: state[t] in {1, 2, 3}
      - new_affected_3: unaffected at t AND affected at t+3 (30 min @ dt=10m)
      - new_affected_6: unaffected at t AND affected at t+6 (60 min @ dt=10m)
    """
    T = state_t.shape[0]
    if cutoff_step + 6 >= T:
        raise ValueError(f"cutoff_step={cutoff_step} + 6 exceeds T={T}")
    burnable = (non_burnable == 0).astype(np.float32)
    s0 = state_t[cutoff_step]
    s3 = state_t[cutoff_step + 3]
    s6 = state_t[cutoff_step + 6]
    burning_now = ((s0 == 1)).astype(np.float32) * burnable
    affected_now = np.isin(s0, (1, 2, 3)).astype(np.float32) * burnable
    aff3 = np.isin(s3, (1, 2, 3)).astype(np.float32) * burnable
    aff6 = np.isin(s6, (1, 2, 3)).astype(np.float32) * burnable
    new3 = ((affected_now == 0) & (aff3 == 1)).astype(np.float32) * burnable
    new6 = ((affected_now == 0) & (aff6 == 1)).astype(np.float32) * burnable
    return {
        "burning_now": burning_now,
        "affected_now": affected_now,
        "new_affected_3": new3,
        "new_affected_6": new6,
        "burnable": burnable,
    }


def blackout_scenario_to_unified_event(
    scenario_id: str,
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    cal_df: pd.DataFrame | None = None,
    *,
    max_packets: int | None = None,
) -> UnifiedEventRecord:
    """Adapt a supplied THE BLACKOUT scenario into UnifiedEventRecord without modifying source data.

    BLIND01 & BLIND02 strictly get split='external_blind', ground_truth_available=False, truth=None.
    Maps Blackout (event_step, available_step) onto explicit 3-timestamp semantics:
      obs = event_step * 10 min, arr = (event_step + 0.5*delay)*10 min, avail = available_step * 10 min.
    """
    is_blind = scenario_id != "CAL01"
    tdf = terrain_df.sort_values("cell_idx")
    rows, cols, dt_min = 64, 64, 10.0
    elev = tdf["elevation_m"].to_numpy(dtype=np.float32).reshape(rows, cols)
    slope = tdf["slope_rad"].to_numpy(dtype=np.float32).reshape(rows, cols)
    aspect = tdf["aspect_rad"].to_numpy(dtype=np.float32).reshape(rows, cols)
    fd = np.nan_to_num(tdf["fuel_density_clean"].to_numpy(dtype=np.float32), nan=0.5).reshape(rows, cols)
    fm = np.nan_to_num(tdf["fuel_moisture_clean"].to_numpy(dtype=np.float32), nan=0.24).reshape(rows, cols)
    lc = tdf["land_cover"].to_numpy()
    non_burn = (lc == "rock").astype(np.uint8).reshape(rows, cols)
    fid_map = {"grass": 1, "shrub": 2, "forest": 3, "rock": 1}
    fuel_id = np.array([fid_map.get(str(x), 2) for x in lc], dtype=np.int16).reshape(rows, cols)

    # Weather as-of per-step median (strictly from valid weather_packets)
    T = 73
    ws_arr = np.full(T, 6.0, dtype=np.float32)
    u_arr = np.zeros(T, dtype=np.float32)
    v_arr = np.zeros(T, dtype=np.float32)
    rh_arr = np.full(T, 45.0, dtype=np.float32)
    temp_arr = np.full(T, 25.0, dtype=np.float32)
    ws = wx_df[(wx_df["scenario_id"] == scenario_id) & wx_df["ws_is_valid"] & wx_df["dir_is_valid"]]
    if len(ws):
        grp = ws.groupby("event_step")[["wind_to_u_ms", "wind_to_v_ms", "humidity_pct_clean", "temp_c_clean"]].median()
        idx_obs = grp.index.to_numpy(dtype=int)
        all_t = np.arange(T)
        u_arr = np.interp(all_t, idx_obs, grp["wind_to_u_ms"].fillna(0.0).to_numpy()).astype(np.float32)
        v_arr = np.interp(all_t, idx_obs, grp["wind_to_v_ms"].fillna(0.0).to_numpy()).astype(np.float32)
        ws_arr = np.hypot(u_arr, v_arr).astype(np.float32)
        rh_arr = np.interp(all_t, idx_obs, grp["humidity_pct_clean"].fillna(45.0).to_numpy()).astype(np.float32)
        temp_arr = np.interp(all_t, idx_obs, grp["temp_c_clean"].fillna(25.0).to_numpy()).astype(np.float32)
    wto_deg = (np.degrees(np.arctan2(u_arr, v_arr)) % 360.0).astype(np.float32)

    th_s = thermal_df[thermal_df["scenario_id"] == scenario_id]
    if max_packets is not None and len(th_s) > max_packets:
        th_s = th_s.iloc[:max_packets]
    packets: list[ObservationPacket] = []
    for row in th_s.itertuples(index=False):
        t_obs = float(row.event_step) * dt_min
        t_avail = float(row.available_step) * dt_min
        # Derive distinct intermediate ingestion timestamp (strictly obs <= arr <= avail)
        t_arr = t_obs + 0.45 * max(0.0, t_avail - t_obs)
        val = float(row.thermal_valid) if pd.notna(row.thermal_valid) else float("nan")
        packets.append(ObservationPacket(
            packet_id=str(row.packet_id),
            event_id=scenario_id,
            source_id=str(row.source_id),
            row=int(row.row),
            col=int(row.col),
            value=val,
            valid=bool(row.is_valid_value),
            reliability=float(row.quality_hint) if pd.notna(row.quality_hint) else 0.5,
            observation_time_min=t_obs,
            arrival_time_min=t_arr,
            availability_time_min=max(t_arr, t_avail),
            provenance_tag="simulated",
        ))

    return UnifiedEventRecord(
        event_id=scenario_id,
        split="external_blind" if is_blind else "external_cal",
        regime="blackout_wind_shift",
        provenance_tag="simulated",
        rows=rows,
        cols=cols,
        cell_m=100.0,
        dt_min=dt_min,
        n_steps=T,
        orientation="row0_south_ym_north",
        seed=0,
        landscape={
            "elevation_m": elev,
            "slope_rad": slope,
            "aspect_rad": aspect,
            "fuel_id": fuel_id,
            "fuel_load_kgm2": fd,
            "m_dead": fm,
            "non_burnable": non_burn,
            "asset_value": np.zeros((rows, cols), dtype=np.float32),
        },
        weather_forecast={
            "wind_speed_ms": ws_arr,
            "wind_to_deg": wto_deg,
            "u": u_arr,
            "v": v_arr,
            "rh_pct": rh_arr,
            "temp_c": temp_arr,
        },
        weather_true=None,
        ignition_rc=(31, 31),
        checkpoints=[18, 30, 42, 54, 66],
        packets=packets,
        ground_truth_available=False if is_blind else (cal_df is not None),
        truth_state_t=None,
        meta={"source_archive": "PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip", "timestamp_note": "arrival_time_min derived at 45% of delivery delay interval when only event_step & available_step are supplied."},
    )


def packet_to_dict(p: ObservationPacket) -> dict[str, Any]:
    return asdict(p)
