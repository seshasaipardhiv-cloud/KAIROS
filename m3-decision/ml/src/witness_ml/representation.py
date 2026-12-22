"""S2 Token representation & Permutation-Invariant Set Transformer encoder (ONNX-friendly)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stubs.stub_engine import BURNED, BURNING, CONTAINED, StubState, StubWildfireEngine

TOKEN_DIM = 14
SUMMARY_DIM = 12


def _norm_time(val: float, horizon_min: float) -> float:
    if not np.isfinite(val):
        return 1.5
    return float(np.clip(val / max(horizon_min, 1.0), 0.0, 2.0))


def extract_summary_vector(
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
) -> np.ndarray:
    """Compact state summary (SUMMARY_DIM,) for world model dynamics and OOD monitoring."""
    total_cells = float(max(engine.rows * engine.cols, 1))
    burning = state.state == BURNING
    burned = state.state == BURNED
    contained = state.state == CONTAINED

    burn_frac = float(np.sum(burning) / total_cells)
    burned_frac = float(np.sum(burned) / total_cells)
    cont_frac = float(np.sum(contained) / total_cells)
    if state.units:
        water_mean = float(np.mean([u.water / max(u.max_water, 1e-6) for u in state.units]))
        cd_mean = float(np.mean([u.cooldown / max(engine.cooldown_steps, 1) for u in state.units]))
        unit_count_norm = float(len(state.units) / max(engine.cfg["scenario"]["max_units"], 1))
    else:
        water_mean, cd_mean, unit_count_norm = 0.0, 0.0, 0.0

    t_idx = min(state.tick, engine.horizon - 1)
    w_spd_norm = float(np.clip(engine.weather["wind_speed_ms"][t_idx] / 40.0, 0.0, 1.5))
    w_rad = float(np.deg2rad(float(engine.weather["wind_to_deg"][t_idx])))
    rh_norm = float(np.clip(engine.weather["rh_pct"][t_idx] / 100.0, 0.0, 1.0))
    threat_mean = float(np.mean(arrival_fields["burn_prob"]))
    asset_risk = float(np.sum(engine.landscape["asset_value"] * (burning | burned)) / max(float(np.sum(engine.landscape["asset_value"])), 1.0))

    return np.array(
        [
            burn_frac,
            burned_frac,
            cont_frac,
            water_mean,
            cd_mean,
            unit_count_norm,
            w_spd_norm,
            float(np.sin(w_rad)),
            float(np.cos(w_rad)),
            rh_norm,
            threat_mean,
            asset_risk,
        ],
        dtype=np.float32,
    )


def build_tokens(
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    candidates: list[dict[str, Any]],
    active_unit_idx: int = 0,
    max_front_tokens: int | None = None,
    max_units: int | None = None,
    max_candidates: int | None = None,
) -> dict[str, np.ndarray]:
    """Encode fire front, variable units, and candidate cut segments into padded token tensors.

    Returns dict with:
      tokens: (N_total, TOKEN_DIM) float32
      valid_mask: (N_total,) float32 (1.0=real token, 0.0=padding)
      cand_indices: (max_cand,) int64 indices of candidate tokens in tokens
      cand_valid: (max_cand,) float32 (1.0=real candidate)
      unit_count: int
    """
    rows, cols = engine.rows, engine.cols
    r_denom = float(max(rows - 1, 1))
    c_denom = float(max(cols - 1, 1))
    horizon_min = float(engine.horizon * engine.dt_min)
    max_front = int(max_front_tokens if max_front_tokens is not None else engine.cfg["scenario"]["max_front_tokens"])
    max_u = int(max_units if max_units is not None else engine.cfg["scenario"]["max_units"])
    max_c = int(max_candidates if max_candidates is not None else engine.cfg["scenario"]["max_candidates"])
    if len(state.units) > max_u:
        raise ValueError(f"Unit count {len(state.units)} exceeds token capacity max_units={max_u}")
    if state.units and not (0 <= active_unit_idx < len(state.units)):
        raise ValueError(f"active_unit_idx={active_unit_idx} out of range for {len(state.units)} units")
    t_idx = min(state.tick, engine.horizon - 1)
    w_rad = float(np.deg2rad(float(engine.weather["wind_to_deg"][t_idx])))
    total_cells = float(max(rows * cols, 1))
    burned_frac = float(np.sum((state.state == BURNING) | (state.state == BURNED) | np.isfinite(state.arrival_min)) / total_cells)
    time_frac = float(state.tick / max(engine.horizon, 1))
    max_asset = max(float(np.max(engine.landscape["asset_value"])), 1.0)

    tokens_list: list[np.ndarray] = []
    valid_list: list[float] = []

    # 1. Fire-front tokens (up to max_front_tokens)
    burning_rc = np.argwhere(state.state == BURNING)
    front_scored = []
    for br, bc in burning_rc:
        br_i, bc_i = int(br), int(bc)
        pri = float(engine.landscape["asset_value"][br_i, bc_i]) + float(arrival_fields["burn_prob"][br_i, bc_i])
        front_scored.append((pri, br_i, bc_i))
    front_scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    for i in range(max_front):
        if i < len(front_scored):
            _, br, bc = front_scored[i]
            asp = float(engine.landscape["aspect_rad"][br, bc])
            slp = float(engine.landscape["slope_rad"][br, bc])
            align = float(np.cos(w_rad - (asp + np.pi)) * np.sin(slp))
            tok = np.array(
                [
                    1.0, 0.0, 0.0,
                    br / r_denom, bc / c_denom,
                    _norm_time(float(arrival_fields["p20_min"][br, bc]), horizon_min),
                    _norm_time(float(arrival_fields["p50_min"][br, bc]), horizon_min),
                    _norm_time(float(arrival_fields["p80_min"][br, bc]), horizon_min),
                    float(arrival_fields["burn_prob"][br, bc]),
                    float(engine.landscape["asset_value"][br, bc] / max_asset),
                    float(np.clip(engine.landscape["fuel_load_kgm2"][br, bc] / 5.0, 0.0, 1.5)),
                    float(np.clip(engine.landscape["m_dead"][br, bc], 0.0, 1.0)),
                    align,
                    1.0,
                ],
                dtype=np.float32,
            )
            tokens_list.append(tok)
            valid_list.append(1.0)
        else:
            tokens_list.append(np.zeros(TOKEN_DIM, dtype=np.float32))
            valid_list.append(0.0)

    # 2. Variable-count Unit tokens (padded to max_u)
    active_u = state.units[active_unit_idx] if state.units else None
    diag = float(np.hypot(rows, cols))
    for ui in range(max_u):
        if ui < len(state.units):
            u = state.units[ui]
            if burning_rc.size > 0:
                dists = np.hypot(burning_rc[:, 0] - u.row, burning_rc[:, 1] - u.col)
                near_d = float(np.min(dists) / max(diag, 1.0))
            else:
                near_d = 1.0
            is_act = 1.0 if ui == active_unit_idx else 0.0
            tok = np.array(
                [
                    0.0, 1.0, 0.0,
                    u.row / r_denom, u.col / c_denom,
                    float(u.water / max(u.max_water, 1e-6)),
                    float(u.cooldown / max(engine.cooldown_steps, 1)),
                    1.0 if u.unit_type == "engine" else 0.0,
                    1.0 if u.unit_type == "crew" else 0.0,
                    is_act,
                    time_frac,
                    near_d,
                    burned_frac,
                    0.0,
                ],
                dtype=np.float32,
            )
            tokens_list.append(tok)
            valid_list.append(1.0)
        else:
            tokens_list.append(np.zeros(TOKEN_DIM, dtype=np.float32))
            valid_list.append(0.0)

    # 3. Candidate cut-segment tokens (padded to max_c)
    kind_map = {"hold": 0.0, "observe": 0.2, "move": 0.35, "drop": 0.5, "build_line": 0.75, "direct_attack": 1.0}
    cand_start = len(tokens_list)
    cand_indices = np.arange(cand_start, cand_start + max_c, dtype=np.int64)
    cand_valid = np.zeros(max_c, dtype=np.float32)
    for ci in range(max_c):
        if ci < len(candidates):
            cand = candidates[ci]
            cells = cand.get("cells", [])
            if cells:
                cr, cc = int(cells[0][0]), int(cells[0][1])
                p20 = _norm_time(float(arrival_fields["p20_min"][cr, cc]), horizon_min)
                p50 = _norm_time(float(arrival_fields["p50_min"][cr, cc]), horizon_min)
                p80 = _norm_time(float(arrival_fields["p80_min"][cr, cc]), horizon_min)
                bp = float(arrival_fields["burn_prob"][cr, cc])
                asset_n = float(engine.landscape["asset_value"][cr, cc] / max_asset)
                dist_u = float(np.hypot(cr - active_u.row, cc - active_u.col) / max(diag, 1.0)) if active_u else 0.0
                r_n, c_n = cr / r_denom, cc / c_denom
            else:
                # Distinct sentinel coordinates (-1.0) so 'hold' never collides with valid corner cell (0, 0)
                p20, p50, p80, bp, asset_n, dist_u, r_n, c_n = 1.5, 1.5, 1.5, 0.0, 0.0, 0.0, -1.0, -1.0
            tok = np.array(
                [
                    0.0, 0.0, 1.0,
                    r_n, c_n,
                    p20, p50, p80,
                    bp, asset_n,
                    float(np.clip(cand.get("build_time_steps", 0.0) / 3.0, 0.0, 1.0)),
                    float(np.clip(cand.get("feasibility_slack", 1.0), 0.0, 1.0)),
                    float(kind_map.get(str(cand["kind"]), 0.0)),
                    dist_u,
                ],
                dtype=np.float32,
            )
            tokens_list.append(tok)
            valid_list.append(1.0)
            cand_valid[ci] = 1.0
        else:
            tokens_list.append(np.zeros(TOKEN_DIM, dtype=np.float32))
            valid_list.append(0.0)

    return {
        "tokens": np.stack(tokens_list, axis=0).astype(np.float32),
        "valid_mask": np.asarray(valid_list, dtype=np.float32),
        "cand_indices": cand_indices,
        "cand_valid": cand_valid,
        "unit_count": len(state.units),
        "cand_start": cand_start,
        "max_candidates": max_c,
    }


class SetAttentionBlock(nn.Module):
    """Explicit multi-head self-attention + FFN block (strictly permutation-equivariant & ONNX-clean)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D), valid_mask: (B, N) in {0.0, 1.0}
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, N, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        # Mask padded keys with large negative constant (safe for float32 & ONNX)
        inv_mask = (1.0 - valid_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        scores = scores - inv_mask * 1.0e9
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1)


class SetTransformerEncoder(nn.Module):
    """Permutation-invariant Set Transformer (no positional encoding)."""

    def __init__(self, in_dim: int = TOKEN_DIM, d_model: int = 32, n_heads: int = 4, n_layers: int = 1) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([SetAttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (per_token_emb (B, N, D), pooled_emb (B, D))."""
        h = self.input_proj(tokens) * valid_mask.unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h, valid_mask)
        h = self.final_norm(h) * valid_mask.unsqueeze(-1)
        denom = torch.clamp(valid_mask.sum(dim=1, keepdim=True), min=1.0)
        pooled = h.sum(dim=1) / denom
        return h, pooled
