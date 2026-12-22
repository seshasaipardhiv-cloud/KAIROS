"""S4 Model 9 — Latent dynamics world model, CEM latent MPC planner, and drift monitor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import candidate_to_action, tuned_heuristic_actions
from .ood import OODDetector
from .representation import SUMMARY_DIM, extract_summary_vector
from .repro import uniform01
from .safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from .stubs.stub_engine import StubState, StubWildfireEngine

ACTION_FEAT_DIM = 9
_KIND_IDX = {"hold": 0, "observe": 1, "drop": 2, "build_line": 3, "direct_attack": 4, "move": 5}


def encode_actions_vector(
    actions: list[dict[str, Any]],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Aggregate variable-count unit actions into a fixed (ACTION_FEAT_DIM,) summary vector."""
    if not actions:
        v = np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
        v[0] = 1.0
        return v
    r_den = float(max(rows - 1, 1))
    c_den = float(max(cols - 1, 1))
    kind_vecs = []
    coord_r: list[float] = []
    coord_c: list[float] = []
    amts: list[float] = []
    for act in actions:
        kv = np.zeros(6, dtype=np.float32)
        k_i = _KIND_IDX.get(str(act.get("kind", "hold")), 0)
        kv[k_i] = 1.0
        kind_vecs.append(kv)
        cells = act.get("cells", [])
        if cells:
            coord_r.append(float(cells[0][0]) / r_den)
            coord_c.append(float(cells[0][1]) / c_den)
        amts.append(float(np.clip(float(act.get("amount", 0.0)) / 4.0, 0.0, 1.0)))
    out = np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
    out[:6] = np.mean(np.stack(kind_vecs, axis=0), axis=0)
    # Average target coords ONLY over actions that actually specify cells (not 'hold')
    if coord_r:
        out[6] = float(np.mean(coord_r))
        out[7] = float(np.mean(coord_c))
    out[8] = float(np.mean(amts))
    return out


class LatentWorldModel(nn.Module):
    """Residual latent dynamics world model over compact wildfire state summaries (ONNX-exportable)."""

    def __init__(
        self,
        summary_dim: int = SUMMARY_DIM,
        action_dim: int = ACTION_FEAT_DIM,
        latent_dim: int = 16,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.summary_dim = int(summary_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(summary_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, summary_dim),
        )

    def forward(
        self,
        summary: torch.Tensor,
        action_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward: (summary, action_vec) -> (next_summary_pred, reward_pred, next_latent)."""
        z = self.encoder(summary)
        za = torch.cat([z, action_vec], dim=-1)
        z_next = z + self.dynamics(za)
        rew = self.reward_head(za).squeeze(-1)
        s_next = self.decoder(z_next)
        return s_next, rew, z_next

    def step_latent(self, z: torch.Tensor, action_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, action_vec], dim=-1)
        z_next = z + self.dynamics(za)
        rew = self.reward_head(za).squeeze(-1)
        return z_next, rew


@dataclass
class DriftMonitor:
    """Monitors discrepancy between predicted summary and real engine summary; triggers re-sync."""

    threshold: float = 0.35
    total_checks: int = 0
    drift_events: int = 0
    last_error: float = 0.0

    def check_and_resync(
        self,
        model: LatentWorldModel,
        predicted_summary: np.ndarray,
        real_summary: np.ndarray,
        device: torch.device,
    ) -> tuple[bool, torch.Tensor]:
        pred_a = np.asarray(predicted_summary, dtype=np.float64)
        real_a = np.asarray(real_summary, dtype=np.float64)
        self.total_checks += 1
        if pred_a.shape != real_a.shape:
            err = float("inf")
            drifted = True
        else:
            err = float(np.linalg.norm(real_a - pred_a))
            drifted = (not np.isfinite(err)) or (err > self.threshold)
        self.last_error = err
        if drifted:
            self.drift_events += 1
        with torch.no_grad():
            z_sync = model.encoder(torch.from_numpy(real_a.astype(np.float32)).unsqueeze(0).to(device))
        return drifted, z_sync


def collect_world_model_transitions(
    scenarios: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]],
    cfg: dict[str, Any],
    max_steps: int = 8,
    j_scale: float | None = None,
    eps_explore: float = 0.35,
) -> list[dict[str, Any]]:
    """Collect deterministic transition trajectories mixing heuristic planner with safe random probes."""
    max_c = int(cfg["scenario"]["max_candidates"])
    j_sc = float(cfg["scenario"]["j_scale"] if j_scale is None else j_scale)
    trajs: list[dict[str, Any]] = []
    for land, wea, scen, arr in scenarios:
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        s_list, a_list, r_list, ns_list = [], [], [], []
        prev_J = float(eng.compute_metrics(st)["J"])
        for t in range(min(max_steps, eng.horizon)):
            s_vec = extract_summary_vector(eng, st, arr)
            acts, _ = tuned_heuristic_actions(eng, st, arr, max_candidates=max_c)
            if eps_explore > 0.0 and st.units:
                cands = build_candidate_segments(eng, st, arr, max_candidates=max_c)
                probed: list[dict[str, Any]] = []
                for ui, u in enumerate(st.units):
                    if uniform01(eng.seed, u.unit_id, t, stream_id=801) < eps_explore:
                        fm = action_feasibility_mask(eng, st, ui, cands)
                        feas = [int(i) for i in np.argwhere(fm).ravel()]
                        if feas:
                            pick = feas[int(uniform01(eng.seed, u.unit_id, t, stream_id=802) * len(feas)) % len(feas)]
                            probed.append(candidate_to_action(u.unit_id, cands[pick]))
                            continue
                    probed.append(acts[ui])
                acts, _ = enforce_safety_gates(eng, st, probed)
            a_vec = encode_actions_vector(acts, eng.rows, eng.cols)
            nxt, _ = eng.step(st, acts, record_history=False)
            ns_vec = extract_summary_vector(eng, nxt, arr)
            cur_J = float(eng.compute_metrics(nxt)["J"])
            rew = -(cur_J - prev_J) / max(j_sc, 1.0)
            s_list.append(s_vec)
            a_list.append(a_vec)
            r_list.append(np.float32(rew))
            ns_list.append(ns_vec)
            prev_J = cur_J
            st = nxt
        if s_list:
            trajs.append(
                {
                    "s": np.stack(s_list, axis=0),
                    "a": np.stack(a_list, axis=0),
                    "r": np.asarray(r_list, dtype=np.float32),
                    "ns": np.stack(ns_list, axis=0),
                }
            )
    return trajs


def train_world_model(
    model: LatentWorldModel,
    trajs: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> tuple[torch.optim.Optimizer, list[float]]:
    if not trajs:
        raise ValueError("Cannot train LatentWorldModel on empty trajectories")
    trajs = [t for t in trajs if t["s"].shape[0] > 0]
    if not trajs:
        raise ValueError("Cannot train LatentWorldModel when all trajectories are empty")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if int(epochs) <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    s_all = np.concatenate([t["s"] for t in trajs], axis=0)
    a_all = np.concatenate([t["a"] for t in trajs], axis=0)
    r_all = np.concatenate([t["r"] for t in trajs], axis=0)
    ns_all = np.concatenate([t["ns"] for t in trajs], axis=0)

    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    model.to(device)
    model.train()
    n = s_all.shape[0]
    losses: list[float] = []

    for _ep in range(int(epochs)):
        perm = rng.permutation(n)
        ep_loss = 0.0
        nb = 0
        for start in range(0, n, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            sb = torch.from_numpy(s_all[idx]).to(device)
            ab = torch.from_numpy(a_all[idx]).to(device)
            rb = torch.from_numpy(r_all[idx]).to(device)
            nsb = torch.from_numpy(ns_all[idx]).to(device)

            s_pred, r_pred, z_next_dyn = model(sb, ab)
            z_next_enc = model.encoder(nsb).detach()
            dyn_loss = F.mse_loss(s_pred, nsb)
            rew_loss = F.mse_loss(r_pred, rb)
            cons_loss = F.mse_loss(z_next_dyn, z_next_enc)
            loss = dyn_loss + 0.5 * rew_loss + 0.25 * cons_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite world model loss: {loss.item()}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        losses.append(ep_loss / max(nb, 1))
    return opt, losses


def evaluate_rollout_error(
    model: LatentWorldModel,
    trajs: list[dict[str, Any]],
    device: torch.device,
    max_horizon: int = 5,
) -> dict[str, Any]:
    """Measure open-loop rollout MSE vs horizon alongside persistence baseline."""
    model.eval()
    wm_errs: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}
    pers_errs: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}

    with torch.no_grad():
        for tr in trajs:
            T = tr["s"].shape[0]
            if T < 1:
                continue
            s0 = tr["s"][0]
            z = model.encoder(torch.from_numpy(s0).unsqueeze(0).to(device))
            for h in range(1, min(max_horizon, T) + 1):
                a_t = torch.from_numpy(tr["a"][h - 1]).unsqueeze(0).to(device)
                z, _r = model.step_latent(z, a_t)
                s_hat = model.decoder(z).squeeze(0).cpu().numpy()
                s_true = tr["ns"][h - 1]
                wm_errs[h].append(float(np.mean((s_hat - s_true) ** 2)))
                pers_errs[h].append(float(np.mean((s0 - s_true) ** 2)))

    return {
        "world_model_mse_by_horizon": {str(h): round(float(np.mean(v)), 6) for h, v in wm_errs.items() if v},
        "persistence_mse_by_horizon": {str(h): round(float(np.mean(v)), 6) for h, v in pers_errs.items() if v},
    }


def cem_latent_mpc_actions(
    model: LatentWorldModel,
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    ood_detector: OODDetector | None = None,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Cross-entropy method (CEM) latent MPC over masked feasible actions with OOD fallback."""
    max_c = int(cfg["scenario"]["max_candidates"])
    wm_cfg = cfg["world_model"]
    s_vec = extract_summary_vector(engine, state, arrival_fields)
    if ood_detector is not None and ood_detector.score(s_vec)[2]:
        acts, viol = tuned_heuristic_actions(engine, state, arrival_fields, max_candidates=max_c)
        return acts, viol, True

    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_c)
    if not state.units or not cands:
        return [], 0, False

    rng = np.random.Generator(np.random.PCG64(int(seed) + state.tick * 97))
    horizon = max(1, int(wm_cfg["cem_horizon"]))
    pop = max(4, int(wm_cfg["cem_pop"]))
    elites = max(1, min(pop // 2, int(wm_cfg["cem_elites"])))
    iters = max(1, int(wm_cfg["cem_iters"]))

    # Per-unit feasible index lists
    feas_lists: list[list[int]] = []
    for ui in range(len(state.units)):
        fm = action_feasibility_mask(engine, state, ui, cands)
        fi = [int(i) for i in np.argwhere(fm).ravel()]
        feas_lists.append(fi if fi else [len(cands) - 1])

    # Update per-step feasible lists dynamically? Candidate set is anchored at t=0; mark action vectors clean
    # (Safety enforcement always re-validates step-0 actions against real engine state at return.)
    n_units = len(state.units)
    cand_vecs = np.stack(
        [encode_actions_vector([candidate_to_action(0, c)], engine.rows, engine.cols) for c in cands],
        axis=0,
    ).astype(np.float32)  # (C, ACTION_FEAT_DIM)
    probs = [
        [np.ones(len(fi), dtype=np.float64) / len(fi) for fi in feas_lists]
        for _h in range(horizon)
    ]
    model.eval()
    with torch.no_grad():
        z0 = model.encoder(torch.from_numpy(s_vec).unsqueeze(0).to(device))
        best_return = -1e18
        best_first_choice = [fi[0] for fi in feas_lists]

        for _ in range(iters):
            # Sample sequences: shape (horizon, pop, n_units)
            seq_choices: list[list[list[int]]] = []
            z = z0.expand(pop, -1).clone()
            pop_returns = np.zeros(pop, dtype=np.float64)
            for h in range(horizon):
                step_choices = []
                a_batch = np.zeros((pop, ACTION_FEAT_DIM), dtype=np.float32)
                for p_i in range(pop):
                    choice_p = [int(rng.choice(feas_lists[ui], p=probs[h][ui])) for ui in range(n_units)]
                    step_choices.append(choice_p)
                    a_batch[p_i] = np.mean(cand_vecs[choice_p], axis=0)
                seq_choices.append(step_choices)
                a_t = torch.from_numpy(a_batch).to(device)
                z, r_pred = model.step_latent(z, a_t)
                pop_returns += r_pred.cpu().numpy().astype(np.float64)

            top_p = int(np.argmax(pop_returns))
            if float(pop_returns[top_p]) > best_return:
                best_return = float(pop_returns[top_p])
                best_first_choice = list(seq_choices[0][top_p])

            elite_idx = np.argsort(pop_returns)[-elites:]
            for h in range(horizon):
                for ui, fi in enumerate(feas_lists):
                    counts = np.full(len(fi), 1e-3, dtype=np.float64)
                    for ei in elite_idx:
                        pos = fi.index(seq_choices[h][int(ei)][ui])
                        counts[pos] += 1.0
                    probs[h][ui] = counts / counts.sum()

    raw_acts: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    for ui in range(n_units):
        chosen_idx = best_first_choice[ui]
        chosen = cands[chosen_idx]
        if chosen["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in chosen.get("cells", [])):
            # Resolve cross-unit contention cleanly before safety gate check
            alt = next(
                (fi for fi in feas_lists[ui] if not (cands[fi]["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in cands[fi].get("cells", [])))),
                len(cands) - 1,
            )
            chosen = cands[alt]
        if chosen["kind"] in ("build_line", "drop"):
            for rc in chosen.get("cells", []):
                claimed.add((int(rc[0]), int(rc[1])))
        raw_acts.append(candidate_to_action(state.units[ui].unit_id, chosen))
    safe, viol = enforce_safety_gates(engine, state, raw_acts)
    return safe, viol, False
