"""S3 Model 8 — AlphaFire: Set Transformer policy-value net with quantile CVaR head,
progressive-widening MCTS, safety action masking, warm start, and expert iteration.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import candidate_to_action, full_rollout_actions, tuned_heuristic_actions
from .ood import OODDetector
from .representation import SetTransformerEncoder, TOKEN_DIM, build_tokens, extract_summary_vector
from .safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from .stubs.stub_engine import StubState, StubWildfireEngine


def quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    target_values: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Quantile Huber regression loss (Dabney et al., 2018)."""
    # pred_quantiles: (B, K), target_values: (B,), taus: (K,)
    diff = target_values.unsqueeze(1) - pred_quantiles  # (B, K)
    abs_diff = torch.abs(diff)
    huber = torch.where(abs_diff <= kappa, 0.5 * diff ** 2, kappa * (abs_diff - 0.5 * kappa))
    weight = torch.abs(taus.unsqueeze(0) - (diff.detach() < 0.0).float())
    return (weight * huber).mean()


def cvar_from_quantiles(quantiles: np.ndarray, alpha: float = 0.25) -> float:
    """Lower-tail CVaR_alpha of return quantiles (higher is better, i.e., -loss_J)."""
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a <= 1.0):
        raise ValueError(f"cvar alpha must be in (0, 1], got {alpha!r}")
    q = np.sort(np.asarray(quantiles, dtype=np.float64).ravel())
    if q.size == 0:
        raise ValueError("cvar_from_quantiles requires a non-empty quantile array")
    k = max(1, int(math.ceil(a * q.size)))
    return float(np.mean(q[:k]))


class AlphaFireNet(nn.Module):
    """Policy-value network with distributional quantile head for CVaR (ONNX-exportable)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        n_quantiles: int,
        cand_start: int,
        max_candidates: int,
        in_dim: int = TOKEN_DIM,
    ) -> None:
        super().__init__()
        self.cand_start = int(cand_start)
        self.max_candidates = int(max_candidates)
        self.n_quantiles = int(n_quantiles)
        self.encoder = SetTransformerEncoder(in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_quantiles),
        )
        taus = (torch.arange(n_quantiles, dtype=torch.float32) + 0.5) / float(n_quantiles)
        self.register_buffer("taus", taus)

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        feasible_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (masked_policy_logits (B, max_c), value_quantiles (B, n_quantiles))."""
        tok_emb, pooled = self.encoder(tokens, valid_mask)
        cand_emb = tok_emb[:, self.cand_start : self.cand_start + self.max_candidates, :]
        pooled_exp = pooled.unsqueeze(1).expand(-1, self.max_candidates, -1)
        logits = self.policy_head(torch.cat([cand_emb, pooled_exp], dim=-1)).squeeze(-1)
        masked_logits = torch.where(feasible_mask > 0.5, logits, torch.full_like(logits, -1.0e9))
        raw_q = self.value_head(pooled)
        if self.n_quantiles > 1:
            q0 = raw_q[:, :1]
            deltas = F.softplus(raw_q[:, 1:])
            quantiles = torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)
        else:
            quantiles = raw_q
        return masked_logits, quantiles


def build_alphafire_from_cfg(cfg: dict[str, Any], max_front_tokens: int | None = None) -> AlphaFireNet:
    m = cfg["model"]
    sc = cfg["scenario"]
    mft = int(sc["max_front_tokens"] if max_front_tokens is None else max_front_tokens)
    cand_start = mft + int(sc["max_units"])
    return AlphaFireNet(
        d_model=int(m["d_model"]),
        n_heads=int(m["n_heads"]),
        n_layers=int(m["n_layers"]),
        n_quantiles=int(m["n_quantiles"]),
        cand_start=cand_start,
        max_candidates=int(sc["max_candidates"]),
    )


@dataclass
class _MCTSNode:
    prior: float
    action_idx: int
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, "_MCTSNode"] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def predict_policy_cvar(
    net: AlphaFireNet,
    tok_pack: dict[str, np.ndarray],
    feas_mask: np.ndarray,
    cvar_alpha: float,
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Run single-state network forward -> (probs (max_c,), cvar_value, quantiles (K,))."""
    max_c = int(tok_pack["max_candidates"])
    fm = np.zeros(max_c, dtype=np.float32)
    fm[: len(feas_mask)] = feas_mask.astype(np.float32)
    if fm.sum() <= 0.0:
        fm[max(0, len(feas_mask) - 1)] = 1.0

    t_tok = torch.from_numpy(tok_pack["tokens"]).unsqueeze(0).to(device)
    t_vm = torch.from_numpy(tok_pack["valid_mask"]).unsqueeze(0).to(device)
    t_fm = torch.from_numpy(fm).unsqueeze(0).to(device)

    net.eval()
    with torch.no_grad():
        logits, quantiles = net(t_tok, t_vm, t_fm)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        q_np = quantiles.squeeze(0).cpu().numpy()
    # Zero out strictly infeasible actions defensively
    probs = probs * fm
    s = float(probs.sum())
    if s > 0.0:
        probs = probs / s
    else:
        probs = fm / max(float(fm.sum()), 1.0)
    return probs.astype(np.float32), cvar_from_quantiles(q_np, alpha=cvar_alpha), q_np.astype(np.float32)


def mcts_search_for_unit(
    net: AlphaFireNet,
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    unit_idx: int,
    prefix_actions: list[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    n_simulations: int | None = None,
    j_scale: float | None = None,
    latency_budget_ms: float | None = None,
) -> tuple[int, np.ndarray, float, list[dict[str, Any]]]:
    """1-ply progressive-widening PUCT search with heuristic rollout continuation over masked candidates.

    Returns (chosen_cand_idx, visit_target_probs (max_c,), root_cvar_val, candidates).
    """
    af = cfg["alphafire"]
    max_c = int(cfg["scenario"]["max_candidates"])
    j_sc = float(cfg["scenario"]["j_scale"] if j_scale is None else j_scale)
    c_puct = float(af["c_puct"])
    pw_k = float(af["pw_k"])
    pw_alpha = float(af["pw_alpha"])
    cvar_alpha = float(af["cvar_alpha"])
    rollout_depth = int(af["rollout_depth"])
    sims = int(af["mcts_simulations"] if n_simulations is None else n_simulations)

    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_c)
    if not cands:
        return 0, np.zeros(max_c, dtype=np.float32), 0.0, []
    feas = action_feasibility_mask(engine, state, unit_idx, cands)
    feasible_idxs = [int(i) for i in np.argwhere(feas).ravel()]
    if not feasible_idxs:
        target = np.zeros(max_c, dtype=np.float32)
        target[len(cands) - 1] = 1.0
        return len(cands) - 1, target, 0.0, cands

    max_front = max(1, int(net.cand_start) - int(cfg["scenario"]["max_units"]))
    tok_pack = build_tokens(engine, state, arrival_fields, cands, active_unit_idx=unit_idx, max_front_tokens=max_front)
    priors, root_val, _ = predict_policy_cvar(net, tok_pack, feas, cvar_alpha=cvar_alpha, device=device)

    # Sort feasible indices descending by prior for progressive widening expansion order
    ranked_feasible = sorted(feasible_idxs, key=lambda idx: (-float(priors[idx]), idx))
    root = _MCTSNode(prior=1.0, action_idx=-1)
    # Seed at least 1 child initially
    first_idx = ranked_feasible[0]
    root.children[first_idx] = _MCTSNode(prior=float(priors[first_idx]), action_idx=first_idx)

    unit_id = state.units[unit_idx].unit_id
    t_mcts0 = time.perf_counter()
    for sim_i in range(max(1, sims)):
        if latency_budget_ms is not None and sim_i > 0 and (time.perf_counter() - t_mcts0) * 1000.0 >= latency_budget_ms:
            break
        # Progressive widening: allow more feasible children as root visits grow
        allowed = min(len(ranked_feasible), max(1, int(math.ceil(pw_k * ((root.visits + 1) ** pw_alpha)))))
        if len(root.children) < allowed:
            for ci in ranked_feasible:
                if ci not in root.children:
                    root.children[ci] = _MCTSNode(prior=float(priors[ci]), action_idx=ci)
                    break

        sqrt_n = math.sqrt(max(1, root.visits))
        best_child = None
        best_ucb = -1e18
        for child in root.children.values():
            u = c_puct * child.prior * (sqrt_n / (1.0 + child.visits))
            score = child.q_value + u
            if score > best_ucb:
                best_ucb = score
                best_child = child
        assert best_child is not None

        act = candidate_to_action(unit_id, cands[best_child.action_idx])
        s_next, _ = engine.step(state, prefix_actions + [act], record_history=False)
        for _d in range(max(0, rollout_depth - 1)):
            if s_next.tick >= engine.horizon:
                break
            h_acts, _ = tuned_heuristic_actions(engine, s_next, arrival_fields, max_candidates=max_c)
            s_next, _ = engine.step(s_next, h_acts, record_history=False)
        leaf_j = float(engine.compute_metrics(s_next)["J"])
        leaf_ret = -leaf_j / max(j_sc, 1.0)
        # Blend rollout return with leaf network CVaR estimate if within horizon
        if s_next.tick < engine.horizon and len(s_next.units) > 0:
            leaf_uidx = min(unit_idx, len(s_next.units) - 1)
            leaf_cands = build_candidate_segments(engine, s_next, arrival_fields, max_candidates=max_c)
            leaf_feas = action_feasibility_mask(engine, s_next, leaf_uidx, leaf_cands)
            leaf_tok = build_tokens(engine, s_next, arrival_fields, leaf_cands, active_unit_idx=leaf_uidx, max_front_tokens=max_front)
            _, net_cvar, _ = predict_policy_cvar(net, leaf_tok, leaf_feas, cvar_alpha=cvar_alpha, device=device)
            val = 0.7 * leaf_ret + 0.3 * net_cvar
        else:
            val = leaf_ret

        best_child.visits += 1
        best_child.value_sum += val
        root.visits += 1
        root.value_sum += val

    visit_probs = np.zeros(max_c, dtype=np.float32)
    total_v = sum(ch.visits for ch in root.children.values())
    if total_v > 0:
        for ci, ch in root.children.items():
            visit_probs[ci] = float(ch.visits) / float(total_v)
        chosen_idx = max(root.children.items(), key=lambda kv: (kv[1].visits, kv[1].q_value))[0]
    else:
        chosen_idx = ranked_feasible[0]
        visit_probs[chosen_idx] = 1.0

    # Extra defense: ensure chosen index is strictly feasible
    if not feas[chosen_idx]:
        chosen_idx = ranked_feasible[0]
    return int(chosen_idx), visit_probs, float(root.q_value if root.visits > 0 else root_val), cands


def alphafire_actions(
    net: AlphaFireNet,
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    ood_detector: OODDetector | None = None,
    n_simulations: int | None = None,
    latency_budget_ms: float | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Select safe multi-unit actions using AlphaFire MCTS (with OOD fallback to heuristic).

    Returns (safe_actions, n_violations_blocked, used_ood_fallback).
    """
    max_c = int(cfg["scenario"]["max_candidates"])
    if ood_detector is not None:
        summ = extract_summary_vector(engine, state, arrival_fields)
        if ood_detector.score(summ)[2]:
            acts, viol = tuned_heuristic_actions(engine, state, arrival_fields, max_candidates=max_c)
            return acts, viol, True

    t0 = time.perf_counter()
    chosen_actions: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    for ui, u in enumerate(state.units):
        # Optional latency equalization: stop expanding extra sims once latency budget is spent
        sims = n_simulations
        rem_ms: float | None = None
        if latency_budget_ms is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rem_ms = max(0.0, latency_budget_ms - elapsed_ms)
            if rem_ms <= 0.0:
                sims = 1
        idx, _vp, _val, cands = mcts_search_for_unit(
            net, engine, state, arrival_fields, ui, chosen_actions, cfg, device, n_simulations=sims, latency_budget_ms=rem_ms
        )
        chosen = cands[idx]
        if chosen["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in chosen.get("cells", [])):
            feas = action_feasibility_mask(engine, state, ui, cands)
            alt = next(
                (ci for ci, c in enumerate(cands) if feas[ci] and not (c["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in c.get("cells", [])))),
                len(cands) - 1,
            )
            chosen = cands[alt]
        if chosen["kind"] in ("build_line", "drop"):
            for rc in chosen.get("cells", []):
                claimed.add((int(rc[0]), int(rc[1])))
        chosen_actions.append(candidate_to_action(u.unit_id, chosen))
    safe, viol = enforce_safety_gates(engine, state, chosen_actions)
    return safe, viol, False


def collect_warmstart_samples(
    scenarios: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]],
    cfg: dict[str, Any],
    max_steps_per_scenario: int = 4,
    j_scale: float | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Collect imitation targets from the non-ML full-rollout planner + state summaries for OOD fitting."""
    max_c = int(cfg["scenario"]["max_candidates"])
    j_sc = float(cfg["scenario"]["j_scale"] if j_scale is None else j_scale)
    rollout_depth = int(cfg["alphafire"]["rollout_depth"])
    samples: list[dict[str, Any]] = []
    summaries: list[np.ndarray] = []

    for sc_idx, (land, wea, scen, arr) in enumerate(scenarios):
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        for _ in range(min(max_steps_per_scenario, eng.horizon)):
            summaries.append(extract_summary_vector(eng, st, arr))
            cands = build_candidate_segments(eng, st, arr, max_candidates=max_c)
            teacher_acts, _ = full_rollout_actions(eng, st, arr, max_candidates=max_c, rollout_depth=min(2, rollout_depth))
            # Match value-target rollout horizon to MCTS leaf rollout_depth
            s_val, _ = eng.step(st, teacher_acts, record_history=False)
            for _d in range(max(0, rollout_depth - 1)):
                if s_val.tick >= eng.horizon:
                    break
                h_acts, _ = tuned_heuristic_actions(eng, s_val, arr, max_candidates=max_c)
                s_val, _ = eng.step(s_val, h_acts, record_history=False)
            ret = -float(eng.compute_metrics(s_val)["J"]) / max(j_sc, 1.0)
            for ui, act in enumerate(teacher_acts):
                feas = action_feasibility_mask(eng, st, ui, cands)
                tok_pack = build_tokens(eng, st, arr, cands, active_unit_idx=ui)
                # Map chosen teacher action back to candidate index strictly
                target_idx = None
                for ci, c in enumerate(cands):
                    if c["kind"] == act["kind"] and c.get("cells", []) == act.get("cells", []):
                        target_idx = ci
                        break
                if target_idx is None:
                    if act["kind"] == "hold":
                        target_idx = len(cands) - 1
                    else:
                        continue
                pi = np.zeros(max_c, dtype=np.float32)
                pi[target_idx] = 1.0
                fm = np.zeros(max_c, dtype=np.float32)
                fm[: len(feas)] = feas.astype(np.float32)
                samples.append(
                    {
                        "tokens": tok_pack["tokens"],
                        "valid_mask": tok_pack["valid_mask"],
                        "feas_mask": fm,
                        "pi_target": pi,
                        "ret_target": np.float32(ret),
                        "scenario_idx": int(sc_idx),
                    }
                )
            st, _ = eng.step(st, teacher_acts, record_history=True)
    return samples, np.stack(summaries, axis=0).astype(np.float32)


def train_alphafire_on_samples(
    net: AlphaFireNet,
    samples: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[torch.optim.Optimizer, list[float]]:
    if not samples:
        raise ValueError("Cannot train AlphaFire on empty samples")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if int(epochs) <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if not np.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite positive, got {lr}")
    opt = optimizer if optimizer is not None else torch.optim.Adam(net.parameters(), lr=float(lr))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    net.to(device)
    net.train()
    losses: list[float] = []
    n = len(samples)

    for _ep in range(int(epochs)):
        perm = rng.permutation(n)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n, int(batch_size)):
            idxs = perm[start : start + int(batch_size)]
            toks = torch.from_numpy(np.stack([samples[i]["tokens"] for i in idxs])).to(device)
            vm = torch.from_numpy(np.stack([samples[i]["valid_mask"] for i in idxs])).to(device)
            fm = torch.from_numpy(np.stack([samples[i]["feas_mask"] for i in idxs])).to(device)
            pi_t = torch.from_numpy(np.stack([samples[i]["pi_target"] for i in idxs])).to(device)
            ret_t = torch.from_numpy(np.array([samples[i]["ret_target"] for i in idxs], dtype=np.float32)).to(device)

            logits, quantiles = net(toks, vm, fm)
            log_probs = F.log_softmax(logits, dim=-1)
            # Zero infeasible targets so (-1e9 * 0) never produces NaN
            safe_lp = torch.where(fm > 0.5, log_probs, torch.zeros_like(log_probs))
            pi_loss = -(pi_t * safe_lp).sum(dim=-1).mean()
            v_loss = quantile_huber_loss(quantiles, ret_t, net.taus)
            loss = pi_loss + v_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in AlphaFire training: {loss.item()}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        losses.append(ep_loss / max(n_batches, 1))
    return opt, losses


def run_expert_iteration(
    net: AlphaFireNet,
    scenarios: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]],
    cfg: dict[str, Any],
    device: torch.device,
    base_samples: list[dict[str, Any]],
    seed: int = 0,
    max_steps_per_scenario: int = 2,
) -> tuple[list[dict[str, Any]], list[float]]:
    """AlphaFire expert iteration: MCTS search generates improved targets -> retrain network."""
    af = cfg["alphafire"]
    max_c = int(cfg["scenario"]["max_candidates"])
    max_front = max(1, int(net.cand_start) - int(cfg["scenario"]["max_units"]))
    buffer = list(base_samples)
    iter_losses: list[float] = []
    opt: torch.optim.Optimizer | None = None

    for it in range(int(af["expert_iters"])):
        new_samples: list[dict[str, Any]] = []
        # Subsample a deterministic slice of scenarios per iteration for CPU tractability
        pick_n = min(len(scenarios), max(2, len(scenarios) // 2))
        for si in range(pick_n):
            sc_idx = (si + it * pick_n) % len(scenarios)
            land, wea, scen, arr = scenarios[sc_idx]
            eng = StubWildfireEngine(land, wea, scen, cfg)
            st = eng.init_state()
            for _step in range(min(max_steps_per_scenario, eng.horizon)):
                prefix: list[dict[str, Any]] = []
                for ui, u in enumerate(st.units):
                    idx, visit_pi, q_val, cands = mcts_search_for_unit(
                        net, eng, st, arr, ui, prefix, cfg, device
                    )
                    feas = action_feasibility_mask(eng, st, ui, cands)
                    tok_pack = build_tokens(eng, st, arr, cands, active_unit_idx=ui, max_front_tokens=max_front)
                    fm = np.zeros(max_c, dtype=np.float32)
                    fm[: len(feas)] = feas.astype(np.float32)
                    new_samples.append(
                        {
                            "tokens": tok_pack["tokens"],
                            "valid_mask": tok_pack["valid_mask"],
                            "feas_mask": fm,
                            "pi_target": visit_pi.astype(np.float32),
                            "ret_target": np.float32(q_val),
                            "scenario_idx": int(sc_idx),
                        }
                    )
                    prefix.append(candidate_to_action(u.unit_id, cands[idx]))
                safe, _ = enforce_safety_gates(eng, st, prefix)
                st, _ = eng.step(st, safe, record_history=True)
        buffer.extend(new_samples)
        opt, losses = train_alphafire_on_samples(
            net,
            buffer,
            epochs=int(af["epochs_per_iter"]),
            batch_size=int(af["batch_size"]),
            lr=float(af["lr"]),
            device=device,
            seed=seed + it * 37,
            optimizer=opt,
        )
        iter_losses.extend(losses)
    return buffer, iter_losses
