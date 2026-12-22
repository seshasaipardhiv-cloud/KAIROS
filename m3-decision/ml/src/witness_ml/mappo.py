"""S6 Model 11 — Action-masked Multi-Agent PPO comparison baseline (NOT novelty).

Honest reporting: logs per-update return variance and clipped fraction to document instability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import candidate_to_action, tuned_heuristic_actions
from .ood import OODDetector
from .representation import SetTransformerEncoder, TOKEN_DIM, build_tokens, extract_summary_vector
from .safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from .stubs.stub_engine import StubState, StubWildfireEngine


class MAPPONet(nn.Module):
    """Shared action-masked actor + centralized value critic over token representations."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        cand_start: int,
        max_candidates: int,
        in_dim: int = TOKEN_DIM,
    ) -> None:
        super().__init__()
        self.cand_start = int(cand_start)
        self.max_candidates = int(max_candidates)
        self.encoder = SetTransformerEncoder(in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.actor = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        feasible_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok_emb, pooled = self.encoder(tokens, valid_mask)
        cand_emb = tok_emb[:, self.cand_start : self.cand_start + self.max_candidates, :]
        pooled_exp = pooled.unsqueeze(1).expand(-1, self.max_candidates, -1)
        logits = self.actor(torch.cat([cand_emb, pooled_exp], dim=-1)).squeeze(-1)
        masked_logits = torch.where(feasible_mask > 0.5, logits, torch.full_like(logits, -1.0e9))
        value = self.critic(pooled).squeeze(-1)
        return masked_logits, value


def build_mappo_from_cfg(cfg: dict[str, Any], max_front_tokens: int | None = None) -> MAPPONet:
    m = cfg["model"]
    sc = cfg["scenario"]
    mft = int(sc["max_front_tokens"] if max_front_tokens is None else max_front_tokens)
    cand_start = mft + int(sc["max_units"])
    return MAPPONet(
        d_model=int(m["d_model"]),
        n_heads=int(m["n_heads"]),
        n_layers=int(m["n_layers"]),
        cand_start=cand_start,
        max_candidates=int(sc["max_candidates"]),
    )


def mappo_actions(
    net: MAPPONet,
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    ood_detector: OODDetector | None = None,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    max_c = int(cfg["scenario"]["max_candidates"])
    if ood_detector is not None:
        if ood_detector.score(extract_summary_vector(engine, state, arrival_fields))[2]:
            acts, viol = tuned_heuristic_actions(engine, state, arrival_fields, max_candidates=max_c)
            return acts, viol, True

    max_front = max(1, int(net.cand_start) - int(cfg["scenario"]["max_units"]))
    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_c)
    if not cands:
        return [], 0, False
    raw_acts: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    net.eval()
    with torch.no_grad():
        for ui, u in enumerate(state.units):
            feas = action_feasibility_mask(engine, state, ui, cands)
            for ci, c in enumerate(cands):
                if c["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in c.get("cells", [])):
                    feas[ci] = False
            if not np.any(feas):
                feas[len(cands) - 1] = True
            tok = build_tokens(engine, state, arrival_fields, cands, active_unit_idx=ui, max_front_tokens=max_front)
            fm = np.zeros(max_c, dtype=np.float32)
            fm[: len(feas)] = feas.astype(np.float32)
            logits, _val = net(
                torch.from_numpy(tok["tokens"]).unsqueeze(0).to(device),
                torch.from_numpy(tok["valid_mask"]).unsqueeze(0).to(device),
                torch.from_numpy(fm).unsqueeze(0).to(device),
            )
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy() * fm
            s = float(probs.sum())
            probs = probs / s if s > 0.0 else fm / max(float(fm.sum()), 1.0)
            if greedy or rng is None:
                idx = int(np.argmax(probs))
            else:
                idx = int(rng.choice(np.arange(max_c), p=probs))
            idx = min(idx, len(cands) - 1)
            if not feas[idx]:
                idx = int(np.argwhere(feas)[0][0])
            chosen = cands[idx]
            if chosen["kind"] in ("build_line", "drop"):
                for rc in chosen.get("cells", []):
                    claimed.add((int(rc[0]), int(rc[1])))
            raw_acts.append(candidate_to_action(u.unit_id, chosen))
    safe, viol = enforce_safety_gates(engine, state, raw_acts)
    return safe, viol, False


def train_mappo(
    net: MAPPONet,
    scenarios: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int = 0,
    max_steps: int = 6,
    j_scale: float | None = None,
) -> dict[str, Any]:
    """Train action-masked MAPPO comparison baseline and track instability metrics honestly."""
    if not scenarios:
        raise ValueError("Cannot train MAPPO on empty scenarios")
    mp = cfg["mappo"]
    if int(mp["updates"]) <= 0 or int(mp["episodes_per_update"]) <= 0:
        raise ValueError("mappo.updates and mappo.episodes_per_update must be positive")
    max_c = int(cfg["scenario"]["max_candidates"])
    max_front = max(1, int(net.cand_start) - int(cfg["scenario"]["max_units"]))
    j_sc = float(cfg["scenario"]["j_scale"] if j_scale is None else j_scale)
    ppo_epochs = max(1, int(mp.get("ppo_epochs", 4)))
    mb_size = max(1, int(mp.get("minibatch_size", 32)))
    opt = torch.optim.Adam(net.parameters(), lr=float(mp["lr"]))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    gamma = float(mp["gamma"])
    lam = float(mp["gae_lambda"])
    clip_eps = float(mp["clip_eps"])
    ent_coef = float(mp["entropy_coef"])
    val_coef = float(mp["value_coef"])

    net.to(device)
    update_returns: list[float] = []
    update_losses: list[float] = []
    update_clip_fracs: list[float] = []
    total_gate_blocks = 0

    for upd in range(int(mp["updates"])):
        buf_tok, buf_vm, buf_fm, buf_act, buf_oldlp, buf_adv, buf_ret = [], [], [], [], [], [], []
        ep_rets: list[float] = []

        for ep in range(int(mp["episodes_per_update"])):
            land, wea, scen, arr = scenarios[(upd * int(mp["episodes_per_update"]) + ep) % len(scenarios)]
            eng = StubWildfireEngine(land, wea, scen, cfg)
            st = eng.init_state()
            prev_J = float(eng.compute_metrics(st)["J"])
            ep_steps = []
            ep_r_sum = 0.0

            net.eval()
            with torch.no_grad():
                for _t in range(min(max_steps, eng.horizon)):
                    cands = build_candidate_segments(eng, st, arr, max_candidates=max_c)
                    step_records = []
                    raw_acts = []
                    claimed: set[tuple[int, int]] = set()
                    for ui, u in enumerate(st.units):
                        feas = action_feasibility_mask(eng, st, ui, cands)
                        for ci, c in enumerate(cands):
                            if c["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in c.get("cells", [])):
                                feas[ci] = False
                        if not np.any(feas):
                            feas[len(cands) - 1] = True
                        tok = build_tokens(eng, st, arr, cands, active_unit_idx=ui, max_front_tokens=max_front)
                        fm = np.zeros(max_c, dtype=np.float32)
                        fm[: len(feas)] = feas.astype(np.float32)
                        logits, val = net(
                            torch.from_numpy(tok["tokens"]).unsqueeze(0).to(device),
                            torch.from_numpy(tok["valid_mask"]).unsqueeze(0).to(device),
                            torch.from_numpy(fm).unsqueeze(0).to(device),
                        )
                        logp = F.log_softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                        probs = np.exp(logp) * fm
                        probs = probs / max(float(probs.sum()), 1e-12)
                        a_idx = int(rng.choice(np.arange(max_c), p=probs))
                        a_idx = min(a_idx, len(cands) - 1)
                        chosen = cands[a_idx]
                        if chosen["kind"] in ("build_line", "drop"):
                            for rc in chosen.get("cells", []):
                                claimed.add((int(rc[0]), int(rc[1])))
                        step_records.append((tok["tokens"], tok["valid_mask"], fm, a_idx, float(logp[a_idx]), float(val.item())))
                        raw_acts.append(candidate_to_action(u.unit_id, chosen))
                    safe, viol = enforce_safety_gates(eng, st, raw_acts)
                    total_gate_blocks += viol
                    st, _ = eng.step(st, safe, record_history=False)
                    cur_J = float(eng.compute_metrics(st)["J"])
                    rew = -(cur_J - prev_J) / max(j_sc, 1.0)
                    prev_J = cur_J
                    ep_r_sum += rew
                    ep_steps.append((step_records, rew))

            ep_rets.append(ep_r_sum)
            # Compute GAE per episode using mean unit value at each step
            adv = 0.0
            next_v = 0.0
            for step_records, rew in reversed(ep_steps):
                if not step_records:
                    continue
                v_t = float(np.mean([sr[5] for sr in step_records]))
                delta = rew + gamma * next_v - v_t
                adv = delta + gamma * lam * adv
                ret = adv + v_t
                next_v = v_t
                for t_arr, vm_arr, fm_arr, a_idx, old_lp, _v in step_records:
                    buf_tok.append(t_arr)
                    buf_vm.append(vm_arr)
                    buf_fm.append(fm_arr)
                    buf_act.append(a_idx)
                    buf_oldlp.append(old_lp)
                    buf_adv.append(adv)
                    buf_ret.append(ret)

        update_returns.append(float(np.mean(ep_rets)))
        if not buf_tok:
            update_losses.append(0.0)
            update_clip_fracs.append(0.0)
            continue
        toks = torch.from_numpy(np.stack(buf_tok)).to(device)
        vms = torch.from_numpy(np.stack(buf_vm)).to(device)
        fms = torch.from_numpy(np.stack(buf_fm)).to(device)
        acts_t = torch.tensor(buf_act, dtype=torch.long, device=device)
        old_lp_t = torch.tensor(buf_oldlp, dtype=torch.float32, device=device)
        adv_t = torch.tensor(buf_adv, dtype=torch.float32, device=device)
        ret_t = torch.tensor(buf_ret, dtype=torch.float32, device=device)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-6)
        else:
            adv_t = adv_t - adv_t.mean()

        # True multi-epoch minibatch PPO update so clipped surrogate engages (ratio != 1.0)
        net.train()
        n_buf = int(toks.shape[0])
        eff_mb = min(mb_size, n_buf)
        ep_losses: list[float] = []
        ep_clips: list[float] = []
        for _pe in range(ppo_epochs):
            perm = rng.permutation(n_buf)
            for start in range(0, n_buf, eff_mb):
                mb = torch.from_numpy(perm[start : start + eff_mb].astype(np.int64)).to(device)
                logits, values = net(toks[mb], vms[mb], fms[mb])
                logp_all = F.log_softmax(logits, dim=-1)
                probs_all = torch.exp(logp_all)
                new_lp = logp_all.gather(1, acts_t[mb].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(torch.clamp(new_lp - old_lp_t[mb], -10.0, 10.0))
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[mb]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.mse_loss(values, ret_t[mb])
                safe_lp = torch.where(fms[mb] > 0.5, logp_all, torch.zeros_like(logp_all))
                entropy = -(probs_all * safe_lp).sum(dim=-1).mean()
                loss = pi_loss + val_coef * v_loss - ent_coef * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite MAPPO loss at update {upd}: {loss.item()}")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                clip_frac = float(((torch.abs(ratio - 1.0) > clip_eps).float().mean()).item())
                ep_losses.append(float(loss.item()))
                ep_clips.append(clip_frac)

        update_losses.append(float(np.mean(ep_losses)))
        update_clip_fracs.append(float(np.mean(ep_clips)))

    return {
        "optimizer": opt,
        "update_returns": update_returns,
        "update_losses": update_losses,
        "update_clip_fracs": update_clip_fracs,
        "return_std_across_updates": round(float(np.std(update_returns)), 6),
        "mean_clip_frac": round(float(np.mean(update_clip_fracs)), 6),
        "gate_blocks_during_train": int(total_gate_blocks),
    }
