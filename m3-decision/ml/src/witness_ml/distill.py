"""S7 Distillation: fast policy distilled from AlphaFire search with low-confidence fallback."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphafire import AlphaFireNet, mcts_search_for_unit
from .baselines import candidate_to_action, tuned_heuristic_actions
from .ood import OODDetector
from .representation import TOKEN_DIM, build_tokens, extract_summary_vector
from .safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from .stubs.stub_engine import StubState, StubWildfireEngine


class FastDistilledPolicy(nn.Module):
    """Lightweight MLP scoring candidate tokens directly (fast CPU UI replans, ONNX-exportable)."""

    def __init__(
        self,
        cand_start: int,
        max_candidates: int,
        hidden_dim: int = 32,
        in_dim: int = TOKEN_DIM,
    ) -> None:
        super().__init__()
        self.cand_start = int(cand_start)
        self.max_candidates = int(max_candidates)
        self.ctx_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU())
        self.cand_mlp = nn.Sequential(
            nn.Linear(in_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        feasible_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Masked mean pooling over all valid tokens as compact global context
        denom = torch.clamp(valid_mask.sum(dim=1, keepdim=True), min=1.0)
        mean_tok = (tokens * valid_mask.unsqueeze(-1)).sum(dim=1) / denom
        ctx = self.ctx_proj(mean_tok).unsqueeze(1).expand(-1, self.max_candidates, -1)
        cand_tok = tokens[:, self.cand_start : self.cand_start + self.max_candidates, :]
        logits = self.cand_mlp(torch.cat([cand_tok, ctx], dim=-1)).squeeze(-1)
        return torch.where(feasible_mask > 0.5, logits, torch.full_like(logits, -1.0e9))


def build_distilled_from_cfg(cfg: dict[str, Any], max_front_tokens: int | None = None) -> FastDistilledPolicy:
    sc = cfg["scenario"]
    m = cfg["model"]
    mft = int(sc["max_front_tokens"] if max_front_tokens is None else max_front_tokens)
    cand_start = mft + int(sc["max_units"])
    return FastDistilledPolicy(
        cand_start=cand_start,
        max_candidates=int(sc["max_candidates"]),
        hidden_dim=int(m["hidden_dim"]),
    )


def train_distilled_policy(
    student: FastDistilledPolicy,
    samples: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> tuple[torch.optim.Optimizer, list[float]]:
    if not samples:
        raise ValueError("Cannot distill on empty samples")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if int(epochs) <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if not np.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite positive, got {lr}")
    opt = torch.optim.Adam(student.parameters(), lr=float(lr))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    student.to(device)
    student.train()
    n = len(samples)
    losses: list[float] = []
    for _ep in range(int(epochs)):
        perm = rng.permutation(n)
        ep_loss = 0.0
        nb = 0
        for start in range(0, n, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            toks = torch.from_numpy(np.stack([samples[i]["tokens"] for i in idx])).to(device)
            vm = torch.from_numpy(np.stack([samples[i]["valid_mask"] for i in idx])).to(device)
            fm = torch.from_numpy(np.stack([samples[i]["feas_mask"] for i in idx])).to(device)
            pi_t = torch.from_numpy(np.stack([samples[i]["pi_target"] for i in idx])).to(device)
            logp = F.log_softmax(student(toks, vm, fm), dim=-1)
            safe_lp = torch.where(fm > 0.5, logp, torch.zeros_like(logp))
            loss = -(pi_t * safe_lp).sum(dim=-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite distillation loss: {loss.item()}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        losses.append(ep_loss / max(nb, 1))
    return opt, losses


def distilled_actions_with_fallback(
    student: FastDistilledPolicy,
    teacher: AlphaFireNet,
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    ood_detector: OODDetector | None = None,
    confidence_threshold: float | None = None,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Fast distilled policy with OOD fallback to heuristic and low-confidence fallback to AlphaFire search."""
    t0 = time.perf_counter()
    max_c = int(cfg["scenario"]["max_candidates"])
    conf_thr = float(cfg["distill"]["confidence_threshold"] if confidence_threshold is None else confidence_threshold)

    if ood_detector is not None and ood_detector.score(extract_summary_vector(engine, state, arrival_fields))[2]:
        acts, viol = tuned_heuristic_actions(engine, state, arrival_fields, max_candidates=max_c)
        return acts, viol, {"latency_ms": (time.perf_counter() - t0) * 1000.0, "search_fallbacks": 0, "ood_fallback": True}

    max_front = max(1, int(student.cand_start) - int(cfg["scenario"]["max_units"]))
    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_c)
    raw_acts: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    search_fallbacks = 0
    student.eval()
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
        with torch.no_grad():
            logits = student(
                torch.from_numpy(tok["tokens"]).unsqueeze(0).to(device),
                torch.from_numpy(tok["valid_mask"]).unsqueeze(0).to(device),
                torch.from_numpy(fm).unsqueeze(0).to(device),
            )
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy() * fm
        s = float(probs.sum())
        probs = probs / s if s > 0.0 else fm / max(float(fm.sum()), 1.0)
        max_p = float(np.max(probs))
        if max_p < conf_thr:
            idx, _vp, _qv, t_cands = mcts_search_for_unit(teacher, engine, state, arrival_fields, ui, raw_acts, cfg, device)
            chosen = t_cands[idx]
            if chosen["kind"] in ("build_line", "drop") and any((int(rc[0]), int(rc[1])) in claimed for rc in chosen.get("cells", [])):
                alt = next(
                    (ci for ci, c in enumerate(cands) if feas[ci]),
                    len(cands) - 1,
                )
                chosen = cands[alt]
            search_fallbacks += 1
        else:
            idx = int(np.argmax(probs))
            if idx >= len(cands) or not feas[idx]:
                idx = int(np.argwhere(feas)[0][0])
            chosen = cands[idx]
        if chosen["kind"] in ("build_line", "drop"):
            for rc in chosen.get("cells", []):
                claimed.add((int(rc[0]), int(rc[1])))
        raw_acts.append(candidate_to_action(u.unit_id, chosen))

    safe, viol = enforce_safety_gates(engine, state, raw_acts)
    return safe, viol, {
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "search_fallbacks": int(search_fallbacks),
        "ood_fallback": False,
    }
