"""Controlled FireMAE recovery experiment (isolated under experiments/firemae_recovery/).

Protocol:
- Strictly disjoint train (100_000+), val (200_000+), and test (300_000+) splits.
- ALL configuration/hyperparameter selection uses VALIDATION ONLY.
- Winning config is frozen BEFORE evaluating on TEST with 3 independent seeds.
- Evaluates against: per-channel train mean, spatial visible-patch mean/interp,
  and original FireMAE checkpoint (artifacts/firemae/weights.pt).
- Preserves ALL original M1 checkpoints and reports untouched.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score

EXP_DIR = Path(__file__).resolve().parent
ML_ROOT = EXP_DIR.parents[1]
ART_DIR = EXP_DIR / "artifacts"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from corpus_factory import REGIMES, build_split_arrays
from firemae_v2 import FireMAEV2, FireMAEV2Config
from models.firemae_model import FireMAE, FireMAEConfig
from utils import count_params, get_git_sha, save_json, seed_everything, sha256_file

CH_NAMES = [
    "elev_norm",
    "fuel_load",
    "m_dead",
    "wind_speed_norm",
    "wind_sin",
    "wind_cos",
    "fire_active",
    "obs_mask",
]
CONT_IDX = [0, 1, 2, 3, 4, 5, 7]
PHYS_IDX = [0, 1, 2, 3, 4, 5]  # excludes temporally random cloud mask ch7


def _per_channel_mse(pred_raw: torch.Tensor, target_raw: torch.Tensor, mask: torch.Tensor, pt: int, ph: int, pw: int, fire_is_logit: bool = True) -> dict[str, float]:
    b, n, _ = target_raw.shape
    v = pt * ph * pw
    pc = pred_raw.view(b, n, 8, v)
    tc = target_raw.view(b, n, 8, v)
    m = mask.unsqueeze(-1).float()  # (B, N, 1)
    denom = (m.sum() * v).clamp_min(1.0)
    out: dict[str, float] = {}
    for c, nm in enumerate(CH_NAMES):
        p = torch.sigmoid(pc[:, :, c, :]) if (c == 6 and fire_is_logit) else pc[:, :, c, :]
        out[nm] = float((((p - tc[:, :, c, :]) ** 2) * m).sum() / denom)
    return out


def _visible_mean_baseline(model: FireMAEV2, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Predict each masked patch as the per-channel mean of VISIBLE patches in the SAME sample (no leakage!)."""
    target, _ = model.patchify(x)
    b, n, _ = target.shape
    v = model.cfg.patch_t * model.cfg.patch_h * model.cfg.patch_w
    tv = target.view(b, n, 8, v)
    vis = (~mask).float().unsqueeze(-1).unsqueeze(-1)  # (B, N, 1, 1)
    mu = (tv * vis).sum(dim=1, keepdim=True) / vis.sum(dim=1, keepdim=True).clamp_min(1.0)
    return mu.expand_as(tv).reshape(b, n, -1)


def _train_mean_baseline(model: FireMAEV2, x_train: torch.Tensor, b: int, n: int) -> torch.Tensor:
    """Predict each masked patch using per-channel TRAIN mean (strictly train-only)."""
    ch_mu = x_train.mean(dim=(0, 1, 3, 4))  # (8,)
    v = model.cfg.patch_t * model.cfg.patch_h * model.cfg.patch_w
    out = ch_mu.view(1, 1, 8, 1).expand(b, n, 8, v).reshape(b, n, -1)
    return out.contiguous()


def _train_one(
    cfg: FireMAEV2Config,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    val_mask: torch.Tensor,
) -> tuple[FireMAEV2, dict[str, Any]]:
    seed_everything(seed)
    model = FireMAEV2(cfg)
    model.set_train_norm(x_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    tr_curve, va_phys_curve, va_cont_curve = [], [], []

    n = x_tr.shape[0]
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        ep_losses = []
        for i in range(0, n, batch_size):
            bx = x_tr[order[i : i + batch_size]]
            out = model.forward_mae(bx, mask_ratio=cfg.mask_ratio)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(out["loss"].item()))
        sched.step()
        tr_curve.append(round(float(np.mean(ep_losses)), 5))

        if (ep + 1) in (1, max(1, epochs // 4), max(1, epochs // 2), max(1, (3 * epochs) // 4), epochs) or epochs <= 10:
            model.eval()
            with torch.no_grad():
                vo = model.forward_mae(x_va, mask=val_mask)
                pc = _per_channel_mse(vo["pred_raw"], vo["target_raw"], val_mask, cfg.patch_t, cfg.patch_h, cfg.patch_w)
                va_phys_curve.append(round(float(np.mean([pc[CH_NAMES[c]] for c in PHYS_IDX])), 5))
                va_cont_curve.append(round(float(np.mean([pc[CH_NAMES[c]] for c in CONT_IDX])), 5))

    model.eval()
    with torch.no_grad():
        vo = model.forward_mae(x_va, mask=val_mask)
        pc = _per_channel_mse(vo["pred_raw"], vo["target_raw"], val_mask, cfg.patch_t, cfg.patch_h, cfg.patch_w)
        val_phys_mse = float(np.mean([pc[CH_NAMES[c]] for c in PHYS_IDX]))
        val_cont_mse = float(np.mean([pc[CH_NAMES[c]] for c in CONT_IDX]))
        val_tm_raw = _train_mean_baseline(model, x_tr, x_va.shape[0], vo["target_raw"].shape[1])
        val_tm_pc = _per_channel_mse(val_tm_raw, vo["target_raw"], val_mask, cfg.patch_t, cfg.patch_h, cfg.patch_w, fire_is_logit=False)
        val_tm_phys = float(np.mean([val_tm_pc[CH_NAMES[c]] for c in PHYS_IDX]))
        val_tm_cont = float(np.mean([val_tm_pc[CH_NAMES[c]] for c in CONT_IDX]))

    return model, {
        "params": count_params(model),
        "val_phys_mse": round(val_phys_mse, 5),
        "val_cont_mse": round(val_cont_mse, 5),
        "val_train_mean_phys_mse": round(val_tm_phys, 5),
        "val_train_mean_cont_mse": round(val_tm_cont, 5),
        "val_per_channel_mse": {k: round(v, 5) for k, v in pc.items()},
        "train_loss_curve": tr_curve,
        "val_phys_curve": va_phys_curve,
        "val_cont_curve": va_cont_curve,
    }


def _eval_downstream_probes(
    model: FireMAEV2,
    tr: dict[str, np.ndarray],
    te: dict[str, np.ndarray],
    budgets: tuple[int, ...] = (32, 64, 128),
) -> dict[str, Any]:
    # Prevent target leakage: zero out t=T-1 fire_active (ch6) before encoding/probing
    # downstream burned/arrival targets.
    tr_x = tr["tensors"].copy()
    te_x = te["tensors"].copy()
    tr_x[:, -1, 6, :, :] = 0.0
    te_x[:, -1, 6, :, :] = 0.0
    with torch.no_grad():
        z_tr_all = model(torch.from_numpy(tr_x)).numpy()
        z_te = model(torch.from_numpy(te_x)).numpy()
    raw_tr_all = tr_x.mean(axis=(1, 3, 4))
    raw_te = te_x.mean(axis=(1, 3, 4))

    out: dict[str, Any] = {}
    for nb in budgets:
        n = min(nb, len(z_tr_all))
        rb_base = Ridge(alpha=1.0).fit(raw_tr_all[:n], tr["burned_targets"][:n])
        rb_mae = Ridge(alpha=1.0).fit(z_tr_all[:n], tr["burned_targets"][:n])
        b_base = float(np.mean(np.abs(rb_base.predict(raw_te) - te["burned_targets"])))
        b_mae = float(np.mean(np.abs(rb_mae.predict(z_te) - te["burned_targets"])))

        ra_base = Ridge(alpha=1.0).fit(raw_tr_all[:n], tr["arrival_targets"][:n])
        ra_mae = Ridge(alpha=1.0).fit(z_tr_all[:n], tr["arrival_targets"][:n])
        a_base = float(np.mean(np.abs(ra_base.predict(raw_te) - te["arrival_targets"])))
        a_mae = float(np.mean(np.abs(ra_mae.predict(z_te) - te["arrival_targets"])))

        clf_base = LogisticRegression(max_iter=500).fit(raw_tr_all[:n], tr["regime_labels"][:n])
        clf_mae = LogisticRegression(max_iter=500).fit(z_tr_all[:n], tr["regime_labels"][:n])
        acc_base = float(accuracy_score(te["regime_labels"], clf_base.predict(raw_te)))
        acc_mae = float(accuracy_score(te["regime_labels"], clf_mae.predict(z_te)))

        wins = int(b_mae <= 0.98 * b_base) + int(a_mae <= 0.98 * a_base) + int(acc_mae >= acc_base + 0.02)
        out[str(n)] = {
            "burned_mae_raw_base": round(b_base, 4),
            "burned_mae_v2": round(b_mae, 4),
            "arrival_mae_raw_base": round(a_base, 4),
            "arrival_mae_v2": round(a_mae, 4),
            "regime_acc_raw_base": round(acc_base, 4),
            "regime_acc_v2": round(acc_mae, 4),
            "wins_vs_raw_base": wins,
        }
    return out


def _save_plots(
    best_curves: dict[str, Any],
    test_summary: dict[str, Any],
    probes: dict[str, Any],
    out_dir: Path,
) -> None:
    # 1. Training curve
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(best_curves["train_loss_curve"], label="Train total loss", color="#1f7a5c")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("FireMAE Recovery Training Curve [simulated-trained]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=110)
    plt.close(fig)

    # 2. Reconstruction comparison bar chart
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["Train Mean", "Visible Mean", "Orig FireMAE", "FireMAE v2 (best)"]
    phys_vals = [
        test_summary["baselines"]["train_mean_phys_mse"],
        test_summary["baselines"]["visible_mean_phys_mse"],
        test_summary["baselines"]["orig_firemae_phys_mse"],
        test_summary["firemae_v2_phys_mse_mean"],
    ]
    cont_vals = [
        test_summary["baselines"]["train_mean_cont_mse"],
        test_summary["baselines"]["visible_mean_cont_mse"],
        test_summary["baselines"]["orig_firemae_cont_mse"],
        test_summary["firemae_v2_cont_mse_mean"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, phys_vals, w, label="6 Physical ch MSE", color="#1f7a5c")
    ax.bar(x + w / 2, cont_vals, w, label="7 Cont ch MSE (incl. obs_mask)", color="#4f6272")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Masked Reconstruction MSE (lower is better)")
    ax.set_title("FireMAE Test Reconstruction vs Baselines [simulated-trained]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "reconstruction_comparison.png", dpi=110)
    plt.close(fig)

    # 3. Per-channel error comparison
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    cx = np.arange(len(CH_NAMES))
    v2_ch = [test_summary["firemae_v2_per_channel_mse_mean"][nm] for nm in CH_NAMES]
    tm_ch = [test_summary["baselines"]["train_mean_per_channel_mse"][nm] for nm in CH_NAMES]
    vm_ch = [test_summary["baselines"]["visible_mean_per_channel_mse"][nm] for nm in CH_NAMES]
    ax.bar(cx - 0.25, tm_ch, 0.25, label="Train Mean", color="#7f8c8d")
    ax.bar(cx, vm_ch, 0.25, label="Visible Mean", color="#2980b9")
    ax.bar(cx + 0.25, v2_ch, 0.25, label="FireMAE v2", color="#1f7a5c")
    ax.set_xticks(cx)
    ax.set_xticklabels(CH_NAMES, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Masked MSE")
    ax.set_title("Per-Channel Masked Reconstruction MSE (Test) [simulated-trained]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "per_channel_error.png", dpi=110)
    plt.close(fig)

    # 4. Downstream probe comparison across label budgets
    budgets = list(probes.keys())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    specs = [
        ("burned_mae_raw_base", "burned_mae_v2", "Burned-Area MAE (↓)"),
        ("arrival_mae_raw_base", "arrival_mae_v2", "Arrival-Time MAE (↓)"),
        ("regime_acc_raw_base", "regime_acc_v2", "Regime Acc (↑)"),
    ]
    for ax, (kb, kv, ttl) in zip(axes, specs, strict=True):
        ax.plot(budgets, [probes[b][kb] for b in budgets], "o--", label="Raw summary", color="#7f8c8d")
        ax.plot(budgets, [probes[b][kv] for b in budgets], "o-", label="FireMAE v2", color="#1f7a5c")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("n_labeled")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("FireMAE v2 Frozen Probes vs Raw Summary Baseline [simulated-trained]", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "downstream_probes.png", dpi=110)
    plt.close(fig)


def main() -> int:
    t_start = time.perf_counter()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    git_sha = get_git_sha()

    # Expanded strictly disjoint corpus (same base seed namespaces 100k/200k/300k; zero overlap!)
    rows, cols, t_steps = 32, 32, 6
    tr = build_split_arrays("train", 160, 100_000, rows=rows, cols=cols, t_steps=t_steps)
    va = build_split_arrays("val", 40, 200_000, rows=rows, cols=cols, t_steps=t_steps)
    te = build_split_arrays("test", 48, 300_000, rows=rows, cols=cols, t_steps=t_steps)

    # Verify strict zero overlap
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert len(set(a["scenario_ids"].tolist()) & set(b["scenario_ids"].tolist())) == 0
        assert len(set(a["seeds"].tolist()) & set(b["seeds"].tolist())) == 0

    x_tr = torch.from_numpy(tr["tensors"])
    x_va = torch.from_numpy(va["tensors"])
    x_te = torch.from_numpy(te["tensors"])

    # Controlled VALIDATION-ONLY sweep (never reads x_te!)
    # Fixed validation masks per patch grid so comparisons are strictly paired
    sweep_candidates: list[dict[str, Any]] = [
        {"name": "raw_mr60_p3x8_e24", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 48, "dec_depth": 1, "mr": 0.60, "loss": "raw", "obs_w": 1.0, "epochs": 24, "lr": 2e-3},
        {"name": "norm_mr60_p3x8_e32", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 64, "dec_depth": 2, "mr": 0.60, "loss": "normalized", "obs_w": 1.0, "epochs": 32, "lr": 2e-3},
        {"name": "norm_mr40_p3x8_e32", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 64, "dec_depth": 2, "mr": 0.40, "loss": "normalized", "obs_w": 0.0, "epochs": 32, "lr": 2e-3},
        {"name": "norm_mr60_p3x8_obs0_e32", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 64, "dec_depth": 2, "mr": 0.60, "loss": "normalized", "obs_w": 0.0, "epochs": 32, "lr": 2e-3},
        {"name": "norm_mr75_p3x8_obs0_e32", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 64, "dec_depth": 2, "mr": 0.75, "loss": "normalized", "obs_w": 0.0, "epochs": 32, "lr": 2e-3},
        {"name": "norm_mr60_p3x8_med_obs0_e40", "patch_t": 3, "patch_h": 8, "patch_w": 8, "embed_dim": 96, "depth": 3, "dec_dim": 64, "dec_depth": 2, "mr": 0.60, "loss": "normalized", "obs_w": 0.0, "epochs": 40, "lr": 1.5e-3},
        {"name": "norm_mr60_p2x8_obs0_e32", "patch_t": 2, "patch_h": 8, "patch_w": 8, "embed_dim": 64, "depth": 2, "dec_dim": 64, "dec_depth": 2, "mr": 0.60, "loss": "normalized", "obs_w": 0.0, "epochs": 32, "lr": 2e-3},
    ]

    sweep_results = []
    best_entry: dict[str, Any] | None = None
    best_cfg_dict: dict[str, Any] | None = None
    for idx, cdict in enumerate(sweep_candidates):
        cfg = FireMAEV2Config(
            in_chans=8,
            patch_t=cdict["patch_t"],
            patch_h=cdict["patch_h"],
            patch_w=cdict["patch_w"],
            embed_dim=cdict["embed_dim"],
            depth=cdict["depth"],
            num_heads=4,
            decoder_dim=cdict["dec_dim"],
            decoder_depth=cdict["dec_depth"],
            mask_ratio=cdict["mr"],
            loss_mode=cdict["loss"],
            obs_channel_weight=cdict["obs_w"],
        )
        tp = t_steps // cfg.patch_t
        hp = rows // cfg.patch_h
        wp = cols // cfg.patch_w
        torch.manual_seed(900 + idx)
        # Use common mask_ratio=0.60 on validation for fair apples-to-apples comparison across mask_ratio choices
        dummy = FireMAEV2(cfg)
        val_mask = dummy.make_random_mask(x_va.shape[0], tp * hp * wp, 0.60, torch.device("cpu"))
        _, res = _train_one(
            cfg, x_tr, x_va, epochs=cdict["epochs"], lr=cdict["lr"],
            weight_decay=1e-2, batch_size=16, seed=700, val_mask=val_mask,
        )
        row = {"config": cdict, **{k: v for k, v in res.items() if not k.endswith("_curve")}}
        sweep_results.append(row)
        print(f"[val sweep] {cdict['name']:30s} phys_mse={res['val_phys_mse']:.5f} cont_mse={res['val_cont_mse']:.5f} (tm_phys={res['val_train_mean_phys_mse']:.5f}) params={res['params']}")
        if best_entry is None or res["val_phys_mse"] < best_entry["val_phys_mse"]:
            best_entry = row
            best_cfg_dict = cdict

    assert best_entry is not None and best_cfg_dict is not None
    print(f"\n>>> FROZEN WINNER (by VAL phys_mse ONLY): {best_cfg_dict['name']} ({best_entry['val_phys_mse']:.5f})\n")

    # Freeze winning config and evaluate on TEST with 3 independent seeds (101, 202, 303)
    win_cfg = FireMAEV2Config(
        in_chans=8,
        patch_t=best_cfg_dict["patch_t"],
        patch_h=best_cfg_dict["patch_h"],
        patch_w=best_cfg_dict["patch_w"],
        embed_dim=best_cfg_dict["embed_dim"],
        depth=best_cfg_dict["depth"],
        num_heads=4,
        decoder_dim=best_cfg_dict["dec_dim"],
        decoder_depth=best_cfg_dict["dec_depth"],
        mask_ratio=best_cfg_dict["mr"],
        loss_mode=best_cfg_dict["loss"],
        obs_channel_weight=best_cfg_dict["obs_w"],
    )
    tp, hp, wp = t_steps // win_cfg.patch_t, rows // win_cfg.patch_h, cols // win_cfg.patch_w
    torch.manual_seed(4242)
    te_mask = FireMAEV2(win_cfg).make_random_mask(x_te.shape[0], tp * hp * wp, 0.60, torch.device("cpu"))

    # Baselines on EXACT same test mask (te_mask)
    tmp_m = FireMAEV2(win_cfg)
    te_targ, _ = tmp_m.patchify(x_te)
    tm_raw = _train_mean_baseline(tmp_m, x_tr, x_te.shape[0], te_targ.shape[1])
    tm_pc = _per_channel_mse(tm_raw, te_targ, te_mask, win_cfg.patch_t, win_cfg.patch_h, win_cfg.patch_w, fire_is_logit=False)
    vm_raw = _visible_mean_baseline(tmp_m, x_te, te_mask)
    vm_pc = _per_channel_mse(vm_raw, te_targ, te_mask, win_cfg.patch_t, win_cfg.patch_h, win_cfg.patch_w, fire_is_logit=False)

    # Original FireMAE baseline on test (only directly mask-aligned when patch_t=3,h=8,w=8; evaluate its own fixed mask on same patch grid)
    orig_cfg = FireMAEConfig(in_chans=8, patch_t=3, patch_h=8, patch_w=8, embed_dim=64, depth=2, num_heads=4, decoder_dim=48, decoder_depth=1, compute_tier="T0")
    orig_m = FireMAE(orig_cfg)
    orig_m.load_state_dict(torch.load(ML_ROOT / "artifacts/firemae/weights.pt", map_location="cpu", weights_only=True))
    orig_m.eval()
    with torch.no_grad():
        if (win_cfg.patch_t, win_cfg.patch_h, win_cfg.patch_w) == (3, 8, 8):
            orig_targ, _ = orig_m.patchify(x_te)
            tok_o, _ = orig_m.encode_tokens(x_te, mask=te_mask)
            dec_o = orig_m.enc_to_dec(tok_o)
            dec_o = torch.where(te_mask.unsqueeze(-1), orig_m.mask_token.expand(x_te.shape[0], te_mask.shape[1], -1), dec_o)
            dec_o = dec_o + orig_m._coord_embed(tp, hp, wp, x_te.device, x_te.dtype, orig_m.dec_pos_mlp)
            for blk in orig_m.decoder:
                dec_o = blk(dec_o)
            orig_pred = orig_m.head(orig_m.dec_norm(dec_o))
            orig_pc = _per_channel_mse(orig_pred, orig_targ, te_mask, 3, 8, 8, fire_is_logit=True)
        else:
            oo = orig_m.forward_mae(x_te, strategy="random", mask_ratio=0.60)
            orig_pc = _per_channel_mse(oo["pred"], oo["target"], oo["mask"], 3, 8, 8, fire_is_logit=True)

    # Multi-seed final test evaluation (3 independent seeds)
    test_seeds = (101, 202, 303)
    per_seed = []
    best_model: FireMAEV2 | None = None
    best_curves: dict[str, Any] = {}
    best_probes: dict[str, Any] = {}
    best_val_phys = float("inf")
    ch_accum = {nm: [] for nm in CH_NAMES}
    regime_accum: dict[str, list[float]] = {r["name"]: [] for r in REGIMES}

    for sd in test_seeds:
        val_m_sd = FireMAEV2(win_cfg).make_random_mask(x_va.shape[0], tp * hp * wp, 0.60, torch.device("cpu"))
        m, info = _train_one(
            win_cfg, x_tr, x_va, epochs=best_cfg_dict["epochs"], lr=best_cfg_dict["lr"],
            weight_decay=1e-2, batch_size=16, seed=sd, val_mask=val_m_sd,
        )
        with torch.no_grad():
            to = m.forward_mae(x_te, mask=te_mask)
            pc = _per_channel_mse(to["pred_raw"], to["target_raw"], te_mask, win_cfg.patch_t, win_cfg.patch_h, win_cfg.patch_w)
            phys_mse = float(np.mean([pc[CH_NAMES[c]] for c in PHYS_IDX]))
            cont_mse = float(np.mean([pc[CH_NAMES[c]] for c in CONT_IDX]))
            for nm in CH_NAMES:
                ch_accum[nm].append(pc[nm])
            # Per-regime test error (6 physical channels)
            for reg in REGIMES:
                rm = te["regime_labels"] == reg["id"]
                if np.any(rm):
                    r_pc = _per_channel_mse(to["pred_raw"][rm], to["target_raw"][rm], te_mask[rm], win_cfg.patch_t, win_cfg.patch_h, win_cfg.patch_w)
                    regime_accum[reg["name"]].append(float(np.mean([r_pc[CH_NAMES[c]] for c in PHYS_IDX])))
        probes = _eval_downstream_probes(m, tr, te, budgets=(32, 64, 128))
        per_seed.append({
            "seed": sd,
            "val_phys_mse": info["val_phys_mse"],
            "test_phys_mse": round(phys_mse, 5),
            "test_phys_rmse": round(float(np.sqrt(phys_mse)), 5),
            "test_cont_mse": round(cont_mse, 5),
            "test_cont_rmse": round(float(np.sqrt(cont_mse)), 5),
            "test_per_channel_mse": {k: round(v, 5) for k, v in pc.items()},
            "downstream_probes": probes,
        })
        # Select checkpoint strictly by validation phys MSE (never test!)
        if info["val_phys_mse"] < best_val_phys:
            best_val_phys = info["val_phys_mse"]
            best_model = m
            best_curves = info
            best_probes = probes

    assert best_model is not None
    # Save best model checkpoint & TorchScript parity check
    best_w = ART_DIR / "best_model.pt"
    best_ts = ART_DIR / "best_torchscript.pt"
    torch.save(best_model.state_dict(), best_w)
    ex = x_te[:2]
    traced = torch.jit.trace(best_model, (ex,), strict=False, check_trace=False)
    traced.save(str(best_ts))
    reloaded = torch.jit.load(str(best_ts), map_location="cpu")
    reloaded.eval()
    with torch.no_grad():
        ts_diff = float((best_model(ex) - reloaded(ex)).abs().max().item())

    phys_vals = [s["test_phys_mse"] for s in per_seed]
    cont_vals = [s["test_cont_mse"] for s in per_seed]
    tm_phys = float(np.mean([tm_pc[CH_NAMES[c]] for c in PHYS_IDX]))
    tm_cont = float(np.mean([tm_pc[CH_NAMES[c]] for c in CONT_IDX]))
    vm_phys = float(np.mean([vm_pc[CH_NAMES[c]] for c in PHYS_IDX]))
    vm_cont = float(np.mean([vm_pc[CH_NAMES[c]] for c in CONT_IDX]))
    orig_phys = float(np.mean([orig_pc[CH_NAMES[c]] for c in PHYS_IDX]))
    orig_cont = float(np.mean([orig_pc[CH_NAMES[c]] for c in CONT_IDX]))

    # Honest verdict against acceptance criteria
    beats_all_recon = (
        float(np.mean(phys_vals)) < min(tm_phys, vm_phys, orig_phys)
        and all(v < min(tm_phys, vm_phys, orig_phys) for v in phys_vals)
    )
    wins_32_list = [s["downstream_probes"]["32"]["wins_vs_raw_base"] for s in per_seed]
    wins_downstream = sum(1 for w in wins_32_list if w >= 2) >= 2
    if beats_all_recon and wins_downstream:
        verdict = "KEPT"
    elif beats_all_recon:
        verdict = "PARTIAL"
    else:
        verdict = "DROPPED"

    test_summary = {
        "provenance": "simulated-trained",
        "git_sha": git_sha,
        "selected_config": best_cfg_dict,
        "params": count_params(best_model),
        "wall_time_s": round(time.perf_counter() - t_start, 3),
        "torchscript_max_abs_diff": ts_diff,
        "torchscript_parity_ok": bool(ts_diff < 1e-4),
        "onnx_exported": False,
        "firemae_v2_phys_mse_mean": round(float(np.mean(phys_vals)), 5),
        "firemae_v2_phys_mse_std": round(float(np.std(phys_vals, ddof=1)), 5),
        "firemae_v2_phys_rmse_mean": round(float(np.mean([s["test_phys_rmse"] for s in per_seed])), 5),
        "firemae_v2_cont_mse_mean": round(float(np.mean(cont_vals)), 5),
        "firemae_v2_cont_mse_std": round(float(np.std(cont_vals, ddof=1)), 5),
        "firemae_v2_per_channel_mse_mean": {nm: round(float(np.mean(ch_accum[nm])), 5) for nm in CH_NAMES},
        "firemae_v2_by_regime_phys_mse": {k: round(float(np.mean(v)), 5) for k, v in regime_accum.items() if v},
        "baselines": {
            "train_mean_phys_mse": round(tm_phys, 5),
            "train_mean_cont_mse": round(tm_cont, 5),
            "train_mean_per_channel_mse": {k: round(v, 5) for k, v in tm_pc.items()},
            "visible_mean_phys_mse": round(vm_phys, 5),
            "visible_mean_cont_mse": round(vm_cont, 5),
            "visible_mean_per_channel_mse": {k: round(v, 5) for k, v in vm_pc.items()},
            "orig_firemae_phys_mse": round(orig_phys, 5),
            "orig_firemae_cont_mse": round(orig_cont, 5),
            "orig_firemae_per_channel_mse": {k: round(v, 5) for k, v in orig_pc.items()},
        },
        "per_seed": per_seed,
        "downstream_wins_at_32_by_seed": wins_32_list,
        "verdict": verdict,
    }

    save_json(ART_DIR / "sweep_results.json", {"selection_split": "val_only", "best_config": best_cfg_dict, "candidates": sweep_results})
    save_json(ART_DIR / "test_results.json", test_summary)
    _save_plots(best_curves, test_summary, best_probes, ART_DIR)

    # Checksums
    cs_lines = []
    for p in sorted(ART_DIR.iterdir()):
        if p.is_file() and p.name != "checksums.sha256":
            cs_lines.append(f"{sha256_file(p)}  {p.name}")
    (ART_DIR / "checksums.sha256").write_text("\n".join(cs_lines) + "\n", encoding="utf-8")

    # Experimental model card
    card = "\n".join([
        "# Model Card — `FireMAE v2` (Recovery Experiment)",
        "",
        "- **Status:** Isolated recovery experiment under `experiments/firemae_recovery/` (original `FireMAE` checkpoint preserved untouched).",
        "- **Provenance Tag:** `simulated-trained`",
        f"- **Selected Config (VAL ONLY):** `{best_cfg_dict['name']}`",
        f"- **Parameters:** `{count_params(best_model)}`",
        f"- **Verdict:** **`{verdict}`**",
        f"- **Export Parity:** TorchScript max_abs_diff `{ts_diff:.2e}` (ok={ts_diff < 1e-4}); `onnx_exported: false` (missing `onnx`/`onnxscript` offline).",
        "",
        "## Test Results (3 Independent Seeds)",
        "",
        f"- 6-physical-ch MSE: **`{test_summary['firemae_v2_phys_mse_mean']:.5f} ± {test_summary['firemae_v2_phys_mse_std']:.5f}`** vs TrainMean `{tm_phys:.5f}` vs VisibleMean `{vm_phys:.5f}` vs Orig FireMAE `{orig_phys:.5f}`",
        f"- 7-cont-ch MSE (incl. random cloud mask `obs_mask`): **`{test_summary['firemae_v2_cont_mse_mean']:.5f} ± {test_summary['firemae_v2_cont_mse_std']:.5f}`** vs TrainMean `{tm_cont:.5f}` vs VisibleMean `{vm_cont:.5f}` vs Orig FireMAE `{orig_cont:.5f}`",
        f"- Downstream wins at `n_labeled=32` by seed: `{wins_32_list}` (out of 3 tasks)",
        "",
    ])
    (ART_DIR / "model_card.md").write_text(card, encoding="utf-8")

    print(f"=== FINAL TEST VERDICT: {verdict} ===")
    print(f"  6-phys MSE: v2={test_summary['firemae_v2_phys_mse_mean']:.5f} ± {test_summary['firemae_v2_phys_mse_std']:.5f} | TrainMean={tm_phys:.5f} | VisMean={vm_phys:.5f} | Orig={orig_phys:.5f}")
    print(f"  7-cont MSE: v2={test_summary['firemae_v2_cont_mse_mean']:.5f} ± {test_summary['firemae_v2_cont_mse_std']:.5f} | TrainMean={tm_cont:.5f} | VisMean={vm_cont:.5f} | Orig={orig_cont:.5f}")
    print(f"  Downstream wins@32: {wins_32_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
