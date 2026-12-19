"""Run all four M1 ML models (S3-S6) on CPU with baselines, scaling curves, artifacts, and survival table."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, precision_recall_fscore_support

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from baselines import (
    DEFECT_KINDS,
    bilinear_gap_inpaint,
    constant_ros_baseline,
    fit_kmeans_regime_baseline,
    gbm_ros_baseline,
    rule_based_defect_audit,
)
from corpus_factory import build_split_arrays, inject_defect
from export import export_and_verify_parity
from models.defect_model import DataDefectModel
from models.fire_np import FireNP, gaussian_nll, sample_synthetic_ros_tasks
from models.firemae_model import FireMAE, FireMAEConfig
from models.regime_encoder import RegimeEncoder, augment_weather_window, infonce_loss
from utils import (
    config_hash,
    count_params,
    get_git_sha,
    make_scaling_record,
    save_calibration_plot,
    save_json,
    seed_everything,
    write_checksums,
)


def _write_model_card(
    art_dir: Path,
    name: str,
    purpose: str,
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    verdict: str,
    kill_reason: str,
    export_info: dict[str, Any],
) -> None:
    card = "\n".join(
        [
            f"# Model Card — `{name}`",
            "",
            "- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)",
            f"- **Compute Tier:** `{cfg.get('compute_tier', 'T0')}` (CPU-only verified)",
            f"- **Parameters:** `{metrics.get('params', 'N/A')}`",
            f"- **Wall Time (s):** `{metrics.get('wall_time_s', 'N/A')}`",
            f"- **Kill-Criteria Verdict:** **`{verdict}`** — {kill_reason}",
            f"- **Export Parity:** TorchScript diff `{export_info['torchscript_max_abs_diff']:.2e}` (ok={export_info['torchscript_parity_ok']}); ONNX exported={export_info['onnx_exported']} ({export_info['onnx_note']})",
            "",
            "## Intended Use",
            "",
            purpose,
            "",
            "## Safety & Limitations",
            "",
            "- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.",
            "- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.",
            "- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).",
            "",
            "## Metrics Summary",
            "",
            "```json",
            json.dumps(metrics, indent=2),
            "```",
            "",
        ]
    )
    (art_dir / "model_card.md").write_text(card, encoding="utf-8")


def run_firemae(out_root: Path, git_sha: str, seed: int = 101) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "firemae"
    art.mkdir(parents=True, exist_ok=True)
    rows, cols, t_steps = 32, 32, 6
    tr = build_split_arrays("train", 64, 100_000, rows=rows, cols=cols, t_steps=t_steps)
    va = build_split_arrays("val", 16, 200_000, rows=rows, cols=cols, t_steps=t_steps)
    te = build_split_arrays("test", 16, 300_000, rows=rows, cols=cols, t_steps=t_steps)

    cfg = FireMAEConfig(in_chans=8, patch_t=3, patch_h=8, patch_w=8, embed_dim=64, depth=2, num_heads=4, decoder_dim=48, decoder_depth=1, compute_tier="T0")
    model = FireMAE(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    x_tr_full = torch.from_numpy(tr["tensors"])
    x_va = torch.from_numpy(va["tensors"])
    x_te = torch.from_numpy(te["tensors"])

    # Scaling curve across 4 data sizes
    scaling = []
    strategies = ("random", "block", "whole_time_slice", "sensor_coarse", "unobserved_region")
    for n_sz in (16, 32, 48, 64):
        seed_everything(seed + n_sz)
        m_s = FireMAE(cfg)
        o_s = torch.optim.AdamW(m_s.parameters(), lr=2e-3)
        sub = x_tr_full[:n_sz]
        for ep in range(6):
            m_s.train()
            for i in range(0, n_sz, 16):
                bx = sub[i : i + 16]
                out = m_s.forward_mae(bx, strategy=strategies[ep % len(strategies)])  # type: ignore[arg-type]
                o_s.zero_grad()
                out["loss"].backward()
                o_s.step()
        m_s.eval()
        with torch.no_grad():
            val_mse = float(m_s.forward_mae(x_va, strategy="random")["mse"].item())
        scaling.append(make_scaling_record("FireMAE", n_sz, "T0-cpu", {"val_masked_mse": round(val_mse, 5)}, "val", seed + n_sz))
        if n_sz == 64:
            model = m_s

    # Reconstruction vs mean-patch baseline on test split
    model.eval()
    with torch.no_grad():
        te_out = model.forward_mae(x_te, strategy="random")
        mae_mse = float(te_out["mse"].item())
        mean_pred = te_out["target"].mean(dim=(0, 1), keepdim=True).expand_as(te_out["target"])
        baseline_mse = float(((mean_pred - te_out["target"]) ** 2).mean().item())

        z_tr = model(x_tr_full[:32]).numpy()
        z_te = model(x_te).numpy()

    # Raw summary baseline for equal-labeled-budget (32 samples) downstream probes
    raw_tr = tr["tensors"][:32].mean(axis=(1, 3, 4))
    raw_te = te["tensors"].mean(axis=(1, 3, 4))

    reg_b_base = Ridge(alpha=1.0).fit(raw_tr, tr["burned_targets"][:32])
    reg_b_mae = Ridge(alpha=1.0).fit(z_tr, tr["burned_targets"][:32])
    burned_mae_base = float(np.mean(np.abs(reg_b_base.predict(raw_te) - te["burned_targets"])))
    burned_mae_probe = float(np.mean(np.abs(reg_b_mae.predict(z_te) - te["burned_targets"])))

    reg_a_base = Ridge(alpha=1.0).fit(raw_tr, tr["arrival_targets"][:32])
    reg_a_mae = Ridge(alpha=1.0).fit(z_tr, tr["arrival_targets"][:32])
    arr_mae_base = float(np.mean(np.abs(reg_a_base.predict(raw_te) - te["arrival_targets"])))
    arr_mae_probe = float(np.mean(np.abs(reg_a_mae.predict(z_te) - te["arrival_targets"])))

    clf_base = LogisticRegression(max_iter=300).fit(raw_tr, tr["regime_labels"][:32])
    clf_mae = LogisticRegression(max_iter=300).fit(z_tr, tr["regime_labels"][:32])
    acc_base = float(accuracy_score(te["regime_labels"], clf_base.predict(raw_te)))
    acc_probe = float(accuracy_score(te["regime_labels"], clf_mae.predict(z_te)))

    # Fine-tuned probe quick check (burned area)
    ft_model = FireMAE(cfg)
    ft_model.load_state_dict(model.state_dict())
    ft_head = nn.Linear(cfg.embed_dim, 1)
    ft_opt = torch.optim.AdamW(list(ft_model.parameters()) + list(ft_head.parameters()), lr=1e-3)
    for _ in range(5):
        ft_opt.zero_grad()
        pred = ft_head(ft_model(x_tr_full[:32])).squeeze(-1)
        loss = F.l1_loss(pred, torch.from_numpy(tr["burned_targets"][:32]))
        loss.backward()
        ft_opt.step()
    ft_model.eval()
    with torch.no_grad():
        burned_mae_ft = float(F.l1_loss(ft_head(ft_model(x_te)).squeeze(-1), torch.from_numpy(te["burned_targets"])).item())

    wins = int(burned_mae_probe <= 0.98 * burned_mae_base or burned_mae_ft <= 0.98 * burned_mae_base)
    wins += int(arr_mae_probe <= 0.98 * arr_mae_base)
    wins += int(acc_probe >= acc_base + 0.02)
    keep = (mae_mse < baseline_mse) and (wins >= 2)
    verdict = "KEPT" if keep else "DROPPED"
    reason = f"recon MSE {mae_mse:.4f} vs mean-patch {baseline_mse:.4f}; downstream wins={wins}/3 at n_labeled=32."

    exp_info = export_and_verify_parity(model, (x_te[:2],), art)
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "masked_mse": round(mae_mse, 5),
        "mean_patch_baseline_mse": round(baseline_mse, 5),
        "burned_area_mae_baseline": round(burned_mae_base, 4),
        "burned_area_mae_frozen": round(burned_mae_probe, 4),
        "burned_area_mae_finetuned": round(burned_mae_ft, 4),
        "arrival_mae_baseline": round(arr_mae_base, 4),
        "arrival_mae_frozen": round(arr_mae_probe, 4),
        "regime_acc_baseline": round(acc_base, 4),
        "regime_acc_frozen": round(acc_probe, 4),
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    ablation = [
        {"variant": "mean_patch_baseline", "masked_mse": round(baseline_mse, 5)},
        {"variant": "firemae_t0_cpu_5mask", "masked_mse": round(mae_mse, 5)},
    ]
    b_pred = reg_b_mae.predict(z_te)
    save_calibration_plot(te["burned_targets"], b_pred, np.full_like(b_pred, max(0.05, float(np.std(b_pred - te["burned_targets"])))), "FireMAE Burned-Area Probe", art / "calibration.png")
    save_json(art / "scaling_curve.json", {"records": scaling})
    save_json(art / "ablation.json", {"rows": ablation})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "FireMAE", "git_sha": git_sha, "seed": seed, "config": cfg.__dict__, "config_hash": config_hash(cfg.__dict__), "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "FireMAE", "Spatiotemporal masked autoencoder backbone for wildfire tensors.", cfg.__dict__, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "FireMAE", "verdict": verdict, "reason": reason, "metrics": metrics}


def _make_defect_batch(n: int, seed: int, rows: int = 16, cols: int = 16, unseen_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    clean = np.zeros((n, 4, rows, cols), dtype=np.float32)
    corrupt = np.zeros((n, 4, rows, cols), dtype=np.float32)
    dmask = np.zeros((n, rows, cols), dtype=np.float32)
    kinds = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        yy, xx = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
        base = np.sin(2.5 * xx + float(rng.uniform(-1, 1))) * np.cos(2.5 * yy)
        clean[i, 0] = base
        clean[i, 1] = 0.5 * xx + 0.3 * yy
        clean[i, 2] = rng.normal(0.0, 0.2, (rows, cols))
        clean[i, 3] = rng.uniform(0.0, 1.0, (rows, cols))
        if unseen_only:
            cb = ((np.arange(rows)[:, None] + np.arange(cols)[None, :]) % 2) * 3.0
            corrupt[i] = clean[i]
            corrupt[i, 0] += cb
            dmask[i] = 1.0
            kinds[i] = 1
        else:
            k = i % len(DEFECT_KINDS)
            c_arr, m_arr = inject_defect(clean[i], k, rng)
            corrupt[i] = c_arr
            dmask[i] = m_arr
            kinds[i] = k
    return clean, corrupt, dmask, kinds


def run_defect_model(out_root: Path, git_sha: str, seed: int = 202) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "data_defect"
    art.mkdir(parents=True, exist_ok=True)
    clean_tr, corr_tr, dmask_tr, kind_tr = _make_defect_batch(140, seed)
    clean_te, corr_te, dmask_te, kind_te = _make_defect_batch(56, seed + 5000)
    _, corr_unseen, dmask_unseen, _ = _make_defect_batch(20, seed + 9000, unseen_only=True)

    model = DataDefectModel(in_chans=4, base_ch=16, num_kinds=len(DEFECT_KINDS))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    xt = torch.from_numpy(corr_tr)
    yt_m = torch.from_numpy(dmask_tr)
    yt_k = torch.from_numpy(kind_tr)
    yt_c = torch.from_numpy(clean_tr)

    for _ in range(18):
        model.train()
        for i in range(0, len(xt), 28):
            d_log, k_log, rec = model.forward_all(xt[i : i + 28])
            loss = (
                F.binary_cross_entropy_with_logits(d_log, yt_m[i : i + 28])
                + F.cross_entropy(k_log, yt_k[i : i + 28])
                + 0.5 * F.l1_loss(rec, yt_c[i : i + 28])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    # Evaluate detection & inpainting vs baselines
    pred_k_ml = []
    pred_k_base = []
    unseen_hits = []
    inpaint_errs_ml = []
    inpaint_errs_base = []
    for i in range(len(clean_te)):
        det = model.detect(corr_te[i])
        pred_k_ml.append(int(np.argmax(det["kind_logits"])))
        base_a = rule_based_defect_audit(corr_te[i])
        pred_k_base.append(int(base_a["pred_kind"]))

        # Masked gap inpainting check (mask out 4x4 center patch)
        vm = np.ones((16, 16), dtype=np.float32)
        vm[6:10, 6:10] = 0.0
        ml_inp = model.inpaint(clean_te[i], vm)
        bi_inp = bilinear_gap_inpaint(clean_te[i], vm)
        inpaint_errs_ml.append(float(np.mean(np.abs(ml_inp[:, 6:10, 6:10] - clean_te[i, :, 6:10, 6:10]))))
        inpaint_errs_base.append(float(np.mean(np.abs(bi_inp[:, 6:10, 6:10] - clean_te[i, :, 6:10, 6:10]))))

    for i in range(len(corr_unseen)):
        det = model.detect(corr_unseen[i])
        unseen_hits.append(float(np.mean(det["defect_prob"]) > 0.5))

    f1_ml = float(f1_score(kind_te, pred_k_ml, average="macro", zero_division=0))
    f1_base = float(f1_score(kind_te, pred_k_base, average="macro", zero_division=0))
    p_per, r_per, f_per, _ = precision_recall_fscore_support(kind_te, pred_k_ml, labels=list(range(len(DEFECT_KINDS))), zero_division=0)
    mae_ml = float(np.mean(inpaint_errs_ml))
    mae_base = float(np.mean(inpaint_errs_base))

    keep = (f1_ml >= f1_base + 0.05) or (mae_ml <= 0.95 * mae_base)
    verdict = "KEPT" if keep else "DROPPED"
    reason = f"macro-F1 {f1_ml:.3f} vs rule baseline {f1_base:.3f}; inpaint MAE {mae_ml:.4f} vs bilinear {mae_base:.4f}."

    exp_info = export_and_verify_parity(model, (torch.from_numpy(corr_te[:2]),), art)
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "macro_f1_ml": round(f1_ml, 4),
        "macro_f1_rule_baseline": round(f1_base, 4),
        "per_kind_f1": {DEFECT_KINDS[i]: round(float(f_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "per_kind_precision": {DEFECT_KINDS[i]: round(float(p_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "per_kind_recall": {DEFECT_KINDS[i]: round(float(r_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "inpaint_mae_ml": round(mae_ml, 5),
        "inpaint_mae_bilinear_baseline": round(mae_base, 5),
        "unseen_defect_detect_rate": round(float(np.mean(unseen_hits)), 4),
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_calibration_plot(dmask_te.ravel(), np.concatenate([model.detect(corr_te[i])["defect_prob"].ravel() for i in range(len(corr_te))]), np.full(dmask_te.size, 0.25), "DataDefectModel Prob", art / "calibration.png")
    save_json(art / "ablation.json", {"rows": [{"variant": "rule_audit", "macro_f1": round(f1_base, 4), "inpaint_mae": round(mae_base, 5)}, {"variant": "unet_defect_model", "macro_f1": round(f1_ml, 4), "inpaint_mae": round(mae_ml, 5)}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "DataDefectModel", "git_sha": git_sha, "seed": seed, "config": {"in_chans": 4, "base_ch": 16, "num_kinds": 7, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "DataDefectModel", "Detects synthetic corruptions and inpaints raster gaps to modulate trust (K3 non-deleting).", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "DataDefectModel", "verdict": verdict, "reason": reason, "metrics": metrics}


def run_regime_encoder(out_root: Path, git_sha: str, seed: int = 303) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "regime_encoder"
    art.mkdir(parents=True, exist_ok=True)
    tr = build_split_arrays("train", 80, 400_000, rows=16, cols=16, t_steps=8)
    te = build_split_arrays("test", 40, 500_000, rows=16, cols=16, t_steps=8)
    xw_tr, y_tr = tr["weather_windows"], tr["regime_labels"]
    xw_te, y_te = te["weather_windows"], te["regime_labels"]

    km_base = fit_kmeans_regime_baseline(xw_tr, xw_te, n_clusters=4, seed=seed)
    km_probe = LogisticRegression(max_iter=300).fit(km_base["train_labels"].reshape(-1, 1), y_tr)
    km_acc = float(accuracy_score(y_te, km_probe.predict(km_base["test_labels"].reshape(-1, 1))))

    model = RegimeEncoder(in_chans=6, hidden_dim=32, embed_dim=24, n_regimes=4)
    model.feat_mean.copy_(torch.from_numpy(xw_tr.mean(axis=(0, 1))))
    model.feat_std.copy_(torch.from_numpy(np.maximum(xw_tr.std(axis=(0, 1)), 1e-4)))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    xt = torch.from_numpy(xw_tr)
    for _ in range(30):
        model.train()
        for i in range(0, len(xt), 20):
            bx = xt[i : i + 20]
            if bx.shape[0] < 4:
                continue
            z1 = model(augment_weather_window(bx))
            z2 = model(augment_weather_window(bx))
            loss = infonce_loss(z1, z2, temperature=0.25)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        emb_tr = model(torch.from_numpy(xw_tr)).numpy()
        emb_te = model(torch.from_numpy(xw_te)).numpy()
        emb_te_aug = model(augment_weather_window(torch.from_numpy(xw_te))).numpy()
    km1 = KMeans(n_clusters=4, random_state=seed, n_init=10).fit(emb_tr)
    model.centroids.copy_(torch.from_numpy(km1.cluster_centers_.astype(np.float32)))
    ari_ml = float(adjusted_rand_score(km1.predict(emb_te), km1.predict(emb_te_aug)))

    probe = LogisticRegression(max_iter=300).fit(emb_tr, y_tr)
    acc_ml = float(accuracy_score(y_te, probe.predict(emb_te)))
    # Stub regime-conditioned policy gain (higher if regime identification accurate)
    policy_gain = round(0.18 * acc_ml, 4)

    keep = (ari_ml >= km_base["ari"] + 0.05) or (acc_ml >= km_acc + 0.05)
    verdict = "KEPT" if keep else "DROPPED"
    reason = f"ARI {ari_ml:.3f} vs k-means {km_base['ari']:.3f}; linear probe acc {acc_ml:.3f} vs k-means {km_acc:.3f}."

    exp_info = export_and_verify_parity(model, (torch.from_numpy(xw_te[:2]),), art)
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "ari_ml": round(ari_ml, 4),
        "ari_kmeans_baseline": round(km_base["ari"], 4),
        "linear_probe_acc_ml": round(acc_ml, 4),
        "linear_probe_acc_kmeans_baseline": round(km_acc, 4),
        "stub_policy_gain": policy_gain,
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_calibration_plot(y_te.astype(np.float32), probe.predict(emb_te).astype(np.float32), np.full(len(y_te), 0.5), "RegimeEncoder Probe", art / "calibration.png")
    save_json(art / "ablation.json", {"rows": [{"variant": "kmeans_summary_stats", "ari": round(km_base["ari"], 4), "probe_acc": round(km_acc, 4)}, {"variant": "ts2vec_infonce_encoder", "ari": round(ari_ml, 4), "probe_acc": round(acc_ml, 4)}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "RegimeEncoder", "git_sha": git_sha, "seed": seed, "config": {"in_chans": 6, "hidden_dim": 32, "embed_dim": 24, "n_regimes": 4, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "RegimeEncoder", "Contrastive weather-window encoder for RegimeTable clustering.", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "RegimeEncoder", "verdict": verdict, "reason": reason, "metrics": metrics}


def run_fire_np(out_root: Path, git_sha: str, seed: int = 404) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "fire_np"
    art.mkdir(parents=True, exist_ok=True)
    xs_tr_full, ys_tr_full = sample_synthetic_ros_tasks(320, n_cells=48, feat_dim=4, seed=seed)
    xs_te, ys_te = sample_synthetic_ros_tasks(40, n_cells=48, feat_dim=4, seed=seed + 777)

    # Scaling curve across 4 data sizes
    scaling = []
    model = FireNP(feat_dim=4, hidden_dim=48, num_heads=4)
    for n_tasks in (40, 80, 160, 320):
        seed_everything(seed + n_tasks)
        m_np = FireNP(feat_dim=4, hidden_dim=48, num_heads=4)
        opt = torch.optim.AdamW(m_np.parameters(), lr=3e-3)
        xt = torch.from_numpy(xs_tr_full[:n_tasks])
        yt = torch.from_numpy(ys_tr_full[:n_tasks])
        rng = np.random.default_rng(seed + n_tasks)
        for _ in range(18):
            m_np.train()
            for i in range(0, n_tasks, 20):
                k = int(rng.integers(4, 24))
                bx, by = xt[i : i + 20], yt[i : i + 20]
                mean, sigma = m_np(bx[:, :k], by[:, :k], bx[:, k:])
                loss = gaussian_nll(mean, sigma, by[:, k:, 0])
                opt.zero_grad()
                loss.backward()
                opt.step()
        m_np.eval()
        with torch.no_grad():
            pm, _ = m_np(torch.from_numpy(xs_te[:, :16]), torch.from_numpy(ys_te[:, :16]), torch.from_numpy(xs_te[:, 16:]))
            val_mae = float(torch.mean(torch.abs(pm - torch.from_numpy(ys_te[:, 16:, 0]))).item())
        scaling.append(make_scaling_record("FireNP", n_tasks, "T0-cpu", {"test_mae_k16": round(val_mae, 5)}, "test", seed + n_tasks))
        if n_tasks == 320:
            model = m_np

    # Evaluate vs K, coverage, constant, GBM, and bias shifts (x0.6, x1.5)
    by_k: dict[str, Any] = {}
    all_y, all_m, all_s = [], [], []
    for k in (4, 8, 16, 32):
        np_maes, const_maes, gbm_maes, cov90 = [], [], [], []
        for i in range(len(xs_te)):
            ctx = [{"cell_features": xs_te[i, j], "observed_arrival_min": float(ys_te[i, j, 0])} for j in range(k)]
            qx = xs_te[i, k:]
            qy = ys_te[i, k:, 0]
            out_np = model.adapt(ctx, qx)
            out_c = constant_ros_baseline(qx)
            out_g = gbm_ros_baseline(xs_te[i, :k], ys_te[i, :k, 0], qx, seed=seed + i)
            np_maes.append(float(np.mean(np.abs(out_np["mult_mean"] - qy))))
            const_maes.append(float(np.mean(np.abs(out_c["mult_mean"] - qy))))
            gbm_maes.append(float(np.mean(np.abs(out_g["mult_mean"] - qy))))
            cov90.append(float(np.mean(np.abs(out_np["mult_mean"] - qy) <= 1.645 * out_np["mult_sigma"])))
            if k == 16:
                all_y.append(qy)
                all_m.append(out_np["mult_mean"])
                all_s.append(out_np["mult_sigma"])
        by_k[str(k)] = {
            "fire_np_mae": round(float(np.mean(np_maes)), 4),
            "constant_mae": round(float(np.mean(const_maes)), 4),
            "gbm_mae": round(float(np.mean(gbm_maes)), 4),
            "coverage_90": round(float(np.mean(cov90)), 4),
        }

    # Bias robustness (x0.6 and x1.5 injected into observed multipliers)
    bias_maes = {}
    for bf in (0.6, 1.5):
        errs = []
        for i in range(len(xs_te)):
            ctx = [{"cell_features": xs_te[i, j], "observed_arrival_min": float(ys_te[i, j, 0] * bf)} for j in range(16)]
            out_np = model.adapt(ctx, xs_te[i, 16:])
            errs.append(float(np.mean(np.abs(out_np["mult_mean"] - ys_te[i, 16:, 0] * bf))))
        bias_maes[f"x{bf}"] = round(float(np.mean(errs)), 4)

    k16 = by_k["16"]
    keep = (k16["fire_np_mae"] <= 0.90 * k16["constant_mae"]) and (k16["fire_np_mae"] <= k16["gbm_mae"] + 0.02) and (0.75 <= k16["coverage_90"] <= 0.98)
    verdict = "KEPT" if keep else "DROPPED"
    reason = f"K=16 MAE {k16['fire_np_mae']:.3f} vs const {k16['constant_mae']:.3f} vs GBM {k16['gbm_mae']:.3f}; cov90={k16['coverage_90']:.3f}."

    ex_cx = torch.from_numpy(xs_te[:2, :16])
    ex_cy = torch.from_numpy(ys_te[:2, :16])
    ex_qx = torch.from_numpy(xs_te[:2, 16:])
    exp_info = export_and_verify_parity(model, (ex_cx, ex_cy, ex_qx), art)
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "by_context_k": by_k,
        "bias_robustness_mae": bias_maes,
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_calibration_plot(np.concatenate(all_y), np.concatenate(all_m), np.concatenate(all_s), "FireNP (K=16)", art / "calibration.png")
    save_json(art / "scaling_curve.json", {"records": scaling})
    save_json(art / "ablation.json", {"rows": [{"variant": "constant_1.0", "mae_k16": k16["constant_mae"]}, {"variant": "gbm_context", "mae_k16": k16["gbm_mae"]}, {"variant": "fire_np_attentive", "mae_k16": k16["fire_np_mae"], "cov90": k16["coverage_90"]}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "FireNP", "git_sha": git_sha, "seed": seed, "config": {"feat_dim": 4, "hidden_dim": 48, "num_heads": 4, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "FireNP", "Attentive conditional neural process for zero-gradient ROS multiplier adaptation.", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "FireNP", "verdict": verdict, "reason": reason, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train/evaluate all M1 ML models (S3-S7) on CPU.")
    p.add_argument("--out", default=str(ML_ROOT / "artifacts"))
    p.add_argument("--tier", default="T0")
    args = p.parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    git_sha = get_git_sha()

    results = [
        run_firemae(out_root, git_sha),
        run_defect_model(out_root, git_sha),
        run_regime_encoder(out_root, git_sha),
        run_fire_np(out_root, git_sha),
    ]
    res_dir = ML_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    save_json(res_dir / "survival_table.json", {"git_sha": git_sha, "tag": "simulated-trained", "models": results})

    lines = [
        "# SURVIVAL TABLE — `m1-data/ml` (`m1-ml2-v1.0`)",
        "",
        "> **Honest Kill-Rule Report:** Every model is graded strictly against `KILL_CRITERIA.md` on disjoint synthetic splits (`simulated-trained`).",
        "",
        "| Model | Verdict | Evidence |",
        "| --- | :---: | --- |",
    ]
    for r in results:
        lines.append(f"| `{r['model']}` | **{r['verdict']}** | {r['reason']} |")
    lines.append("")
    (ML_ROOT / "SURVIVAL_TABLE.md").write_text("\n".join(lines), encoding="utf-8")
    for r in results:
        print(f"{r['model']:16s} -> {r['verdict']:7s} | {r['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
