# KAIROS — Known Limitations and Responsible-Use Boundaries

1. **No real-world dynamic wildfire-spread validation:** All propagation, posterior-SMC, and dispatch evaluations use synthetic/simulated fire scenarios (`simulated-trained`). Current public datasets validate **observation segmentation, retrospective fire-size correlation, and weather error modeling only**.
2. **Bounded real-data subsets:**
   - Sen2Fire: `127 / 2,466` patches (`5.15%`), only `5` positive test patches in `scene4` (wide patch-level bootstrap CIs, e.g., `segformer s=42: [0.018, 0.542]`).
   - EO4Wildfires: `327 / 31,730` events (`1.03%`), `66` test events; event-level CIs overlap modestly between `cross_attention` and `early_concat`.
   - GEFS v12: `5 / 31` members across `3` dates (`2024-01-15`, `2024-07-15`, `2024-10-15`) — NOT a full 365-day operational archive.
   - FPA-FOD v2: `33,600 / ~2.66M` records; lacks weather, fuel, terrain, and suppression covariates.
3. **CPU-only scratch training:** Although an `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,151 MiB`) is physically present, system Python runs `torch 2.14.1+cpu`. All Phase 4 vision models were trained from scratch (`pretrained_weights=False`) at downsampled resolution (`128×128` Sen2Fire, `64×64` EO4Wildfires).
4. **Probability calibration & threshold transfer:**
   - `pos_weight` Dice+BCE training on Sen2Fire causes elevated Brier scores (`0.084–0.215` vs `0.054` prevalence). Post-hoc calibration is required before feeding scores into downstream likelihoods.
   - Thresholds tuned on `scene3` (`1.87%` pos) transfer imperfectly to `scene4` (`5.66%` pos), causing occasional high FPR or low recall.
5. **Raw NWP ensemble underdispersion & bias:** 5-member GEFS v12 at `0.5°` vs airport stations exhibits `spread/skill = 0.128–0.349`, cold forecast bias in `2t` (right-skewed rank histogram, `obs > max member`), and symmetric U-shaped underdispersion in `2r` and `wind_ms`.
6. **Negative results preserved:** `FireMAE v1` (`DROPPED`), `swin_tiny_seg` & `convnext_tiny_seg` on Sen2Fire (`< UNet`), `gated_fusion` on EO4W (`< early_concat`), `Model 9 World Model` (`KILL/MARGINAL`, `J=259.78` in `m3-decision/ml/artifacts/MANIFEST.json` at `c9366cb`; earlier `e21d7f5` verdicts for `MAPPO`/`Distilled` were superseded), and FPA-FOD v2 geographic shift (`XGB R² = −0.188`).
7. **Incomplete / blocked components:** `N1` (real perimeter progression sequences), `N4` (real suppression/response logs), ImageNet-pretrained fine-tuning, full-archive GPU runs, `duckdb` provenance tests, and `onnx` local export checks. (Note: Rust `witness-cut` in `m3-decision/rust` is now vendored and verified offline on Linux; it was only unbuilt on the earlier Windows dev host.)
8. **No operational safety certification:** KAIROS is a research prototype. Do **not** deploy for live emergency dispatch, evacuation orders, or operational firefighting decisions. Conformal coverage is marginal under exchangeability, not guaranteed for extreme out-of-distribution fires.
