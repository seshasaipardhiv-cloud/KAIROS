# KAIROS UI modernisation handover

## Changes

The existing Canvas replay is now presented as a KAIROS workspace. The overview shows the embedded scenario, grid resolution and bridge adapter. The header identifies offline simulation and playback state and retains PNG, JSON and CSV export.

The fire comparison offers optimised, baseline and side-by-side views. Grid zoom, fit, pointer or keyboard pan and browser full screen are available in the map toolbar. The fire-state legend follows the relevant visibility controls. The layer panel groups the nine existing toggles and retains provenance labels, with an expandable interpretation guide. Replay settings retain the original selectors, sliders and local edit actions. A row and column form provides keyboard access to local ignition overlays. The playback strip retains play/pause, step, reset, scrub and speed controls. The unit-credit table remains available in the analysis section.

See the [feature preservation matrix](UI_FEATURE_PRESERVATION_MATRIX.md) for the baseline behaviour, dependencies and new locations.

## Files

Source and documentation changes made for this work

- `m4-platform/ui/index.html` — shared visual styles, responsive layout and accessibility states.
- `m4-platform/ui/src/app.ts` — workspace structure and display controls, with existing replay handlers retained.
- `m4-platform/ui/package.json` — build and run both UI test files through the test command.
- `m4-platform/ui/tests/workspace.test.mjs` — bundled workspace interaction tests using a DOM and Canvas adapter.
- `docs/UI_FEATURE_PRESERVATION_MATRIX.md` — inventory and preservation mapping.
- `docs/UI_MODERNISATION_HANDOVER.md` — this report.

Regenerated local artifacts

- `m4-platform/ui/dist/app.js`
- `m4-platform/dist/replay.html`

Both generated paths are ignored by the existing Git configuration. They are present locally and can be rebuilt from the source.

## Design and responsive behaviour

The shared styles use midnight slate surfaces, restrained orange for primary actions, teal for derived information, blue for forecast labels and amber for simulated data. Typography, spacing, borders, focus indicators, controls, badges and panels follow common conventions.

Desktop uses a collapsible sidebar, map workspace and contextual controls. At tablet widths the controls move below the workspace and navigation becomes a menu. Mobile stacks the overview and controls, wraps playback buttons and keeps the comparison canvases within the viewport.

## Offline operation

The standalone HTML still embeds its payload, styles and JavaScript. No network assets, packages or services were added. Open `m4-platform/dist/replay.html` locally. To rebuild, run `node m4-platform/ui/build.mjs` followed by `python m4-platform/tools/build_replay.py`. The existing Node build requires Node 22.6 or newer with TypeScript stripping support.

## Scope and limitations

The repository exposes one interactive replay frontend. Its sample contains simulated trace data. The scenario selector does not load another trace and the strategy selectors change displayed names only. Local edits do not rerun the simulation. These limitations are labelled in the settings panel.

The replay payload does not expose satellite ingestion, observation detail, arrival quantiles, uncertainty explanations, planning alternatives or operational dispatch. Research and validation workflows remain in their existing modules and CLI tools. No new operational capabilities are implied.

Physics, inference, planning, schemas, contracts and research results were unchanged. No datasets or training runs were acquired or started.

## Verification

- UI build and four Node tests passed.
- The platform test suite passed all 22 tests, including standalone replay generation and offline checks.
- The bundled JavaScript passed Node syntax validation.
- The local browser preview was blocked by the browser's local-page policy. Visual appearance, real pointer gestures and full-screen behaviour still need manual browser verification. The interaction test uses a simulated DOM and Canvas adapter.

## Git

Branch `kairos/rigor-gap-gates`, HEAD `4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`. No commits, staging, pushes, merges or branch changes were performed. The existing changes to `.gitignore` and `README.md` and the pre-existing untracked project directories were left intact.

The following status includes both pre-existing work and the UI changes.

```text
 M .gitignore
 M README.md
 M m4-platform/ui/index.html
 M m4-platform/ui/package.json
 M m4-platform/ui/src/app.ts
?? KAIROS_FINAL_SUBMISSION_MANIFEST.csv
?? data/external_user_dataset/README_RESERVED.md
?? data/public/manifests/public_dataset_catalog.csv
?? data/public/manifests/public_dataset_catalog.xlsx
?? data/public/reports/fpa_fod_summary.xlsx
?? docs/UI_FEATURE_PRESERVATION_MATRIX.md
?? docs/UI_MODERNISATION_HANDOVER.md
?? docs/public_data/DATASET_LICENSE_AND_PROVENANCE.md
?? docs/public_data/EXTERNAL_DATASET_RESERVATION.md
?? docs/public_data/GPU_TRAINING_ENVIRONMENT.md
?? docs/public_data/MODEL_SURVIVAL_REPORT.md
?? docs/public_data/MULTIMODAL_BENCHMARK_REPORT.md
?? docs/public_data/P1_EO4WILDFIRES_MULTIMODAL_REPORT.md
?? docs/public_data/P2_SEN2FIRE_TRAINING_REPORT.md
?? docs/public_data/P5_EXPANDED_EVALUATION.md
?? docs/public_data/P6_WEATHER_V2_REPORT.md
?? docs/public_data/PHASE4_ARCHITECTURE_BENCHMARK.md
?? docs/public_data/PHASE4_GENERALISATION_AND_FAILURES.md
?? docs/public_data/PHASE4_HIGH_END_DL_REPORT.md
?? docs/public_data/PHASE4_MODEL_CARDS/convnext_tiny_seg.md
?? docs/public_data/PHASE4_MODEL_CARDS/gefs_multidate_verification.md
?? docs/public_data/PHASE4_MODEL_CARDS/multimodal_fusion_net.md
?? docs/public_data/PHASE4_MODEL_CARDS/segformer_mit_b0.md
?? docs/public_data/PHASE4_MODEL_CARDS/swin_tiny_seg.md
?? docs/public_data/PHASE4_MODEL_CARDS/unet_baseline.md
?? docs/public_data/PHASE4_MULTIMODAL_FUSION_REPORT.md
?? docs/public_data/PREPROCESSING_AND_SPLIT_REPORT.md
?? docs/public_data/PUBLIC_DATASET_ACQUISITION_REPORT.md
?? docs/public_data/PUBLIC_MULTIMODAL_TRAINING_REPORT.md
?? docs/rigor/KAIROS_RIGOR_AND_GAP_GATE_REPORT.md
?? docs/rigor/N1_KILL_CRITERIA.md
?? docs/rigor/N2_KILL_CRITERIA.md
?? docs/rigor/N3_KILL_CRITERIA.md
?? docs/rigor/N4_KILL_CRITERIA.md
?? docs/rigor/N5_DEPLOYMENT_MATRIX.md
?? docs/rigor/baseline_inventory.md
?? docs/rigor/compute_environment.md
?? docs/rigor/paired_data_audit.md
?? docs/rigor/plots/n3_ppc_rank_hist.png
?? docs/rigor/plots/sensitivity_tornado.png
?? docs/rigor/results/gap_gate_results.json
?? experiments/public_multimodal/p1_eo4wildfires_v1/MODEL_CARD.md
?? experiments/public_multimodal/p1_eo4wildfires_v1/learning_curves.png
?? experiments/public_multimodal/p1_eo4wildfires_v1/metrics.json
?? experiments/public_multimodal/p2_sen2fire_v1/MODEL_CARD.md
?? experiments/public_multimodal/p2_sen2fire_v1/learning_curves.png
?? experiments/public_multimodal/p2_sen2fire_v1/metrics.json
?? experiments/public_multimodal/p5_fpa_fod/feature_importance.png
?? experiments/public_multimodal/p5_fpa_fod/lgb_cls_large300.txt
?? experiments/public_multimodal/p5_fpa_fod/lgb_reg_log1p_acres.txt
?? experiments/public_multimodal/p5_fpa_fod/metrics.json
?? experiments/public_multimodal/p5_fpa_fod/model_card.md
?? experiments/public_multimodal/p5_fpa_fod/stability_3seeds.json
?? experiments/public_multimodal/p5_fpa_fod/xgb_cls_large300.json
?? experiments/public_multimodal/p5_fpa_fod/xgb_reg_log1p_acres.json
?? experiments/public_multimodal/p5_fpa_fod_v2/MODEL_CARD.md
?? experiments/public_multimodal/p5_fpa_fod_v2/lgb_cls_large300.txt
?? experiments/public_multimodal/p5_fpa_fod_v2/lgb_reg_log1p_acres.txt
?? experiments/public_multimodal/p5_fpa_fod_v2/metrics.json
?? experiments/public_multimodal/p5_fpa_fod_v2/p5_v2_diagnostics.png
?? experiments/public_multimodal/p5_fpa_fod_v2/xgb_cls_large300.json
?? experiments/public_multimodal/p5_fpa_fod_v2/xgb_reg_log1p_acres.json
?? experiments/public_multimodal/p6_n3_weather/metrics.json
?? experiments/public_multimodal/p6_n3_weather/model_card.md
?? experiments/public_multimodal/p6_n3_weather/rmse_comparison.png
?? experiments/public_multimodal/p6_n3_weather_v2/MODEL_CARD.md
?? experiments/public_multimodal/p6_n3_weather_v2/metrics.json
?? experiments/public_multimodal/p6_n3_weather_v2/p6_v2_diagnostics.png
?? experiments/public_multimodal/phase4_eo4w_fusion/fusion_and_robustness.png
?? experiments/public_multimodal/phase4_eo4w_fusion/metrics.json
?? experiments/public_multimodal/phase4_eo4w_fusion/split_manifest.json
?? experiments/public_multimodal/phase4_gefs_multidate/metrics.json
?? experiments/public_multimodal/phase4_sen2fire/architecture_comparison.png
?? experiments/public_multimodal/phase4_sen2fire/failure_cases_scene4.png
?? experiments/public_multimodal/phase4_sen2fire/metrics.json
?? experiments/public_multimodal/phase4_sen2fire/split_manifest.json
?? m4-platform/ui/tests/workspace.test.mjs
?? rigor/__init__.py
?? rigor/conformal_posterior.py
?? rigor/credit.py
?? rigor/deployment.py
?? rigor/failure_taxonomy.py
?? rigor/ppc.py
?? rigor/reachability.py
?? rigor/run_gap_gates.py
?? rigor/scenario_grammar.py
?? rigor/sensitivity.py
?? rigor/tests/test_rigor.py
?? rigor/voi.py
?? scripts/public_data/build_dataset_catalog.py
?? scripts/public_data/decode_gefs_ensemble.py
?? scripts/public_data/download_fpa_fod.py
?? scripts/public_data/download_fpa_fod_v2.py
?? scripts/public_data/download_noaa_isd_gefs.py
?? scripts/public_data/download_sen2fire.py
?? scripts/public_data/download_weather_v2.py
?? scripts/public_data/eval_gefs_multidate.py
?? scripts/public_data/fetch_sen2fire_range.py
?? scripts/public_data/generate_phase4_cards_and_catalog.py
?? scripts/public_data/phase4_models.py
?? scripts/public_data/setup_cuda_venv.ps1
?? scripts/public_data/stream_eo4wildfires_prefix.py
?? scripts/public_data/train_eo4wildfires_unet.py
?? scripts/public_data/train_eo4wildfires_v1.py
?? scripts/public_data/train_fpa_fod.py
?? scripts/public_data/train_fpa_fod_v2.py
?? scripts/public_data/train_phase4_eo4w_fusion.py
?? scripts/public_data/train_phase4_sen2fire.py
?? scripts/public_data/train_sen2fire_unet.py
?? scripts/public_data/train_sen2fire_v1.py
?? scripts/public_data/train_weather_n3_pilot.py
?? scripts/public_data/train_weather_n3_v2.py
?? scripts/public_data/update_catalog_v2.py
?? scripts/submission/build_paper_and_presentation.py
?? scripts/submission/build_submission_assets.py
?? scripts/submission/package_submission.py
?? submission/DATA_AND_MODEL_ATTRIBUTION.md
?? submission/FINAL_RESULTS_AND_CONTRIBUTIONS.md
?? submission/KNOWN_LIMITATIONS.md
?? submission/QUICK_START.md
?? submission/README.md
?? submission/REPRODUCIBILITY_GUIDE.md
?? submission/architecture/kairos_7layer_architecture.png
?? submission/architecture/kairos_7layer_architecture.svg
?? submission/architecture/kairos_data_inference_flow.png
?? submission/architecture/kairos_data_inference_flow.svg
?? submission/demo/DEMO_WALKTHROUGH.md
?? submission/manifests/checkpoint_manifest.csv
?? submission/manifests/dataset_manifest.csv
?? submission/manifests/sen2fire_reconciliation.json
?? submission/model_cards/CONSOLIDATED_MODEL_INVENTORY.md
?? submission/model_cards/core_m1_data_defect.md
?? submission/model_cards/core_m1_fire_np.md
?? submission/model_cards/core_m1_firemae_v2.md
?? submission/model_cards/core_m1_regime_encoder.md
?? submission/model_cards/core_m2_diff_eikonal.md
?? submission/model_cards/core_m2_eikonal_operator_v2.md
?? submission/model_cards/core_m2_posterior_generator.md
?? submission/model_cards/phase3_p1_eo4wildfires_v1.md
?? submission/model_cards/phase3_p2_sen2fire_v1.md
?? submission/model_cards/phase3_p5_fpa_fod_v2.md
?? submission/model_cards/phase3_p6_weather_v2.md
?? submission/model_cards/phase4_convnext_tiny_seg.md
?? submission/model_cards/phase4_gefs_multidate_verification.md
?? submission/model_cards/phase4_multimodal_fusion_net.md
?? submission/model_cards/phase4_segformer_mit_b0.md
?? submission/model_cards/phase4_swin_tiny_seg.md
?? submission/model_cards/phase4_unet_baseline.md
?? submission/paper/KAIROS_RESEARCH_PAPER.md
?? submission/paper/KAIROS_RESEARCH_PAPER.pdf
?? submission/presentation/KAIROS_FINAL_PRESENTATION.pdf
?? submission/presentation/KAIROS_FINAL_PRESENTATION.pptx
?? submission/results/consolidated_experiment_ledger.csv
?? submission/results/consolidated_experiment_ledger.json
?? submission/results/plots/gefs_rank_histograms.png
?? submission/results/plots/p1_eo4w_fusion_robustness.png
?? submission/results/plots/p2_sen2fire_arch_comparison.png
?? submission/results/plots/p2_sen2fire_failure_cases.png
?? submission/results/plots/p5_fpa_fod_v2_diagnostics.png
?? submission/results/plots/p6_weather_v2_diagnostics.png
?? submission/results/plots/rigor_n3_ppc_rank_hist.png
?? submission/results/plots/rigor_sensitivity_tornado.png
?? submission/results/public_dataset_catalog.xlsx
```

Staged files

None
