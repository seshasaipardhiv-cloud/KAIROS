# Track B S8 Evaluation

## Design

This is a synthetic simulator evaluation, not an operational fire forecast.
The committed manifest is `simulation/track_b_config.json`. It records the
eight combinations of 2x2/4x4 coarse aggregation, 0/10 minute delivery
latency, and 0/50% probability of dropping a complete observation frame.
Each combination runs both the no-assimilation baseline and S7 filter with the
same 12 fixed evaluation seeds (192 run rows total).

The world is a uniform 16x16 grid with six 10-minute weather intervals. Truth
and 16-member prior use deterministic but different counter-RNG draws for
wind. Observations are exact active fractions from the block-average stub;
there is no additive sensor noise. The baseline uses the same prior particles
but masks every observation. Cloud gaps use `mask=0` and NaN payloads, which
the filter must ignore. Cloud-gap draws are decoupled from `coarse_block` for
paired common-random-numbers (CRN) missingness across resolutions.

`EngineParticle::new` activates `t_min <= 0.0` ignitions without advancing tick
0. All settings and both arms are scored on the identical common delivery
window `[eval_start, eval_end] = [10.0, 50.0]` min (`[max_latency,
(weather_intervals - 1) * dt_min]`). All eight `no_assimilation` baselines
therefore match identically.

IoU is averaged over common-window delivery frames using an active-probability
threshold of 0.5; an empty union scores 1. Both continuous `arrival_mae_min` and
delivery-grid-aligned `arrival_mae_quantized_min` are evaluated only on
truth-reached cells with `truth_time <= eval_end` (estimated arrivals `<
eval_start` are clamped to `eval_start`; arrivals `> eval_end` or `inf` count
as missed with the 70-minute horizon-plus-one-step penalty). Brier score and
10-bin ECE are computed over all cells and common-window delivery frames. ESS
is recorded before standard systematic resampling (no diversity-override weight
reset). An ESS fraction below 0.1 is a diagnostic warning, not a safety
threshold.

## Results

Across 96 matched seed-setting comparisons (post-fix common window `[10, 50]`
min, `t=0` ignition active, strict systematic resampling, CRN cloud gaps):

- Mean active IoU was **0.760** for the filter versus **0.743** for baseline.
- Mean Brier score was **0.0704** versus **0.0583** (worse overall).
- Mean 10-bin ECE was **0.0684** versus **0.0490** (worse overall).
- Mean continuous arrival MAE was **6.708 min** versus **6.012 min** (worse in 8/8 settings).
- Mean delivery-grid-aligned `arrival_mae_quantized_min` was **4.408 min** versus **4.194 min** (improved in 3/8 `4x4` settings).
- `latency=0` strictly outperforms `latency=10` in every matched `(block, gap)` pair.

| Block | Latency (min) | Gap probability | Δ IoU (filter - baseline) | Δ arrival MAE (min) | Δ quantized MAE (min) | Δ Brier | Filter runs below 0.1 ESS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2x2 | 0 | 0% | +0.0253 | +0.6737 | +0.2918 | +0.0228 | 12/12 |
| 2x2 | 0 | 50% | -0.0005 | +0.6211 | +0.6027 | +0.0252 | 11/12 |
| 2x2 | 10 | 0% | -0.0061 | +1.0391 | +0.7345 | +0.0253 | 12/12 |
| 2x2 | 10 | 50% | -0.0226 | +1.0495 | +1.1503 | +0.0288 | 11/12 |
| 4x4 | 0 | 0% | +0.0839 | +0.2418 | -1.0088 | -0.0090 | 5/12 |
| 4x4 | 0 | 50% | +0.0367 | +0.2258 | -0.4427 | -0.0053 | 3/12 |
| 4x4 | 10 | 0% | +0.0237 | +0.8407 | -0.1213 | +0.0022 | 5/12 |
| 4x4 | 10 | 50% | -0.0071 | +0.8709 | +0.5047 | +0.0061 | 2/12 |

The filter crossed the low-ESS warning in **61/96 runs** (46/48 at `2x2`
resolution vs 15/48 at `4x4`) and triggered **144 resampling events**. The
baseline had no weight collapse because it does not assimilate observations.
With `observation_sigma=0.15` and only 16 ensemble members, sharp `2x2`
likelihoods collapse particle weights to a single trajectory, degrading Brier,
ECE, and arrival MAE relative to the unassimilated prior. Only the coarser
`4x4`, low-latency settings show consistent gains across IoU, Brier, and
quantized arrival MAE.

Detailed per-seed records are in `metrics.csv`; grouped values are in
`summary.csv`. Reproduce them with `make -C m2-physics track-b`.
