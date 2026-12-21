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
the filter must ignore.

IoU is averaged over delivery frames using an active-probability threshold of
0.5; an empty union scores 1. Arrival MAE is evaluated only on truth-reached
cells. A missed arrival is imputed at the 70-minute horizon-plus-one-step
penalty; the missed fraction is reported separately. Brier score and 10-bin
ECE are computed over all cells and delivery frames. ESS is recorded before
resampling. An ESS fraction below 0.1 is a diagnostic warning, not a safety
threshold.

## Results

Across 96 matched seed-setting comparisons, mean active IoU was **0.834** for
the filter versus **0.797** for baseline; mean Brier score was **0.0437**
versus **0.0471**, and mean 10-bin ECE was **0.0406** versus **0.0439**.
However, mean arrival MAE was
**6.685 minutes** for the filter versus **5.990 minutes** for baseline. The
filter's arrival MAE was worse in all eight settings; its active overlap and
Brier score were not uniformly better.

| Block | Latency (min) | Gap probability | Δ IoU (filter - baseline) | Δ arrival MAE (min) | Δ Brier | Filter runs below 0.1 ESS |
|---:|---:|---:|---:|---:|---:|---:|
| 2x2 | 0 | 0% | +0.0873 | +0.6189 | -0.0118 | 12/12 |
| 2x2 | 0 | 50% | +0.0495 | +0.4312 | -0.0084 | 9/12 |
| 2x2 | 10 | 0% | +0.0038 | +1.2302 | +0.0143 | 12/12 |
| 2x2 | 10 | 50% | -0.0015 | +0.7021 | +0.0085 | 9/12 |
| 4x4 | 0 | 0% | +0.0801 | +0.7742 | -0.0163 | 9/12 |
| 4x4 | 0 | 50% | +0.0524 | +0.3339 | -0.0107 | 7/12 |
| 4x4 | 10 | 0% | +0.0137 | +0.9672 | -0.0010 | 11/12 |
| 4x4 | 10 | 50% | +0.0110 | +0.5074 | -0.0014 | 8/12 |

The filter crossed the low-ESS warning in **77/96 runs** and triggered **364
resampling events**. The baseline had no weight collapse because it does not
assimilate observations. The ESS signal and worse arrival MAE are material
limitations: better mean active-mask overlap did not imply better arrival
estimates. These results do not isolate the cause and are not evidence of
generalization beyond this synthetic setup.

Detailed per-seed records are in `metrics.csv`; grouped values are in
`summary.csv`. Reproduce them with `make -C m2-physics track-b`.
