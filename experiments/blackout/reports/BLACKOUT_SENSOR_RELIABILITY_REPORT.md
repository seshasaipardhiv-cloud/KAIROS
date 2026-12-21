# BLACKOUT Sensor Reliability, Conflict & Delayed-Evidence Report

Reliability weighting uses documented heuristic priors (`GROUND_A=0.90, SAT_A=0.85, DRONE_A=0.80, DRONE_B=0.72` reflecting `sensor_sources.csv` anchor/broad-area vs mobile conflicting descriptions) combined with per-packet `quality_hint`, valid-value rate, delivery lag penalty, and cross-source disagreement (`std`/`range`). Note: exact-step CAL01 labelled matches are sparse (24–56 burning obs per source), so heuristic priors are explicitly labelled as such rather than over-fitted reliability scores.

## Checkpoint Coverage, Blackout, Conflict & Delayed Updates

| Scenario | Cutoff | Recent-6 Obs Frac | Blackout Frac | Conflict Frac | Mean Reliability | Mean Age (steps) | Late Packets for Past | Past Cell-Steps Updated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CAL01` | 18 | 17.60% | 82.40% | 0.54% | 0.114 | 13.36 | 0 | 0 |
| `CAL01` | 30 | 12.35% | 87.65% | 0.49% | 0.083 | 19.90 | 859 | 753 |
| `CAL01` | 42 | 16.24% | 83.76% | 0.76% | 0.096 | 24.99 | 662 | 588 |
| `CAL01` | 54 | 16.63% | 83.37% | 0.76% | 0.107 | 27.21 | 778 | 693 |
| `CAL01` | 66 | 18.24% | 81.76% | 0.76% | 0.116 | 28.68 | 797 | 719 |
| `BLIND01` | 18 | 17.70% | 82.30% | 0.68% | 0.114 | 13.31 | 0 | 0 |
| `BLIND01` | 30 | 13.82% | 86.18% | 0.63% | 0.090 | 19.60 | 852 | 763 |
| `BLIND01` | 42 | 16.72% | 83.28% | 0.78% | 0.096 | 24.86 | 607 | 543 |
| `BLIND01` | 54 | 15.94% | 84.06% | 0.81% | 0.105 | 27.25 | 785 | 706 |
| `BLIND01` | 66 | 18.02% | 81.98% | 0.49% | 0.114 | 29.33 | 762 | 691 |
| `BLIND02` | 18 | 17.26% | 82.74% | 0.71% | 0.113 | 13.41 | 0 | 0 |
| `BLIND02` | 30 | 13.53% | 86.47% | 0.46% | 0.089 | 19.73 | 848 | 766 |
| `BLIND02` | 42 | 16.09% | 83.91% | 0.73% | 0.096 | 24.95 | 635 | 570 |
| `BLIND02` | 54 | 16.19% | 83.81% | 0.83% | 0.106 | 27.62 | 769 | 690 |
| `BLIND02` | 66 | 17.70% | 82.30% | 0.56% | 0.114 | 29.21 | 791 | 714 |

## Delayed-Observation Assimilation Guarantee
When a late packet arrives (`available_step in (prev_cutoff, cutoff]`, `event_step <= prev_cutoff`), it is written onto its true historical `event_step` slice inside `belief_history[event_step]`. It never overwrites a newer valid `event_step` observation. Re-running the Model-1 SMC posterior from step 0 propagates that revised historical evidence forward to the current checkpoint.
