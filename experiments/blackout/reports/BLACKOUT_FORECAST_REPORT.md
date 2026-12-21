# BLACKOUT Checkpoint-by-Checkpoint Forecast Report

CAL01 is the **only** labelled scenario. **NO accuracy metrics are claimed for BLIND01 or BLIND02** (no truth supplied). On CAL01, cutoff `t=66` is classified as a **development diagnostic checkpoint** (inspected across Run 1 → Run 2), not an untouched blind test. Probability semantics verified across all 15 checkpoints: 4,096 cells each, finite `[0, 1]`, `0` violations of `burning <= affected`, `new30 <= new60`, `new30/new60 <= burnable - affected`, and `affected <= burnable`.

## Expected Affected/Burning/Forecast Cell Counts & Wind Shifts (All 15 Checkpoints)

| Scenario | Cutoff (min) | Persist Wind TO (deg / m/s) | Wind Shift (deg) | E[Burning] | E[Affected] | E[+30m New] | E[+60m New] | Mean Unc | Logic Violations |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `CAL01` | 18 (180m) | 253.11° / 7.244 | +2.2° | 98.2 | 186.6 | 79.3 | 185.9 | 0.130 | 0 |
| `CAL01` | 30 (300m) | 11.44° / 9.089 | +118.0° | 205.8 | 586.3 | 146.3 | 315.4 | 0.165 | 0 |
| `CAL01` | 42 (420m) | 20.74° / 9.516 | +126.5° | 315.2 | 1239.2 | 208.3 | 438.1 | 0.187 | 0 |
| `CAL01` | 54 (540m) | 207.48° / 8.257 | -42.4° | 399.1 | 2072.6 | 245.9 | 489.9 | 0.211 | 0 |
| `CAL01` | 66 (660m) | 206.38° / 7.498 | -47.5° | 355.4 | 2995.9 | 193.5 | 349.1 | 0.206 | 0 |
| `BLIND01` | 18 (180m) | 260.31° / 7.316 | +7.2° | 71.6 | 138.8 | 62.7 | 157.6 | 0.125 | 0 |
| `BLIND01` | 30 (300m) | 59.35° / 8.502 | +171.8° | 154.1 | 430.0 | 119.0 | 270.2 | 0.154 | 0 |
| `BLIND01` | 42 (420m) | 67.16° / 8.828 | +163.1° | 277.8 | 1035.7 | 196.0 | 407.2 | 0.186 | 0 |
| `BLIND01` | 54 (540m) | 332.63° / 8.257 | +84.6° | 362.8 | 1872.9 | 254.6 | 534.8 | 0.207 | 0 |
| `BLIND01` | 66 (660m) | 332.59° / 7.209 | +72.1° | 389.1 | 2906.6 | 174.2 | 343.5 | 0.210 | 0 |
| `BLIND02` | 18 (180m) | 261.25° / 7.457 | +7.1° | 85.9 | 166.1 | 74.1 | 180.6 | 0.128 | 0 |
| `BLIND02` | 30 (300m) | 138.87° / 9.408 | -116.3° | 205.4 | 556.6 | 131.9 | 277.4 | 0.162 | 0 |
| `BLIND02` | 42 (420m) | 146.94° / 8.703 | -111.5° | 302.4 | 1198.9 | 215.5 | 439.2 | 0.185 | 0 |
| `BLIND02` | 54 (540m) | 358.74° / 8.421 | +104.5° | 385.3 | 1987.0 | 258.4 | 558.4 | 0.209 | 0 |
| `BLIND02` | 66 (660m) | 351.56° / 7.459 | +95.5° | 344.8 | 3027.3 | 158.4 | 334.5 | 0.206 | 0 |

## Output Files Per Scenario
- `experiments/blackout/predictions/CAL01/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`
- `experiments/blackout/predictions/BLIND01/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`
- `experiments/blackout/predictions/BLIND02/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`
All `.npz` archives store `burning_now_probability`, `affected_now_probability`, `newly_affected_30m_probability`, `newly_affected_60m_probability`, `burnable_probability`, `posterior_uncertainty`, `sensor_reliability`, `sensor_conflict`, `blackout_mask`, and raw unclipped model outputs.
