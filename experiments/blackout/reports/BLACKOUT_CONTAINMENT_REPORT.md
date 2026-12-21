# BLACKOUT Containment Optimization Report

**Disclaimer:** Simulated decision recommendations ONLY — no real firefighting actions were taken or claimed.
Optimizer: `m3-decision/witness_m3/assignment.py:assign_units_hungarian` + wind-perpendicular barrier cell allocation honoring ALL 6 unchanged supplied units (`U1..U6`).

| Scenario | Cutoff | Units Assigned | Feasible <=30m | Feasible <=60m | Capacity Used / Avail | Cap Violations | Total Risk Score |
|---|---:|---:|---:|---:|---|---:|---:|
| `CAL01` | 18 | 6/6 | 1/6 | 6/6 | 59/59 | 0 | 77.23 |
| `CAL01` | 30 | 6/6 | 1/6 | 4/6 | 59/59 | 0 | 87.18 |
| `CAL01` | 42 | 6/6 | 3/6 | 6/6 | 59/59 | 0 | 81.76 |
| `CAL01` | 54 | 6/6 | 4/6 | 5/6 | 59/59 | 0 | 73.39 |
| `CAL01` | 66 | 6/6 | 2/6 | 5/6 | 59/59 | 0 | 76.33 |
| `BLIND01` | 18 | 6/6 | 1/6 | 6/6 | 59/59 | 0 | 75.04 |
| `BLIND01` | 30 | 6/6 | 1/6 | 5/6 | 59/59 | 0 | 74.27 |
| `BLIND01` | 42 | 6/6 | 2/6 | 6/6 | 59/59 | 0 | 78.31 |
| `BLIND01` | 54 | 6/6 | 3/6 | 3/6 | 59/59 | 0 | 81.97 |
| `BLIND01` | 66 | 6/6 | 3/6 | 5/6 | 59/59 | 0 | 78.91 |
| `BLIND02` | 18 | 6/6 | 1/6 | 6/6 | 59/59 | 0 | 80.14 |
| `BLIND02` | 30 | 6/6 | 1/6 | 5/6 | 59/59 | 0 | 81.97 |
| `BLIND02` | 42 | 6/6 | 3/6 | 5/6 | 59/59 | 0 | 85.24 |
| `BLIND02` | 54 | 6/6 | 2/6 | 4/6 | 59/59 | 0 | 81.42 |
| `BLIND02` | 66 | 6/6 | 3/6 | 4/6 | 59/59 | 0 | 75.85 |

## Sample Unit Rationales (BLIND01 Cutoff 42)

| Unit | Start | Action | Target | Travel (min) | Cells | Rationale |
|---|---|---|---|---:|---:|---|
| `U1` | `C0000` | `build_line` | `C1393` | 59.2 | 8/8 | intercept_30_60m_front(p3=0.51,p6=0.80,fuel=0.96,unc=0.21); travel=59.2min @ 90m/min; cap=8/8 cells; cooldown=30min. |
| `U2` | `C0063` | `build_line` | `C1586` | 34.1 | 10/10 | intercept_30_60m_front(p3=0.52,p6=0.76,fuel=0.75,unc=0.32); travel=34.1min @ 80m/min; cap=10/10 cells; cooldown=40min. |
| `U3` | `C4032` | `build_line` | `C3231` | 48.0 | 12/12 | intercept_30_60m_front(p3=0.52,p6=0.84,fuel=0.55,unc=0.27); travel=48.0min @ 70m/min; cap=12/12 cells; cooldown=45min. |
| `U4` | `C4095` | `build_line` | `C3051` | 25.6 | 6/6 | intercept_30_60m_front(p3=0.52,p6=0.82,fuel=0.84,unc=0.29); travel=25.6min @ 100m/min; cap=6/6 cells; cooldown=25min. |
| `U5` | `C0032` | `build_line` | `C0612` | 16.4 | 14/14 | intercept_30_60m_front(p3=0.42,p6=0.66,fuel=0.83,unc=0.33); travel=16.4min @ 60m/min; cap=14/14 cells; cooldown=50min. |
| `U6` | `C2048` | `build_line` | `C1842` | 59.0 | 9/9 | intercept_30_60m_front(p3=0.56,p6=0.82,fuel=1.00,unc=0.33); travel=59.0min @ 85m/min; cap=9/9 cells; cooldown=35min. |
