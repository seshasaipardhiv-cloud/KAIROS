# M2 Physics Audit

**Status:** PASS — all ten audit assertions passed
**Scope:** Synthetic fixtures and simulator rules only; not field validation or
real-world safety certification.
**Threshold source:** `spec/physics.md`, frozen before the final S4 audit run.
**Command:** `make -C m2-physics audit`

| Audit | Acceptance threshold | Observed result |
| --- | --- | --- |
| Flat still-air radial spread | Max/min sector radius `<= 1.20` | `1.1402` |
| Ellipse directional rates | Relative error `<= 1e-12` | Passed for 17 sampled bearings |
| Uphill vs downhill | Uphill at least `1.05x` downhill | `13.9282x` |
| No reburn / fixed arrivals | No terminal-to-burning transition; finite arrivals immutable | Passed |
| Timestep refinement | 30-minute footprint IoU `>= 0.85` | `1.0000` (9 cells in each run) |
| Determinism | State and arrival bytes identical | Passed |
| Moisture and extinction | ROS non-increasing; zero at `M_f >= M_x` | `1.16197, 0.62785, 0.41926, 0.25655, 0.00000 m/min` |
| Wind-from convention | Toward-south arrival earlier than north | `0.40425` vs `5.63046 min` |
| Barrier / knight ray | Supercover barrier prevents knight edge | Target was not reachable |
| Rotation / reflection | Exact mask; time error `<= 1e-5 min` | Max errors `7.11e-15` / `5.33e-15 min` |

## Failure diagnosis

The first radial audit sample used a 30-minute horizon and had only one or two
occupied cells per sector. Its max/min radius ratio was `1.4142`, so it failed
the predeclared `1.20` criterion. The cause was inadequate spatial sampling for
the chosen cell width, not a directional ROS difference: opposite sectors had
identical radii. The threshold was not changed. The audit fixture horizon was
increased to 60 minutes to observe a larger front; the measured ratio became
`1.1402` and passed.

The earlier S3 smoke test also exposed that recalculating ROS from linearly
depleted fuel made the front stop before reaching a neighbor. The engine now
uses the initial fuel-bed load for ROS while separately decrementing remaining
fuel, and S3 tests require actual propagation. That correction is covered by
commit `906c798`.

## Limitations

These are internal consistency checks against the M2 simulator specification.
They do not validate synthetic fuel parameters against field observations,
validate the model against an independent fire simulator, or establish that
the results are suitable for operational use.
