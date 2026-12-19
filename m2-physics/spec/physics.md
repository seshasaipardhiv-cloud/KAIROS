# M2 Physics Specification

**Status:** APPROVED FOR IMPLEMENTATION
**Version:** 0.1
**Scope:** Research/simulation; no operational prediction or safety certification.

## Coordinates, units, and contract interpretation

- Arrays are `(rows, cols)`, C-contiguous; row 0 is north. `cell_m` is the
  square-cell width in metres.
- Bearings use clockwise degrees from north. Contract `wind_to_deg` already
  points where the air moves. Thus a meteorological wind-from-north input is
  converted at load to `wind_to_deg = 180°`, and fire spread is southward.
- `aspect_rad` is the downslope bearing. The uphill vector points in the
  opposite direction.
- Contract fields remain SI. The reference implementation converts inputs to
  the units required by the cited Rothermel equations at the model boundary.
  `wind_speed_ms` is assumed to be mid-flame wind speed; no wind-height
  adjustment is applied. Use `1 m/s = 196.8503937008 ft/min` and
  `1 kg/m^2 = 0.2048161436 lb/ft^2`; the fuel table documents the remaining
  conversions for depth, particle density, and surface-area/volume ratio.
- `m_dead` is dry-mass moisture fraction and is held fixed during a run.
  Temperature, relative humidity, and precipitation do not alter moisture in
  this version.

## Fuel inputs

M1 has no available fuel-property table, so M2 uses a small synthetic table.
Each synthetic `fuel_id` maps to dry load, bed depth, particle
surface-area-to-volume ratio, particle density, heat content, total/effective
mineral content, and moisture of extinction. The table must publish units,
valid ranges, and the tag `simulated`; values are illustrative and are not
calibrated or tied to a real vegetation class.

The model uses one representative particle class per cell. `fuel_load_kgm2`
is authoritative for cell load; table values supply the remaining properties.
Unknown fuel IDs, non-finite properties, negative loads, and invalid moisture
are errors, not silent defaults.

The initial test table is deliberately synthetic:

| `fuel_id` | Bed depth (m) | Surface/volume (m^-1) | Particle density (kg/m^3) | Low heat (kJ/kg) | Total mineral | Effective mineral | Moisture extinction | Burn duration (min) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.20 | 5,000 | 512 | 18,600 | 0.055 | 0.010 | 0.30 | 20 |
| 2 | 0.50 | 3,000 | 512 | 18,600 | 0.055 | 0.010 | 0.25 | 45 |
| 3 | 1.00 | 1,500 | 512 | 18,600 | 0.055 | 0.010 | 0.20 | 90 |

These illustrative values exist only to exercise the algorithms and fixtures.
They are not representative estimates for grass, shrub, timber, or any named
fuel model. Scenario `burn_duration_min`, when supplied, overrides the table;
otherwise use the table value for the cell's `fuel_id`.

## Rothermel-inspired head rate

The reference implementation follows the single-fuel-bed structure of
Rothermel (1972), with explicit unit conversion. **[VERIFY]** The source
equations and every conversion constant must be checked against the report
before the first physics implementation. In the source's customary units,
`R_h` is ft/min; `I_R` is Btu/(ft^2 min); `w_0` and `w_n` are lb/ft^2;
`h` and `Q_ig` are Btu/lb; `rho_b` and `rho_p` are lb/ft^3; `delta` is ft;
`sigma` is ft^-1; `M_f` and `M_x` are moisture fractions; `beta`, `A`,
`epsilon`, `xi`, and `phi` terms are dimensionless:

```text
R_h = I_R * xi * (1 + phi_w + phi_s) / (rho_b * epsilon * Q_ig)
I_R = Gamma' * w_n * h * eta_M * eta_S
Gamma' = Gamma'_max * (beta / beta_op)**A
         * exp(A * (1 - beta / beta_op))
Gamma'_max = sigma**1.5 / (495 + 0.0594 * sigma**1.5)
beta_op = 3.348 * sigma**(-0.8189)
A = 1 / (4.774 * sigma**0.1 - 7.27)
beta = rho_b / rho_p
rho_b = w_0 / delta
w_n = w_0 / (1 + M_f)
epsilon = exp(-138 / sigma)
Q_ig = 250 + 1116 * M_f
```

Moisture damping, for `r = M_f / M_x`:

```text
eta_M = 0                                      when M_f >= M_x
eta_M = max(0, 1 - 2.59*r + 5.11*r**2 - 3.52*r**3) otherwise
```

Mineral damping and propagating flux ratio:

```text
eta_S = 0.174 * S_e**(-0.19)
xi = exp((0.792 + 0.681 * sqrt(sigma)) * (beta + 0.1))
     / (192 + 0.2595 * sigma)
```

Wind and slope multipliers:

```text
C = 7.47 * exp(-0.133 * sigma**0.55)
B = 0.02526 * sigma**0.54
E = 0.715 * exp(-3.59e-4 * sigma)
phi_w = C * U**B * (beta / beta_op)**(-E)
phi_s = 5.275 * beta**(-0.3) * tan(slope)**2
```

Here `sigma` is surface-area-to-volume ratio, `M_f` is dead-fuel moisture,
`M_x` is moisture of extinction, `h` is low heat content, `S_e` is effective
mineral content, and `U` is mid-flame wind speed. Formula constants and source
units must be verified against the cited report before implementation; unit
conversion tests are part of S2/S4. Rates are converted to metres per minute
at the output boundary. For synthetic table inputs, convert bed depth by
`ft = m * 3.280839895`; particle density by
`lb/ft^3 = kg/m^3 * 0.0624279606`; surface/volume by
`ft^-1 = m^-1 * 0.3048`; heat content by
`Btu/lb = kJ/kg * 0.429922614`; and wind by
`ft/min = m/s * 196.8503937008`. **[VERIFY]** These conversions must be
covered by unit tests before audit thresholds are fixed.

## Direction and 16-neighbour propagation

Wind and uphill bearings determine an effective heading by the vector sum
`v = phi_w * unit(wind_to) + phi_s * unit(uphill)`. If both terms are zero,
the front is circular. For nonzero forcing, `R_h` is the head rate above and
the configured `ellipse_lbr >= 1` defines the front:

```text
e = sqrt(1 - 1 / ellipse_lbr**2)
R(a) = R_h * (1 - e) / (1 - e*cos(a))
```

`a` is the direction from the effective heading to the candidate edge. This
elliptical projection is an adaptation for grid propagation and must be
tagged `[VERIFY]`; it is not asserted to be part of Rothermel (1972).
If `v` cancels numerically to zero despite nonzero terms, use a circular front
for that cell rather than choosing an arbitrary heading.

The stencil contains offsets `(±1,0)`, `(0,±1)`, `(±1,±1)`, and
`(±2,±1)`, `(±1,±2)`. Edge length is `cell_m * hypot(dr, dc)`. An edge is
blocked if its target is invalid, contained, non-burnable, or already burned.
Knight moves use a supercover segment check: every grid cell touched between
source and target is inspected, and any contained/non-burnable cell blocks the
move. A fire front cannot jump a barrier through a knight edge.

For each weather tick of duration `dt`, use:

```text
K = max(5, ceil(R_max * dt / (0.5 * cell_m)))
```

where `R_max` is the maximum candidate rate in metres/minute and `dt` is in
minutes. Propagation is evaluated over `K` deterministic substeps. Arrival
time is the first substep at which a burnable cell ignites.

## Burnout, spotting, and no-reburn invariant

- A burning cell remains active for `config.fire.burn_duration_min` after its
  arrival, then transitions to `burned`. Fuel remaining decreases linearly
  from initial load to zero over that interval.
- `config.spotting.enabled` defaults to false. When enabled, each burning cell
  and weather tick gets at most one spot event, keyed by cell/tick/stream.
  `probability_per_cell_tick` controls event probability; distance is uniform
  from one cell width to `max_distance_m`; bearing is uniform on `[0, 2*pi)`.
  This deliberately simple mechanism is tagged `[VERIFY]` and is a stochastic
  simulator rule, not an ember-transport model.
- A cell in `burning`, `burned`, `contained`, or `non-burnable` cannot be
  ignited again. The engine never resets a previously finite arrival time.

## Fireline intensity

For consumed dry fuel load `w` in kg/m^2, low heat content `H` in kJ/kg, and
head rate `R` in m/min:

```text
I_kw_per_m = H * w * (R / 60)
```

This is the Byram-style fireline-intensity diagnostic. It does not impose
tactical safety thresholds and is not a certification.

## Suppression action semantics

Actions are applied in input order after validating all referenced cells.
`amount` for `drop` must be finite and in `[0,1]`.

| Action | Physics effect |
| --- | --- |
| `move`, `observe`, `hold` | No direct fire-state effect |
| `build_line` | Set listed cells' `suppression=1` and `state=contained`; they block propagation |
| `drop` | Increase `moist_boost` and `suppression` by `amount`, each capped at 1; moisture boost is retained for the rest of the run |
| `direct_attack` | Burning listed cells become `contained`, with `suppression=1`; contained cells cannot reburn |

These are deterministic simulator semantics. They do not model real equipment
or guarantee containment.

## Audit criteria

The audit suite must verify:

1. Flat, still, uniform fuel produces a circular front with max/min
   eight-sector arrival-radius ratio no greater than `1.20` at the same
   observed time.
2. Wind-driven directional rates match the documented ellipse equation with
   relative error no greater than `1e-12`.
3. Uphill spread is at least 5% faster than downhill spread on a 30-degree
   otherwise symmetric slope fixture.
4. No reburn occurs: each cell follows only `unburned -> burning -> burned`
   (or `unburned -> contained`), and finite arrival times never change.
5. At a fixed 30-minute horizon, 5-minute and 10-minute tick configurations
   have burned-footprint IoU of at least `0.85`; this is a convergence
   acceptance bound, not a calibration target.
6. Identical seed/config/input yields bit-identical state arrays and `run_hash`.
7. Increasing moisture never increases ROS; `M_f >= M_x` yields exactly zero.
8. For the paired wind convention fixture, `wind_to_deg=180` (meteorological
   from-north converted to toward-south) has southward arrival earlier than
   northward arrival.
9. Barriers and non-burnable cells block direct and knight-move propagation,
   including every supercover cell touched by a knight ray.
10. Rotating/reflecting the fixture and vectors yields exactly rotated/reflected
    burned masks and arrival-time absolute error no greater than `1e-5` minute.

These thresholds were declared before the S4 audit run and must not be changed
to make a failing implementation pass.

## Sources and limitations

- Rothermel, R.C. (1972), *A Mathematical Model for Predicting Fire Spread in
  Wildland Fuels*, USDA Forest Service Research Paper INT-115. Source equations
  are the basis for the head-rate terms above:
  <https://www.govinfo.gov/content/pkg/GOVPUB-A13-PURL-gpo36989/pdf/GOVPUB-A13-PURL-gpo36989.pdf>
- Byram, G.M. (1959), “Combustion of forest fuels,” in *Forest Fire: Control
  and Use*. FRAMES-hosted source:
  <https://www.frames.gov/documents/behaveplus/publications/Byram_1959_CombustionOfForestFuels.pdf>

The synthetic fuel table, static moisture, ellipse projection, stochastic
spotting, fixed burnout, and suppression effects are M2 choices/adaptations.
They must remain visibly labeled and must not be represented as field-validated
fire behavior.
