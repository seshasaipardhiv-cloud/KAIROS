# M2 RNG Specification

**Status:** APPROVED FOR IMPLEMENTATION
**Version:** 0.1

## Purpose and contract

Provide order-independent random values keyed by
`(seed, cell_id, step, stream_id)`. Implementations must not consume shared
mutable RNG state. Inputs are unsigned 64-bit integers; all arithmetic wraps
modulo `2**64`.

## Integer generator

Constants:

```text
MASK      = 0xffffffffffffffff
GAMMA     = 0x9e3779b97f4a7c15
MUL1      = 0xbf58476d1ce4e5b9
MUL2      = 0x94d049bb133111eb
```

Define `splitmix64(x)`:

```text
z = (x + GAMMA) & MASK
z = ((z xor (z >> 30)) * MUL1) & MASK
z = ((z xor (z >> 27)) * MUL2) & MASK
return z xor (z >> 31)
```

Define the counter function, applying `splitmix64` after each component:

```text
x = splitmix64(seed xor cell_id)
x = splitmix64(x xor step)
noise(seed, cell_id, step, stream_id) = splitmix64(x xor stream_id)
```

This mapping is deterministic and independent of call order. It is a
simulation PRNG, not a cryptographic primitive.

## Distributions

- Uniform open interval: `n = noise >> 12`, then
  `u = (n + 0.5) / 2**52`. Using 52 bits makes every midpoint exactly
  representable in binary64, including values adjacent to 0 and 1.
- Standard normal: use Box–Muller with two independently keyed uniforms:
  `z = sqrt(-2 * ln(u1)) * cos(2*pi*u2)`. The paired sine output is not used.
  The normal/lognormal API therefore takes two distinct stream IDs; both must
  be reserved and recorded by the caller.
- Lognormal: for `mu` and `sigma` in natural-log units, return
  `exp(mu + sigma*z)`. Require finite `mu`, finite `sigma`, and `sigma >= 0`.

`u1` and `u2` are generated with distinct stream IDs. A caller must reserve
stream IDs and use distinct IDs for logically independent draws. Floating
transcendental functions may differ by a few ULPs between platforms; uint64
results are exact, and floating-vector tests use documented tolerances.

## Required streams

Reserve these names centrally before implementation. Numeric values are
provisional until the code table is reviewed:

| Purpose | Stream name | Numeric ID |
| --- | --- | --- |
| Spot occurrence | `spot_occurrence` | 1 |
| Spot distance | `spot_distance` | 2 |
| Spot direction | `spot_direction` | 3 |
| Ensemble perturbation normal | `ensemble_perturbation` | 10, 11 |
| Observation noise normal | `observation_noise` | 20, 21 |
| Filter resampling | `filter_resampling` | 30 |
| Rust filter resampling | `STREAM_RESAMPLE` | `0x4d32_4600` (1295140352) |
| Track B truth wind speed | `STREAM_TRUTH_SPEED` | `0x4d32_5401` (1295143937) |
| Track B truth wind direction | `STREAM_TRUTH_DIRECTION` | `0x4d32_5402` (1295143938) |
| Track B prior wind speed | `STREAM_PRIOR_SPEED` | `0x4d32_5001` (1295142913) |
| Track B prior wind direction | `STREAM_PRIOR_DIRECTION` | `0x4d32_5002` (1295142914) |
| Track B cloud gap | `STREAM_CLOUD_GAP` | `0x4d32_4301` (1295139585) |
| Planner member shuffle | `STREAM_MEMBER` | `0x4d32_5000` (1295142912) |
| Planner wind speed normal | `STREAM_WIND_SPEED` | `0x4d32_5010, 0x4d32_5011` |
| Planner wind direction normal | `STREAM_WIND_DIRECTION` | `0x4d32_5020, 0x4d32_5021` |
| Planner moisture normal | `STREAM_MOISTURE` | `0x4d32_5030, 0x4d32_5031` |
| Planner ROS lognormal | `STREAM_ROS` | `0x4d32_5040, 0x4d32_5041` |

Normal/lognormal transforms use their listed pair of IDs. No stream may be
renumbered after vectors or traces are published; additions must use unused
IDs.

## Test vectors and acceptance

`spec/rng_vectors.json` will contain at least 1,000 rows with all four inputs,
expected uint64 output, expected uniform, normal, and lognormal values. Include
seed `0`, seed `2**64 - 1`, component values at both integer bounds, and
repeated calls in shuffled order.

Acceptance:

1. Integer output matches every vector exactly.
2. Uniform values match by their binary64 representation.
3. Normal/lognormal values match the documented tolerance.
4. Permuting requests does not change any tuple's output.

## Source note

SplitMix64 is used here as a deterministic counter-mixing construction. The
tuple composition, stream registry, uniform mapping, and distribution
transforms above are KAIROS-specific choices, not claims about the cited fire
model.
