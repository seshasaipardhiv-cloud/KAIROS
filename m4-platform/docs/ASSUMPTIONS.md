# Assumptions & Verification Tags (`m4-platform`)

| ID | Tag | Statement |
| --- | --- | --- |
| A1 | `[ASSUMPTION]` | Mock composite objective `J` is a lower-is-better weighted sum pending frozen contract weights. |
| A2 | `[ASSUMPTION]` | Mock RNG uses a local `splitmix64`-style counter function pending `m2-physics/spec/rng.md`. |
| A3 | `[VERIFY]` | `cargo`, `julia`, `zig`, and `mojo` toolchains are not installed on this host; only Python 3.11 and Node 26 are verified offline. |
| A4 | `[ASSUMPTION]` | Mock strategy effect sizes (`B0..O-full`) exist solely to validate statistical power, null calibration, and UI rendering. |

See `docs/TOOLCHAIN_SPIKE.md` for measured host environment details.
