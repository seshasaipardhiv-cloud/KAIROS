# Canonical Data Schema & Provenance Tags

Mirrors `contracts/CONTRACT_v0.1.md` (FROZEN v0.1).

## Provenance Tags

Every layer and record carries exactly one tag:
- `observed`: direct measurement from an instrument or field record.
- `derived`: deterministically computed from upstream layers (e.g., Horn slope/aspect, trust map, calibrated risk probability).
- `forecast`: meteorological or model-projected future state.
- `simulated`: synthetic generator output or synthetic event stand-in. Never presented as `observed`.

## Canonical Units & Conventions

| Field | Unit / Convention | Notes |
| --- | --- | --- |
| Grid orientation | Row `0` = north | C-contiguous `(rows, cols)` |
| `wind_to_deg` | degrees clockwise from N (`0=N`, direction air moves **toward**) | Converted once from `"from"`: `(from + 180) mod 360` |
| `wind_speed_ms` | m/s, clipped `[0, 50]` | `km/h`, `mph`, `kt` converted on load |
| `temp_c` | degrees Celsius | `F` and `K` converted on load |
| `rh_pct` | `%`, clipped `[0, 100]` | `[0, 1]` fraction scaled by 100 |
| `slope_rad` | radians, clipped `[0, deg2rad(85)]` | Recomputed after regridding via Horn 3x3 |
| `aspect_rad` | downslope azimuth, radians `[0, 2*pi)` | `0=N`, clockwise |
| `precip_mm` | mm per `dt_min` interval, `>= 0` | Spread uniformly across missing windows; never interpolated |
| `fuel_id` | `i16` fuel class ID (`>= 0`) | Mapped to `configs/fuels.yaml`; negative/sentinel values cleaned |
| `fuel_load_kgm2` | `f32`, `>= 0` kg/m² | Defaulted from `fuels.yaml` when missing |
| `canopy_cover` | `f32`, `[0, 1]` | Fractional canopy cover |
| `m_dead` | `f32`, `[0, 1.5]` (contract allows `[0, 5.0]`) | Dead fuel moisture fraction of dry weight |
| `road_mask` | `u8`, `{0, 1}` | Road mask (bridges clear `water_mask`) |
| `water_mask` | `u8`, `{0, 1}` | Water mask |
| `valid_mask` | `u8`, `{0, 1}` | Domain validity mask |
| `asset_value` | `f32`, `>= 0` | Value-at-risk exposure index |
| `t_min` | `f64`, uniform step `dt_min` | Elapsed simulation/observation minutes |
| `trust` | `[0, 1]` `f32` | See `docs/TRUST_FORMULA.md` |
