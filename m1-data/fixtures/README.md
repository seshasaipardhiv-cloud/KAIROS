# m1-data Standalone Fixtures

Binary datasets (`.npz`, `.npy`) are intentionally not committed per repo rules (`.gitignore`).
Instead, this folder ships:

- `build_fixtures.py` — deterministic generator producing:
  1. `clean/` — clean `24x32`, `cell_m=50`, `dt_min=15` contract-valid scenario (`seed=1001`, `tag=simulated`).
  2. `defects/` — defect-injected scenario (`seed=2002`, `tag=simulated`) with sentinels (`-9999`), exact & keyed duplicates, unit errors (`km/h`, `F`/`K`, `RH 0-1`, `slope %`), `wind_from_deg`, time gaps (`<=1h`, `1-6h`, `>6h`), mixed CRS/resolution, and missing layers (`m_dead`, `canopy_cover`), plus its `audit/` output.
- `clean/fixture_config.json` & `defects/fixture_config.json` — committed metadata configs.

Regenerate offline from `m1-data/`:

```bash
PYTHONPATH=src python3 fixtures/build_fixtures.py --out fixtures/out
```
