# Standalone Contract Fixtures

Per repository rules, no binary fixtures (`.npz`, `.arrow`, `.parquet`) are committed to git.
Generate all Contract v0.1 fixtures deterministically and offline with:

```bash
python fixtures/generate_fixtures.py --out fixtures/out
```

Custom grid sizes and `dt_min` can be passed via `--rows`, `--cols`, `--cell-m`, `--dt-min`.
