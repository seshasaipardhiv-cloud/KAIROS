# m2-physics

- **Owner:** Member 2 (`@m2-owner`)
- **Reviewer (next in ring):** Member 3 (`@m3-owner`)
- **Branch naming:** `m2/{short-topic}`
- **Milestone tags:** `m2-v0.1`, `m2-v0.2`, ...

## Offline Verification

```bash
make -C m2-physics test
make -C m2-physics conformance
make -C m2-physics audit
```

On Windows without `make`, run from `m2-physics/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```

## Python reference

The standard-library reference engine reads contract-compatible `Landscape.npz`,
`Weather.npz`, and `Scenario.json` inputs and writes `Trace.npz`:

```bash
m2-physics/engine run --scenario m2-physics/fixtures/calm-circle/Scenario.json \
  --out /tmp/trace.npz
```

The compact NPZ codec supports the numeric dtypes used by the frozen contract;
it has no runtime third-party dependency. Rebuild the three small tracked
fixtures and their traces with:

```bash
make -C m2-physics fixtures
```
