# m1-data

- **Owner:** Member 1 (`@m1-owner`)
- **Reviewer (next in ring):** Member 2 (`@m2-owner`)
- **Branch naming:** `m1/{short-topic}`
- **Milestone tags:** `m1-v0.1`, `m1-v0.2`, ...
- **Data rule:** Do not commit large binaries. Use a manifest + generator script.

## Offline Verification

```bash
make -C m1-data test
make -C m1-data conformance
```

On Windows without `make`, run from `m1-data/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```
