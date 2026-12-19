# m4-platform

- **Owner:** Member 4 (`@m4-owner`)
- **Reviewer (next in ring):** Member 1 (`@m1-owner`)
- **Branch naming:** `m4/{short-topic}`
- **Milestone tags:** `m4-v0.1`, `m4-v0.2`, ...

## Offline Verification

```bash
make -C m4-platform test
make -C m4-platform conformance
```

On Windows without `make`, run from `m4-platform/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```
