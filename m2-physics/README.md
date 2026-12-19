# m2-physics

- **Owner:** Member 2 (`@m2-owner`)
- **Reviewer (next in ring):** Member 3 (`@m3-owner`)
- **Branch naming:** `m2/{short-topic}`
- **Milestone tags:** `m2-v0.1`, `m2-v0.2`, ...

## Offline Verification

```bash
make -C m2-physics test
make -C m2-physics conformance
```

On Windows without `make`, run from `m2-physics/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```
