# m3-decision

- **Owner:** Member 3 (`@m3-owner`)
- **Reviewer (next in ring):** Member 4 (`@m4-owner`)
- **Branch naming:** `m3/{short-topic}`
- **Milestone tags:** `m3-v0.1`, `m3-v0.2`, ...

## Offline Verification

```bash
make -C m3-decision test
make -C m3-decision conformance
```

On Windows without `make`, run from `m3-decision/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```
