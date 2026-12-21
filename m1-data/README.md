# m1-data

- **Owner:** Member 1 (`@m1-owner`)
- **Reviewer (next in ring):** Member 2 (`@m2-owner`)
- **Branch:** `m1/data-pipeline`
- **Milestone tags:** `m1-v0.1` (S1–S6), `m1-v0.2` (S7–S8), `m1-v1.0` (S9–S10 + standalone acceptance)
- **Data rule:** Do not commit large binaries. Use `fixtures/build_fixtures.py` and `MANIFEST.json`.
- **Docs:** [INTERFACE.md](INTERFACE.md), [REPORT.md](REPORT.md), [QUESTIONS.md](QUESTIONS.md), [docs/TRUST_FORMULA.md](docs/TRUST_FORMULA.md), [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md), [docs/model_cards/](docs/model_cards/).

## Offline Verification

```bash
pip install -r requirements.txt   # build-time only; runtime is 100% offline
make -C m1-data test
make -C m1-data conformance
```

On Windows PowerShell (without `make`):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
python tools/check_model_cards.py
python tools/verify_no_network.py
```
