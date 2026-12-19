# m1-data Report

Status: **In progress** (initializing S1–S10).

## Completed

- Repository scaffold, `pyproject.toml`, `requirements.txt` (exact measured local versions), `Makefile`, `INTERFACE.md`, `QUESTIONS.md`.

## Gaps / Pending

- S1–S10 implementation and tests pending.
- Real external wildfire datasets (PyroStack, GOFER, Global Fire Atlas, VIIRS) are not bundled offline; synthetic stand-ins tagged `tag=simulated` will be provided in fixtures.
- `.github/workflows/ci.yml` does not yet install `m1-data/requirements.txt` (tracked in `QUESTIONS.md` Q6).
