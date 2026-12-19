# KAIROS

Monorepo for the KAIROS project.

## Repository Layout

| Path | Owner | Notes |
| --- | --- | --- |
| `contracts/` | All 4 members | Frozen `CONTRACT_v0.1.md`. Change only by PR with all 4 approvals. |
| `m1-data/` | Member 1 | Data module (use manifest + generator script — no large binaries in git). |
| `m2-physics/` | Member 2 | Physics module. |
| `m3-decision/` | Member 3 | Decision module. |
| `m4-platform/` | Member 4 | Platform module. |
| `integration/` | All 4 members | Empty until Part C. |
| `CODEOWNERS` | All 4 members | Placeholder handles until replaced with real GitHub usernames. |

## Working Rules

- **Branches:** One branch per task named `m{N}/{short-topic}`. Never push directly to `main`.
- **Pull requests & review ring:** PR into `main` with 1 review from the next member in the ring (`M1 -> M2 -> M3 -> M4 -> M1`). Reviews check **contract conformance** and **offline compliance** only. Changes under `contracts/` require approval from all 4 members.
- **Commits:** Commit small and often; push after every green test. Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- **Milestones:** Tag each module milestone as `m{N}-v0.1`, `m{N}-v0.2`, ...
- **Cross-module requests:** Never edit another member's folder. Open an issue labelled `contract-change` or `request`.
- **Offline verification:** Every module must pass both commands from a clean clone, offline:
  ```bash
  make -C m{N}-<name> test
  make -C m{N}-<name> conformance
  ```
- **CI:** Path-filtered per module folder; any change under `contracts/` runs all four modules.
- **Secrets & data:** No secrets and no large binaries in git. Use a manifest plus a generator script for datasets.

## GitHub Setup Checklist

Before pushing and collaborating:

1. Replace `@m1-owner` … `@m4-owner` in [CODEOWNERS](CODEOWNERS) with real GitHub usernames.
2. Create the GitHub repository and add it as `origin`:
   ```bash
   git remote add origin <repo-url>
   git push -u origin main
   ```
3. Configure branch protection on `main`:
   - Require pull request reviews before merging (1 approval; enforce code owner review for `contracts/`).
   - Require status checks from CI to pass.
   - Disallow direct pushes / force pushes.
4. Create repository issue labels: `contract-change` and `request`.
