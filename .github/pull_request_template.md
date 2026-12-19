## Summary

<!-- Short description of this PR and module milestone (if any). -->

## Branch & Ownership

- [ ] Branch follows `m{N}/{short-topic}` naming.
- [ ] Only edits my own module folder (or `contracts/` with all 4 approvals).
- [ ] Reviewer is next member in ring (`M1 -> M2 -> M3 -> M4 -> M1`) — or **all 4 members** if `contracts/` is modified.
- [ ] Cross-module needs are filed as an issue labelled `contract-change` or `request`.

## Checklist (Review Scope: Contract Conformance & Offline Compliance)

- [ ] `make -C m{N}-<name> test` passes offline from a clean clone.
- [ ] `make -C m{N}-<name> conformance` passes offline from a clean clone.
- [ ] No secrets or large binaries committed (data uses manifest + generator script).
- [ ] Commits follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
