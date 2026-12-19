# KAIROS Contract v0.1

> **Status:** FROZEN TEMPLATE (`v0.1`)
>
> **Change Policy:** Changes to this file or anything under `contracts/` are allowed **only via PR with approvals from all 4 members** (`@m1-owner`, `@m2-owner`, `@m3-owner`, `@m4-owner`).
> To propose a change, open an issue labelled `contract-change` first.

## 1. Purpose & Scope

<!-- Define the shared system boundary, assumptions, and invariants across M1, M2, M3, and M4. -->

- **Version:** `0.1`
- **Applies to:** `m1-data`, `m2-physics`, `m3-decision`, `m4-platform`, and `integration` (Part C)
- **Offline guarantee:** Every module's `test` and `conformance` targets must pass from a clean clone without network access.

## 2. Module Interfaces

### 2.1 `m1-data` (Owner: Member 1)
- **Inputs:** <!-- TODO -->
- **Outputs:** <!-- TODO -->
- **Data policy:** Manifest + generator script only; no large binaries in git.

### 2.2 `m2-physics` (Owner: Member 2)
- **Inputs:** <!-- TODO -->
- **Outputs:** <!-- TODO -->

### 2.3 `m3-decision` (Owner: Member 3)
- **Inputs:** <!-- TODO -->
- **Outputs:** <!-- TODO -->

### 2.4 `m4-platform` (Owner: Member 4)
- **Inputs:** <!-- TODO -->
- **Outputs:** <!-- TODO -->

## 3. Shared Data Schemas & Units

<!-- Define canonical field names, types, shapes, coordinate frames, units, and serialization formats. -->

| Interface | Format | Schema / Fields | Units / Frame |
| --- | --- | --- | --- |
| TODO | TODO | TODO | TODO |

## 4. Error & Edge-Case Semantics

<!-- Define validation rules, missing-data behavior, numerical tolerances, and failure modes. -->

## 5. Conformance Criteria

Each module's `make -C m{N}-<name> conformance` target validates compliance with this contract offline.

## 6. Revision History

| Version | Date | Summary | Approvals |
| --- | --- | --- | --- |
| `0.1` | 2026-12-19 | Initial frozen stub template | Pending all 4 members |
