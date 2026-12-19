# M2 Specification Ambiguities

| ID | Ambiguity | Current resolution | Evidence / follow-up |
| --- | --- | --- | --- |
| A-001 | M1 provides no fuel-property table. | Use a fully specified synthetic table tagged `simulated`. | Confirmed by inspecting `m1-data`; user approved synthetic inputs. |
| A-002 | Contract wind speed has no stated measurement height, and no fuel-moisture response model is defined. | Treat speed as mid-flame; use static `m_dead`; ignore temperature/RH/precipitation effects in v1. | User approved this interpretation; disclose as a limitation. |
| A-003 | Rothermel provides a head spread rate; the contract does not define the 16-direction front geometry. | Use an explicit ellipse and mark the adaptation `[VERIFY]`. | User approved an elliptical directional projection. |
| A-004 | Spotting has a toggle but no transport equation or parameters in the frozen contract. | Default off; enabled mode uses configured event probability, uniform range and azimuth, and counter-based RNG. | User approved configurable stochastic spotting; it remains a research approximation. |
| A-005 | Contract action semantics name fields affected by actions but do not define amounts, accumulation, or persistence. | Apply normalized values as specified in `spec/physics.md`; validate `drop.amount` in `[0,1]`. | Spec choice; validate that test fixtures and downstream consumers agree without changing the contract. |
| A-006 | Cross-platform `log`, `sqrt`, `cos`, and `exp` may differ in their final floating-point bits. | Require exact uint64 and uniform vectors; use documented tolerances for normal/lognormal. | Test vectors will state the tolerance explicitly. |
| A-007 | The `m_dead` moisture input and the synthetic fuel moisture-extinction value must share the same dry-mass basis. | Both are fractions of dry fuel mass. | Enforce in loader validation and synthetic fixtures. |
