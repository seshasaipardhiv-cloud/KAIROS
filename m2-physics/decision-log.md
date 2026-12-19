# M2 Decision Log

| ID | Decision | Status | Rationale / notes |
| --- | --- | --- | --- |
| D-001 | Keep M2 research/simulation-only; do not describe it as operational fire behavior or safety certification. | Accepted | User clarified this scope. |
| D-002 | Use a synthetic, fully documented fuel table because M1 has no table. | Accepted | User selected synthetic after M1 contents were checked. Values must be tagged `simulated`, not calibrated. |
| D-003 | Allow necessary Python/Rust dependencies with pinned lockfiles and checked-in vendoring for offline clean-clone tests. | Accepted | User approved vendored dependencies. Exact packages/versions remain to be selected and recorded. |
| D-004 | Interpret `wind_speed_ms` as mid-flame wind; hold `m_dead` static and do not modify it from temperature/RH/precipitation in v1. | Accepted | User selected this bounded contract interpretation; disclose as a limitation. |
| D-005 | Use Rothermel-inspired head ROS plus an explicit elliptical directional projection for the 16-neighbor stencil. | Accepted | User approved the ellipse adaptation; the chosen ratio and audit tolerances are documented in the spec. |
| D-006 | Spotting defaults off; enabled mode uses configured probability/distance and counter-based RNG. | Accepted | User approved stochastic-config behavior; the draft uses uniform distance/bearing and tags it `[VERIFY]`. |
| D-007 | Commit/push M2 milestones to the existing branch and tag only after their acceptance gates pass. | Pending | User requested branch/push and tags; Git identity must be confirmed before first commit. |
| D-008 | Proceed after the user approved the written specifications and waived the unavailable fresh-context review. | Accepted | The independent reviewer could not launch because no complementary model was configured; implementation proceeds with direct self-review and test evidence. |
