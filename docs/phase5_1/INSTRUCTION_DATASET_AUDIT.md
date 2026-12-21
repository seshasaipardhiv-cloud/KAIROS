# KAIROS Phase 5.1 — Instruction Dataset Audit

**Evidence Class:** **`INSTRUCTIONAL TEXT` (UNVERIFIED — NEVER OBSERVED, DERIVED, FORECAST, OR SIMULATED GROUND TRUTH)**  
**Numeric Model Training Allowed:** **`false`**  
**Scientific Ground-Truth Allowed:** **`false`**  
**Audit Output Ledger:** [`experiments/phase5_1/metrics/instruction_dataset_audit.json`](../../experiments/phase5_1/metrics/instruction_dataset_audit.json), [`experiments/phase5_1/metrics/instruction_dataset_quality.csv`](../../experiments/phase5_1/metrics/instruction_dataset_quality.csv)  
**Filtered Safe Excerpt Corpus:** [`experiments/phase5_1/instruction_corpus/filtered_instruction_corpus.jsonl`](../../experiments/phase5_1/instruction_corpus/filtered_instruction_corpus.jsonl) (`120` top-scored excerpts, `200.2 KB`)  
**Safe Retrieval Interface:** [`kairos_phase5_1/instruction_layer.py`](../../kairos_phase5_1/instruction_layer.py)  
**Reproducible Audit Script:** [`scripts/phase5_1/audit_instruction_datasets.py`](../../scripts/phase5_1/audit_instruction_datasets.py)

> **Privacy & Storage Notice:** The two raw supplied CSV archives (`66.3 MB` combined) were audited read-only in place. Personal local transfer paths are intentionally **never** recorded in Git, manifests, or reports, and the raw 66.3 MB LLM text CSVs are **not** copied into Git.

---

## 1. File Identity, Schema & Encoding

| Field | `wildfire_propagation_dynamics.csv` | `wildfire_simulation_instruct (1).csv` |
|---|---:|---:|
| SHA-256 | `9BA574EABD4491EA2552D77007E8216B4CF21A36571E975CC95F1B588E20F117` | `58270B39E661EB0BFC712E58D23B8CF0E9143BDD2617D2C07027F0141D19C203` |
| Size (bytes) | `38,318,162` | `27,967,087` |
| Encoding / BOM | `utf-8` (strict OK, `0` replacement chars, no BOM) | `utf-8` (strict OK, `0` replacement chars, no BOM) |
| Columns | `["enhanced_prompt", "enhanced_completion"]` | `["enhanced_prompt", "enhanced_completion"]` |
| Rows | `5,000` | `5,000` |
| Malformed column rows | `0` | `0` |
| Null / empty fields | `0` / `0` | `0` / `0` |
| Prompt chars (mean / min–max) | `679.6` (`118–2,150`) | `511.4` (`112–2,523`) |
| Completion chars (mean / min–max) | `6,954.8` (`568–35,702`) | `4,963.4` (`1–29,069`) |

---

## 2. Duplicate, Quality & Content-Risk Findings (Post False-Positive Correction)

> **Auditor Verification Note:** An initial regex pass produced two classes of false positives that were caught by manual row inspection and corrected before finalizing counts:
> 1. `\b\d{3,}\s*m/s` matched decimal suffixes such as `0.045 m/s` as `045 m/s` (inflating `unit_suspect` from `46` to `710`). Corrected with negative lookbehind `(?<![\d.])`.
> 2. Validation-claim regex matched negated disclaimers such as *"have **not** been empirically validated against live fire tests"* (inflating `false_val` from `9` to `38`). Corrected with negation context check `RE_NEGATED_VALIDATION`.

| Audit Metric | `wildfire_propagation_dynamics.csv` | `wildfire_simulation_instruct (1).csv` | Combined |
|---|---:|---:|---:|
| Exact duplicate prompts / completions / pairs | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| Cross-file duplicate prompts / completions | `0 / 0` | `0 / 0` | `0 / 0` |
| Near-duplicate prompts (6-word shingle Jaccard ≥ 0.70) | `0` | `4` | `4` |
| Truncated or unbalanced code fences | `6` (`0` unbal. fences) | `567` (`1` unbal. fence) | `573` |
| Placeholder / omitted content (`...`, `[omitted]`, etc.) | `14` | `337` | `351` |
| Synthetic / fabricated-looking CSV or table outputs | `0` | `929` | `929` |
| False / unverified validation claims (non-negated) | `9` | `1` | `10` |
| Implausible physical unit values (post-FP fix) | `46` | `0` | `46` |
| Mixed SI & imperial units in same completion | `1,321` | `8` | `1,329` |
| Rows with ≥ 3 numeric claims (total mentions) | `4,905` (`115,532`) | `3,094` (`21,540`) | `7,999` (`137,072`) |
| Geographic assumptions mentioned | `1,184` | `145` | `1,329` |
| Unverified named citations (e.g., Rothermel, Byram, FARSITE) | `2,209` | `13` | `2,222` |
| Distinguishes observed / simulated / forecast / hypothetical | `4,880` (`97.6%`) | `1,835` (`36.7%`) | `6,715` (`67.2%`) |
| Personal / local machine paths detected | `0` | `0` | `0` |
| Mean quality score `[0, 1]` | `0.8800` (`0.30–1.00`) | `0.7455` (`0.00–1.00`) | — |
| **Disposition: `retained_safe_instructional`** | **`4,811`** | **`1,317`** | **`6,128`** |
| **Disposition: `quarantined_needs_review`** | **`128`** | **`2,717`** | **`2,845`** |
| **Disposition: `excluded`** | **`61`** | **`966`** | **`1,027`** |

---

## 3. Subject Categorization

| Topic | `wildfire_propagation_dynamics.csv` | `wildfire_simulation_instruct (1).csv` |
|---|---:|---:|
| `terrain_fuel_weather` | `4,662` | `1,082` |
| `code_data_pipeline` | `1` | `1,646` |
| `dispatch_suppression_ops` | `32` | `1,343` |
| `spread_physics_equations` | `249` | `219` |
| `evaluation_metrics_reporting` | `6` | `373` |
| `general_wildfire_text` | `6` | `204` |
| `sensor_blackout_uncertainty` | `44` | `133` |

---

## 4. Safe Integration Inside KAIROS

1. **Strict Segregation:** Neither CSV enters any numerical dataset, label file, feature matrix, calibration split, or training loop. Every numeric claim (`137,072` mentions across the 10,000 rows) is treated as **unverified instructional prose**, NOT evidence.
2. **Hard Provenance Guard:** `SafeInstructionRetriever` (`kairos_phase5_1/instruction_layer.py`) refuses at load time to accept any JSONL record unless `provenance_tag == "instructional_text"` and `verified_evidence is False` (verified by unit test `test_instruction_layer_provenance_guard`).
3. **Permitted Uses Only:** Terminology/concept explanations, workflow/schema guidance, conceptual physics exposition, report drafting assistance, and plain-language explanation of posterior uncertainty — always returned in a **disjoint JSON key** (`instructional_support_section`) separate from authoritative KAIROS outputs (`kairos_outputs_section`).
4. **Prohibited Uses:** Fire-state estimation, spread forecasting, conformal calibration, physics parameterization, citation generation without verifying primary papers, or field-validation claims.
5. **Known Audit Limitations:** Regex rules cannot detect subtle physical derivation errors, hallucinated literature page numbers, or silently fabricated numerical constants inside fluent prose. Any downstream human reuse requires independent verification against primary peer-reviewed literature or audited code (`m2-physics/py/physics.py`).
