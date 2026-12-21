# Methodology (`m4-platform`)

## Statistical Design

- **Pairing / CRN:** Strategies are compared on identical `(scenario_id, seed)` pairs using common random numbers.
- **Unit of analysis:** Scenario (mean across seeds inside each scenario) to avoid pseudo-replication.
- **Confidence intervals:** Non-parametric paired percentile bootstrap 95% CIs (`n_boot` configured in `results/eval_summary.json`).
- **Hypothesis testing:** Two-sided Wilcoxon signed-rank test with Holm-Bonferroni step-down multiplicity correction.
- **Effect sizes:** Paired Cohen's `d_z` and rank-biserial correlation.
- **Censoring:** Uncontained runs (`t_contain_min = null`) are treated as right-censored at horizon (`censoring_rate`, `fraction_contained`, RMST).

## Claims We Do Not Make

- No real 100m/10-min ground truth.
- Simulated response gains aren't real effectiveness.
- No operational safety certification.
- Conformal coverage is conditional.
- Novelty = "not found in reviewed sources".
