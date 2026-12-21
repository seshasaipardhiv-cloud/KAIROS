"""Feature 8: Auditable multi-label post-run failure-mode taxonomy.

Labels:
- data_provenance: corrupt input layer, invalid values, low trust, missing provenance tag
- observation_inference: miscalibrated posterior, missed fire under mask, high arrival error
- planning: infeasible plan, safety-gate violation, suboptimal plan vs oracle under same posterior
- dispatch_execution: wrong unit assignment, missed reachability deadline, cooldown/water error
- luck_stochastic: poor realized J DESPITE near-oracle planning (defined strictly via CRN oracle delta)

Allows multiple labels while identifying the dominant cause with concrete supporting evidence.
"""

from __future__ import annotations

from typing import Any, Mapping

VALID_FAILURE_LABELS = (
    "data_provenance",
    "observation_inference",
    "planning",
    "dispatch_execution",
    "luck_stochastic",
)


def classify_run_failure(
    diagnostics: Mapping[str, Any],
    *,
    defect_prob_max_thresh: float = 0.70,
    min_trust_thresh: float = 0.50,
    max_cov_error: float = 0.15,
    max_arrival_mae_min: float = 15.0,
    planning_regret_thresh: float = 2.0,
    luck_gap_thresh: float = 2.0,
) -> dict[str, Any]:
    """Classify a run's failure modes from concrete diagnostic evidence.

    diagnostics keys (all optional except objective comparison when diagnosing luck):
    - corrupt_input (bool), max_defect_prob (float), mean_trust (float), missing_provenance (bool)
    - posterior_cov_error (float), posterior_arrival_mae_min (float), obs_masked_miss (bool)
    - plan_feasible (bool), gate_violations (int), plan_J (float), oracle_posterior_J (float)
    - assignment_error (bool), unreachable_assignments (int), execution_errors (int)
    - realized_J (float), oracle_full_info_J (float), expected_J_under_plan (float)
    """
    scores: dict[str, float] = {}
    evidence: dict[str, list[str]] = {}

    def flag(label: str, score: float, reason: str) -> None:
        scores[label] = max(scores.get(label, 0.0), float(score))
        evidence.setdefault(label, []).append(reason)

    # 1. Data / provenance
    if bool(diagnostics.get("corrupt_input", False)):
        flag("data_provenance", 1.0, "corrupt_input=True")
    if bool(diagnostics.get("missing_provenance", False)):
        flag("data_provenance", 0.9, "missing_provenance=True")
    mdp = diagnostics.get("max_defect_prob")
    if mdp is not None and float(mdp) >= defect_prob_max_thresh:
        flag("data_provenance", float(mdp), f"max_defect_prob={float(mdp):.3f} >= {defect_prob_max_thresh}")
    mtrust = diagnostics.get("mean_trust")
    if mtrust is not None and float(mtrust) < min_trust_thresh:
        flag("data_provenance", 1.0 - float(mtrust), f"mean_trust={float(mtrust):.3f} < {min_trust_thresh}")

    # 2. Observation / inference
    cov_err = diagnostics.get("posterior_cov_error")
    if cov_err is not None and float(cov_err) > max_cov_error:
        flag("observation_inference", min(1.0, float(cov_err) / max(max_cov_error, 1e-6)), f"posterior_cov_error={float(cov_err):.3f} > {max_cov_error}")
    arr_mae = diagnostics.get("posterior_arrival_mae_min")
    if arr_mae is not None and float(arr_mae) > max_arrival_mae_min:
        flag("observation_inference", min(1.0, float(arr_mae) / (2.0 * max_arrival_mae_min)), f"posterior_arrival_mae_min={float(arr_mae):.2f} > {max_arrival_mae_min}")
    if bool(diagnostics.get("obs_masked_miss", False)):
        flag("observation_inference", 0.85, "obs_masked_miss=True")

    # 3. Planning
    if diagnostics.get("plan_feasible") is False:
        flag("planning", 1.0, "plan_feasible=False")
    gv = int(diagnostics.get("gate_violations", 0))
    if gv > 0:
        flag("planning", 1.0, f"gate_violations={gv}")
    if "plan_J" in diagnostics and "oracle_posterior_J" in diagnostics:
        regret = float(diagnostics["plan_J"]) - float(diagnostics["oracle_posterior_J"])
        if regret > planning_regret_thresh:
            flag("planning", min(0.95, regret / (3.0 * planning_regret_thresh)), f"plan_vs_oracle_regret={regret:.3f} > {planning_regret_thresh}")

    # 4. Dispatch / execution
    if bool(diagnostics.get("assignment_error", False)):
        flag("dispatch_execution", 0.9, "assignment_error=True")
    unreach = int(diagnostics.get("unreachable_assignments", 0))
    if unreach > 0:
        flag("dispatch_execution", 0.95, f"unreachable_assignments={unreach}")
    ex_err = int(diagnostics.get("execution_errors", 0))
    if ex_err > 0:
        flag("dispatch_execution", 0.9, f"execution_errors={ex_err}")

    # 5. Luck / stochastic variation (STRICT oracle-defined criterion under CRN!)
    if (
        "realized_J" in diagnostics
        and "expected_J_under_plan" in diagnostics
        and "oracle_full_info_J" in diagnostics
    ):
        realized = float(diagnostics["realized_J"])
        expected = float(diagnostics["expected_J_under_plan"])
        oracle = float(diagnostics["oracle_full_info_J"])
        plan_err = expected - oracle
        stoch_shock = realized - expected
        if (
            stoch_shock > luck_gap_thresh
            and plan_err <= planning_regret_thresh
            and not any(k in scores for k in ("data_provenance", "observation_inference", "planning", "dispatch_execution"))
        ):
            flag(
                "luck_stochastic",
                min(0.85, stoch_shock / (3.0 * luck_gap_thresh)),
                f"CRN shock realized-expected={stoch_shock:.3f} > {luck_gap_thresh} while plan-oracle={plan_err:.3f} <= {planning_regret_thresh}",
            )

    if not scores:
        return {
            "failed": False,
            "labels": [],
            "dominant_cause": None,
            "evidence": {},
            "note": "No failure thresholds triggered.",
        }

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "failed": True,
        "labels": [k for k, _ in ordered],
        "dominant_cause": ordered[0][0],
        "scores": {k: round(v, 4) for k, v in ordered},
        "evidence": evidence,
        "note": "Multi-label diagnosis; luck_stochastic requires controlled CRN oracle comparison.",
    }
