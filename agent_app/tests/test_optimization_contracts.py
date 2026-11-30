from __future__ import annotations

from pathlib import Path

import pytest

from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    CandidateIdeaCodec,
    ConclusionRelation,
    ExperimentConclusionLink,
    ExperimentTrial,
    ExperimentTrialCodec,
    MetricDirection,
    MetricObservation,
    MetricRule,
    OptimizationContractValidationError,
    OptimizationObjective,
    OptimizationObjectiveCodec,
    PromotableOutput,
    PromotionDecision,
    TrialEvaluation,
    TrialState,
)


DIGEST = "a" * 64


def _metric(name: str = "validation_score", **overrides) -> MetricRule:
    values = {
        "name": name,
        "direction": MetricDirection.MAXIMIZE,
        "minimum_improvement": 0.01,
        "regression_tolerance": 0.0,
    }
    values.update(overrides)
    return MetricRule(**values)


def _objective(**overrides) -> OptimizationObjective:
    values = {
        "objective_id": "objective_forecast_v1",
        "run_id": "run_autosota",
        "goal_id": "forecast-demand",
        "revision": 1,
        "primary_metrics": [_metric()],
        "secondary_metrics": [
            _metric(
                "runtime_seconds",
                direction=MetricDirection.MINIMIZE,
                minimum_improvement=0.0,
                regression_tolerance=1.0,
            )
        ],
        "guardrail_metrics": [
            _metric(
                "worst_group_error",
                direction=MetricDirection.MINIMIZE,
                minimum_improvement=0.0,
                regression_tolerance=0.02,
            )
        ],
        "feasibility_checks": ["schema_valid", "constraints_satisfied"],
        "baseline_metrics": {
            "validation_score": 0.70,
            "runtime_seconds": 12.0,
            "worst_group_error": 0.20,
        },
        "baseline_artifact_id": "artifact_baseline",
        "baseline_digest": DIGEST,
        "evaluator_path": Path("evaluators/forecast.py"),
        "protected_paths": [
            Path("evaluators/forecast.py"),
            Path("inputs/test.csv"),
        ],
        "protected_digests": {
            "evaluators/forecast.py": "b" * 64,
            "inputs/test.csv": "c" * 64,
        },
        "candidate_entrypoint": Path("code/solve.py"),
        "workspace_inputs": [Path("inputs/train.csv"), Path("inputs/test.csv")],
        "promotable_outputs": [
            PromotableOutput(
                source_path=Path("results/predictions.csv"),
                target_path=Path("results/forecast-demand.csv"),
            )
        ],
        "metrics_path": Path("metrics.json"),
        "max_trials": 5,
        "stagnation_limit": 3,
        "wall_time_seconds": 120,
        "token_budget": 20000,
        "compute_budget": 5,
        "conclusion_links": [
            ExperimentConclusionLink(
                claim="The selected model improves held-out forecast accuracy",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="validation_score improves without guardrail regression",
            )
        ],
    }
    values.update(overrides)
    return OptimizationObjective(**values)


def _idea(**overrides) -> CandidateIdea:
    values = {
        "idea_id": "idea_add_calendar",
        "run_id": "run_autosota",
        "goal_id": "forecast-demand",
        "objective_id": "objective_forecast_v1",
        "hypothesis": "Calendar covariates reduce validation error",
        "expected_benefit": "Improve validation_score by at least 0.01",
        "estimated_cost": "one bounded trial",
        "risk": "may overfit sparse holiday periods",
        "required_evidence": ["held-out metric", "worst-group guardrail"],
        "candidate_path": Path("candidates/idea_add_calendar/solve.py"),
        "input_digest": "d" * 64,
    }
    values.update(overrides)
    return CandidateIdea(**values)


def _evaluation(**overrides) -> TrialEvaluation:
    values = {
        "success": True,
        "metrics": [
            MetricObservation(
                name="validation_score",
                value=0.74,
                source="metrics.json#/validation_score",
                unit="score",
            ),
            MetricObservation(
                name="runtime_seconds",
                value=11.0,
                source="metrics.json#/runtime_seconds",
                unit="seconds",
            ),
            MetricObservation(
                name="worst_group_error",
                value=0.19,
                source="metrics.json#/worst_group_error",
                unit="error",
            ),
        ],
        "feasibility": {"schema_valid": True, "constraints_satisfied": True},
        "output_paths": [Path("results/predictions.csv")],
        "stdout": "evaluation complete",
        "stderr": "",
        "elapsed_seconds": 1.2,
        "compute_units": 1,
        "error": "",
    }
    values.update(overrides)
    return TrialEvaluation(**values)


def _decision(**overrides) -> PromotionDecision:
    values = {
        "promote": True,
        "disposition": "promoted",
        "reasons": ["all primary metrics improved and guardrails passed"],
        "primary_improvements": {"validation_score": 0.04},
        "guardrail_regressions": {"worst_group_error": -0.01},
    }
    values.update(overrides)
    return PromotionDecision(**values)


def _trial(**overrides) -> ExperimentTrial:
    values = {
        "trial_id": "trial_calendar_001",
        "run_id": "run_autosota",
        "goal_id": "forecast-demand",
        "objective_id": "objective_forecast_v1",
        "idea_id": "idea_add_calendar",
        "idempotency_key": "trial:calendar:001",
        "input_digest": "e" * 64,
        "state": TrialState.PROMOTED,
        "candidate_digest": "f" * 64,
        "evaluator_digest": "b" * 64,
        "protected_digests": {
            "evaluators/forecast.py": "b" * 64,
            "inputs/test.csv": "c" * 64,
        },
        "workspace_path": Path(
            ".runtime/trials/forecast-demand/trial_calendar_001/workspace"
        ),
        "evaluation": _evaluation(),
        "decision": _decision(),
        "reservation_id": "reservation_trial_calendar_001",
        "promoted_paths": [Path("results/forecast-demand.csv")],
        "created_at": "2026-07-21T00:00:00+00:00",
        "updated_at": "2026-07-21T00:01:00+00:00",
    }
    values.update(overrides)
    return ExperimentTrial(**values)


def test_optimization_objective_round_trip_is_exact_and_digest_stable():
    objective = _objective()

    encoded = OptimizationObjectiveCodec.dumps(objective)
    decoded = OptimizationObjectiveCodec.loads(encoded)

    assert decoded == objective
    assert decoded.digest == objective.digest
    assert OptimizationObjectiveCodec.dumps(decoded) == encoded
    with pytest.raises(OptimizationContractValidationError, match="unknown fields"):
        OptimizationObjectiveCodec.loads(encoded[:-1] + ',"unknown":true}')


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_metric_contracts_reject_nonfinite_values(value):
    with pytest.raises(OptimizationContractValidationError, match="finite"):
        MetricObservation("score", value, "metrics.json#/score", "score")
    with pytest.raises(OptimizationContractValidationError, match="finite"):
        _metric(minimum_improvement=value)
    with pytest.raises(OptimizationContractValidationError, match="finite"):
        _objective(baseline_metrics={"validation_score": value})


def test_metric_rule_rejects_invalid_direction_and_negative_tolerances():
    with pytest.raises((ValueError, OptimizationContractValidationError), match="direction"):
        _metric(direction="sideways")
    with pytest.raises(OptimizationContractValidationError, match="nonnegative"):
        _metric(minimum_improvement=-0.1)
    with pytest.raises(OptimizationContractValidationError, match="nonnegative"):
        _metric(regression_tolerance=-0.1)


def test_objective_requires_primary_baselines_provenance_and_protected_digests():
    with pytest.raises(OptimizationContractValidationError, match="primary_metrics"):
        _objective(primary_metrics=[])
    with pytest.raises(OptimizationContractValidationError, match="baseline metrics"):
        _objective(baseline_metrics={"validation_score": 0.7})
    with pytest.raises(OptimizationContractValidationError, match="baseline_artifact_id"):
        _objective(baseline_artifact_id="")
    with pytest.raises(OptimizationContractValidationError, match="protected digests"):
        _objective(protected_digests={"evaluators/forecast.py": "b" * 64})
    with pytest.raises(OptimizationContractValidationError, match="evaluator_path"):
        _objective(protected_paths=[Path("inputs/test.csv")])


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("max_trials", 0, "max_trials"),
        ("stagnation_limit", 0, "stagnation_limit"),
        ("wall_time_seconds", 0, "wall_time_seconds"),
        ("token_budget", 0, "token_budget"),
        ("compute_budget", 0, "compute_budget"),
        ("evaluator_path", Path("../evaluator.py"), "relative"),
        ("metrics_path", Path("/tmp/metrics.json"), "relative"),
    ],
)
def test_objective_rejects_invalid_budgets_and_paths(field, value, match):
    with pytest.raises(OptimizationContractValidationError, match=match):
        _objective(**{field: value})


@pytest.mark.parametrize(
    "metric_name",
    ["paper_style_score", "prose_readability", "writing_quality", "论文文风"],
)
def test_objective_rejects_paper_prose_optimization_metrics(metric_name):
    with pytest.raises(OptimizationContractValidationError, match="paper prose"):
        _objective(primary_metrics=[_metric(metric_name)])


def test_objective_rejects_duplicate_metrics_and_missing_conclusion_mapping():
    with pytest.raises(OptimizationContractValidationError, match="unique"):
        _objective(secondary_metrics=[_metric("validation_score")])
    with pytest.raises(OptimizationContractValidationError, match="conclusion_links"):
        _objective(conclusion_links=[])


def test_candidate_idea_round_trip_and_validation():
    idea = _idea()
    encoded = CandidateIdeaCodec.dumps(idea)

    assert CandidateIdeaCodec.loads(encoded) == idea
    assert CandidateIdeaCodec.loads(encoded).digest == idea.digest
    with pytest.raises(OptimizationContractValidationError, match="candidate_path"):
        _idea(candidate_path=Path(".runtime/trial.py"))
    with pytest.raises(OptimizationContractValidationError, match="required_evidence"):
        _idea(required_evidence=[])
    with pytest.raises(OptimizationContractValidationError, match="input_digest"):
        _idea(input_digest="bad")


def test_trial_evaluation_rejects_duplicate_metrics_and_invalid_feasibility():
    metric = MetricObservation("score", 1.0, "metrics.json#/score", "score")
    with pytest.raises(OptimizationContractValidationError, match="unique"):
        _evaluation(metrics=[metric, metric])
    with pytest.raises(OptimizationContractValidationError, match="boolean"):
        _evaluation(feasibility={"schema_valid": "yes"})
    with pytest.raises(OptimizationContractValidationError, match="elapsed_seconds"):
        _evaluation(elapsed_seconds=-1.0)


def test_experiment_trial_round_trip_and_terminal_state_invariants():
    trial = _trial()
    encoded = ExperimentTrialCodec.dumps(trial)

    assert ExperimentTrialCodec.loads(encoded) == trial
    assert ExperimentTrialCodec.loads(encoded).digest == trial.digest
    with pytest.raises(OptimizationContractValidationError, match="terminal trial"):
        _trial(evaluation=None)
    with pytest.raises(OptimizationContractValidationError, match="prepared trial"):
        _trial(
            state=TrialState.PREPARED,
            evaluation=_evaluation(),
            decision=_decision(),
        )
    with pytest.raises(OptimizationContractValidationError, match="promoted paths"):
        _trial(promoted_paths=[])


def test_promotion_decision_disposition_must_match_boolean():
    with pytest.raises(OptimizationContractValidationError, match="disposition"):
        _decision(promote=False, disposition="promoted")
    with pytest.raises(OptimizationContractValidationError, match="reasons"):
        _decision(reasons=[])


def test_conclusion_relation_is_limited_to_support_limit_or_falsify():
    assert {item.value for item in ConclusionRelation} == {
        "support",
        "limit",
        "falsify",
    }
    with pytest.raises((ValueError, OptimizationContractValidationError)):
        ExperimentConclusionLink(
            claim="A claim",
            relation="decorate",
            decision_signal="a signal",
        )
