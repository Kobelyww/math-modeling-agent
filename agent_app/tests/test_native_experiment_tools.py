from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_app.deepagent.native_experiment_tools import (
    NATIVE_EXPERIMENT_TOOL_NAMES,
    build_native_experiment_tools,
)
from agent_app.deepagent.native_middleware import DOMAIN_TOOL_NAMES
from agent_app.runtime.autosota import AutoSOTAOutcome, AutoSOTAOutcomeCode
from agent_app.runtime.contracts import BudgetSnapshot, GoalEnvelope, NewRunEvent
from agent_app.runtime.goal_graph import GoalGraph, GoalNode
from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    ConclusionRelation,
    ExperimentConclusionLink,
    ExperimentTrial,
    MetricDirection,
    MetricObservation,
    MetricRule,
    OptimizationObjective,
    PromotableOutput,
    PromotionDecision,
    TrialEvaluation,
    TrialState,
)
from agent_app.runtime.bootstrap import bootstrap_runtime


RUN_ID = "run_native_experiment_tools"
GOAL_ID = "forecast-demand"


def _graph() -> GoalGraph:
    return GoalGraph(
        run_id=RUN_ID,
        revision=1,
        source_artifact_id="artifact_problem",
        source_digest="1" * 64,
        nodes=[
            GoalNode(
                goal_id=GOAL_ID,
                title="Forecast demand",
                objective="Forecast held-out demand",
                dependencies=[],
                required_data=[Path("inputs/history.csv")],
                acceptance_criteria=["Report held-out error"],
                expected_artifacts=[Path("results/forecast.csv")],
            )
        ],
    )


def _objective() -> OptimizationObjective:
    return OptimizationObjective(
        objective_id="objective_forecast_v1",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        revision=1,
        primary_metrics=[
            MetricRule(
                "validation_score",
                MetricDirection.MAXIMIZE,
                minimum_improvement=0.01,
            )
        ],
        secondary_metrics=[],
        guardrail_metrics=[
            MetricRule(
                "worst_group_error",
                MetricDirection.MINIMIZE,
                regression_tolerance=0.02,
            )
        ],
        feasibility_checks=["constraints_satisfied"],
        baseline_metrics={"validation_score": 0.70, "worst_group_error": 0.20},
        baseline_artifact_id="artifact_baseline",
        baseline_digest="a" * 64,
        evaluator_path=Path("evaluators/forecast.py"),
        protected_paths=[Path("evaluators/forecast.py")],
        protected_digests={"evaluators/forecast.py": "b" * 64},
        candidate_entrypoint=Path("code/solve.py"),
        workspace_inputs=[Path("inputs/train.csv")],
        promotable_outputs=[
            PromotableOutput(
                source_path=Path("results/predictions.csv"),
                target_path=Path("results/forecast.csv"),
            )
        ],
        metrics_path=Path("metrics.json"),
        max_trials=3,
        stagnation_limit=2,
        wall_time_seconds=60,
        token_budget=10000,
        compute_budget=3,
        conclusion_links=[
            ExperimentConclusionLink(
                claim="The model improves held-out forecast accuracy",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="validation improves without guardrail regression",
            )
        ],
    )


def _idea(objective: OptimizationObjective) -> CandidateIdea:
    return CandidateIdea(
        idea_id="idea_calendar",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=objective.objective_id,
        hypothesis="Calendar covariates improve held-out forecasts",
        expected_benefit="Increase validation_score",
        estimated_cost="one bounded trial",
        risk="may overfit",
        required_evidence=["held-out metric"],
        candidate_path=Path("candidates/calendar.py"),
        input_digest="d" * 64,
    )


def _trial(objective: OptimizationObjective, idea: CandidateIdea) -> ExperimentTrial:
    return ExperimentTrial(
        trial_id="trial_calendar_001",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=objective.objective_id,
        idea_id=idea.idea_id,
        idempotency_key="trial:calendar:001",
        input_digest="e" * 64,
        state=TrialState.PREPARED,
        candidate_digest="f" * 64,
        evaluator_digest="b" * 64,
        protected_digests={"evaluators/forecast.py": "b" * 64},
        workspace_path=Path(
            ".runtime/trials/forecast-demand/trial_calendar_001"
        ),
        evaluation=None,
        decision=None,
        reservation_id="reservation_trial_calendar_001",
        promoted_paths=[],
        created_at="2026-07-21T00:00:00+00:00",
        updated_at="2026-07-21T00:00:00+00:00",
    )


def _promoted(trial: ExperimentTrial) -> ExperimentTrial:
    evaluation = TrialEvaluation(
        success=True,
        metrics=[
            MetricObservation(
                "validation_score",
                0.74,
                "metrics.json#/validation_score",
                "score",
            ),
            MetricObservation(
                "worst_group_error",
                0.19,
                "metrics.json#/worst_group_error",
                "error",
            ),
        ],
        feasibility={"constraints_satisfied": True},
        output_paths=[Path("results/predictions.csv")],
        stdout="private evaluator output",
        stderr="",
        elapsed_seconds=1.0,
        compute_units=1,
    )
    decision = PromotionDecision(
        promote=True,
        disposition="promoted",
        reasons=["verified improvement"],
        primary_improvements={"validation_score": 0.04},
        guardrail_regressions={"worst_group_error": -0.01},
    )
    return replace(
        trial,
        state=TrialState.PROMOTED,
        evaluation=evaluation,
        decision=decision,
        promoted_paths=[Path("results/forecast.csv")],
        updated_at="2026-07-21T00:01:00+00:00",
    )


def _services(tmp_path):
    services = bootstrap_runtime(
        RUN_ID,
        tmp_path / RUN_ID,
        GoalEnvelope(run_id=RUN_ID, objective="produce a verified paper"),
    )
    services.goal_graph_store.save(_graph())
    return services


class FakeOptimizer:
    def __init__(self):
        self.calls = []

    def run_selected(self, objective, selected_idea_id, trial):
        self.calls.append((objective, selected_idea_id, trial))
        promoted = _promoted(trial)
        return AutoSOTAOutcome(
            code=AutoSOTAOutcomeCode.PROMOTED,
            message="verified trial became the current best",
            run_id=RUN_ID,
            goal_id=GOAL_ID,
            objective_id=objective.objective_id,
            selected_idea_id=selected_idea_id,
            trial=promoted,
            best=None,
            budget=BudgetSnapshot(
                account="autosota:test",
                limit=3,
                reserved=0,
                consumed=1,
                unit="trial",
            ),
            remaining_trials=2,
        )


class FakeGoalExecutionService:
    def __init__(self):
        self.calls = []

    def execute(self, *, task_id, goal_id, input_artifacts):
        self.calls.append((task_id, goal_id, input_artifacts))
        return {
            "success": True,
            "execution_status": "completed",
            "goal_id": goal_id,
            "artifact_paths": [],
        }


def _tools(services, optimizer=None, goal_execution_service=None):
    return {
        tool.name: tool
        for tool in build_native_experiment_tools(
            services,
            optimizer=optimizer,
            goal_execution_service=goal_execution_service,
        )
    }


def test_native_experiment_tools_have_exact_names_and_strict_outer_schemas(tmp_path):
    tools = _tools(_services(tmp_path), FakeOptimizer())

    assert set(tools) == set(NATIVE_EXPERIMENT_TOOL_NAMES)
    assert set(NATIVE_EXPERIMENT_TOOL_NAMES).issubset(DOMAIN_TOOL_NAMES)
    with pytest.raises(ValidationError, match="extra"):
        tools["register_experiment_objective"].invoke(
            {
                "run_id": RUN_ID,
                "goal_id": GOAL_ID,
                "objective": _objective().to_json_dict(),
                "unexpected": True,
            }
        )


def test_execute_goal_solver_description_exposes_numeric_result_contract(tmp_path):
    tool = _tools(_services(tmp_path), FakeOptimizer())["execute_goal_solver"]

    for column in ("decision", "objective", "estimate", "diagnostic"):
        assert f"`{column}`" in tool.description
    assert "finite number" in tool.description
    assert "parameter sources" in tool.description
    assert "paper conclusion" in tool.description
    assert "failure conditions" in tool.description
    assert "claim ID" in tool.description


def test_execute_goal_solver_uses_task_bound_goal_and_inputs(tmp_path):
    services = _services(tmp_path)
    execution = FakeGoalExecutionService()
    tool = _tools(
        services,
        FakeOptimizer(),
        goal_execution_service=execution,
    )["execute_goal_solver"]
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_goal_runner_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="task_envelope_middleware",
            payload={
                "task_id": "task_goal_q1",
                "subagent_type": "experiment_runner",
                "goal_id": GOAL_ID,
                "input_artifacts": [],
                "expected_output_type": "GoalSolutionExecution",
            },
        )
    )

    result = tool.invoke({"task_id": "task_goal_q1"})

    assert result["goal_id"] == GOAL_ID
    assert execution.calls == [("task_goal_q1", GOAL_ID, [])]
    assert set(tool.args_schema.model_fields) == {"task_id"}
    with pytest.raises(ValidationError):
        tool.invoke({"task_id": "task_goal_q1", "goal_id": "other-goal"})


def test_register_objective_tool_enforces_active_run_goal_and_exact_contract(tmp_path):
    services = _services(tmp_path)
    tool = _tools(services, FakeOptimizer())["register_experiment_objective"]
    objective = _objective()

    result = tool.invoke(
        {
            "run_id": RUN_ID,
            "goal_id": GOAL_ID,
            "objective": objective.to_json_dict(),
        }
    )

    assert result == {
        "ok": True,
        "objective_id": objective.objective_id,
        "goal_id": GOAL_ID,
        "revision": 1,
        "digest": objective.digest,
    }
    assert services.experiment_ledger.current_objective(RUN_ID, GOAL_ID) == objective

    with pytest.raises(ValueError, match="active run"):
        tool.invoke(
            {
                "run_id": "other-run",
                "goal_id": GOAL_ID,
                "objective": objective.to_json_dict(),
            }
        )
    with pytest.raises(ValueError, match="goal_id"):
        tool.invoke(
            {
                "run_id": RUN_ID,
                "goal_id": "other-goal",
                "objective": objective.to_json_dict(),
            }
        )
    malformed = objective.to_json_dict() | {"unknown": True}
    with pytest.raises(ValueError, match="unknown fields"):
        tool.invoke(
            {"run_id": RUN_ID, "goal_id": GOAL_ID, "objective": malformed}
        )


def test_register_candidate_tool_persists_only_same_scope_idea(tmp_path):
    services = _services(tmp_path)
    tools = _tools(services, FakeOptimizer())
    objective = _objective()
    tools["register_experiment_objective"].invoke(
        {
            "run_id": RUN_ID,
            "goal_id": GOAL_ID,
            "objective": objective.to_json_dict(),
        }
    )
    idea = _idea(objective)

    result = tools["register_candidate_idea"].invoke(
        {
            "run_id": RUN_ID,
            "goal_id": GOAL_ID,
            "idea": idea.to_json_dict(),
        }
    )

    assert result["ok"] is True
    assert result["idea_id"] == idea.idea_id
    assert result["disposition"] == "proposed"
    assert services.experiment_ledger.get_idea(idea.idea_id) == idea


def test_run_trial_tool_uses_selected_idea_and_hides_private_trial_material(tmp_path):
    services = _services(tmp_path)
    optimizer = FakeOptimizer()
    tools = _tools(services, optimizer)
    objective = _objective()
    idea = _idea(objective)
    tools["register_experiment_objective"].invoke(
        {
            "run_id": RUN_ID,
            "goal_id": GOAL_ID,
            "objective": objective.to_json_dict(),
        }
    )
    tools["register_candidate_idea"].invoke(
        {"run_id": RUN_ID, "goal_id": GOAL_ID, "idea": idea.to_json_dict()}
    )
    trial = _trial(objective, idea)

    result = tools["run_experiment_trial"].invoke(
        {
            "run_id": RUN_ID,
            "goal_id": GOAL_ID,
            "objective_id": objective.objective_id,
            "selected_idea_id": idea.idea_id,
            "trial": trial.to_json_dict(),
        }
    )

    assert optimizer.calls == [(objective, idea.idea_id, trial)]
    assert result["code"] == "promoted"
    assert result["published_paths"] == ["results/forecast.csv"]
    encoded = json.dumps(result, ensure_ascii=False)
    assert ".runtime" not in encoded
    assert "private evaluator output" not in encoded
    assert "candidate" not in result
    assert "evaluator" not in result


def test_run_trial_tool_rejects_cross_scope_objective_or_trial(tmp_path):
    services = _services(tmp_path)
    optimizer = FakeOptimizer()
    tools = _tools(services, optimizer)
    objective = _objective()
    idea = _idea(objective)
    services.experiment_ledger.register_objective(objective)
    services.experiment_ledger.register_idea(idea)
    trial = _trial(objective, idea)

    with pytest.raises(ValueError, match="objective_id"):
        tools["run_experiment_trial"].invoke(
            {
                "run_id": RUN_ID,
                "goal_id": GOAL_ID,
                "objective_id": "missing-objective",
                "selected_idea_id": idea.idea_id,
                "trial": trial.to_json_dict(),
            }
        )
    with pytest.raises(ValueError, match="goal_id"):
        tools["run_experiment_trial"].invoke(
            {
                "run_id": RUN_ID,
                "goal_id": "other-goal",
                "objective_id": objective.objective_id,
                "selected_idea_id": idea.idea_id,
                "trial": trial.to_json_dict(),
            }
        )
    assert optimizer.calls == []
