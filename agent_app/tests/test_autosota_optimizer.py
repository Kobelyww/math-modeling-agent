from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.autosota import (
    AutoSOTAConflict,
    AutoSOTAOptimizer,
    AutoSOTAOutcomeCode,
)
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.experiment_ledger import ExperimentLedger, IdeaDisposition
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore, GoalNode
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
    TrialEvaluation,
    TrialState,
)
from agent_app.runtime.trial_execution import (
    DeterministicPromotionPolicy,
    TrialExecutionError,
    TrialExecutionResult,
)


RUN_ID = "run_autosota_optimizer"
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


def _objective(**overrides) -> OptimizationObjective:
    values = {
        "objective_id": "objective_forecast_v1",
        "run_id": RUN_ID,
        "goal_id": GOAL_ID,
        "revision": 1,
        "primary_metrics": [
            MetricRule(
                "validation_score",
                MetricDirection.MAXIMIZE,
                minimum_improvement=0.01,
            )
        ],
        "secondary_metrics": [
            MetricRule("runtime_seconds", MetricDirection.MINIMIZE)
        ],
        "guardrail_metrics": [
            MetricRule(
                "worst_group_error",
                MetricDirection.MINIMIZE,
                regression_tolerance=0.02,
            )
        ],
        "feasibility_checks": ["constraints_satisfied"],
        "baseline_metrics": {
            "validation_score": 0.70,
            "runtime_seconds": 12.0,
            "worst_group_error": 0.20,
        },
        "baseline_artifact_id": "artifact_baseline",
        "baseline_digest": "a" * 64,
        "evaluator_path": Path("evaluators/forecast.py"),
        "protected_paths": [Path("evaluators/forecast.py")],
        "protected_digests": {"evaluators/forecast.py": "b" * 64},
        "candidate_entrypoint": Path("code/solve.py"),
        "workspace_inputs": [Path("inputs/train.csv")],
        "promotable_outputs": [
            PromotableOutput(
                source_path=Path("results/predictions.csv"),
                target_path=Path("results/forecast.csv"),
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
                claim="The model improves held-out forecast accuracy",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="validation improves without guardrail regression",
            )
        ],
    }
    values.update(overrides)
    return OptimizationObjective(**values)


def _idea(index: int, objective: OptimizationObjective | None = None) -> CandidateIdea:
    objective = objective or _objective()
    return CandidateIdea(
        idea_id=f"idea_{index:02d}",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=objective.objective_id,
        hypothesis=f"Candidate hypothesis {index}",
        expected_benefit="Improve validation_score",
        estimated_cost="one bounded trial",
        risk="may not generalize",
        required_evidence=["held-out metric"],
        candidate_path=Path(f"candidates/idea_{index:02d}.py"),
        input_digest=f"{index % 10}" * 64,
    )


def _trial(index: int, idea: CandidateIdea) -> ExperimentTrial:
    trial_id = f"trial_{index:02d}"
    return ExperimentTrial(
        trial_id=trial_id,
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=idea.objective_id,
        idea_id=idea.idea_id,
        idempotency_key=f"trial:selected:{index:02d}",
        input_digest="e" * 64,
        state=TrialState.PREPARED,
        candidate_digest="f" * 64,
        evaluator_digest="b" * 64,
        protected_digests={"evaluators/forecast.py": "b" * 64},
        workspace_path=Path(f".runtime/trials/{GOAL_ID}/{trial_id}"),
        evaluation=None,
        decision=None,
        reservation_id=f"reservation_{trial_id}",
        promoted_paths=[],
        created_at=f"2026-07-21T00:{index:02d}:00+00:00",
        updated_at=f"2026-07-21T00:{index:02d}:00+00:00",
    )


def _evaluation(
    *,
    score: float = 0.74,
    runtime: float = 11.0,
    guardrail: float = 0.19,
    success: bool = True,
    feasible: bool = True,
) -> TrialEvaluation:
    return TrialEvaluation(
        success=success,
        metrics=[
            MetricObservation(
                "validation_score",
                score,
                "metrics.json#/validation_score",
                "score",
            ),
            MetricObservation(
                "runtime_seconds",
                runtime,
                "metrics.json#/runtime_seconds",
                "seconds",
            ),
            MetricObservation(
                "worst_group_error",
                guardrail,
                "metrics.json#/worst_group_error",
                "error",
            ),
        ],
        feasibility={"constraints_satisfied": feasible},
        output_paths=[Path("results/predictions.csv")],
        stdout="evaluated",
        stderr="",
        elapsed_seconds=1.0,
        compute_units=1,
        error="" if success else "execution failed",
    )


class ScriptedExecutor:
    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []
        self.baselines = []
        self.policy = DeterministicPromotionPolicy()

    def execute(self, objective, idea, trial):
        self.calls.append((objective, idea, trial))
        self.baselines.append(dict(objective.baseline_metrics))
        action = self.actions.pop(0)
        if isinstance(action, Exception):
            raise action
        evaluation = action
        decision = self.policy.decide(objective, evaluation)
        state = (
            TrialState.PROMOTED
            if decision.promote
            else TrialState.FAILED
            if decision.disposition == "failed"
            else TrialState.REJECTED
        )
        finished = replace(
            trial,
            state=state,
            evaluation=evaluation,
            decision=decision,
            promoted_paths=(
                [Path("results/forecast.csv")]
                if state == TrialState.PROMOTED
                else []
            ),
            updated_at="2026-07-21T01:00:00+00:00",
        )
        return TrialExecutionResult(
            trial=finished,
            published_paths=tuple(finished.promoted_paths),
        )


class FailIfCalledExecutor:
    def __init__(self):
        self.calls = 0

    def execute(self, objective, idea, trial):  # pragma: no cover - must not run
        self.calls += 1
        raise AssertionError("committed replay called the evaluator")


def _runtime(tmp_path, objective=None, ideas=(), actions=()):
    objective = objective or _objective()
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    goals = GoalGraphStore(database, events)
    goals.save(_graph())
    ledger = ExperimentLedger(database, events, goals)
    ledger.register_objective(objective)
    registered = tuple(ledger.register_idea(idea) for idea in ideas)
    budgets = BudgetLedger(database)
    executor = ScriptedExecutor(actions)
    optimizer = AutoSOTAOptimizer(ledger, budgets, executor)
    return optimizer, ledger, budgets, executor, objective, registered, database


def test_optimizer_uses_current_best_as_next_baseline_and_never_regresses_best(tmp_path):
    objective = _objective()
    ideas = (_idea(1, objective), _idea(2, objective))
    optimizer, ledger, budgets, executor, _, registered, _ = _runtime(
        tmp_path,
        objective,
        ideas,
        actions=[_evaluation(score=0.74), _evaluation(score=0.72)],
    )

    first = optimizer.run_selected(
        objective,
        registered[0].idea_id,
        _trial(1, registered[0]),
    )
    second = optimizer.run_selected(
        objective,
        registered[1].idea_id,
        _trial(2, registered[1]),
    )

    assert first.code == AutoSOTAOutcomeCode.PROMOTED
    assert second.code == AutoSOTAOutcomeCode.REJECTED
    assert executor.baselines[0]["validation_score"] == 0.70
    assert executor.baselines[1]["validation_score"] == 0.74
    best = ledger.current_best(RUN_ID, GOAL_ID)
    assert best is not None
    assert best.trial_id == "trial_01"
    assert best.metrics["validation_score"] == 0.74
    assert budgets.snapshot(RUN_ID, optimizer.budget_account(objective)).consumed == 2


def test_committed_trial_replay_makes_zero_extra_calls_or_budget_charges(tmp_path):
    objective = _objective()
    idea = _idea(1, objective)
    optimizer, ledger, budgets, executor, _, registered, database = _runtime(
        tmp_path,
        objective,
        (idea,),
        actions=[_evaluation()],
    )
    trial = _trial(1, registered[0])
    first = optimizer.run_selected(objective, idea.idea_id, trial)
    assert first.code == AutoSOTAOutcomeCode.PROMOTED
    assert len(executor.calls) == 1

    reopened_database = RuntimeDatabase(database.path)
    reopened_events = EventLedger(reopened_database)
    reopened_goals = GoalGraphStore(reopened_database, reopened_events)
    reopened_ledger = ExperimentLedger(
        reopened_database,
        reopened_events,
        reopened_goals,
    )
    replay_executor = FailIfCalledExecutor()
    reopened = AutoSOTAOptimizer(
        reopened_ledger,
        BudgetLedger(reopened_database),
        replay_executor,
    )
    replay = reopened.run_selected(objective, idea.idea_id, trial)

    assert replay.code == AutoSOTAOutcomeCode.PROMOTED
    assert replay.replayed is True
    assert replay.trial == ledger.get_trial(trial.trial_id)
    assert replay_executor.calls == 0
    assert budgets.snapshot(RUN_ID, optimizer.budget_account(objective)).consumed == 1


def test_pre_execution_failure_releases_budget_and_becomes_recoverable(tmp_path):
    objective = _objective()
    idea = _idea(1, objective)
    optimizer, ledger, budgets, _, _, registered, _ = _runtime(
        tmp_path,
        objective,
        (idea,),
        actions=[TrialExecutionError("unsafe workspace")],
    )
    trial = _trial(1, registered[0])

    outcome = optimizer.run_selected(objective, idea.idea_id, trial)

    assert outcome.code == AutoSOTAOutcomeCode.NEEDS_RECOVERY
    assert outcome.trial.state == TrialState.NEEDS_RECOVERY
    assert ledger.get_trial(trial.trial_id).state == TrialState.NEEDS_RECOVERY
    reservation = budgets.get(trial.reservation_id)
    assert reservation.state == "released"
    snapshot = budgets.snapshot(RUN_ID, optimizer.budget_account(objective))
    assert snapshot.reserved == 0
    assert snapshot.consumed == 0
    assert optimizer.status(objective).code == AutoSOTAOutcomeCode.NEEDS_RECOVERY


def test_completed_failure_settles_one_unit_and_never_becomes_best(tmp_path):
    objective = _objective()
    idea = _idea(1, objective)
    optimizer, ledger, budgets, _, _, registered, _ = _runtime(
        tmp_path,
        objective,
        (idea,),
        actions=[_evaluation(success=False)],
    )
    trial = _trial(1, registered[0])

    outcome = optimizer.run_selected(objective, idea.idea_id, trial)

    assert outcome.code == AutoSOTAOutcomeCode.REJECTED
    assert outcome.trial.state == TrialState.FAILED
    assert ledger.current_best(RUN_ID, GOAL_ID) is None
    assert budgets.get(trial.reservation_id).state == "settled"
    assert budgets.snapshot(RUN_ID, optimizer.budget_account(objective)).consumed == 1


@pytest.mark.parametrize(
    "evaluation",
    [
        _evaluation(score=0.60),
        _evaluation(score=0.90, feasible=False),
        _evaluation(score=0.95, guardrail=0.30),
        _evaluation(success=False),
    ],
)
def test_regressing_infeasible_guardrail_and_failed_trials_never_become_best(
    tmp_path,
    evaluation,
):
    objective = _objective()
    idea = _idea(1, objective)
    optimizer, ledger, _, _, _, registered, _ = _runtime(
        tmp_path,
        objective,
        (idea,),
        actions=[evaluation],
    )

    outcome = optimizer.run_selected(
        objective,
        idea.idea_id,
        _trial(1, registered[0]),
    )

    assert outcome.code == AutoSOTAOutcomeCode.REJECTED
    assert ledger.current_best(RUN_ID, GOAL_ID) is None


def test_status_reports_continue_and_ideas_depleted_without_selecting_an_idea(tmp_path):
    objective = _objective()
    idea = _idea(1, objective)
    optimizer, ledger, _, executor, _, registered, _ = _runtime(
        tmp_path,
        objective,
        (idea,),
    )

    assert optimizer.status(objective).code == AutoSOTAOutcomeCode.CONTINUE
    assert executor.calls == []
    ledger.set_idea_disposition(registered[0].idea_id, IdeaDisposition.REJECTED)
    assert optimizer.status(objective).code == AutoSOTAOutcomeCode.IDEAS_DEPLETED
    assert executor.calls == []


def test_status_reports_budget_exhaustion_after_maximum_trial_count(tmp_path):
    objective = _objective(max_trials=1)
    idea = _idea(1, objective)
    optimizer, _, _, _, _, registered, _ = _runtime(
        tmp_path,
        objective,
        (idea,),
        actions=[_evaluation(score=0.705)],
    )

    optimizer.run_selected(objective, idea.idea_id, _trial(1, registered[0]))

    assert optimizer.status(objective).code == AutoSOTAOutcomeCode.BUDGET_EXHAUSTED


def test_status_reports_stagnation_after_bounded_consecutive_rejections(tmp_path):
    objective = _objective(stagnation_limit=2)
    ideas = tuple(_idea(index, objective) for index in (1, 2, 3))
    optimizer, _, _, _, _, registered, _ = _runtime(
        tmp_path,
        objective,
        ideas,
        actions=[_evaluation(score=0.705), _evaluation(score=0.705)],
    )

    optimizer.run_selected(objective, ideas[0].idea_id, _trial(1, registered[0]))
    optimizer.run_selected(objective, ideas[1].idea_id, _trial(2, registered[1]))

    assert optimizer.status(objective).code == AutoSOTAOutcomeCode.STAGNATED


def test_optimizer_executes_only_the_explicitly_selected_idea(tmp_path):
    objective = _objective()
    ideas = (_idea(1, objective), _idea(2, objective))
    optimizer, ledger, _, executor, _, registered, _ = _runtime(
        tmp_path,
        objective,
        ideas,
        actions=[_evaluation()],
    )

    outcome = optimizer.run_selected(
        objective,
        ideas[1].idea_id,
        _trial(2, registered[1]),
    )

    assert outcome.code == AutoSOTAOutcomeCode.PROMOTED
    assert executor.calls[0][1].idea_id == ideas[1].idea_id
    assert ledger.idea_disposition(ideas[0].idea_id) == IdeaDisposition.PROPOSED
    with pytest.raises(AutoSOTAConflict, match="selected idea"):
        optimizer.run_selected(
            objective,
            "missing-idea",
            _trial(1, registered[0]),
        )
