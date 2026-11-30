from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.bootstrap import bootstrap_runtime
from agent_app.runtime.contracts import GoalEnvelope
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.experiment_ledger import (
    ExperimentLedger,
    ExperimentLedgerConflict,
    ExperimentRecoveryCounts,
    IdeaDisposition,
    InvalidExperimentTransition,
)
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
    PromotionDecision,
    TrialEvaluation,
    TrialState,
)


RUN_ID = "run_experiment_ledger"
GOAL_ID = "forecast-demand"
DIGEST = "a" * 64


def _graph(revision: int = 1) -> GoalGraph:
    return GoalGraph(
        run_id=RUN_ID,
        revision=revision,
        source_artifact_id=f"artifact_problem_v{revision}",
        source_digest=str(revision) * 64,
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


def _objective(revision: int = 1, **overrides) -> OptimizationObjective:
    values = {
        "objective_id": f"objective_forecast_v{revision}",
        "run_id": RUN_ID,
        "goal_id": GOAL_ID,
        "revision": revision,
        "primary_metrics": [
            MetricRule(
                name="validation_score",
                direction=MetricDirection.MAXIMIZE,
                minimum_improvement=0.01,
                regression_tolerance=0.0,
            )
        ],
        "secondary_metrics": [],
        "guardrail_metrics": [
            MetricRule(
                name="worst_group_error",
                direction=MetricDirection.MINIMIZE,
                minimum_improvement=0.0,
                regression_tolerance=0.02,
            )
        ],
        "feasibility_checks": ["constraints_satisfied"],
        "baseline_metrics": {
            "validation_score": 0.70,
            "worst_group_error": 0.20,
        },
        "baseline_artifact_id": f"artifact_baseline_v{revision}",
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
                claim="The selected model improves held-out forecast accuracy",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="validation_score improves without guardrail regression",
            )
        ],
    }
    values.update(overrides)
    return OptimizationObjective(**values)


def _idea(objective: OptimizationObjective | None = None, **overrides) -> CandidateIdea:
    objective = objective or _objective()
    values = {
        "idea_id": f"idea_calendar_v{objective.revision}",
        "run_id": objective.run_id,
        "goal_id": objective.goal_id,
        "objective_id": objective.objective_id,
        "hypothesis": "Calendar covariates improve held-out forecasts",
        "expected_benefit": "Increase validation_score by at least 0.01",
        "estimated_cost": "one bounded trial",
        "risk": "holiday sparsity may overfit",
        "required_evidence": ["held-out metric", "guardrail metric"],
        "candidate_path": Path("candidates/calendar/solve.py"),
        "input_digest": "d" * 64,
    }
    values.update(overrides)
    return CandidateIdea(**values)


def _evaluation() -> TrialEvaluation:
    return TrialEvaluation(
        success=True,
        metrics=[
            MetricObservation(
                name="validation_score",
                value=0.74,
                source="metrics.json#/validation_score",
                unit="score",
            ),
            MetricObservation(
                name="worst_group_error",
                value=0.19,
                source="metrics.json#/worst_group_error",
                unit="error",
            ),
        ],
        feasibility={"constraints_satisfied": True},
        output_paths=[Path("results/predictions.csv")],
        stdout="evaluation complete",
        stderr="",
        elapsed_seconds=1.2,
        compute_units=1,
    )


def _decision(state: TrialState) -> PromotionDecision:
    disposition = {
        TrialState.PROMOTED: "promoted",
        TrialState.REJECTED: "rejected",
        TrialState.FAILED: "failed",
        TrialState.TAMPERED: "tampered",
        TrialState.NEEDS_RECOVERY: "failed",
    }[state]
    return PromotionDecision(
        promote=state == TrialState.PROMOTED,
        disposition=disposition,
        reasons=[f"trial disposition is {disposition}"],
        primary_improvements={"validation_score": 0.04},
        guardrail_regressions={"worst_group_error": -0.01},
    )


def _prepared_trial(
    objective: OptimizationObjective | None = None,
    idea: CandidateIdea | None = None,
    **overrides,
) -> ExperimentTrial:
    objective = objective or _objective()
    idea = idea or _idea(objective)
    values = {
        "trial_id": f"trial_calendar_v{objective.revision}",
        "run_id": objective.run_id,
        "goal_id": objective.goal_id,
        "objective_id": objective.objective_id,
        "idea_id": idea.idea_id,
        "idempotency_key": f"trial:calendar:v{objective.revision}",
        "input_digest": "e" * 64,
        "state": TrialState.PREPARED,
        "candidate_digest": "f" * 64,
        "evaluator_digest": "b" * 64,
        "protected_digests": {
            "evaluators/forecast.py": "b" * 64,
            "inputs/test.csv": "c" * 64,
        },
        "workspace_path": Path(
            f".runtime/trials/{objective.goal_id}/trial_calendar_v{objective.revision}"
        ),
        "evaluation": None,
        "decision": None,
        "reservation_id": f"reservation_calendar_v{objective.revision}",
        "promoted_paths": [],
        "created_at": "2026-07-21T00:00:00+00:00",
        "updated_at": "2026-07-21T00:00:00+00:00",
    }
    values.update(overrides)
    return ExperimentTrial(**values)


def _finished_trial(
    prepared: ExperimentTrial,
    state: TrialState = TrialState.PROMOTED,
) -> ExperimentTrial:
    return replace(
        prepared,
        state=state,
        evaluation=_evaluation(),
        decision=_decision(state),
        promoted_paths=(
            [Path("results/forecast.csv")]
            if state == TrialState.PROMOTED
            else []
        ),
        updated_at="2026-07-21T00:01:00+00:00",
    )


def _ledger(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    goals = GoalGraphStore(database, events)
    goals.save(_graph())
    return ExperimentLedger(database, events, goals), database, events, goals


def _register_ready_idea(ledger: ExperimentLedger):
    objective = ledger.register_objective(_objective())
    idea = ledger.register_idea(_idea(objective))
    return objective, idea


def test_objective_registration_is_idempotent_and_supersedes_older_revision(tmp_path):
    ledger, database, events, goals = _ledger(tmp_path)
    first = _objective()

    assert ledger.register_objective(first) == first
    assert ledger.register_objective(first) == first
    goals.save(_graph(revision=2))
    second = _objective(revision=2)
    assert ledger.register_objective(second) == second

    assert ledger.get_objective(first.objective_id) == first
    assert ledger.current_objective(RUN_ID, GOAL_ID) == second
    with database.connection() as connection:
        states = connection.execute(
            """
            SELECT objective_id, state FROM optimization_objectives
            WHERE run_id = ? AND goal_id = ? ORDER BY revision
            """,
            (RUN_ID, GOAL_ID),
        ).fetchall()
    assert [(row["objective_id"], row["state"]) for row in states] == [
        (first.objective_id, "superseded"),
        (second.objective_id, "active"),
    ]
    registered = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type == "optimization.objective_registered"
    ]
    assert len(registered) == 2
    assert registered[-1].payload["revision"] == 2


def test_objective_requires_a_matching_goal_graph_revision_and_unique_slot(tmp_path):
    ledger, _, _, _ = _ledger(tmp_path)
    ledger.register_objective(_objective())

    with pytest.raises(ExperimentLedgerConflict, match="goal revision"):
        ledger.register_objective(
            _objective(objective_id="objective_conflict_same_revision")
        )
    with pytest.raises(ExperimentLedgerConflict, match="unknown goal"):
        ledger.register_objective(
            _objective(goal_id="unknown-goal", objective_id="objective_unknown_goal")
        )
    with pytest.raises(ExperimentLedgerConflict, match="goal graph revision 2"):
        ledger.register_objective(_objective(revision=2))


def test_candidate_registration_round_trips_and_enforces_same_run_goal_objective(tmp_path):
    ledger, _, events, _ = _ledger(tmp_path)
    objective = ledger.register_objective(_objective())
    idea = _idea(objective)

    assert ledger.register_idea(idea) == idea
    assert ledger.register_idea(idea) == idea
    assert ledger.get_idea(idea.idea_id) == idea
    assert ledger.list_ideas(RUN_ID, GOAL_ID) == (idea,)
    assert ledger.idea_disposition(idea.idea_id) == IdeaDisposition.PROPOSED

    with pytest.raises(ExperimentLedgerConflict, match="same run and goal"):
        ledger.register_idea(_idea(objective, idea_id="idea_wrong_run", run_id="other"))
    with pytest.raises(ExperimentLedgerConflict, match="same run and goal"):
        ledger.register_idea(
            _idea(objective, idea_id="idea_wrong_goal", goal_id="other-goal")
        )
    with pytest.raises(ExperimentLedgerConflict, match="unknown objective"):
        ledger.register_idea(
            _idea(objective, idea_id="idea_unknown_objective", objective_id="missing")
        )
    assert len(
        [
            event
            for event in events.list_after(RUN_ID)
            if event.event_type == "optimization.idea_registered"
        ]
    ) == 1


def test_idea_disposition_is_idempotent_and_terminal(tmp_path):
    ledger, _, events, _ = _ledger(tmp_path)
    _, idea = _register_ready_idea(ledger)

    assert ledger.set_idea_disposition(idea.idea_id, IdeaDisposition.TESTED) == (
        IdeaDisposition.TESTED
    )
    assert ledger.set_idea_disposition(idea.idea_id, IdeaDisposition.TESTED) == (
        IdeaDisposition.TESTED
    )
    with pytest.raises(InvalidExperimentTransition, match="tested"):
        ledger.set_idea_disposition(idea.idea_id, IdeaDisposition.REJECTED)
    with pytest.raises(ExperimentLedgerConflict, match="unknown idea"):
        ledger.set_idea_disposition("missing", IdeaDisposition.REJECTED)

    changed = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type == "optimization.idea_disposition_changed"
    ]
    assert len(changed) == 1


def test_trial_prepare_replays_exact_idempotency_and_rejects_conflicts(tmp_path):
    ledger, _, events, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)
    prepared = _prepared_trial(objective, idea)

    assert ledger.prepare_trial(prepared) == prepared
    assert ledger.prepare_trial(prepared) == prepared
    with pytest.raises(ExperimentLedgerConflict, match="idempotency"):
        ledger.prepare_trial(replace(prepared, input_digest="9" * 64))
    with pytest.raises(ExperimentLedgerConflict, match="trial_id"):
        ledger.prepare_trial(
            replace(prepared, idempotency_key="trial:calendar:other")
        )

    assert len(
        [
            event
            for event in events.list_after(RUN_ID)
            if event.event_type == "experiment.trial_prepared"
        ]
    ) == 1


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("run_id", "other-run", "same run and goal"),
        ("goal_id", "other-goal", "same run and goal"),
        ("objective_id", "missing-objective", "objective"),
        ("idea_id", "missing-idea", "idea"),
    ],
)
def test_trial_prepare_rejects_cross_scope_references(tmp_path, field, value, match):
    ledger, _, _, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)

    with pytest.raises(ExperimentLedgerConflict, match=match):
        ledger.prepare_trial(
            _prepared_trial(
                objective,
                idea,
                trial_id=f"trial_bad_{field}",
                idempotency_key=f"trial:bad:{field}",
                **{field: value},
            )
        )


def test_trial_transitions_to_promoted_best_and_terminal_record_is_immutable(tmp_path):
    ledger, _, _, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)
    prepared = ledger.prepare_trial(_prepared_trial(objective, idea))

    running = ledger.mark_trial_running(
        prepared.trial_id,
        updated_at="2026-07-21T00:00:30+00:00",
    )
    assert running.state == TrialState.RUNNING
    assert ledger.mark_trial_running(
        prepared.trial_id,
        updated_at="2026-07-21T00:00:30+00:00",
    ) == running

    finished = _finished_trial(prepared)
    assert ledger.finish_trial(finished) == finished
    assert ledger.get_trial(prepared.trial_id) == finished
    assert ledger.list_trials(RUN_ID, GOAL_ID) == (finished,)
    assert ledger.idea_disposition(idea.idea_id) == IdeaDisposition.TESTED

    best = ledger.current_best(RUN_ID, GOAL_ID)
    assert best is not None
    assert best.objective_id == objective.objective_id
    assert best.trial_id == finished.trial_id
    assert best.metrics == {
        "validation_score": 0.74,
        "worst_group_error": 0.19,
    }

    assert ledger.finish_trial(finished) == finished
    assert ledger.prepare_trial(prepared) == finished
    with pytest.raises(InvalidExperimentTransition, match="immutable"):
        ledger.finish_trial(_finished_trial(prepared, TrialState.REJECTED))
    with pytest.raises(InvalidExperimentTransition, match="immutable"):
        ledger.mark_trial_running(
            prepared.trial_id,
            updated_at="2026-07-21T00:02:00+00:00",
        )


def test_rejected_trial_marks_idea_rejected_and_never_becomes_best(tmp_path):
    ledger, _, _, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)
    prepared = ledger.prepare_trial(_prepared_trial(objective, idea))

    rejected = _finished_trial(prepared, TrialState.REJECTED)
    assert ledger.finish_trial(rejected) == rejected
    assert ledger.idea_disposition(idea.idea_id) == IdeaDisposition.REJECTED
    assert ledger.current_best(RUN_ID, GOAL_ID) is None
    with pytest.raises(InvalidExperimentTransition, match="proposed idea"):
        ledger.prepare_trial(
            replace(
                prepared,
                trial_id="trial_second_attempt",
                idempotency_key="trial:second-attempt",
            )
        )


def test_trial_events_are_bounded_decision_records_without_scheduling_text(tmp_path):
    ledger, _, events, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)
    prepared = ledger.prepare_trial(_prepared_trial(objective, idea))
    ledger.finish_trial(_finished_trial(prepared))

    experiment_events = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type.startswith(("optimization.", "experiment."))
    ]
    event_types = {event.event_type for event in experiment_events}
    assert {
        "optimization.objective_registered",
        "optimization.idea_registered",
        "optimization.idea_disposition_changed",
        "experiment.trial_prepared",
        "experiment.trial_finished",
        "experiment.best_updated",
    }.issubset(event_types)
    finished = next(
        event
        for event in experiment_events
        if event.event_type == "experiment.trial_finished"
    )
    assert finished.payload["state"] == "promoted"
    assert finished.payload["decision"]["disposition"] == "promoted"
    for event in experiment_events:
        assert not ({"next_tool", "next_idea", "stage"} & set(event.payload))


def test_ledger_reconstructs_records_best_and_counts_after_restart(tmp_path):
    ledger, database, _, _ = _ledger(tmp_path)
    objective, idea = _register_ready_idea(ledger)
    prepared = ledger.prepare_trial(_prepared_trial(objective, idea))
    finished = ledger.finish_trial(_finished_trial(prepared))

    reopened_database = RuntimeDatabase(database.path)
    reopened_events = EventLedger(reopened_database)
    reopened_goals = GoalGraphStore(reopened_database, reopened_events)
    reopened = ExperimentLedger(reopened_database, reopened_events, reopened_goals)

    assert reopened.current_objective(RUN_ID, GOAL_ID) == objective
    assert reopened.get_idea(idea.idea_id) == idea
    assert reopened.get_trial(finished.trial_id) == finished
    assert reopened.current_best(RUN_ID, GOAL_ID) == ledger.current_best(
        RUN_ID,
        GOAL_ID,
    )
    assert reopened.recovery_counts(RUN_ID) == ExperimentRecoveryCounts(
        objectives=1,
        ideas=1,
        trials=1,
        unfinished_trials=0,
        best_versions=1,
    )


def test_runtime_bootstrap_exposes_ledger_and_recovery_projection_counts(tmp_path):
    run_dir = tmp_path / "run"
    goal = GoalEnvelope(
        run_id=RUN_ID,
        objective="produce a defensible paper",
        constraints=["use verified results"],
        acceptance_criteria=["all blocking checks pass"],
    )
    services = bootstrap_runtime(RUN_ID, run_dir, goal)

    assert services.experiment_ledger.database is services.database
    assert services.recovery_snapshot().experiment_counts == ExperimentRecoveryCounts(
        objectives=0,
        ideas=0,
        trials=0,
        unfinished_trials=0,
        best_versions=0,
    )

    services.goal_graph_store.save(_graph())
    objective = services.experiment_ledger.register_objective(_objective())
    idea = services.experiment_ledger.register_idea(_idea(objective))
    services.experiment_ledger.prepare_trial(_prepared_trial(objective, idea))
    before = services.recovery_snapshot()

    reopened = bootstrap_runtime(RUN_ID, run_dir, goal)
    after = reopened.recovery_snapshot()
    assert after == before
    assert after.experiment_counts == ExperimentRecoveryCounts(
        objectives=1,
        ideas=1,
        trials=1,
        unfinished_trials=1,
        best_versions=0,
    )
