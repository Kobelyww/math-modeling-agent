from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

from agent_app.runtime.artifact_readiness import (
    ArtifactReadinessEvaluator,
    ToolReadinessRegistry,
)
from agent_app.runtime.autosota import AutoSOTAOptimizer, AutoSOTAOutcomeCode
from agent_app.runtime.bootstrap import bootstrap_runtime
from agent_app.runtime.contracts import GoalEnvelope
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
    TrialEvaluation,
    TrialState,
)
from agent_app.runtime.trial_execution import TrialExecutor


RUN_ID = "run_phase3_integration"
ROOT_A = "root-alpha"
ROOT_B = "root-beta"
CHILD_A = "child-alpha"
CHILD_B = "child-beta"
SYNTHESIS = "joint-synthesis"


def _goal(run_id: str = RUN_ID) -> GoalEnvelope:
    return GoalEnvelope(
        run_id=run_id,
        objective="solve a problem-neutral dependency graph",
        constraints=["use protected evaluators"],
        acceptance_criteria=["all goal results are verified"],
    )


def _graph(run_id: str = RUN_ID) -> GoalGraph:
    def node(goal_id: str, dependencies=()) -> GoalNode:
        return GoalNode(
            goal_id=goal_id,
            title=goal_id,
            objective=f"Solve {goal_id}",
            dependencies=list(dependencies),
            required_data=[],
            acceptance_criteria=[f"Verify {goal_id}"],
            expected_artifacts=[Path(f"results/{goal_id}.txt")],
        )

    return GoalGraph(
        run_id=run_id,
        revision=1,
        source_artifact_id="artifact_problem",
        source_digest="a" * 64,
        nodes=[
            node(ROOT_A),
            node(ROOT_B),
            node(CHILD_A, (ROOT_A,)),
            node(CHILD_B, (ROOT_B,)),
            node(SYNTHESIS, (CHILD_A, CHILD_B)),
        ],
    )


def _services(tmp_path, run_id: str = RUN_ID):
    services = bootstrap_runtime(run_id, tmp_path / run_id, _goal(run_id))
    services.goal_graph_store.save(_graph(run_id))
    return services


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _register_artifact(services, relative_path: str, content: str = "{}"):
    path = _write(services.run_dir / relative_path, content)
    return services.artifact_graph.register_file(
        services.run_id,
        Path(relative_path),
        "integration",
        f"event_{relative_path.replace('/', '_')}",
    )


def test_five_goal_readiness_unlocks_only_exact_dependencies(tmp_path):
    services = _services(tmp_path)
    evaluator = ArtifactReadinessEvaluator(
        registry=ToolReadinessRegistry.default(),
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
    )
    for goal_id in (ROOT_A, ROOT_B, CHILD_A, CHILD_B, SYNTHESIS):
        _register_artifact(services, f"contracts/models/{goal_id}.json")
        _register_artifact(services, f"contracts/experiments/{goal_id}.json")

    initial = {
        goal_id: evaluator.evaluate(
            RUN_ID,
            "run_experiment_trial",
            goal_id=goal_id,
        )
        for goal_id in (ROOT_A, ROOT_B, CHILD_A, CHILD_B, SYNTHESIS)
    }
    assert initial[ROOT_A].eligible is True
    assert initial[ROOT_B].eligible is True
    assert initial[CHILD_A].blocked_dependency_ids == [ROOT_A]
    assert initial[CHILD_B].blocked_dependency_ids == [ROOT_B]
    assert initial[SYNTHESIS].blocked_dependency_ids == [CHILD_A, CHILD_B]

    _register_artifact(services, f"results/{ROOT_A}.txt", "verified root A")
    _register_artifact(services, f"results/{ROOT_B}.txt", "verified root B")
    assert evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id=CHILD_A,
    ).eligible
    assert evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id=CHILD_B,
    ).eligible
    assert evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id=SYNTHESIS,
    ).blocked_dependency_ids == [CHILD_A, CHILD_B]

    _register_artifact(services, f"results/{CHILD_A}.txt", "verified child A")
    assert evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id=SYNTHESIS,
    ).blocked_dependency_ids == [CHILD_B]
    _register_artifact(services, f"results/{CHILD_B}.txt", "verified child B")
    assert evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id=SYNTHESIS,
    ).eligible


def _objective(
    services,
    goal_id: str,
    evaluator_path: Path,
) -> OptimizationObjective:
    return OptimizationObjective(
        objective_id=f"objective-{goal_id}",
        run_id=services.run_id,
        goal_id=goal_id,
        revision=1,
        primary_metrics=[
            MetricRule(
                "score",
                MetricDirection.MAXIMIZE,
                minimum_improvement=0.01,
            )
        ],
        secondary_metrics=[],
        guardrail_metrics=[
            MetricRule(
                "guardrail",
                MetricDirection.MINIMIZE,
                regression_tolerance=0.0,
            )
        ],
        feasibility_checks=["valid"],
        baseline_metrics={"score": 0.70, "guardrail": 0.20},
        baseline_artifact_id=f"baseline-{goal_id}",
        baseline_digest="b" * 64,
        evaluator_path=evaluator_path,
        protected_paths=[evaluator_path],
        protected_digests={evaluator_path.as_posix(): _digest(services.run_dir / evaluator_path)},
        candidate_entrypoint=Path("code/solve.py"),
        workspace_inputs=[],
        promotable_outputs=[
            PromotableOutput(
                source_path=Path("results/output.txt"),
                target_path=Path(f"results/{goal_id}.txt"),
            )
        ],
        metrics_path=Path("metrics.json"),
        max_trials=3,
        stagnation_limit=2,
        wall_time_seconds=30,
        token_budget=1000,
        compute_budget=3,
        conclusion_links=[
            ExperimentConclusionLink(
                claim=f"The method solves {goal_id}",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="score improves and guardrail holds",
            )
        ],
    )


def _idea(services, objective: OptimizationObjective, index: int) -> CandidateIdea:
    candidate_path = Path(f"candidates/{objective.goal_id}-{index}.py")
    _write(services.run_dir / candidate_path, f"print('{objective.goal_id}-{index}')\n")
    return CandidateIdea(
        idea_id=f"idea-{objective.goal_id}-{index}",
        run_id=services.run_id,
        goal_id=objective.goal_id,
        objective_id=objective.objective_id,
        hypothesis=f"Improve {objective.goal_id} with candidate {index}",
        expected_benefit="increase protected score",
        estimated_cost="one trial",
        risk="may regress",
        required_evidence=["protected score"],
        candidate_path=candidate_path,
        input_digest=str(index) * 64,
    )


def _trial(
    services,
    objective: OptimizationObjective,
    idea: CandidateIdea,
    index: int,
) -> ExperimentTrial:
    candidate_path = services.run_dir / idea.candidate_path
    evaluator_digest = objective.protected_digests[
        objective.evaluator_path.as_posix()
    ]
    trial_id = f"trial-{objective.goal_id}-{index}"
    return ExperimentTrial(
        trial_id=trial_id,
        run_id=services.run_id,
        goal_id=objective.goal_id,
        objective_id=objective.objective_id,
        idea_id=idea.idea_id,
        idempotency_key=f"trial:{objective.goal_id}:{index}",
        input_digest="e" * 64,
        state=TrialState.PREPARED,
        candidate_digest=_digest(candidate_path),
        evaluator_digest=evaluator_digest,
        protected_digests=dict(objective.protected_digests),
        workspace_path=Path(f".runtime/trials/{objective.goal_id}/{trial_id}"),
        evaluation=None,
        decision=None,
        reservation_id=f"reservation-{trial_id}",
        promoted_paths=[],
        created_at=f"2026-07-21T00:{index:02d}:00+00:00",
        updated_at=f"2026-07-21T00:{index:02d}:00+00:00",
    )


class WorkspaceEvaluator:
    def __init__(self, barrier: Barrier | None = None):
        self.barrier = barrier
        self.calls = []
        self.lock = Lock()

    def evaluate(self, *, workspace, objective):
        with self.lock:
            self.calls.append(objective.goal_id)
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        _write(workspace / "results" / "output.txt", objective.goal_id)
        return TrialEvaluation(
            success=True,
            metrics=[
                MetricObservation(
                    "score",
                    0.80,
                    "metrics.json#/score",
                    "score",
                ),
                MetricObservation(
                    "guardrail",
                    0.10,
                    "metrics.json#/guardrail",
                    "error",
                ),
            ],
            feasibility={"valid": True},
            output_paths=[Path("results/output.txt")],
            stdout="verified",
            stderr="",
            elapsed_seconds=1.0,
            compute_units=1,
        )


def _registered_case(services, evaluator, goal_id: str, index: int = 1):
    evaluator_path = Path("evaluators/protected.py")
    if not (services.run_dir / evaluator_path).exists():
        _write(services.run_dir / evaluator_path, "# protected evaluator\n")
    objective = services.experiment_ledger.register_objective(
        _objective(services, goal_id, evaluator_path)
    )
    idea = services.experiment_ledger.register_idea(
        _idea(services, objective, index)
    )
    trial = _trial(services, objective, idea, index)
    optimizer = AutoSOTAOptimizer(
        services.experiment_ledger,
        services.budget_ledger,
        TrialExecutor(services.run_dir, evaluator),
    )
    return optimizer, objective, idea, trial


def test_two_independent_trials_run_concurrently_without_workspace_or_budget_collision(
    tmp_path,
):
    services = _services(tmp_path)
    evaluator = WorkspaceEvaluator(Barrier(2))
    case_a = _registered_case(services, evaluator, ROOT_A)
    case_b = _registered_case(services, evaluator, ROOT_B)

    def run(case):
        optimizer, objective, idea, trial = case
        return optimizer.run_selected(objective, idea.idea_id, trial)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(run, (case_a, case_b)))

    assert {outcome.code for outcome in outcomes} == {AutoSOTAOutcomeCode.PROMOTED}
    assert {trial.trial_id for trial in services.experiment_ledger.list_trials(RUN_ID, ROOT_A)} == {
        case_a[3].trial_id
    }
    assert {trial.trial_id for trial in services.experiment_ledger.list_trials(RUN_ID, ROOT_B)} == {
        case_b[3].trial_id
    }
    workspace_a = services.run_dir / case_a[3].workspace_path
    workspace_b = services.run_dir / case_b[3].workspace_path
    assert workspace_a != workspace_b
    assert (workspace_a / "results" / "output.txt").read_text() == ROOT_A
    assert (workspace_b / "results" / "output.txt").read_text() == ROOT_B
    for optimizer, objective, _, _ in (case_a, case_b):
        snapshot = services.budget_ledger.snapshot(
            RUN_ID,
            optimizer.budget_account(objective),
        )
        assert (snapshot.reserved, snapshot.consumed) == (0, 1)


class FailIfExecuted:
    def __init__(self):
        self.calls = 0

    def execute(self, objective, idea, trial):  # pragma: no cover - must not execute
        self.calls += 1
        raise AssertionError("replay executed evaluator")


def test_restart_replays_committed_promotion_without_evaluator_execution(tmp_path):
    services = _services(tmp_path)
    evaluator = WorkspaceEvaluator()
    optimizer, objective, idea, trial = _registered_case(
        services,
        evaluator,
        ROOT_A,
    )
    first = optimizer.run_selected(objective, idea.idea_id, trial)
    assert first.code == AutoSOTAOutcomeCode.PROMOTED

    reopened = bootstrap_runtime(RUN_ID, services.run_dir, _goal())
    fail_executor = FailIfExecuted()
    replay_optimizer = AutoSOTAOptimizer(
        reopened.experiment_ledger,
        reopened.budget_ledger,
        fail_executor,
    )
    replay = replay_optimizer.run_selected(objective, idea.idea_id, trial)

    assert replay.code == AutoSOTAOutcomeCode.PROMOTED
    assert replay.replayed is True
    assert fail_executor.calls == 0
    assert replay.best == first.best
    assert reopened.experiment_ledger.current_best(RUN_ID, ROOT_A).trial_id == trial.trial_id


def test_changed_protected_evaluator_rejects_later_trial_without_moving_best(tmp_path):
    services = _services(tmp_path)
    evaluator = WorkspaceEvaluator()
    optimizer, objective, first_idea, first_trial = _registered_case(
        services,
        evaluator,
        ROOT_A,
    )
    first = optimizer.run_selected(objective, first_idea.idea_id, first_trial)
    assert first.code == AutoSOTAOutcomeCode.PROMOTED
    original_best = services.experiment_ledger.current_best(RUN_ID, ROOT_A)

    second_idea = services.experiment_ledger.register_idea(
        _idea(services, objective, 2)
    )
    second_trial = _trial(services, objective, second_idea, 2)
    evaluator_file = services.run_dir / objective.evaluator_path
    evaluator_file.write_text("# tampered evaluator\n", encoding="utf-8")

    second = optimizer.run_selected(
        objective,
        second_idea.idea_id,
        second_trial,
    )

    assert second.code == AutoSOTAOutcomeCode.REJECTED
    assert second.trial.state == TrialState.TAMPERED
    assert evaluator.calls == [ROOT_A]
    assert services.experiment_ledger.current_best(RUN_ID, ROOT_A) == original_best
    assert services.budget_ledger.snapshot(
        RUN_ID,
        optimizer.budget_account(objective),
    ).consumed == 2
