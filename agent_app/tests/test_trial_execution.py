from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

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
    DockerTrialEvaluator,
    TrialExecutionError,
    TrialExecutor,
)
from agent_app.sandbox.docker_sandbox import SandboxConfig, SandboxResult


RUN_ID = "run_trial_execution"
GOAL_ID = "forecast-demand"


def test_public_target_parent_creation_tolerates_concurrent_directory_winner(
    tmp_path,
    monkeypatch,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    executor = TrialExecutor(run_dir, evaluator=object())
    shared_parent = run_dir / "results"
    barrier = Barrier(2)
    original_exists = Path.exists

    def synchronized_exists(path):
        exists = original_exists(path)
        if path == shared_parent and not exists:
            barrier.wait(timeout=5)
        return exists

    monkeypatch.setattr(Path, "exists", synchronized_exists)

    with ThreadPoolExecutor(max_workers=2) as pool:
        targets = list(
            pool.map(
                executor._prepare_public_target,
                (Path("results/a.csv"), Path("results/b.csv")),
            )
        )

    assert targets == [run_dir / "results/a.csv", run_dir / "results/b.csv"]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _case(tmp_path):
    run_dir = tmp_path / "run"
    evaluator_path = _write(
        run_dir / "evaluators" / "forecast.py",
        "from pathlib import Path\nPath('metrics.json').write_text('{}')\n",
    )
    train_path = _write(run_dir / "inputs" / "train.csv", "x,y\n1,2\n")
    test_path = _write(run_dir / "inputs" / "test.csv", "x,y\n3,4\n")
    candidate_path = _write(
        run_dir / "candidates" / "calendar.py",
        "print('candidate')\n",
    )
    objective = OptimizationObjective(
        objective_id="objective_forecast_v1",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        revision=1,
        primary_metrics=[
            MetricRule(
                name="validation_score",
                direction=MetricDirection.MAXIMIZE,
                minimum_improvement=0.01,
                regression_tolerance=0.0,
            )
        ],
        secondary_metrics=[
            MetricRule(
                name="runtime_seconds",
                direction=MetricDirection.MINIMIZE,
                minimum_improvement=0.0,
                regression_tolerance=0.0,
            )
        ],
        guardrail_metrics=[
            MetricRule(
                name="worst_group_error",
                direction=MetricDirection.MINIMIZE,
                minimum_improvement=0.0,
                regression_tolerance=0.02,
            )
        ],
        feasibility_checks=["schema_valid", "constraints_satisfied"],
        baseline_metrics={
            "validation_score": 0.70,
            "runtime_seconds": 12.0,
            "worst_group_error": 0.20,
        },
        baseline_artifact_id="artifact_baseline",
        baseline_digest="a" * 64,
        evaluator_path=Path("evaluators/forecast.py"),
        protected_paths=[
            Path("evaluators/forecast.py"),
            Path("inputs/test.csv"),
        ],
        protected_digests={
            "evaluators/forecast.py": _digest(evaluator_path),
            "inputs/test.csv": _digest(test_path),
        },
        candidate_entrypoint=Path("code/solve.py"),
        workspace_inputs=[Path("inputs/train.csv"), Path("inputs/test.csv")],
        promotable_outputs=[
            PromotableOutput(
                source_path=Path("results/predictions.csv"),
                target_path=Path("results/forecast.csv"),
            )
        ],
        metrics_path=Path("metrics.json"),
        max_trials=5,
        stagnation_limit=3,
        wall_time_seconds=120,
        token_budget=20000,
        compute_budget=5,
        conclusion_links=[
            ExperimentConclusionLink(
                claim="The model improves held-out forecast accuracy",
                relation=ConclusionRelation.SUPPORT,
                decision_signal="validation improves without guardrail regression",
            )
        ],
    )
    idea = CandidateIdea(
        idea_id="idea_calendar",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=objective.objective_id,
        hypothesis="Calendar covariates improve held-out forecasts",
        expected_benefit="Increase validation_score by at least 0.01",
        estimated_cost="one bounded trial",
        risk="holiday sparsity may overfit",
        required_evidence=["held-out metric", "guardrail metric"],
        candidate_path=Path("candidates/calendar.py"),
        input_digest="d" * 64,
    )
    trial = ExperimentTrial(
        trial_id="trial_calendar_001",
        run_id=RUN_ID,
        goal_id=GOAL_ID,
        objective_id=objective.objective_id,
        idea_id=idea.idea_id,
        idempotency_key="trial:calendar:001",
        input_digest="e" * 64,
        state=TrialState.PREPARED,
        candidate_digest=_digest(candidate_path),
        evaluator_digest=_digest(evaluator_path),
        protected_digests=dict(objective.protected_digests),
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
    return SimpleNamespace(
        run_dir=run_dir,
        evaluator_path=evaluator_path,
        train_path=train_path,
        test_path=test_path,
        candidate_path=candidate_path,
        objective=objective,
        idea=idea,
        trial=trial,
    )


def _evaluation(
    *,
    validation_score: float = 0.74,
    runtime_seconds: float = 11.0,
    worst_group_error: float = 0.19,
    success: bool = True,
    feasibility: dict[str, bool] | None = None,
    output_paths: list[Path] | None = None,
    stdout: str = "evaluation complete",
    stderr: str = "",
) -> TrialEvaluation:
    return TrialEvaluation(
        success=success,
        metrics=[
            MetricObservation(
                "validation_score",
                validation_score,
                "metrics.json#/validation_score",
                "score",
            ),
            MetricObservation(
                "runtime_seconds",
                runtime_seconds,
                "metrics.json#/runtime_seconds",
                "seconds",
            ),
            MetricObservation(
                "worst_group_error",
                worst_group_error,
                "metrics.json#/worst_group_error",
                "error",
            ),
        ],
        feasibility=(
            feasibility
            if feasibility is not None
            else {"schema_valid": True, "constraints_satisfied": True}
        ),
        output_paths=(
            output_paths
            if output_paths is not None
            else [Path("results/predictions.csv")]
        ),
        stdout=stdout,
        stderr=stderr,
        elapsed_seconds=1.2,
        compute_units=1,
        error="" if success else "execution failed",
    )


class FakeEvaluator:
    def __init__(self, evaluation=None, callback=None):
        self.evaluation = evaluation or _evaluation()
        self.callback = callback
        self.calls = []

    def evaluate(self, *, workspace, objective):
        self.calls.append((workspace, objective))
        if self.callback is not None:
            self.callback(workspace, objective)
        return self.evaluation


def _write_promotable_output(workspace: Path, content: str = "forecast") -> None:
    _write(workspace / "results" / "predictions.csv", content)


def test_executor_rejects_noncanonical_or_existing_trial_workspace(tmp_path):
    case = _case(tmp_path)
    evaluator = FakeEvaluator()
    executor = TrialExecutor(case.run_dir, evaluator)

    nested = replace(
        case.trial,
        workspace_path=case.trial.workspace_path / "nested",
    )
    with pytest.raises(TrialExecutionError, match="workspace path"):
        executor.execute(case.objective, case.idea, nested)

    workspace = case.run_dir / case.trial.workspace_path
    workspace.mkdir(parents=True)
    with pytest.raises(TrialExecutionError, match="already exists"):
        executor.execute(case.objective, case.idea, case.trial)
    assert evaluator.calls == []


def test_executor_rejects_symlinked_workspace_ancestor(tmp_path):
    case = _case(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    trials_dir = case.run_dir / ".runtime" / "trials"
    trials_dir.mkdir(parents=True)
    (trials_dir / GOAL_ID).symlink_to(outside, target_is_directory=True)
    evaluator = FakeEvaluator()

    with pytest.raises(TrialExecutionError, match="symlink"):
        TrialExecutor(case.run_dir, evaluator).execute(
            case.objective,
            case.idea,
            case.trial,
        )
    assert evaluator.calls == []


@pytest.mark.parametrize("source_name", ["candidate", "input"])
def test_executor_rejects_symlinked_candidate_or_input_source(tmp_path, source_name):
    case = _case(tmp_path)
    outside = _write(tmp_path / "outside.txt", "outside")
    source = case.candidate_path if source_name == "candidate" else case.train_path
    source.unlink()
    source.symlink_to(outside)

    with pytest.raises(TrialExecutionError, match="symlink"):
        TrialExecutor(case.run_dir, FakeEvaluator()).execute(
            case.objective,
            case.idea,
            case.trial,
        )


def test_executor_does_not_publish_before_a_promotion_decision(tmp_path):
    case = _case(tmp_path)
    target = case.run_dir / "results" / "forecast.csv"

    def callback(workspace, _objective):
        assert not target.exists()
        _write_promotable_output(workspace)

    evaluator = FakeEvaluator(
        _evaluation(validation_score=0.705),
        callback,
    )
    result = TrialExecutor(case.run_dir, evaluator).execute(
        case.objective,
        case.idea,
        case.trial,
    )

    assert result.trial.state == TrialState.REJECTED
    assert result.published_paths == ()
    assert not target.exists()


def test_protected_digest_mismatch_before_execution_is_tampered(tmp_path):
    case = _case(tmp_path)
    case.evaluator_path.write_text("changed", encoding="utf-8")
    evaluator = FakeEvaluator()

    result = TrialExecutor(case.run_dir, evaluator).execute(
        case.objective,
        case.idea,
        case.trial,
    )

    assert result.trial.state == TrialState.TAMPERED
    assert result.trial.decision.disposition == "tampered"
    assert evaluator.calls == []
    assert not (case.run_dir / "results" / "forecast.csv").exists()


def test_protected_digest_mismatch_after_execution_is_tampered(tmp_path):
    case = _case(tmp_path)

    def callback(workspace, _objective):
        _write_promotable_output(workspace)
        case.test_path.write_text("tampered", encoding="utf-8")

    result = TrialExecutor(
        case.run_dir,
        FakeEvaluator(callback=callback),
    ).execute(case.objective, case.idea, case.trial)

    assert result.trial.state == TrialState.TAMPERED
    assert result.published_paths == ()
    assert not (case.run_dir / "results" / "forecast.csv").exists()


@pytest.mark.parametrize(
    "evaluation,reason",
    [
        (_evaluation(success=False), "execution"),
        (
            replace(
                _evaluation(),
                metrics=[
                    MetricObservation(
                        "validation_score",
                        0.74,
                        "metrics.json#/validation_score",
                        "score",
                    )
                ],
            ),
            "missing",
        ),
        (
            _evaluation(feasibility={"schema_valid": True, "constraints_satisfied": False}),
            "feasibility",
        ),
        (_evaluation(validation_score=0.65), "regressed"),
        (_evaluation(validation_score=0.705), "minimum improvement"),
        (_evaluation(validation_score=0.90, worst_group_error=0.23), "guardrail"),
    ],
)
def test_promotion_policy_rejects_failures_regressions_and_guardrails(
    tmp_path,
    evaluation,
    reason,
):
    objective = _case(tmp_path).objective

    decision = DeterministicPromotionPolicy().decide(objective, evaluation)

    assert decision.promote is False
    assert reason in " ".join(decision.reasons).lower()


def test_promotion_policy_rejects_nonfinite_metrics_even_if_contract_is_bypassed(tmp_path):
    objective = _case(tmp_path).objective
    evaluation = _evaluation()
    object.__setattr__(evaluation.metrics[0], "value", float("nan"))

    decision = DeterministicPromotionPolicy().decide(objective, evaluation)

    assert decision.promote is False
    assert "finite" in " ".join(decision.reasons).lower()


def test_secondary_metric_gain_cannot_override_guardrail_rejection(tmp_path):
    objective = _case(tmp_path).objective
    evaluation = _evaluation(
        validation_score=0.95,
        runtime_seconds=1.0,
        worst_group_error=0.30,
    )

    decision = DeterministicPromotionPolicy().decide(objective, evaluation)

    assert decision.promote is False
    assert decision.primary_improvements["validation_score"] == pytest.approx(0.25)
    assert decision.guardrail_regressions["worst_group_error"] == pytest.approx(0.10)


def test_verified_outputs_are_atomically_promoted_and_unconfigured_files_stay_private(
    tmp_path,
):
    case = _case(tmp_path)
    target = _write(case.run_dir / "results" / "forecast.csv", "old")

    def callback(workspace, _objective):
        assert target.read_text(encoding="utf-8") == "old"
        _write_promotable_output(workspace, "new")
        _write(workspace / "results" / "unconfigured.txt", "private")

    result = TrialExecutor(
        case.run_dir,
        FakeEvaluator(callback=callback),
        clock=lambda: "2026-07-21T00:01:00+00:00",
    ).execute(case.objective, case.idea, case.trial)

    assert result.trial.state == TrialState.PROMOTED
    assert result.trial.promoted_paths == [Path("results/forecast.csv")]
    assert result.published_paths == (Path("results/forecast.csv"),)
    assert target.read_text(encoding="utf-8") == "new"
    assert not (case.run_dir / "results" / "unconfigured.txt").exists()


def test_atomic_promotion_restores_existing_target_when_replacement_fails(
    tmp_path,
    monkeypatch,
):
    case = _case(tmp_path)
    target = _write(case.run_dir / "results" / "forecast.csv", "old")

    def callback(workspace, _objective):
        _write_promotable_output(workspace, "new")

    real_replace = os.replace

    def fail_candidate_replace(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path.name.startswith(".autosota-trial_calendar_001-")
            and destination_path == target
        ):
            raise OSError("injected replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr(
        "agent_app.runtime.trial_execution.os.replace",
        fail_candidate_replace,
    )
    result = TrialExecutor(
        case.run_dir,
        FakeEvaluator(callback=callback),
    ).execute(case.objective, case.idea, case.trial)

    assert result.trial.state == TrialState.REJECTED
    assert target.read_text(encoding="utf-8") == "old"
    assert not list(target.parent.glob(".autosota-*"))


def test_missing_or_symlinked_output_is_rejected_without_publication(tmp_path):
    missing_case = _case(tmp_path / "missing")
    missing = TrialExecutor(
        missing_case.run_dir,
        FakeEvaluator(),
    ).execute(missing_case.objective, missing_case.idea, missing_case.trial)
    assert missing.trial.state == TrialState.REJECTED
    assert "missing" in " ".join(missing.trial.decision.reasons).lower()

    symlink_case = _case(tmp_path / "symlink")
    outside = _write(tmp_path / "outside-output.csv", "outside")

    def symlink_output(workspace, _objective):
        path = workspace / "results" / "predictions.csv"
        path.parent.mkdir(parents=True)
        path.symlink_to(outside)

    symlinked = TrialExecutor(
        symlink_case.run_dir,
        FakeEvaluator(callback=symlink_output),
    ).execute(symlink_case.objective, symlink_case.idea, symlink_case.trial)
    assert symlinked.trial.state == TrialState.REJECTED
    assert "symlink" in " ".join(symlinked.trial.decision.reasons).lower()
    assert not (symlink_case.run_dir / "results" / "forecast.csv").exists()


def test_symlinked_public_target_parent_is_rejected(tmp_path):
    case = _case(tmp_path)
    outside = tmp_path / "public-outside"
    outside.mkdir()
    (case.run_dir / "results").symlink_to(outside, target_is_directory=True)

    def callback(workspace, _objective):
        _write_promotable_output(workspace)

    result = TrialExecutor(
        case.run_dir,
        FakeEvaluator(callback=callback),
    ).execute(case.objective, case.idea, case.trial)

    assert result.trial.state == TrialState.REJECTED
    assert "symlink" in " ".join(result.trial.decision.reasons).lower()
    assert not (outside / "forecast.csv").exists()


def test_trial_output_captures_are_bounded(tmp_path):
    case = _case(tmp_path)

    def callback(workspace, _objective):
        _write_promotable_output(workspace)

    result = TrialExecutor(
        case.run_dir,
        FakeEvaluator(
            _evaluation(stdout="x" * 10000, stderr="y" * 10000),
            callback,
        ),
    ).execute(case.objective, case.idea, case.trial)

    assert len(result.trial.evaluation.stdout) == 4000
    assert len(result.trial.evaluation.stderr) == 2000


class FakeDockerSandbox:
    def __init__(self, *, available=True, network="none"):
        self.available = available
        self.config = SandboxConfig(network=network)
        self.calls = []

    def run(self, code, timeout, cwd):
        self.calls.append((code, timeout, cwd))
        _write(
            Path(cwd) / "metrics.json",
            """{
                "metrics": {
                    "validation_score": {"value": 0.74, "unit": "score"},
                    "runtime_seconds": {"value": 11.0, "unit": "seconds"},
                    "worst_group_error": {"value": 0.19, "unit": "error"}
                },
                "feasibility": {
                    "schema_valid": true,
                    "constraints_satisfied": true
                },
                "output_paths": ["results/predictions.csv"]
            }""",
        )
        return SandboxResult(True, "ok", "", 0)


def test_docker_evaluator_uses_network_none_and_parses_protected_metrics(tmp_path):
    case = _case(tmp_path)
    workspace = case.run_dir / ".runtime" / "manual-workspace"
    workspace.mkdir(parents=True)
    sandbox = FakeDockerSandbox()
    evaluator = DockerTrialEvaluator(case.run_dir, sandbox=sandbox)

    evaluation = evaluator.evaluate(workspace=workspace, objective=case.objective)

    assert evaluation.success is True
    assert {metric.name: metric.value for metric in evaluation.metrics} == {
        "validation_score": 0.74,
        "runtime_seconds": 11.0,
        "worst_group_error": 0.19,
    }
    assert sandbox.calls[0][1] == case.objective.wall_time_seconds
    assert sandbox.calls[0][2] == workspace
    assert "Path('metrics.json')" in sandbox.calls[0][0]


def test_docker_evaluator_has_no_host_fallback_and_rejects_networked_sandbox(tmp_path):
    case = _case(tmp_path)
    workspace = case.run_dir / ".runtime" / "manual-workspace"
    workspace.mkdir(parents=True)

    unavailable = DockerTrialEvaluator(
        case.run_dir,
        sandbox=FakeDockerSandbox(available=False),
    ).evaluate(workspace=workspace, objective=case.objective)
    assert unavailable.success is False
    assert "unavailable" in unavailable.error.lower()

    with pytest.raises(ValueError, match="network=none"):
        DockerTrialEvaluator(
            case.run_dir,
            sandbox=FakeDockerSandbox(network="bridge"),
        )
