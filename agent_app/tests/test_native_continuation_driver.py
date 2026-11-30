from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent_app.deepagent.native_completion import (
    NativeCompletionCheckSet,
    NativeContinuationDriver,
)
from agent_app.deepagent.native_contracts import CoordinatorResult
from agent_app.deepagent.native_persistence import NativePersistence
from agent_app.deepagent.native_task_leases import TaskLeaseService, TaskLeaseState
from agent_app.domain.models import QualityReport, RunSpec
from agent_app.runtime import (
    ArtifactState,
    GoalEnvelope,
    NewRunEvent,
    RuntimeStatus,
    bootstrap_runtime,
)
from agent_app.runtime.final_verification import FinalVerificationError
from agent_app.runtime.goal_graph import GoalGraph, GoalNode
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceFinding,
    AcceptanceSource,
    ResearchPhase,
)
from agent_app.runtime.research_acceptance import MAX_REJECTED_ATTEMPTS_PER_SCOPE
from agent_app.services.run_store import RunStore


CORE_CONTENT = {
    "modeling_report.md": "# Modeling\n",
    "solve.py": "print('solved')\n",
    "paper.md": "# Paper\n",
    "paper.tex": "\\documentclass{article}\n",
    "review_report.md": "# Review\n\nPassed.\n",
    "results/q1.json": '{"objective": 1.0}\n',
}
FINAL_VERIFICATION = SimpleNamespace(
    verification_id="final_verification_test",
    digest="a" * 64,
    panel_digest="b" * 64,
    artifact_versions={"artifact_release": 1},
)


class FakeFinalVerificationService:
    def __init__(self, services) -> None:
        self.services = services

    def require_current_passing(self, run_id):
        projection = self.services.artifact_graph.current(
            run_id,
            Path("review/final_verification.json"),
        )
        if projection is None or projection.state is ArtifactState.STALE:
            raise FinalVerificationError("final verification is not current")
        return FINAL_VERIFICATION


def _environment(tmp_path, *, with_research_acceptance: bool = True):
    run_store = RunStore(tmp_path / "runs")
    state = run_store.create_run(RunSpec(question="solve an arbitrary problem"))
    run_dir = run_store.run_dir(state.run_id)
    services = bootstrap_runtime(
        state.run_id,
        run_dir,
        GoalEnvelope(
            run_id=state.run_id,
            objective="produce a verified competition paper",
            acceptance_criteria=["current submission package"],
        ),
    )
    if with_research_acceptance:
        _seed_research_acceptance(services)
    return run_store, state.run_id, services


def _tool_event(services, tool_name: str) -> str:
    event_id = f"event_{tool_name}_{services.event_ledger.latest_sequence(services.run_id) + 1}"
    services.event_ledger.append(
        NewRunEvent(
            event_id=event_id,
            run_id=services.run_id,
            event_type="tool.completed",
            actor_id="test_tool",
            payload={"tool": tool_name},
        )
    )
    return event_id


def _register(
    services,
    relative_path: str,
    content: str,
    *,
    producer_event_id: str | None = None,
):
    path = services.run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    producer = producer_event_id or _tool_event(services, "test_write")
    return services.artifact_graph.register_file(
        services.run_id,
        Path(relative_path),
        path.suffix.lstrip(".") or "file",
        producer,
    )


def _acceptance_ref(artifact) -> AcceptanceArtifactRef:
    return AcceptanceArtifactRef(
        artifact_id=artifact.artifact_id,
        logical_path=artifact.logical_path,
        version=artifact.version,
        digest=artifact.digest,
    )


def _accept_phase(
    services,
    *,
    phase: ResearchPhase,
    inputs,
    outputs,
    scope_id: str = "",
    suffix: str,
):
    attempt = services.research_acceptance_ledger.start_attempt(
        run_id=services.run_id,
        phase=phase,
        scope_id=scope_id,
        input_artifacts=[_acceptance_ref(item) for item in inputs],
        direction_fingerprint="a" * 64,
        started_by_event_id=f"event_seed_started_{suffix}",
    )
    done = services.research_acceptance_ledger.mark_done(
        attempt.attempt_id,
        output_artifacts=[_acceptance_ref(item) for item in outputs],
        completed_by_event_id=f"event_seed_done_{suffix}",
    )
    return services.research_acceptance_ledger.accept(
        done.attempt_id,
        source=AcceptanceSource.DETERMINISTIC,
        verifier_id=f"deterministic:{phase.value}",
        verifier_version=f"{phase.value}.v1",
        policy_digest="b" * 64,
        packet_digest="c" * 64,
        findings=[],
    )


def _seed_research_acceptance(services) -> None:
    problem = _register(
        services,
        "contracts/problem_contract.json",
        '{"subproblems":[{"id":"q1"}]}\n',
    )
    services.goal_graph_store.save(
        GoalGraph(
            run_id=services.run_id,
            revision=1,
            source_artifact_id=problem.artifact_id,
            source_digest=problem.digest,
            nodes=[
                GoalNode(
                    goal_id="q1",
                    title="Q1",
                    objective="Solve q1",
                    dependencies=[],
                    required_data=[],
                    acceptance_criteria=["produce a verified q1 result"],
                    expected_artifacts=[Path("results/q1.json")],
                )
            ],
        )
    )
    plan = _register(services, "contracts/model_plan.json", "{}\n")
    solution = _register(services, "research/q1_solution.json", "{}\n")
    _accept_phase(
        services,
        phase=ResearchPhase.PROBLEM_ANALYSIS,
        inputs=[],
        outputs=[problem],
        suffix="analysis",
    )
    _accept_phase(
        services,
        phase=ResearchPhase.MODEL_PLANNING,
        inputs=[problem],
        outputs=[plan],
        suffix="planning",
    )
    _accept_phase(
        services,
        phase=ResearchPhase.GOAL_SOLUTION,
        scope_id="q1",
        inputs=[problem, plan],
        outputs=[solution],
        suffix="goal_q1",
    )


def _register_core(services, *, include_modeling_report: bool = True):
    artifacts = {}
    for relative_path, content in CORE_CONTENT.items():
        if relative_path == "modeling_report.md" and not include_modeling_report:
            continue
        artifacts[relative_path] = _register(services, relative_path, content)
    artifacts["review/final_verification.json"] = _register(
        services,
        "review/final_verification.json",
        json.dumps(
            {
                "verification_id": FINAL_VERIFICATION.verification_id,
                "digest": FINAL_VERIFICATION.digest,
                "package_allowed": True,
            }
        ),
    )
    return artifacts


def _register_package(services):
    package_event = _tool_event(services, "package_submission")
    manifest_paths = list(CORE_CONTENT)
    audit = {
        "run_id": services.run_id,
        "submission_artifact_paths": manifest_paths,
        "final_verification_id": FINAL_VERIFICATION.verification_id,
        "final_verification_digest": FINAL_VERIFICATION.digest,
        "panel_digest": FINAL_VERIFICATION.panel_digest,
        "artifact_versions": FINAL_VERIFICATION.artifact_versions,
    }
    final = _register(
        services,
        "final_synthesis.md",
        "# Final Synthesis\n",
        producer_event_id=package_event,
    )
    package = _register(
        services,
        "package_audit.json",
        json.dumps(audit),
        producer_event_id=package_event,
    )
    return package_event, final, package


def _conditions(check_set: NativeCompletionCheckSet):
    return {
        condition.code: condition
        for condition in (
            check.evaluate(check_set.runtime_services.run_id)
            for check in check_set.checks()
        )
    }


def _check_set(services, run_store):
    return NativeCompletionCheckSet(
        services,
        run_store,
        final_verification_service=FakeFinalVerificationService(services),
    )


def test_completion_checks_require_goal_core_results_reviews_and_package(tmp_path):
    run_store, _, services = _environment(tmp_path)
    checks = _check_set(services, run_store)

    initial = _conditions(checks)
    assert initial["durable_goal_present"].passed is True
    assert initial["core_artifact_versions_current"].passed is False
    assert initial["stale_artifacts"].passed is True
    assert initial["blocking_quality_reports_resolved"].passed is True
    assert initial["final_verification_current"].passed is False
    assert initial["submission_package_current"].passed is False

    _register_core(services)
    before_package = _conditions(checks)
    assert before_package["core_artifact_versions_current"].passed is True
    assert before_package["final_verification_current"].passed is True
    assert before_package["submission_package_current"].passed is False

    _register_package(services)
    completed = _conditions(checks)
    assert all(condition.passed for condition in completed.values())


def test_completion_rejects_done_only_research_without_acceptance(tmp_path):
    run_store, run_id, services = _environment(
        tmp_path,
        with_research_acceptance=False,
    )
    problem = _register(
        services,
        "contracts/problem_contract.json",
        '{"subproblems":[{"id":"q1"}]}\n',
    )
    services.goal_graph_store.save(
        GoalGraph(
            run_id=run_id,
            revision=1,
            source_artifact_id=problem.artifact_id,
            source_digest=problem.digest,
            nodes=[
                GoalNode(
                    goal_id="q1",
                    title="Q1",
                    objective="Solve q1",
                    dependencies=[],
                    required_data=[],
                    acceptance_criteria=["produce a verified q1 result"],
                    expected_artifacts=[Path("results/q1.json")],
                )
            ],
        )
    )
    analysis_attempt = services.research_acceptance_ledger.start_attempt(
        run_id=run_id,
        phase=ResearchPhase.PROBLEM_ANALYSIS,
        scope_id="",
        input_artifacts=[],
        direction_fingerprint="a" * 64,
        started_by_event_id="event_analysis_started",
    )
    analysis_done = services.research_acceptance_ledger.mark_done(
        analysis_attempt.attempt_id,
        output_artifacts=[_acceptance_ref(problem)],
        completed_by_event_id="event_analysis_done",
    )
    services.research_acceptance_ledger.accept(
        analysis_done.attempt_id,
        source=AcceptanceSource.DETERMINISTIC,
        verifier_id="deterministic:problem_analysis",
        verifier_version="problem_analysis.v1",
        policy_digest="b" * 64,
        packet_digest="c" * 64,
        findings=[],
    )
    plan = _register(services, "contracts/model_plan.json", "{}\n")
    planning_attempt = services.research_acceptance_ledger.start_attempt(
        run_id=run_id,
        phase=ResearchPhase.MODEL_PLANNING,
        scope_id="",
        input_artifacts=[_acceptance_ref(problem)],
        direction_fingerprint="d" * 64,
        started_by_event_id="event_planning_started",
    )
    planning_done = services.research_acceptance_ledger.mark_done(
        planning_attempt.attempt_id,
        output_artifacts=[_acceptance_ref(plan)],
        completed_by_event_id="event_planning_done",
    )

    condition = _conditions(_check_set(services, run_store))[
        "research_acceptance_current"
    ]

    assert condition.passed is False
    assert planning_done.attempt_id in condition.message
    assert "model_planning" in condition.message
    assert "done" in condition.message


def test_completion_projects_rejected_attempt_budget_as_partial_budget_resolution(tmp_path):
    run_store, run_id, services = _environment(tmp_path)
    problem = services.artifact_graph.current(
        run_id,
        Path("contracts/problem_contract.json"),
    )
    assert problem is not None
    rejection_artifact = _register(
        services,
        "reports/q1_budget_rejection.json",
        '{"required_fixes":["repair validation"]}\n',
    )
    latest_verdict = None
    for number in range(1, MAX_REJECTED_ATTEMPTS_PER_SCOPE + 1):
        attempt = services.research_acceptance_ledger.start_attempt(
            run_id=run_id,
            phase=ResearchPhase.GOAL_SOLUTION,
            scope_id="q1",
            input_artifacts=[_acceptance_ref(problem)],
            direction_fingerprint="d" * 64,
            started_by_event_id=f"event_budget_started_{number}",
        )
        done = services.research_acceptance_ledger.mark_done(
            attempt.attempt_id,
            output_artifacts=[_acceptance_ref(rejection_artifact)],
            completed_by_event_id=f"event_budget_done_{number}",
        )
        latest_verdict = services.research_acceptance_ledger.reject(
            done.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id="deterministic:goal_solution",
            verifier_version="goal_solution.v1",
            policy_digest="b" * 64,
            packet_digest="c" * 64,
            findings=[
                AcceptanceFinding(
                    code="validation_failed",
                    message="Goal validation failed.",
                    artifact_ids=[rejection_artifact.artifact_id],
                )
            ],
            required_changes=["Repair validation."],
            rejection_fingerprint=f"{number:064x}",
        )
    assert latest_verdict is not None

    condition = _conditions(_check_set(services, run_store))[
        "research_acceptance_current"
    ]

    assert condition.passed is False
    assert condition.resolution == "budget"
    assert "attempt_budget_exhausted" in condition.message
    assert latest_verdict.verdict_id in condition.message


def test_completion_checks_reject_stale_artifacts_and_failed_quality(tmp_path):
    run_store, run_id, services = _environment(tmp_path)
    artifacts = _register_core(services)
    _register_package(services)
    services.artifact_graph.add_dependency(
        artifacts["modeling_report.md"].artifact_id,
        artifacts["paper.md"].artifact_id,
    )
    services.artifact_graph.invalidate_descendants(
        artifacts["modeling_report.md"].artifact_id,
        "model changed",
    )
    state = run_store.load_state(run_id)
    state.quality_reports = [
        QualityReport(
            gate_name="paper_review",
            passed=False,
            required_fixes=["repair unsupported claim"],
        )
    ]
    run_store.save_state(state)

    conditions = _conditions(_check_set(services, run_store))

    assert conditions["stale_artifacts"].passed is False
    assert artifacts["paper.md"].artifact_id in conditions[
        "stale_artifacts"
    ].artifact_ids
    assert conditions["blocking_quality_reports_resolved"].passed is False
    assert "paper_review" in conditions[
        "blocking_quality_reports_resolved"
    ].message


def test_completion_checks_reject_package_older_than_current_artifact(tmp_path):
    run_store, _, services = _environment(tmp_path)
    _register_core(services)
    _register_package(services)
    replacement_event = _tool_event(services, "draft_competition_paper")
    replacement = _register(
        services,
        "paper.md",
        "# Revised paper\n",
        producer_event_id=replacement_event,
    )

    condition = _conditions(_check_set(services, run_store))[
        "submission_package_current"
    ]

    assert condition.passed is False
    assert replacement.artifact_id in condition.artifact_ids
    assert "newer" in condition.message


class RepairingFakeAgent:
    def __init__(self, services) -> None:
        self.services = services
        self.calls: list[dict[str, Any]] = []
        self.config_ids: list[int] = []

    def invoke(self, payload, config):
        self.calls.append(payload)
        self.config_ids.append(id(config))
        if len(self.calls) == 1:
            _register(
                self.services,
                "modeling_report.md",
                CORE_CONTENT["modeling_report.md"],
            )
        else:
            _register_core(self.services, include_modeling_report=False)
            _register_package(self.services)
        return {
            "structured_response": CoordinatorResult(
                completion_claimed=True,
                summary="claimed complete",
                referenced_artifact_ids=[],
                unresolved_issues=[],
            )
        }


def test_unsupported_completion_continues_same_thread_until_artifacts_pass(tmp_path):
    run_store, run_id, services = _environment(tmp_path)
    agent = RepairingFakeAgent(services)

    with NativePersistence.open(services.runtime_dir) as persistence:
        driver = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        )
        outcome = driver.run(
            agent,
            {"messages": [{"role": "user", "content": "produce the paper"}]},
        )

    assert outcome.status == RuntimeStatus.COMPLETED
    assert outcome.invocation_count == 2
    assert outcome.verdict is not None and outcome.verdict.passed is True
    assert len(set(agent.config_ids)) == 1
    assert outcome.thread_config == {"configurable": {"thread_id": run_id}}
    directive_message = agent.calls[1]["messages"][0]["content"]
    directive = json.loads(directive_message)
    assert directive["type"] == "continuation.directive"
    assert "core_artifact_versions_current" in directive["directive"][
        "unsatisfied_codes"
    ]
    serialized = json.dumps(directive).lower()
    assert "next_tool" not in serialized
    assert "stage_name" not in serialized
    assert "run_experiment" not in serialized


def test_continuation_driver_resumes_failed_runtime_before_invoking_agent(tmp_path):
    run_store, _, services = _environment(tmp_path)
    services.transition_status(RuntimeStatus.RUNNING, "coordinator", "event_start")
    services.transition_status(RuntimeStatus.FAILED, "coordinator", "event_failure")
    agent = RepairingFakeAgent(services)

    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(agent, {"messages": [{"role": "user", "content": "resume"}]})

    assert outcome.status is RuntimeStatus.COMPLETED
    events = services.event_ledger.list_after(services.run_id)
    resume_events = [
        event
        for event in events
        if event.event_type == "run.status_changed"
        and event.payload.get("previous_status") == "failed"
    ]
    assert len(resume_events) == 1
    assert resume_events[0].payload["resume_reason"]


def test_resume_retries_when_coordinator_does_not_dispatch_bound_action(tmp_path):
    run_store, run_id, services = _environment(tmp_path)

    class DispatchOnCorrectionAgent(RepairingFakeAgent):
        def invoke(self, payload, config):
            response = super().invoke(payload, config)
            if len(self.calls) == 2:
                services.event_ledger.append(
                    NewRunEvent(
                        event_id="event_bound_q1_started",
                        run_id=run_id,
                        event_type="subagent.started",
                        actor_id="test",
                        payload={
                            "task_id": "task_bound_q1",
                            "subagent_type": "model_goal_strategist",
                            "goal_id": "q1",
                        },
                    )
                )
                services.event_ledger.append(
                    NewRunEvent(
                        event_id="event_bound_q1_completed",
                        run_id=run_id,
                        event_type="subagent.completed",
                        actor_id="test",
                        payload={
                            "task_id": "task_bound_q1",
                            "subagent_type": "model_goal_strategist",
                            "goal_id": "q1",
                        },
                    )
                )
            return response

    resume_payload = {
        "type": "resume_existing_run",
        "durable_state": {
            "next_action": {
                "role": "model_goal_strategist",
                "goal_id": "q1",
            }
        },
    }
    agent = DispatchOnCorrectionAgent(services)
    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(
            agent,
            {"messages": [{"role": "user", "content": json.dumps(resume_payload)}]},
        )

    assert outcome.status is RuntimeStatus.COMPLETED
    assert outcome.invocation_count == 2
    correction = json.loads(agent.calls[1]["messages"][0]["content"])
    assert correction["type"] == "resume_dispatch_correction"
    assert correction["required_action"]["goal_id"] == "q1"
    assert correction["prepare_task_envelope_args"] == {
        "run_id": run_id,
        "subagent_type": "model_goal_strategist",
        "objective": "Execute the exact durably bound resume action.",
        "input_paths": [],
        "acceptance_checks": [],
        "goal_id": "q1",
    }


def test_resume_binding_is_consumed_after_bound_subagent_starts(tmp_path):
    run_store, run_id, services = _environment(tmp_path)

    class BoundActionThenFinishAgent:
        def __init__(self):
            self.calls = []

        def invoke(self, payload, config):
            del config
            self.calls.append(payload)
            if len(self.calls) == 1:
                task_payload = {
                    "task_id": "task_bound_q1",
                    "subagent_type": "model_goal_strategist",
                    "goal_id": "q1",
                }
                services.event_ledger.append(
                    NewRunEvent(
                        event_id="event_bound_q1_started_once",
                        run_id=run_id,
                        event_type="subagent.started",
                        actor_id="test",
                        payload=task_payload,
                    )
                )
                services.event_ledger.append(
                    NewRunEvent(
                        event_id="event_bound_q1_completed_once",
                        run_id=run_id,
                        event_type="subagent.completed",
                        actor_id="test",
                        payload=task_payload,
                    )
                )
            else:
                _register_core(services)
                _register_package(services)
            return {
                "structured_response": CoordinatorResult(
                    completion_claimed=False,
                    summary="continue",
                    referenced_artifact_ids=[],
                    unresolved_issues=[],
                )
            }

    resume_payload = {
        "type": "resume_existing_run",
        "durable_state": {
            "next_action": {
                "role": "model_goal_strategist",
                "goal_id": "q1",
            }
        },
    }
    agent = BoundActionThenFinishAgent()
    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(
            agent,
            {"messages": [{"role": "user", "content": json.dumps(resume_payload)}]},
        )

    assert outcome.status is RuntimeStatus.COMPLETED
    assert len(agent.calls) == 2
    continuation = json.loads(agent.calls[1]["messages"][0]["content"])
    assert continuation["type"] == "continuation.directive"


def test_continuation_driver_revokes_abandoned_task_before_resume(tmp_path):
    run_store, _, services = _environment(tmp_path)
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_abandoned_task_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": "task_abandoned",
                "subagent_type": "experiment_runner",
            },
        )
    )
    services.transition_status(RuntimeStatus.RUNNING, "test", "event_start")
    services.transition_status(RuntimeStatus.FAILED, "test", "event_failure")
    leases = TaskLeaseService(services)

    class InspectingAgent(RepairingFakeAgent):
        observed_state = None

        def invoke(self, payload, config):
            self.observed_state = leases.project("task_abandoned").state
            return super().invoke(payload, config)

    agent = InspectingAgent(services)
    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(agent, {"messages": [{"role": "user", "content": "resume"}]})

    assert outcome.status is RuntimeStatus.COMPLETED
    assert agent.observed_state is TaskLeaseState.REVOKED


def test_explicit_resume_revokes_abandoned_task_even_when_runtime_is_running(tmp_path):
    run_store, run_id, services = _environment(tmp_path)
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_abandoned_running_task_started",
            run_id=run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": "task_abandoned_running",
                "subagent_type": "model_goal_strategist",
                "goal_id": "q1",
            },
        )
    )
    services.transition_status(RuntimeStatus.RUNNING, "test", "event_start")
    leases = TaskLeaseService(services)

    class InspectingAgent(RepairingFakeAgent):
        observed_state = None

        def invoke(self, payload, config):
            self.observed_state = leases.project("task_abandoned_running").state
            services.event_ledger.append(
                NewRunEvent(
                    event_id="event_replacement_task_started",
                    run_id=run_id,
                    event_type="subagent.started",
                    actor_id="test",
                    payload={
                        "task_id": "task_replacement",
                        "subagent_type": "model_goal_strategist",
                        "goal_id": "q1",
                    },
                )
            )
            services.event_ledger.append(
                NewRunEvent(
                    event_id="event_replacement_task_completed",
                    run_id=run_id,
                    event_type="subagent.completed",
                    actor_id="test",
                    payload={
                        "task_id": "task_replacement",
                        "subagent_type": "model_goal_strategist",
                        "goal_id": "q1",
                    },
                )
            )
            return super().invoke(payload, config)

    resume_payload = {
        "type": "resume_existing_run",
        "durable_state": {
            "next_action": {
                "role": "model_goal_strategist",
                "goal_id": "q1",
            }
        },
    }
    agent = InspectingAgent(services)
    with NativePersistence.open(services.runtime_dir) as persistence:
        NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(
            agent,
            {"messages": [{"role": "user", "content": json.dumps(resume_payload)}]},
        )

    assert agent.observed_state is TaskLeaseState.REVOKED


class NoProgressAgent:
    def __init__(self) -> None:
        self.calls = 0
        self.config_ids: list[int] = []

    def invoke(self, payload, config):
        del payload
        self.calls += 1
        self.config_ids.append(id(config))
        return {
            "structured_response": CoordinatorResult(
                completion_claimed=True,
                summary="done",
                referenced_artifact_ids=[],
                unresolved_issues=[],
            )
        }


def test_review_control_plane_changes_continuation_progress_digest(tmp_path):
    run_store, _, services = _environment(tmp_path)

    with NativePersistence.open(services.runtime_dir) as persistence:
        driver = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        )
        before = driver._progress_digest()
        with services.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO review_rubrics (
                    rubric_id, run_id, round_number, version,
                    payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "rubric_progress",
                    services.run_id,
                    1,
                    1,
                    "{}",
                    "f" * 64,
                    "2026-07-24T00:00:00+00:00",
                ),
            )
        after = driver._progress_digest()

    assert after != before


def test_three_identical_no_progress_returns_without_fourth_model_call(tmp_path):
    run_store, _, services = _environment(tmp_path)
    agent = NoProgressAgent()

    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(agent, {"messages": [{"role": "user", "content": "solve"}]})

    assert agent.calls == 3
    assert len(set(agent.config_ids)) == 1
    assert outcome.invocation_count == 3
    assert outcome.status == RuntimeStatus.REVISION_REQUIRED
    progress_events = [
        event
        for event in services.event_ledger.list_after(services.run_id)
        if event.event_type == "completion.progress_recorded"
    ]
    assert [event.payload["repeat_count"] for event in progress_events] == [1, 2, 3]


def test_graph_interrupt_transitions_to_waiting_user_without_completion_claim(tmp_path):
    run_store, _, services = _environment(tmp_path)

    class InterruptingAgent:
        def invoke(self, payload, config):
            del payload, config
            return {"__interrupt__": ({"value": "approve package"},)}

    with NativePersistence.open(services.runtime_dir) as persistence:
        outcome = NativeContinuationDriver(
            runtime_services=services,
            persistence=persistence,
            completion_checks=_check_set(services, run_store),
        ).run(
            InterruptingAgent(),
            {"messages": [{"role": "user", "content": "solve"}]},
        )

    assert outcome.status == RuntimeStatus.WAITING_USER
    assert outcome.invocation_count == 1
    assert outcome.verdict is None
    assert services.event_ledger.project_status(services.run_id) == (
        RuntimeStatus.WAITING_USER
    )
