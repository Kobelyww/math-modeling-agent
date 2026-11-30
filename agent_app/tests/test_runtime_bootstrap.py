from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from agent_app.runtime.bootstrap import (
    InvalidStatusTransition,
    RuntimeBootstrapConflict,
    RuntimeServices,
    bootstrap_runtime,
)
from agent_app.runtime.contracts import (
    CompletionCondition,
    GoalEnvelope,
    RuntimeStatus,
    SteeringCommand,
    SteeringKind,
)
from agent_app.runtime.evidence_contracts import EvidencePacket
from agent_app.runtime.review_contracts import (
    CriterionStatus,
    EvaluationMode,
    Materiality,
    ReviewCase,
    ReviewCaseState,
    ReviewFinding,
    ReviewPolicy,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)
from agent_app.runtime.review_ledger import ReviewRecoveryCounts
from agent_app.runtime.research_acceptance import ResearchAcceptanceRecoveryCounts
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    ResearchPhase,
)


RUN_ID = "run_bootstrap"


@dataclass(frozen=True)
class FixedCheck:
    condition: CompletionCondition

    def evaluate(self, run_id: str) -> CompletionCondition:
        assert run_id == RUN_ID
        return self.condition


def _goal(objective: str = "produce a defensible competition paper") -> GoalEnvelope:
    return GoalEnvelope(
        run_id=RUN_ID,
        objective=objective,
        constraints=["use evidence-backed results"],
        acceptance_criteria=["all blocking completion checks pass"],
    )


def _review_records():
    criterion = RubricCriterion(
        criterion_id="model.formulation",
        title="Mathematical formulation",
        requirement="The formulation answers the assigned goal.",
        reviewer_role="model_reviewer",
        evaluation_mode=EvaluationMode.HYBRID,
        weight=1.0,
        blocking=True,
        hard_veto=False,
        materiality=Materiality.MATERIAL,
        required_evidence_kinds=["formula_id"],
        pass_rule="The formulation is complete and evidence-consistent.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route="model",
        affected_artifact_kinds=["model", "experiment", "result", "claim", "section"],
    )
    rubric = RubricDefinition(
        rubric_id="rubric_bootstrap_round_1",
        run_id=RUN_ID,
        round_number=1,
        version=1,
        problem_contract_digest="a" * 64,
        goal_graph_digest="b" * 64,
        project_type="cumcm",
        problem_types=["optimization"],
        criteria=[criterion],
        policy=ReviewPolicy(),
        sources=["fixed:competition"],
        rationale="Frozen review criteria for recovery testing.",
        created_by_event_id="event_rubric_bootstrap",
        created_at="2026-07-21T00:00:00+00:00",
    )
    round_record = ReviewRound(
        round_id="round_bootstrap_1",
        run_id=RUN_ID,
        round_number=1,
        rubric_id=rubric.rubric_id,
        rubric_digest=rubric.digest,
        state=ReviewRoundState.REVIEWING,
        case_ids=["case_bootstrap_model"],
        deterministic_results=[],
        blocked_roles=[],
        prior_round_id="",
        blocking_signature="",
        created_at="2026-07-21T00:01:00+00:00",
        updated_at="2026-07-21T00:01:00+00:00",
    )
    packet = EvidencePacket(
        packet_id="packet_bootstrap_model",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        case_id="case_bootstrap_model",
        reviewer_role="model_reviewer",
        rubric_digest=rubric.digest,
        criterion_ids=[criterion.criterion_id],
        locators=[],
        frozen_cells=[],
        claim_ids=[],
        excerpts={},
        token_budget=1000,
        created_by_event_id="event_packet_bootstrap",
        created_at="2026-07-21T00:02:00+00:00",
    )
    case = ReviewCase(
        case_id=packet.case_id,
        run_id=RUN_ID,
        round_id=round_record.round_id,
        reviewer_role=packet.reviewer_role,
        criterion_ids=list(packet.criterion_ids),
        packet_id=packet.packet_id,
        packet_digest=packet.digest,
        state=ReviewCaseState.PREPARED,
        assigned_task_id="",
        attempt_count=0,
        created_at="2026-07-21T00:02:00+00:00",
        updated_at="2026-07-21T00:02:00+00:00",
    )
    finding = ReviewFinding(
        finding_id="finding_bootstrap_pass",
        criterion_id=criterion.criterion_id,
        status=CriterionStatus.PASS,
        normalized_score=1.0,
        severity="info",
        materiality=Materiality.MATERIAL,
        confidence=0.9,
        locator_ids=[],
        actionable_gap="",
        revision_route="",
        affected_artifact_ids=[],
        affected_versions={},
    )
    verdict = ReviewerVerdict(
        verdict_id="verdict_bootstrap_model",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        case_id=case.case_id,
        reviewer_role=case.reviewer_role,
        model_route="deepseek-v4-pro",
        rubric_digest=rubric.digest,
        packet_digest=packet.digest,
        attempt=1,
        findings=[finding],
        overall_status=CriterionStatus.PASS,
        confidence=0.9,
        rationale="The assigned criterion passes.",
        created_at="2026-07-21T00:03:00+00:00",
    )
    return rubric, round_record, packet, case, verdict


def test_bootstrap_creates_runtime_database_events_and_coherent_bundle(tmp_path):
    run_dir = tmp_path / "run"

    services = bootstrap_runtime(RUN_ID, run_dir, _goal())

    assert isinstance(services, RuntimeServices)
    assert services.run_id == RUN_ID
    assert services.run_dir == run_dir.resolve()
    assert services.runtime_dir == run_dir.resolve() / ".runtime"
    assert (services.runtime_dir / "runtime.sqlite3").is_file()
    assert services.event_ledger.database is services.database
    assert services.artifact_graph.database is services.database
    assert services.research_acceptance_ledger.database is services.database
    assert (
        services.research_acceptance_ledger.artifact_graph
        is services.artifact_graph
    )
    assert services.review_ledger.database is services.database
    assert services.budget_ledger.database is services.database
    assert services.steering_inbox.database is services.database
    assert services.tool_execution_store.database is services.database
    events = services.event_ledger.list_after(RUN_ID)
    assert [event.event_type for event in events] == [
        "run.created",
        "run.status_changed",
    ]
    assert events[0].payload["goal"]["objective"] == _goal().objective
    assert events[1].payload["status"] == "pending"
    assert services.event_ledger.project_status(RUN_ID) == RuntimeStatus.PENDING


def test_bootstrap_is_idempotent_and_reopens_latest_status(tmp_path):
    run_dir = tmp_path / "run"
    first = bootstrap_runtime(RUN_ID, run_dir, _goal())
    first.transition_status(RuntimeStatus.RUNNING, "coordinator", "event_start")

    reopened = bootstrap_runtime(RUN_ID, run_dir, _goal())

    assert reopened.event_ledger.project_status(RUN_ID) == RuntimeStatus.RUNNING
    assert len(reopened.event_ledger.list_after(RUN_ID)) == 3


def test_bootstrap_rejects_conflicting_initial_goal(tmp_path):
    run_dir = tmp_path / "run"
    services = bootstrap_runtime(RUN_ID, run_dir, _goal())
    original_sequence = services.event_ledger.latest_sequence(RUN_ID)

    with pytest.raises(RuntimeBootstrapConflict, match="goal"):
        bootstrap_runtime(RUN_ID, run_dir, _goal("write a different paper"))

    assert services.event_ledger.latest_sequence(RUN_ID) == original_sequence


def test_status_transition_replays_same_causation_and_rejects_terminal_restart(tmp_path):
    services = bootstrap_runtime(RUN_ID, tmp_path / "run", _goal())

    first = services.transition_status(
        RuntimeStatus.RUNNING,
        "coordinator",
        "event_start",
    )
    replay = services.transition_status(
        RuntimeStatus.RUNNING,
        "coordinator",
        "event_start",
    )

    assert replay == first
    assert services.event_ledger.latest_sequence(RUN_ID) == 3
    services.transition_status(
        RuntimeStatus.COMPLETED,
        "completion_supervisor",
        "event_complete",
    )
    with pytest.raises(InvalidStatusTransition, match="completed"):
        services.transition_status(
            RuntimeStatus.RUNNING,
            "coordinator",
            "event_restart",
        )


def test_failed_runtime_requires_explicit_audited_resume(tmp_path):
    services = bootstrap_runtime(RUN_ID, tmp_path / "run", _goal())
    services.transition_status(RuntimeStatus.RUNNING, "coordinator", "event_start")
    services.transition_status(RuntimeStatus.FAILED, "coordinator", "event_failure")

    with pytest.raises(InvalidStatusTransition, match="failed"):
        services.transition_status(
            RuntimeStatus.RUNNING,
            "coordinator",
            "event_implicit_restart",
        )

    resumed = services.resume_failed(
        "native_continuation_driver",
        reason="resume from the durable checkpoint after a repaired contract failure",
        causation_id="event_resume_failure",
    )

    assert services.event_ledger.project_status(RUN_ID) is RuntimeStatus.RUNNING
    assert resumed.payload == {
        "status": "running",
        "previous_status": "failed",
        "resume_reason": (
            "resume from the durable checkpoint after a repaired contract failure"
        ),
    }


def test_recovery_snapshot_is_identical_after_reopening_services(tmp_path):
    run_dir = tmp_path / "run"
    services = bootstrap_runtime(RUN_ID, run_dir, _goal())
    artifact_path = run_dir / "results" / "frozen.json"
    artifact_path.parent.mkdir()
    artifact_path.write_text('{"objective": 8.0}', encoding="utf-8")
    artifact = services.artifact_graph.register_file(
        RUN_ID,
        Path("results/frozen.json"),
        "frozen_result",
        "event_solver",
    )
    services.budget_ledger.configure(RUN_ID, "trials", 5, "trial")
    services.budget_ledger.reserve(
        RUN_ID,
        "trials",
        2,
        "reservation_recovery",
    )
    services.steering_inbox.enqueue(
        SteeringCommand(
            command_id="command_recovery",
            run_id=RUN_ID,
            kind=SteeringKind.CORRECT,
            payload={"instruction": "verify units"},
        )
    )
    services.completion_supervisor.evaluate(
        RUN_ID,
        [
            FixedCheck(
                CompletionCondition(
                    code="paper_complete",
                    passed=False,
                    blocking=True,
                    message="paper is incomplete",
                )
            )
        ],
    )

    before = services.recovery_snapshot()
    reopened = bootstrap_runtime(RUN_ID, run_dir, _goal())
    after = reopened.recovery_snapshot()

    assert after == before
    assert after.status == RuntimeStatus.PENDING
    assert after.artifacts[0].artifact_id == artifact.artifact_id
    assert after.budgets[0].reserved == 2
    assert after.pending_steering[0].command_id == "command_recovery"
    assert after.unresolved_condition_codes == ("paper_complete",)
    assert after.latest_sequence_id == services.event_ledger.latest_sequence(RUN_ID)


def test_recovery_snapshot_preserves_review_counts_after_submitted_case(tmp_path):
    run_dir = tmp_path / "run"
    services = bootstrap_runtime(RUN_ID, run_dir, _goal())
    rubric, round_record, packet, case, verdict = _review_records()

    services.review_ledger.save_rubric(rubric)
    services.review_ledger.start_round(round_record)
    services.review_ledger.save_packet(packet)
    services.review_ledger.create_case(case)
    services.review_ledger.assign_case(
        case.case_id,
        "task_bootstrap_review",
        case.reviewer_role,
    )
    services.review_ledger.submit_verdict(
        verdict,
        "verdict:case_bootstrap_model",
    )

    before = services.recovery_snapshot()
    reopened = bootstrap_runtime(RUN_ID, run_dir, _goal())
    after = reopened.recovery_snapshot()

    assert after == before
    assert after.review_counts == ReviewRecoveryCounts(
        rubrics=1,
        rounds=1,
        packets=1,
        cases=1,
        active_cases=0,
        verdicts=1,
        revision_tasks=0,
        pending_revision_tasks=0,
        source_snapshots=0,
        final_verifications=0,
    )


def test_recovery_snapshot_preserves_research_acceptance_counts(tmp_path):
    run_dir = tmp_path / "run"
    services = bootstrap_runtime(RUN_ID, run_dir, _goal())
    question_path = run_dir / "question.md"
    question_path.write_text("Question", encoding="utf-8")
    artifact = services.artifact_graph.register_file(
        RUN_ID,
        Path("question.md"),
        "markdown",
        "event_question",
    )
    services.research_acceptance_ledger.start_attempt(
        run_id=RUN_ID,
        phase=ResearchPhase.PROBLEM_ANALYSIS,
        scope_id="",
        input_artifacts=[
            AcceptanceArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
        ],
        direction_fingerprint="a" * 64,
        started_by_event_id="event_analysis_started",
    )

    before = services.recovery_snapshot()
    reopened = bootstrap_runtime(RUN_ID, run_dir, _goal())
    after = reopened.recovery_snapshot()

    assert after == before
    assert after.research_acceptance_counts == ResearchAcceptanceRecoveryCounts(
        pending=0,
        running=1,
        done=0,
        accepted=0,
        rejected=0,
        failed=0,
        skipped=0,
        verdicts=0,
    )


def test_bootstrap_keeps_runtime_files_beneath_private_runtime_directory(tmp_path):
    run_dir = tmp_path / "run"
    services = bootstrap_runtime(RUN_ID, run_dir, _goal())

    runtime_files = [path for path in run_dir.rglob("*") if path.is_file()]
    assert runtime_files
    assert all(
        path.resolve().is_relative_to(services.runtime_dir)
        for path in runtime_files
    )


def test_bootstrap_rejects_symlinked_runtime_directory(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (run_dir / ".runtime").symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeBootstrapConflict, match="symlink"):
        bootstrap_runtime(RUN_ID, run_dir, _goal())
