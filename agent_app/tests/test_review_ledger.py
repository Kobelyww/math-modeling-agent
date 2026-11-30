from __future__ import annotations

from dataclasses import replace

import pytest

from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidencePacket,
    SourceSnapshot,
)
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    EvaluationMode,
    FinalVerification,
    Materiality,
    ReviewCase,
    ReviewCaseState,
    ReviewDisagreement,
    ReviewFinding,
    ReviewPanelResult,
    ReviewPolicy,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)
from agent_app.runtime.review_ledger import (
    ReviewLedger,
    ReviewLedgerConflict,
    ReviewRecoveryCounts,
)
from agent_app.runtime.revision_contracts import (
    RevisionRoute,
    RevisionTask,
    RevisionTaskState,
)


RUN_ID = "run_phase4"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _criterion() -> RubricCriterion:
    return RubricCriterion(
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


def _rubric(round_number: int = 1, **changes) -> RubricDefinition:
    values = {
        "rubric_id": f"rubric_run_phase4_round_{round_number}",
        "run_id": RUN_ID,
        "round_number": round_number,
        "version": 1,
        "problem_contract_digest": DIGEST_A,
        "goal_graph_digest": DIGEST_B,
        "project_type": "cumcm",
        "problem_types": ["optimization"],
        "criteria": [_criterion()],
        "policy": ReviewPolicy(),
        "sources": ["fixed:competition", "goal:goal_x"],
        "rationale": "Frozen fixed gates plus current goal criteria.",
        "created_by_event_id": f"event_rubric_round_{round_number}",
        "created_at": f"2026-07-21T00:0{round_number}:00+00:00",
    }
    values.update(changes)
    return RubricDefinition(**values)


def _round(
    rubric: RubricDefinition,
    *,
    case_ids: list[str] | None = None,
    **changes,
) -> ReviewRound:
    values = {
        "round_id": f"round_{rubric.round_number}",
        "run_id": rubric.run_id,
        "round_number": rubric.round_number,
        "rubric_id": rubric.rubric_id,
        "rubric_digest": rubric.digest,
        "state": ReviewRoundState.REVIEWING,
        "case_ids": case_ids if case_ids is not None else ["case_model_round_1"],
        "deterministic_results": [],
        "blocked_roles": [],
        "prior_round_id": "" if rubric.round_number == 1 else f"round_{rubric.round_number - 1}",
        "blocking_signature": "",
        "created_at": f"2026-07-21T00:1{rubric.round_number}:00+00:00",
        "updated_at": f"2026-07-21T00:1{rubric.round_number}:00+00:00",
    }
    values.update(changes)
    return ReviewRound(**values)


def _packet(
    rubric: RubricDefinition,
    round_record: ReviewRound,
    *,
    case_id: str = "case_model_round_1",
    role: str = "model_reviewer",
    **changes,
) -> EvidencePacket:
    values = {
        "packet_id": f"packet_{case_id}",
        "run_id": rubric.run_id,
        "round_id": round_record.round_id,
        "case_id": case_id,
        "reviewer_role": role,
        "rubric_digest": rubric.digest,
        "criterion_ids": ["model.formulation"],
        "locators": [],
        "frozen_cells": [],
        "claim_ids": [],
        "excerpts": {},
        "token_budget": 2000,
        "created_by_event_id": f"event_packet_{case_id}",
        "created_at": "2026-07-21T00:20:00+00:00",
    }
    values.update(changes)
    return EvidencePacket(**values)


def _case(packet: EvidencePacket, **changes) -> ReviewCase:
    values = {
        "case_id": packet.case_id,
        "run_id": packet.run_id,
        "round_id": packet.round_id,
        "reviewer_role": packet.reviewer_role,
        "criterion_ids": list(packet.criterion_ids),
        "packet_id": packet.packet_id,
        "packet_digest": packet.digest,
        "state": ReviewCaseState.PREPARED,
        "assigned_task_id": "",
        "attempt_count": 0,
        "created_at": "2026-07-21T00:20:00+00:00",
        "updated_at": "2026-07-21T00:20:00+00:00",
    }
    values.update(changes)
    return ReviewCase(**values)


def _finding(*, status: CriterionStatus = CriterionStatus.PASS) -> ReviewFinding:
    failing = status in {
        CriterionStatus.FAIL,
        CriterionStatus.LIMITED,
        CriterionStatus.UNVERIFIABLE,
    }
    return ReviewFinding(
        finding_id=f"finding_model_{status.value}",
        criterion_id="model.formulation",
        status=status,
        normalized_score=1.0 if status is CriterionStatus.PASS else 0.25,
        severity="info" if status is CriterionStatus.PASS else "error",
        materiality=Materiality.MATERIAL,
        confidence=0.9,
        locator_ids=["loc_model_formula"] if status in {CriterionStatus.FAIL, CriterionStatus.LIMITED} else [],
        actionable_gap="Repair the formulation." if failing else "",
        revision_route="model" if failing else "",
        affected_artifact_ids=["artifact_model_v1"] if failing else [],
        affected_versions={"artifact_model_v1": 1} if failing else {},
    )


def _verdict(
    rubric: RubricDefinition,
    packet: EvidencePacket,
    *,
    status: CriterionStatus = CriterionStatus.PASS,
    attempt: int = 1,
    **changes,
) -> ReviewerVerdict:
    values = {
        "verdict_id": f"verdict_{packet.case_id}",
        "run_id": packet.run_id,
        "round_id": packet.round_id,
        "case_id": packet.case_id,
        "reviewer_role": packet.reviewer_role,
        "model_route": "deepseek-v4-pro",
        "rubric_digest": rubric.digest,
        "packet_digest": packet.digest,
        "attempt": attempt,
        "findings": [_finding(status=status)],
        "overall_status": status,
        "confidence": 0.9,
        "rationale": "The verdict follows the frozen rubric and packet evidence.",
        "created_at": "2026-07-21T00:30:00+00:00",
    }
    values.update(changes)
    return ReviewerVerdict(**values)


def _check() -> DeterministicCheckResult:
    return DeterministicCheckResult(
        check_id="check_numeric_current",
        criterion_id="numeric.current",
        status="pass",
        blocking=True,
        expected_value="123.46",
        observed_value="123.46",
        comparison_rule="exact",
        locator_ids=["loc_result_profit"],
        message="The current numeric result matches.",
    )


def _revision_task(round_record: ReviewRound, **changes) -> RevisionTask:
    values = {
        "task_id": "revision_model_qx_r1",
        "run_id": round_record.run_id,
        "round_id": round_record.round_id,
        "goal_id": "goal_qx",
        "finding_ids": ["finding_model_fail"],
        "route": RevisionRoute.MODEL,
        "specialist_role": "model_strategist",
        "target_artifact_ids": ["artifact_model_v1"],
        "target_versions": {"artifact_model_v1": 1},
        "read_scopes": ["/workspace/contracts/"],
        "write_scopes": ["/workspace/contracts/model_qx.json"],
        "prerequisite_task_ids": [],
        "acceptance_conditions": ["model.formulation passes"],
        "invalidation_kinds": ["experiment", "result", "claim", "section", "review", "package"],
        "blocking": True,
        "budget_account": "revision:model",
        "budget_amount": 1,
        "state": RevisionTaskState.PENDING,
        "idempotency_key": "revision:run_phase4:round_1:model_qx",
        "prerequisite_artifact_ids": [],
        "target_digests": {"artifact_model_v1": DIGEST_A},
    }
    values.update(changes)
    return RevisionTask(**values)


def _source_snapshot(**changes) -> SourceSnapshot:
    values = {
        "snapshot_id": "snapshot_reference_1",
        "run_id": RUN_ID,
        "source_id": "source_reference_1",
        "canonical_uri": "https://example.org/paper",
        "title": "A verified source",
        "authors": ["Researcher A"],
        "year": 2025,
        "content_digest": DIGEST_C,
        "retrieved_at": "2026-07-21T00:40:00+00:00",
    }
    values.update(changes)
    return SourceSnapshot(**values)


def _ledger(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    return ReviewLedger(database, events), database, events


def _prepare_case(ledger: ReviewLedger, *, case_ids: list[str] | None = None):
    rubric = ledger.save_rubric(_rubric())
    round_record = ledger.start_round(_round(rubric, case_ids=case_ids))
    packet = ledger.save_packet(_packet(rubric, round_record))
    case = ledger.create_case(_case(packet))
    return rubric, round_record, packet, case


def test_rubric_replay_is_exact_and_conflicting_content_is_rejected(tmp_path):
    ledger, _, events = _ledger(tmp_path)
    rubric = _rubric()

    saved = ledger.save_rubric(rubric)
    assert ledger.save_rubric(rubric) == saved
    with pytest.raises(ReviewLedgerConflict, match="different content"):
        ledger.save_rubric(replace(rubric, rationale="changed"))

    emitted = [event for event in events.list_after(RUN_ID) if event.event_type == "review.rubric_saved"]
    assert len(emitted) == 1


def test_rounds_are_monotonic_and_packets_and_cases_are_same_run_bound(tmp_path):
    ledger, _, _ = _ledger(tmp_path)
    rubric, round_record, packet, case = _prepare_case(ledger)

    assert ledger.current_round(RUN_ID) == round_record
    assert ledger.save_packet(packet) == packet
    assert ledger.create_case(case) == case
    with pytest.raises(ReviewLedgerConflict, match="same run"):
        ledger.save_packet(
            replace(
                packet,
                packet_id="packet_other_run",
                run_id="other_run",
                case_id="case_other_run",
                created_by_event_id="event_packet_other_run",
            )
        )

    rubric_three = ledger.save_rubric(_rubric(3))
    with pytest.raises(ReviewLedgerConflict, match="next monotonic round"):
        ledger.start_round(_round(rubric_three))


def test_case_assignment_attempt_failure_and_replay_are_durable(tmp_path):
    ledger, _, _ = _ledger(tmp_path)
    _, _, _, case = _prepare_case(ledger)

    assigned = ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")
    assert assigned.state is ReviewCaseState.ASSIGNED
    assert ledger.assign_case(case.case_id, "task_review_model", "model_reviewer") == assigned
    with pytest.raises(ReviewLedgerConflict, match="already assigned"):
        ledger.assign_case(case.case_id, "task_other", "model_reviewer")
    with pytest.raises(ReviewLedgerConflict, match="reviewer role"):
        ledger.assign_case(case.case_id, "task_review_model", "paper_reviewer")

    failed_once = ledger.record_attempt_failure(
        case.case_id,
        "attempt_review_1",
        "attempt:case_model_round_1:1",
        {"code": "provider_timeout", "message": "request timed out"},
    )
    replay = ledger.record_attempt_failure(
        case.case_id,
        "attempt_review_1",
        "attempt:case_model_round_1:1",
        {"code": "provider_timeout", "message": "request timed out"},
    )
    assert replay == failed_once
    assert failed_once.attempt_count == 1
    assert failed_once.state is ReviewCaseState.ASSIGNED
    with pytest.raises(ReviewLedgerConflict, match="different content"):
        ledger.record_attempt_failure(
            case.case_id,
            "attempt_review_1",
            "attempt:case_model_round_1:1",
            {"code": "different_error"},
        )


def test_third_failed_attempt_exhausts_case_without_failing_a_criterion(tmp_path):
    ledger, _, events = _ledger(tmp_path)
    _, _, _, case = _prepare_case(ledger)
    ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")

    current = None
    for number in range(1, 4):
        current = ledger.record_attempt_failure(
            case.case_id,
            f"attempt_review_{number}",
            f"attempt:case_model_round_1:{number}",
            {"code": "schema_error", "attempt": number},
        )

    assert current is not None
    assert current.state is ReviewCaseState.FAILED
    assert current.attempt_count == 3
    case_failed = [event for event in events.list_after(RUN_ID) if event.event_type == "review.case_failed"]
    assert len(case_failed) == 1
    assert "criterion_status" not in case_failed[0].payload


def test_submitted_verdict_is_immutable_and_can_be_replayed_after_restart(tmp_path):
    ledger, database, _ = _ledger(tmp_path)
    rubric, _, packet, case = _prepare_case(ledger)
    ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")
    verdict = _verdict(rubric, packet)

    submitted = ledger.submit_verdict(verdict, "verdict:case_model_round_1")
    assert ledger.submit_verdict(verdict, "verdict:case_model_round_1") == submitted
    replayed_case = ledger.assign_case(
        case.case_id,
        "task_review_model",
        "model_reviewer",
    )
    assert replayed_case.state is ReviewCaseState.SUBMITTED
    with pytest.raises(ReviewLedgerConflict, match="immutable"):
        ledger.submit_verdict(
            replace(verdict, rationale="changed after submission"),
            "verdict:case_model_round_1",
        )

    reopened_database = RuntimeDatabase(database.path)
    reopened = ReviewLedger(reopened_database, EventLedger(reopened_database))
    assert reopened.submit_verdict(verdict, "verdict:case_model_round_1") == submitted
    assert reopened.recovery_counts(RUN_ID).verdicts == 1


def test_attempt_limit_comes_from_rubric_and_stored_errors_are_redacted(tmp_path):
    ledger, database, _ = _ledger(tmp_path)
    rubric = ledger.save_rubric(
        _rubric(policy=ReviewPolicy(max_schema_repairs=0))
    )
    round_record = ledger.start_round(_round(rubric))
    packet = ledger.save_packet(_packet(rubric, round_record))
    case = ledger.create_case(_case(packet))
    ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")

    failed = ledger.record_attempt_failure(
        case.case_id,
        "attempt_review_1",
        "attempt:case_model_round_1:1",
        {
            "api_key": "sk-do-not-store",
            "message": "Bearer do-not-store",
        },
    )

    assert failed.state is ReviewCaseState.FAILED
    assert failed.attempt_count == 1
    with database.connection() as connection:
        error_json = connection.execute(
            "SELECT error_json FROM review_attempts WHERE attempt_id = ?",
            ("attempt_review_1",),
        ).fetchone()[0]
    assert "sk-do-not-store" not in error_json
    assert "Bearer do-not-store" not in error_json
    assert "[REDACTED]" in error_json


def test_panel_revision_source_and_final_verification_round_trip(tmp_path):
    ledger, _, _ = _ledger(tmp_path)
    rubric, round_record, packet, case = _prepare_case(ledger)
    ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")
    verdict = ledger.submit_verdict(
        _verdict(rubric, packet),
        "verdict:case_model_round_1",
    )
    panel = ReviewPanelResult(
        panel_id="panel_round_1",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        rubric_digest=rubric.digest,
        deterministic_check_ids=[],
        verdict_ids=[verdict.verdict_id],
        fact_report_id="fact_report_round_1",
        blocking_criterion_ids=[],
        warning_ids=[],
        disagreements=[],
        disposition="passed",
        created_at="2026-07-21T00:35:00+00:00",
    )
    assert ledger.save_panel_result(panel) == panel
    assert ledger.save_panel_result(panel) == panel

    revision = _revision_task(round_record)
    assert ledger.save_revision_tasks([revision]) == (revision,)
    claimed = replace(revision, state=RevisionTaskState.CLAIMED)
    assert ledger.update_revision_task(claimed) == claimed
    completed = replace(revision, state=RevisionTaskState.COMPLETED)
    assert ledger.update_revision_task(completed) == completed

    snapshot = _source_snapshot()
    assert ledger.save_source_snapshot(snapshot) == snapshot
    assert ledger.save_source_snapshot(snapshot) == snapshot

    verification = FinalVerification(
        verification_id="verification_round_1",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        rubric_digest=rubric.digest,
        panel_digest=panel.digest,
        artifact_versions={"artifact_paper_v1": 1},
        artifact_digests={"artifact_paper_v1": DIGEST_C},
        required_verdict_ids=[verdict.verdict_id],
        deterministic_results=[_check()],
        unresolved_warning_ids=[],
        unresolved_material_claim_ids=[],
        failure_signature="",
        package_allowed=True,
        created_by_event_id="event_final_verification",
        created_at="2026-07-21T00:45:00+00:00",
    )
    assert ledger.save_final_verification(verification) == verification
    assert ledger.save_final_verification(verification) == verification


def test_revision_task_can_depend_on_an_already_persisted_upstream_task(tmp_path):
    ledger, _, _ = _ledger(tmp_path)
    rubric = ledger.save_rubric(_rubric())
    round_record = ledger.start_round(_round(rubric))
    upstream = _revision_task(
        round_record,
        task_id="revision_model_upstream_r1",
        idempotency_key="revision:run_phase4:round_1:model_upstream",
    )
    ledger.save_revision_tasks([upstream])
    downstream = _revision_task(
        round_record,
        task_id="revision_section_downstream_r1",
        route=RevisionRoute.SECTION,
        prerequisite_task_ids=[upstream.task_id],
        idempotency_key="revision:run_phase4:round_1:section_downstream",
    )

    assert ledger.save_revision_tasks([downstream]) == (downstream,)


def test_arbitration_is_bound_to_persisted_panel_and_original_verdicts(tmp_path):
    ledger, _, _ = _ledger(tmp_path)
    rubric = ledger.save_rubric(_rubric())
    case_ids = ["case_model_round_1", "case_paper_round_1"]
    round_record = ledger.start_round(_round(rubric, case_ids=case_ids))

    packets = []
    verdicts = []
    for case_id, role, status in (
        (case_ids[0], "model_reviewer", CriterionStatus.FAIL),
        (case_ids[1], "paper_reviewer", CriterionStatus.PASS),
    ):
        packet = ledger.save_packet(
            _packet(rubric, round_record, case_id=case_id, role=role)
        )
        case = ledger.create_case(_case(packet))
        ledger.assign_case(case.case_id, f"task_{case_id}", role)
        verdicts.append(
            ledger.submit_verdict(
                _verdict(rubric, packet, status=status),
                f"verdict:{case_id}",
            )
        )
        packets.append(packet)

    disagreement = ReviewDisagreement(
        disagreement_id="disagreement_model_formulation",
        criterion_id="model.formulation",
        verdict_ids=[verdict.verdict_id for verdict in verdicts],
        material=True,
        reason="The independent reviewers disagree.",
        resolved=False,
        arbitration_id="",
    )
    panel = ledger.save_panel_result(
        ReviewPanelResult(
            panel_id="panel_round_1",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[],
            verdict_ids=[verdict.verdict_id for verdict in verdicts],
            fact_report_id="fact_report_round_1",
            blocking_criterion_ids=["model.formulation"],
            warning_ids=[],
            disagreements=[disagreement],
            disposition="arbitration_required",
            created_at="2026-07-21T00:35:00+00:00",
        )
    )
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_round_1",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        panel_id=panel.panel_id,
        rubric_digest=rubric.digest,
        disagreement_ids=[disagreement.disagreement_id],
        original_verdict_ids=[verdict.verdict_id for verdict in verdicts],
        packet_digests=[packet.digest for packet in packets],
        criterion_statuses={"model.formulation": CriterionStatus.FAIL},
        rationale="The cited formulation omits a required constraint.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:40:00+00:00",
    )

    assert ledger.save_arbitration(arbitration, "arbitration:round_1") == arbitration
    assert ledger.save_arbitration(arbitration, "arbitration:round_1") == arbitration


def test_review_mutation_and_event_commit_atomically(tmp_path, monkeypatch):
    ledger, database, _ = _ledger(tmp_path)

    def fail_event(*args, **kwargs):
        raise RuntimeError("event write failed")

    monkeypatch.setattr(ledger.event_ledger, "_append_in_transaction", fail_event)
    with pytest.raises(RuntimeError, match="event write failed"):
        ledger.save_rubric(_rubric())

    with database.connection() as connection:
        count = connection.execute("SELECT COUNT(*) FROM review_rubrics").fetchone()[0]
    assert count == 0


def test_recovery_counts_and_events_survive_restart_without_next_tool(tmp_path):
    ledger, database, events = _ledger(tmp_path)
    rubric, round_record, packet, case = _prepare_case(ledger)
    ledger.assign_case(case.case_id, "task_review_model", "model_reviewer")
    ledger.submit_verdict(_verdict(rubric, packet), "verdict:case_model_round_1")
    ledger.save_revision_tasks([_revision_task(round_record)])
    ledger.save_source_snapshot(_source_snapshot())

    before = ledger.recovery_counts(RUN_ID)
    reopened_database = RuntimeDatabase(database.path)
    reopened = ReviewLedger(reopened_database, EventLedger(reopened_database))
    after = reopened.recovery_counts(RUN_ID)

    assert after == before == ReviewRecoveryCounts(
        rubrics=1,
        rounds=1,
        packets=1,
        cases=1,
        active_cases=0,
        verdicts=1,
        revision_tasks=1,
        pending_revision_tasks=1,
        source_snapshots=1,
        final_verifications=0,
    )
    review_events = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type.startswith(("review.", "revision.", "verification."))
    ]
    assert {
        "review.rubric_saved",
        "review.round_started",
        "review.packet_saved",
        "review.case_created",
        "review.case_assigned",
        "review.verdict_submitted",
        "revision.task_saved",
        "review.source_snapshot_saved",
    } <= {event.event_type for event in review_events}
    assert all("next_tool" not in event.payload for event in review_events)
