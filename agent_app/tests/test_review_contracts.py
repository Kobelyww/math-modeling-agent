from __future__ import annotations

from dataclasses import replace

import pytest

from agent_app.runtime.evidence_contracts import DeterministicCheckResult
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    EvaluationMode,
    FactCheckItem,
    FactCheckReport,
    FinalVerification,
    Materiality,
    ReviewCase,
    ReviewCaseState,
    ReviewContractError,
    ReviewDisagreement,
    ReviewFinding,
    ReviewPanelResult,
    ReviewPolicy,
    ReviewPreparation,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _criterion(**changes) -> RubricCriterion:
    values = {
        "criterion_id": "model.formulation",
        "title": "Mathematical formulation",
        "requirement": "The formulation answers the assigned goal.",
        "reviewer_role": "model_reviewer",
        "evaluation_mode": EvaluationMode.HYBRID,
        "weight": 0.8,
        "blocking": True,
        "hard_veto": False,
        "materiality": Materiality.MATERIAL,
        "required_evidence_kinds": ["formula_id", "markdown_block"],
        "pass_rule": "The formulation is complete and evidence-consistent.",
        "absolute_tolerance": "",
        "relative_tolerance": "",
        "revision_route": "model",
        "affected_artifact_kinds": ["model", "experiment", "result", "claim", "section"],
    }
    values.update(changes)
    return RubricCriterion(**values)


def _rubric(**changes) -> RubricDefinition:
    values = {
        "rubric_id": "rubric_run_phase4_round_1",
        "run_id": "run_phase4",
        "round_number": 1,
        "version": 1,
        "problem_contract_digest": DIGEST_A,
        "goal_graph_digest": DIGEST_B,
        "project_type": "cumcm",
        "problem_types": ["optimization", "statistics"],
        "criteria": [_criterion()],
        "policy": ReviewPolicy(),
        "sources": ["fixed:competition", "goal:goal_x"],
        "rationale": "Fixed gates plus current goal acceptance criteria.",
        "created_by_event_id": "event_rubric_created",
        "created_at": "2026-07-21T00:00:00+00:00",
    }
    values.update(changes)
    return RubricDefinition(**values)


def _finding(**changes) -> ReviewFinding:
    values = {
        "finding_id": "finding_model_formulation",
        "criterion_id": "model.formulation",
        "status": CriterionStatus.FAIL,
        "normalized_score": 0.35,
        "severity": "error",
        "materiality": Materiality.MATERIAL,
        "confidence": 0.9,
        "locator_ids": ["loc_model_formula"],
        "actionable_gap": "Derive the missing capacity constraint.",
        "revision_route": "model",
        "affected_artifact_ids": ["artifact_model_v1"],
        "affected_versions": {"artifact_model_v1": 1},
    }
    values.update(changes)
    return ReviewFinding(**values)


def _verdict(**changes) -> ReviewerVerdict:
    values = {
        "verdict_id": "verdict_model_round_1",
        "run_id": "run_phase4",
        "round_id": "round_1",
        "case_id": "case_model_round_1",
        "reviewer_role": "model_reviewer",
        "model_route": "deepseek-v4-pro",
        "rubric_digest": DIGEST_A,
        "packet_digest": DIGEST_B,
        "attempt": 1,
        "findings": [_finding()],
        "overall_status": CriterionStatus.FAIL,
        "confidence": 0.9,
        "rationale": "The cited formula omits one required constraint.",
        "created_at": "2026-07-21T00:01:00+00:00",
    }
    values.update(changes)
    return ReviewerVerdict(**values)


def _check(*, status: str = "pass", blocking: bool = True) -> DeterministicCheckResult:
    return DeterministicCheckResult(
        check_id="check_numeric_current",
        criterion_id="numeric.current",
        status=status,
        blocking=blocking,
        expected_value="123.46",
        observed_value="123.456",
        comparison_rule="display_rounding:2",
        locator_ids=["loc_result_profit"],
        message="Numeric evidence was checked against the current cell.",
    )


def _case(**changes) -> ReviewCase:
    values = {
        "case_id": "case_model_round_1",
        "run_id": "run_phase4",
        "round_id": "round_1",
        "reviewer_role": "model_reviewer",
        "criterion_ids": ["model.formulation"],
        "packet_id": "packet_model_round_1",
        "packet_digest": DIGEST_B,
        "state": ReviewCaseState.PREPARED,
        "assigned_task_id": "",
        "attempt_count": 0,
        "created_at": "2026-07-21T00:00:00+00:00",
        "updated_at": "2026-07-21T00:00:00+00:00",
    }
    values.update(changes)
    return ReviewCase(**values)


def _round(**changes) -> ReviewRound:
    values = {
        "round_id": "round_1",
        "run_id": "run_phase4",
        "round_number": 1,
        "rubric_id": "rubric_run_phase4_round_1",
        "rubric_digest": DIGEST_A,
        "state": ReviewRoundState.REVIEWING,
        "case_ids": ["case_model_round_1"],
        "deterministic_results": [_check()],
        "blocked_roles": [],
        "prior_round_id": "",
        "blocking_signature": "",
        "created_at": "2026-07-21T00:00:00+00:00",
        "updated_at": "2026-07-21T00:00:00+00:00",
    }
    values.update(changes)
    return ReviewRound(**values)


def test_review_policy_defaults_are_frozen_and_bounded():
    policy = ReviewPolicy()

    assert policy.max_rounds == 3
    assert policy.max_schema_repairs == 2
    assert policy.arbitration_score_spread == 0.25
    assert policy.low_confidence_threshold == 0.60
    assert ReviewPolicy.from_json_dict(policy.to_json_dict()) == policy
    with pytest.raises(ReviewContractError, match="max_rounds"):
        replace(policy, max_rounds=0)
    with pytest.raises(ReviewContractError, match="between 0 and 1"):
        replace(policy, arbitration_score_spread=1.1)


def test_hard_veto_criterion_must_be_blocking():
    with pytest.raises(ReviewContractError, match="hard veto"):
        _criterion(blocking=False, hard_veto=True)


def test_rubric_criterion_round_trips_and_rejects_invalid_tolerance():
    criterion = _criterion(absolute_tolerance="0.01")

    assert RubricCriterion.from_json_dict(criterion.to_json_dict()) == criterion
    with pytest.raises(ReviewContractError, match="finite nonnegative decimal"):
        replace(criterion, absolute_tolerance="NaN")
    with pytest.raises(ReviewContractError, match="unknown fields"):
        RubricCriterion.from_json_dict(criterion.to_json_dict() | {"extra": True})


def test_rubric_requires_unique_criteria_and_stable_digest():
    rubric = _rubric()

    replay = RubricDefinition.from_json_dict(rubric.to_json_dict())
    assert replay == rubric
    assert replay.digest == rubric.digest
    with pytest.raises(ReviewContractError, match="criterion IDs.*unique"):
        replace(rubric, criteria=[_criterion(), _criterion()])


def test_failing_review_finding_requires_locator_gap_and_exact_versions():
    finding = _finding()

    assert ReviewFinding.from_json_dict(finding.to_json_dict()) == finding
    with pytest.raises(ReviewContractError, match="locator"):
        replace(finding, locator_ids=[])
    with pytest.raises(ReviewContractError, match="actionable_gap"):
        replace(finding, actionable_gap="")
    with pytest.raises(ReviewContractError, match="exactly cover"):
        replace(finding, affected_versions={})


def test_review_finding_score_and_confidence_are_bounded():
    with pytest.raises(ReviewContractError, match="normalized_score"):
        _finding(normalized_score=1.01)
    with pytest.raises(ReviewContractError, match="confidence"):
        _finding(confidence=-0.01)


def test_reviewer_verdict_binds_case_rubric_packet_and_unique_criteria():
    verdict = _verdict()

    assert ReviewerVerdict.from_json_dict(verdict.to_json_dict()) == verdict
    with pytest.raises(ReviewContractError, match="criterion IDs.*unique"):
        replace(
            verdict,
            findings=[_finding(), replace(_finding(), finding_id="finding_duplicate")],
        )
    with pytest.raises(ReviewContractError, match="overall_status"):
        replace(verdict, overall_status=CriterionStatus.PASS)


def test_fact_check_report_separates_bibliography_and_proposition_support():
    item = FactCheckItem(
        claim_id="claim_method_choice",
        materiality=Materiality.MATERIAL,
        status=CriterionStatus.UNVERIFIABLE,
        bibliography_status=CriterionStatus.PASS,
        proposition_status=CriterionStatus.UNVERIFIABLE,
        locator_ids=["loc_source_claim"],
        message="The paper identity is correct but the proposition is unavailable.",
    )
    report = FactCheckReport(
        report_id="fact_report_round_1",
        run_id="run_phase4",
        round_id="round_1",
        case_id="case_fact_round_1",
        rubric_digest=DIGEST_A,
        packet_digest=DIGEST_B,
        items=[item],
        created_at="2026-07-21T00:02:00+00:00",
    )

    assert FactCheckReport.from_json_dict(report.to_json_dict()) == report
    assert report.blocking_claim_ids == ("claim_method_choice",)
    background = replace(item, materiality=Materiality.BACKGROUND)
    assert FactCheckReport(
        report_id="fact_report_background",
        run_id="run_phase4",
        round_id="round_1",
        case_id="case_fact_round_1",
        rubric_digest=DIGEST_A,
        packet_digest=DIGEST_B,
        items=[background],
        created_at="2026-07-21T00:02:00+00:00",
    ).blocking_claim_ids == ()


def test_review_case_state_requires_assignment_identity():
    prepared = _case()
    assigned = replace(
        prepared,
        state=ReviewCaseState.ASSIGNED,
        assigned_task_id="task_model_review",
        updated_at="2026-07-21T00:01:00+00:00",
    )

    assert ReviewCase.from_json_dict(assigned.to_json_dict()) == assigned
    with pytest.raises(ReviewContractError, match="assigned_task_id"):
        replace(prepared, state=ReviewCaseState.ASSIGNED)
    with pytest.raises(ReviewContractError, match="prepared case"):
        replace(prepared, assigned_task_id="task_model_review")


def test_review_round_and_preparation_round_trip_without_next_tool():
    rubric = _rubric()
    round_record = _round(rubric_digest=rubric.digest)
    preparation = ReviewPreparation(
        run_id="run_phase4",
        round_record=round_record,
        rubric=rubric,
        deterministic_results=[_check()],
        ready_cases=[_case()],
        blocked_roles=["paper_reviewer"],
        revision_candidate_codes=["missing_current_result"],
    )

    assert ReviewRound.from_json_dict(round_record.to_json_dict()) == round_record
    payload = preparation.to_json_dict()
    assert ReviewPreparation.from_json_dict(payload) == preparation
    assert "next_tool" not in payload
    with pytest.raises(ReviewContractError, match="round_number"):
        replace(round_record, round_number=4)


def test_panel_preserves_disagreement_and_all_source_verdicts():
    disagreement = ReviewDisagreement(
        disagreement_id="disagreement_model_fit",
        criterion_id="model.formulation",
        verdict_ids=["verdict_model_round_1", "verdict_paper_round_1"],
        material=True,
        reason="One reviewer passed and one reviewer failed the formulation.",
        resolved=False,
        arbitration_id="",
    )
    panel = ReviewPanelResult(
        panel_id="panel_round_1",
        run_id="run_phase4",
        round_id="round_1",
        rubric_digest=DIGEST_A,
        deterministic_check_ids=["check_numeric_current"],
        verdict_ids=["verdict_model_round_1", "verdict_paper_round_1"],
        fact_report_id="fact_report_round_1",
        blocking_criterion_ids=["model.formulation"],
        warning_ids=[],
        disagreements=[disagreement],
        disposition="arbitration_required",
        created_at="2026-07-21T00:03:00+00:00",
    )

    assert ReviewPanelResult.from_json_dict(panel.to_json_dict()) == panel
    assert panel.verdict_ids == ["verdict_model_round_1", "verdict_paper_round_1"]
    with pytest.raises(ReviewContractError, match="unresolved material disagreement"):
        replace(panel, disposition="passed", blocking_criterion_ids=[])


def test_arbitration_is_scoped_to_persisted_disagreement_and_verdicts():
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_round_1",
        run_id="run_phase4",
        round_id="round_1",
        panel_id="panel_round_1",
        rubric_digest=DIGEST_A,
        disagreement_ids=["disagreement_model_fit"],
        original_verdict_ids=["verdict_model_round_1", "verdict_paper_round_1"],
        packet_digests=[DIGEST_B, DIGEST_C],
        criterion_statuses={"model.formulation": CriterionStatus.FAIL},
        rationale="The failed constraint is visible in the cited formula.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:04:00+00:00",
    )

    assert ArbitrationVerdict.from_json_dict(arbitration.to_json_dict()) == arbitration
    with pytest.raises(ReviewContractError, match="original_verdict_ids"):
        replace(arbitration, original_verdict_ids=[])


def test_final_verification_cannot_allow_package_with_failed_hard_condition():
    passed = FinalVerification(
        verification_id="verification_round_1",
        run_id="run_phase4",
        round_id="round_1",
        rubric_digest=DIGEST_A,
        panel_digest=DIGEST_B,
        artifact_versions={"artifact_paper_v1": 1},
        artifact_digests={"artifact_paper_v1": DIGEST_C},
        required_verdict_ids=["verdict_model_round_1", "verdict_final_round_1"],
        deterministic_results=[_check()],
        unresolved_warning_ids=[],
        unresolved_material_claim_ids=[],
        failure_signature="",
        package_allowed=True,
        created_by_event_id="event_final_verification",
        created_at="2026-07-21T00:05:00+00:00",
    )

    assert FinalVerification.from_json_dict(passed.to_json_dict()) == passed
    with pytest.raises(ReviewContractError, match="blocking deterministic"):
        replace(passed, deterministic_results=[_check(status="fail")])
    with pytest.raises(ReviewContractError, match="material claim"):
        replace(passed, unresolved_material_claim_ids=["claim_unverified"])


def test_failed_final_verification_requires_failure_signature():
    with pytest.raises(ReviewContractError, match="failure_signature"):
        FinalVerification(
            verification_id="verification_failed_round_1",
            run_id="run_phase4",
            round_id="round_1",
            rubric_digest=DIGEST_A,
            panel_digest=DIGEST_B,
            artifact_versions={"artifact_paper_v1": 1},
            artifact_digests={"artifact_paper_v1": DIGEST_C},
            required_verdict_ids=["verdict_model_round_1"],
            deterministic_results=[_check(status="fail")],
            unresolved_warning_ids=[],
            unresolved_material_claim_ids=[],
            failure_signature="",
            package_allowed=False,
            created_by_event_id="event_final_verification",
            created_at="2026-07-21T00:05:00+00:00",
        )
