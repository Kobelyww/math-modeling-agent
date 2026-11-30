from __future__ import annotations

from agent_app.runtime.evidence_contracts import DeterministicCheckResult
from agent_app.runtime.review_aggregation import ReviewAggregator
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    EvaluationMode,
    FactCheckItem,
    FactCheckReport,
    Materiality,
    ReviewFinding,
    ReviewPolicy,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)


RUN_ID = "run_aggregation"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _criterion(
    criterion_id: str,
    *,
    hard_veto: bool = False,
    reviewer_role: str = "model_reviewer",
    materiality: Materiality = Materiality.MATERIAL,
) -> RubricCriterion:
    return RubricCriterion(
        criterion_id=criterion_id,
        title=criterion_id,
        requirement=f"Pass {criterion_id}.",
        reviewer_role=reviewer_role,
        evaluation_mode=(
            EvaluationMode.DETERMINISTIC if hard_veto else EvaluationMode.HYBRID
        ),
        weight=1.0,
        blocking=True,
        hard_veto=hard_veto,
        materiality=materiality,
        required_evidence_kinds=["markdown_block"],
        pass_rule=f"{criterion_id} passes.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route="model",
        affected_artifact_kinds=["model", "result", "claim", "section"],
    )


def _rubric() -> RubricDefinition:
    return RubricDefinition(
        rubric_id="rubric_aggregation_round_1",
        run_id=RUN_ID,
        round_number=1,
        version=1,
        problem_contract_digest=DIGEST_A,
        goal_graph_digest=DIGEST_B,
        project_type="cumcm",
        problem_types=["optimization"],
        criteria=[
            _criterion("evidence.current_artifact", hard_veto=True, reviewer_role="fact_checker"),
            _criterion("model.fit"),
            _criterion("model.novelty"),
        ],
        policy=ReviewPolicy(
            arbitration_score_spread=0.25,
            low_confidence_threshold=0.60,
        ),
        sources=["fixed:test"],
        rationale="Aggregation matrix fixture.",
        created_by_event_id="event_rubric_aggregation",
        created_at="2026-07-21T00:00:00+00:00",
    )


def _check(status: CriterionStatus = CriterionStatus.PASS) -> DeterministicCheckResult:
    return DeterministicCheckResult(
        check_id=f"check_hard_{status.value}",
        criterion_id="evidence.current_artifact",
        status=status,
        blocking=True,
        expected_value="current",
        observed_value=status.value,
        comparison_rule="artifact_identity",
        locator_ids=["loc_hard_gate"],
        message=f"Hard gate is {status.value}.",
    )


def _hybrid_check(status: CriterionStatus) -> DeterministicCheckResult:
    return DeterministicCheckResult(
        check_id=f"check_hybrid_{status.value}",
        criterion_id="model.fit",
        status=status,
        blocking=True,
        expected_value="constraint_satisfied",
        observed_value=status.value,
        comparison_rule="constraint_check",
        locator_ids=["loc_model_fit"],
        message=f"Hybrid deterministic check is {status.value}.",
    )


def _finding(
    criterion_id: str,
    status: CriterionStatus,
    *,
    score: float = 0.9,
    confidence: float = 0.9,
    suffix: str = "a",
) -> ReviewFinding:
    failing = status in {
        CriterionStatus.FAIL,
        CriterionStatus.LIMITED,
        CriterionStatus.UNVERIFIABLE,
    }
    return ReviewFinding(
        finding_id=f"finding_{criterion_id.replace('.', '_')}_{suffix}",
        criterion_id=criterion_id,
        status=status,
        normalized_score=score,
        severity="error" if failing else "info",
        materiality=Materiality.MATERIAL,
        confidence=confidence,
        locator_ids=[f"loc_{suffix}"] if status in {CriterionStatus.FAIL, CriterionStatus.LIMITED} else [],
        actionable_gap="Repair this criterion." if failing else "",
        revision_route="model" if failing else "",
        affected_artifact_ids=["artifact_model"] if failing else [],
        affected_versions={"artifact_model": 1} if failing else {},
    )


def _verdict(
    criterion_id: str,
    status: CriterionStatus,
    *,
    suffix: str,
    score: float = 0.9,
    confidence: float = 0.9,
    role: str = "model_reviewer",
) -> ReviewerVerdict:
    return ReviewerVerdict(
        verdict_id=f"verdict_{suffix}",
        run_id=RUN_ID,
        round_id="round_1",
        case_id=f"case_{suffix}",
        reviewer_role=role,
        model_route="deepseek-v4-pro",
        rubric_digest=_rubric().digest,
        packet_digest=hashlib_digest(suffix),
        attempt=1,
        findings=[
            _finding(
                criterion_id,
                status,
                score=score,
                confidence=confidence,
                suffix=suffix,
            )
        ],
        overall_status=status,
        confidence=confidence,
        rationale=f"Verdict {suffix} evaluates {criterion_id}.",
        created_at="2026-07-21T00:10:00+00:00",
    )


def hashlib_digest(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _round(
    verdicts: list[ReviewerVerdict],
    deterministic: list[DeterministicCheckResult] | None = None,
) -> ReviewRound:
    rubric = _rubric()
    return ReviewRound(
        round_id="round_1",
        run_id=RUN_ID,
        round_number=1,
        rubric_id=rubric.rubric_id,
        rubric_digest=rubric.digest,
        state=ReviewRoundState.REVIEWING,
        case_ids=[verdict.case_id for verdict in verdicts],
        deterministic_results=deterministic or [_check()],
        blocked_roles=[],
        prior_round_id="",
        blocking_signature="",
        created_at="2026-07-21T00:00:00+00:00",
        updated_at="2026-07-21T00:20:00+00:00",
    )


def _fact_report(
    *,
    materiality: Materiality = Materiality.MATERIAL,
    bibliography: CriterionStatus = CriterionStatus.PASS,
    proposition: CriterionStatus = CriterionStatus.PASS,
) -> FactCheckReport:
    ranks = {
        CriterionStatus.FAIL: 4,
        CriterionStatus.UNVERIFIABLE: 3,
        CriterionStatus.LIMITED: 2,
        CriterionStatus.PASS: 1,
        CriterionStatus.NOT_APPLICABLE: 0,
    }
    status = max((bibliography, proposition), key=ranks.__getitem__)
    return FactCheckReport(
        report_id="fact_report_round_1",
        run_id=RUN_ID,
        round_id="round_1",
        case_id="case_fact",
        rubric_digest=_rubric().digest,
        packet_digest=DIGEST_C,
        items=[
            FactCheckItem(
                claim_id="claim_external",
                materiality=materiality,
                status=status,
                bibliography_status=bibliography,
                proposition_status=proposition,
                locator_ids=["loc_source"],
                message="Bibliography and proposition were checked separately.",
            )
        ],
        created_at="2026-07-21T00:15:00+00:00",
    )


def test_hard_veto_failure_remains_blocked_with_four_passing_verdicts():
    verdicts = [
        _verdict("model.fit", CriterionStatus.PASS, suffix=f"pass_{index}")
        for index in range(4)
    ]

    panel = ReviewAggregator().aggregate(
        _round(verdicts, deterministic=[_check(CriterionStatus.FAIL)]),
        _rubric(),
        [_check(CriterionStatus.FAIL)],
        verdicts,
        _fact_report(),
    )

    assert "evidence.current_artifact" in panel.blocking_criterion_ids
    assert panel.disposition == "revision_required"
    assert panel.verdict_ids == [verdict.verdict_id for verdict in verdicts]


def test_material_pass_fail_conflict_triggers_arbitration_and_stays_blocking():
    verdicts = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="pass"),
        _verdict("model.fit", CriterionStatus.FAIL, suffix="fail", score=0.2),
    ]

    panel = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(),
    )

    assert panel.disposition == "arbitration_required"
    assert "model.fit" in panel.blocking_criterion_ids
    assert len(panel.disagreements) == 1
    assert panel.disagreements[0].verdict_ids == ["verdict_pass", "verdict_fail"]


def test_score_spread_threshold_is_inclusive_but_just_below_does_not_arbitrate():
    at_threshold = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="low", score=0.5),
        _verdict("model.fit", CriterionStatus.PASS, suffix="high", score=0.75),
    ]
    below_threshold = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="low2", score=0.5),
        _verdict("model.fit", CriterionStatus.PASS, suffix="high2", score=0.749),
    ]

    threshold_panel = ReviewAggregator().aggregate(
        _round(at_threshold), _rubric(), [_check()], at_threshold, _fact_report()
    )
    below_panel = ReviewAggregator().aggregate(
        _round(below_threshold),
        _rubric(),
        [_check()],
        below_threshold,
        _fact_report(),
    )

    assert threshold_panel.disposition == "arbitration_required"
    assert below_panel.disposition == "passed"
    assert below_panel.disagreements == []


def test_low_novelty_confidence_triggers_arbitration():
    verdicts = [
        _verdict(
            "model.novelty",
            CriterionStatus.PASS,
            suffix="uncertain",
            confidence=0.59,
        ),
        _verdict(
            "model.novelty",
            CriterionStatus.PASS,
            suffix="certain",
            confidence=0.9,
        ),
    ]

    panel = ReviewAggregator().aggregate(
        _round(verdicts), _rubric(), [_check()], verdicts, _fact_report()
    )

    assert panel.disposition == "arbitration_required"
    assert panel.disagreements[0].criterion_id == "model.novelty"


def test_single_low_confidence_novelty_verdict_can_be_arbitrated():
    verdicts = [
        _verdict(
            "model.novelty",
            CriterionStatus.PASS,
            suffix="single_uncertain",
            confidence=0.59,
        )
    ]
    initial = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(),
    )
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_single_novelty",
        run_id=RUN_ID,
        round_id="round_1",
        panel_id=initial.panel_id,
        rubric_digest=_rubric().digest,
        disagreement_ids=[initial.disagreements[0].disagreement_id],
        original_verdict_ids=[verdicts[0].verdict_id],
        packet_digests=[verdicts[0].packet_digest],
        criterion_statuses={"model.novelty": CriterionStatus.PASS},
        rationale="A focused read-only check resolves the uncertain novelty judgment.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:25:00+00:00",
    )

    resolved = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(),
        arbitration,
    )

    assert initial.disposition == "arbitration_required"
    assert initial.disagreements[0].verdict_ids == [verdicts[0].verdict_id]
    assert resolved.disposition == "passed"


def test_material_unverified_fact_blocks_while_background_is_warning_only():
    verdicts = [_verdict("model.fit", CriterionStatus.PASS, suffix="pass")]
    material_panel = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(proposition=CriterionStatus.UNVERIFIABLE),
    )
    background_panel = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(
            materiality=Materiality.BACKGROUND,
            proposition=CriterionStatus.UNVERIFIABLE,
        ),
    )

    assert "fact.proposition" in material_panel.blocking_criterion_ids
    assert material_panel.disposition == "revision_required"
    assert background_panel.blocking_criterion_ids == []
    assert background_panel.warning_ids == ["claim_external"]
    assert background_panel.disposition == "passed"


def test_arbitration_resolves_only_dispute_and_cannot_override_hard_gate():
    verdicts = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="pass"),
        _verdict("model.fit", CriterionStatus.FAIL, suffix="fail", score=0.2),
    ]
    failed_hard_gate = [_check(CriterionStatus.FAIL)]
    initial = ReviewAggregator().aggregate(
        _round(verdicts, deterministic=failed_hard_gate),
        _rubric(),
        failed_hard_gate,
        verdicts,
        _fact_report(),
    )
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_round_1",
        run_id=RUN_ID,
        round_id="round_1",
        panel_id=initial.panel_id,
        rubric_digest=_rubric().digest,
        disagreement_ids=[initial.disagreements[0].disagreement_id],
        original_verdict_ids=[verdict.verdict_id for verdict in verdicts],
        packet_digests=[verdict.packet_digest for verdict in verdicts],
        criterion_statuses={"model.fit": CriterionStatus.PASS},
        rationale="The persisted evidence resolves model.fit only.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:25:00+00:00",
    )

    resolved = ReviewAggregator().aggregate(
        _round(verdicts, deterministic=failed_hard_gate),
        _rubric(),
        failed_hard_gate,
        verdicts,
        _fact_report(),
        arbitration,
    )

    assert "model.fit" not in resolved.blocking_criterion_ids
    assert "evidence.current_artifact" in resolved.blocking_criterion_ids
    assert resolved.disagreements[0].resolved is True
    assert resolved.disposition == "revision_required"


def test_arbitration_receives_only_verdicts_in_the_selected_disagreement():
    verdicts = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="pass"),
        _verdict("model.fit", CriterionStatus.FAIL, suffix="fail", score=0.2),
        _verdict("model.novelty", CriterionStatus.PASS, suffix="unrelated"),
    ]
    initial = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(),
    )
    disputed_verdicts = verdicts[:2]
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_scoped_round_1",
        run_id=RUN_ID,
        round_id="round_1",
        panel_id=initial.panel_id,
        rubric_digest=_rubric().digest,
        disagreement_ids=[initial.disagreements[0].disagreement_id],
        original_verdict_ids=[item.verdict_id for item in disputed_verdicts],
        packet_digests=[item.packet_digest for item in disputed_verdicts],
        criterion_statuses={"model.fit": CriterionStatus.PASS},
        rationale="Only the two disputed model.fit verdicts are exposed.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:25:00+00:00",
    )

    resolved = ReviewAggregator().aggregate(
        _round(verdicts),
        _rubric(),
        [_check()],
        verdicts,
        _fact_report(),
        arbitration,
    )

    assert resolved.disposition == "passed"
    assert resolved.disagreements[0].resolved is True


def test_arbitration_pass_cannot_remove_a_blocking_hybrid_deterministic_failure():
    verdicts = [
        _verdict("model.fit", CriterionStatus.PASS, suffix="pass"),
        _verdict("model.fit", CriterionStatus.FAIL, suffix="fail", score=0.2),
    ]
    checks = [_check(), _hybrid_check(CriterionStatus.FAIL)]
    initial = ReviewAggregator().aggregate(
        _round(verdicts, deterministic=checks),
        _rubric(),
        checks,
        verdicts,
        _fact_report(),
    )
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_hybrid_check",
        run_id=RUN_ID,
        round_id="round_1",
        panel_id=initial.panel_id,
        rubric_digest=_rubric().digest,
        disagreement_ids=[initial.disagreements[0].disagreement_id],
        original_verdict_ids=[item.verdict_id for item in verdicts],
        packet_digests=[item.packet_digest for item in verdicts],
        criterion_statuses={"model.fit": CriterionStatus.PASS},
        rationale="The reviewer disagreement is resolved, not the failed constraint check.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:25:00+00:00",
    )

    resolved = ReviewAggregator().aggregate(
        _round(verdicts, deterministic=checks),
        _rubric(),
        checks,
        verdicts,
        _fact_report(),
        arbitration,
    )

    assert resolved.disagreements[0].resolved is True
    assert "model.fit" in resolved.blocking_criterion_ids
    assert resolved.disposition == "revision_required"
