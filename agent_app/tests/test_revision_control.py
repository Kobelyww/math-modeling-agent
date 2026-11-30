from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import RuntimeStatus
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.evidence_contracts import EvidencePacket
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore, GoalNode
from agent_app.runtime.review_contracts import (
    CriterionStatus,
    EvaluationMode,
    FactCheckItem,
    FactCheckReport,
    Materiality,
    ReviewCase,
    ReviewCaseState,
    ReviewFinding,
    ReviewPanelResult,
    ReviewPolicy,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)
from agent_app.runtime.review_ledger import ReviewLedger
from agent_app.runtime.revision import (
    RevisionCompilationError,
    RevisionRoundController,
    RevisionTaskCompiler,
)
from agent_app.runtime.revision_contracts import (
    RevisionRound,
    RevisionRoute,
    RevisionTask,
    RevisionTaskState,
)


RUN_ID = "run_revision_control"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _runtime(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    graph = ArtifactGraph(database, events, run_dir)
    goals = GoalGraphStore(database, events)
    ledger = ReviewLedger(database, events)
    return graph, goals, ledger, run_dir


def _artifact(
    graph: ArtifactGraph,
    run_dir: Path,
    *,
    path: str,
    kind: str,
    goal_id: str,
    content: str | None = None,
):
    target = run_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content or f"{kind}:{goal_id}", encoding="utf-8")
    return graph.register_file(
        RUN_ID,
        Path(path),
        kind,
        f"event_{kind}_{goal_id}",
        {"goal_id": goal_id},
    )


def _criterion(
    criterion_id: str,
    route: RevisionRoute,
) -> RubricCriterion:
    return RubricCriterion(
        criterion_id=criterion_id,
        title=criterion_id,
        requirement=f"Repair {criterion_id}.",
        reviewer_role="model_reviewer",
        evaluation_mode=EvaluationMode.HYBRID,
        weight=1.0,
        blocking=True,
        hard_veto=False,
        materiality=Materiality.MATERIAL,
        required_evidence_kinds=["markdown_block"],
        pass_rule=f"{criterion_id} is supported by current evidence.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route=route.value,
        affected_artifact_kinds=[
            "model",
            "experiment",
            "result",
            "claim",
            "section",
            "reference",
            "review",
            "package",
        ],
    )


def _rubric(criteria: list[RubricCriterion]) -> RubricDefinition:
    return RubricDefinition(
        rubric_id="rubric_revision_round_1",
        run_id=RUN_ID,
        round_number=1,
        version=1,
        problem_contract_digest=DIGEST_A,
        goal_graph_digest=DIGEST_B,
        project_type="cumcm",
        problem_types=["optimization"],
        criteria=criteria,
        policy=ReviewPolicy(),
        sources=["fixed:test"],
        rationale="Revision compiler fixture.",
        created_by_event_id="event_rubric_revision",
        created_at="2026-07-21T00:00:00+00:00",
    )


def _finding(
    criterion_id: str,
    route: RevisionRoute,
    targets,
    *,
    suffix: str = "a",
) -> ReviewFinding:
    return ReviewFinding(
        finding_id=f"finding_{criterion_id.replace('.', '_')}_{suffix}",
        criterion_id=criterion_id,
        status=CriterionStatus.FAIL,
        normalized_score=0.2,
        severity="error",
        materiality=Materiality.MATERIAL,
        confidence=0.9,
        locator_ids=[f"loc_{suffix}"],
        actionable_gap=f"Repair {criterion_id} without changing unrelated goals.",
        revision_route=route.value,
        affected_artifact_ids=[item.artifact_id for item in targets],
        affected_versions={item.artifact_id: item.version for item in targets},
    )


def _persist_panel(
    ledger: ReviewLedger,
    rubric: RubricDefinition,
    findings: list[ReviewFinding],
) -> ReviewPanelResult:
    ledger.save_rubric(rubric)
    round_record = ledger.start_round(
        ReviewRound(
            round_id="review_round_revision_1",
            run_id=RUN_ID,
            round_number=1,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=ReviewRoundState.REVIEWING,
            case_ids=["case_revision_model"],
            deterministic_results=[],
            blocked_roles=[],
            prior_round_id="",
            blocking_signature="",
            created_at="2026-07-21T00:00:00+00:00",
            updated_at="2026-07-21T00:10:00+00:00",
        )
    )
    packet = ledger.save_packet(
        EvidencePacket(
            packet_id="packet_revision_model",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id="case_revision_model",
            reviewer_role="model_reviewer",
            rubric_digest=rubric.digest,
            criterion_ids=[item.criterion_id for item in findings],
            locators=[],
            frozen_cells=[],
            claim_ids=[],
            excerpts={},
            token_budget=4000,
            created_by_event_id="event_packet_revision",
            created_at="2026-07-21T00:01:00+00:00",
        )
    )
    case = ledger.create_case(
        ReviewCase(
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
            created_at="2026-07-21T00:01:00+00:00",
            updated_at="2026-07-21T00:01:00+00:00",
        )
    )
    ledger.assign_case(case.case_id, "task_revision_review", case.reviewer_role)
    verdict = ledger.submit_verdict(
        ReviewerVerdict(
            verdict_id="verdict_revision_model",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id=case.case_id,
            reviewer_role=case.reviewer_role,
            model_route="deepseek-v4-pro",
            rubric_digest=rubric.digest,
            packet_digest=packet.digest,
            attempt=1,
            findings=findings,
            overall_status=CriterionStatus.FAIL,
            confidence=0.9,
            rationale="The persisted findings require bounded repair.",
            created_at="2026-07-21T00:05:00+00:00",
        ),
        "verdict:revision:model",
    )
    return ledger.save_panel_result(
        ReviewPanelResult(
            panel_id="panel_revision_round_1",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[],
            verdict_ids=[verdict.verdict_id],
            fact_report_id="fact_report_revision_round_1",
            blocking_criterion_ids=[item.criterion_id for item in findings],
            warning_ids=[],
            disagreements=[],
            disposition="revision_required",
            created_at="2026-07-21T00:10:00+00:00",
        )
    )


@pytest.mark.parametrize(
    ("criterion_id", "route", "target_kind", "invalidates"),
    [
        (
            "model.derivation",
            RevisionRoute.MODEL,
            "model",
            {"experiment", "result", "claim", "section", "review", "package"},
        ),
        (
            "experiment.reproducible",
            RevisionRoute.EXPERIMENT,
            "experiment",
            {"result", "claim", "section", "review", "package"},
        ),
        (
            "paper.numeric_copy",
            RevisionRoute.PAPER_VALUE,
            "claim",
            {"claim", "section", "review", "package"},
        ),
        (
            "paper.explanation",
            RevisionRoute.SECTION,
            "section",
            {"section", "review", "package"},
        ),
        (
            "fact.proposition",
            RevisionRoute.CLAIM,
            "claim",
            {"claim", "section", "reference", "review", "package"},
        ),
        (
            "paper.presentation",
            RevisionRoute.PRESENTATION,
            "section",
            {"section", "review", "package"},
        ),
    ],
)
def test_revision_route_is_minimal(
    tmp_path,
    criterion_id,
    route,
    target_kind,
    invalidates,
):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    target = _artifact(
        graph,
        run_dir,
        path=f"{target_kind}s/goal-a.txt",
        kind=target_kind,
        goal_id="goal-a",
    )
    unrelated = _artifact(
        graph,
        run_dir,
        path=f"{target_kind}s/goal-b.txt",
        kind=target_kind,
        goal_id="goal-b",
    )
    criterion = _criterion(criterion_id, route)
    panel = _persist_panel(
        ledger,
        _rubric([criterion]),
        [_finding(criterion_id, route, [target])],
    )

    tasks = RevisionTaskCompiler().compile(panel, _rubric([criterion]), graph)

    assert len(tasks) == 1
    assert tasks[0].route is route
    assert set(tasks[0].invalidation_kinds) == invalidates
    assert tasks[0].target_artifact_ids == [target.artifact_id]
    assert unrelated.artifact_id not in tasks[0].target_artifact_ids
    assert tasks[0].goal_id == "goal-a"
    assert tasks[0].target_versions == {target.artifact_id: target.version}
    assert tasks[0].target_digests == {target.artifact_id: target.digest}


def test_compiler_normalizes_legacy_action_label_to_frozen_route(tmp_path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    target = _artifact(
        graph,
        run_dir,
        path="models/goal-a.md",
        kind="model",
        goal_id="goal-a",
    )
    criterion = _criterion("model.derivation", RevisionRoute.MODEL)
    finding = replace(
        _finding("model.derivation", RevisionRoute.MODEL, [target]),
        revision_route="fix_goal_a_model_type",
    )
    panel = _persist_panel(ledger, _rubric([criterion]), [finding])

    tasks = RevisionTaskCompiler().compile(panel, _rubric([criterion]), graph)

    assert len(tasks) == 1
    assert tasks[0].route is RevisionRoute.MODEL


def test_compiler_ignores_global_evidence_when_resolving_target_goal(tmp_path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    model = _artifact(
        graph,
        run_dir,
        path="models/goal-a.md",
        kind="model",
        goal_id="goal-a",
    )
    global_contract = _artifact(
        graph,
        run_dir,
        path="contracts/problem.json",
        kind="problem_contract",
        goal_id="",
    )
    criterion = _criterion("model.derivation", RevisionRoute.MODEL)
    finding = _finding(
        "model.derivation",
        RevisionRoute.MODEL,
        [model, global_contract],
    )
    panel = _persist_panel(ledger, _rubric([criterion]), [finding])

    tasks = RevisionTaskCompiler().compile(panel, _rubric([criterion]), graph)

    assert len(tasks) == 1
    assert tasks[0].goal_id == "goal-a"
    assert tasks[0].target_artifact_ids == [model.artifact_id]


@pytest.mark.parametrize(
    "route,kind,path",
    [
        (RevisionRoute.MODEL, "model_contract", "contracts/models/goal-a.json"),
        (
            RevisionRoute.EXPERIMENT,
            "experiment_contract",
            "contracts/experiments/goal-a.json",
        ),
    ],
)
def test_compiler_accepts_native_contract_target_kinds(tmp_path, route, kind, path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    target = _artifact(
        graph,
        run_dir,
        path=path,
        kind=kind,
        goal_id="goal-a",
    )
    criterion = _criterion(f"{route.value}.validity", route)
    finding = _finding(criterion.criterion_id, route, [target])
    panel = _persist_panel(ledger, _rubric([criterion]), [finding])

    tasks = RevisionTaskCompiler().compile(panel, _rubric([criterion]), graph)

    assert len(tasks) == 1
    assert tasks[0].target_artifact_ids == [target.artifact_id]


def test_compiler_rejects_weaker_suggested_route_and_cross_goal_expansion(tmp_path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    goal_a = _artifact(
        graph,
        run_dir,
        path="models/goal-a.md",
        kind="model",
        goal_id="goal-a",
    )
    goal_b = _artifact(
        graph,
        run_dir,
        path="models/goal-b.md",
        kind="model",
        goal_id="goal-b",
    )
    criterion = _criterion("model.derivation", RevisionRoute.MODEL)
    weak = _finding("model.derivation", RevisionRoute.SECTION, [goal_a])
    weak_panel = _persist_panel(ledger, _rubric([criterion]), [weak])

    with pytest.raises(RevisionCompilationError, match="suggested route"):
        RevisionTaskCompiler().compile(weak_panel, _rubric([criterion]), graph)

    other_graph, _, other_ledger, other_run_dir = _runtime(tmp_path / "other")
    other_a = _artifact(
        other_graph,
        other_run_dir,
        path="models/goal-a.md",
        kind="model",
        goal_id="goal-a",
    )
    other_b = _artifact(
        other_graph,
        other_run_dir,
        path="models/goal-b.md",
        kind="model",
        goal_id="goal-b",
    )
    expanded = _finding(
        "model.derivation",
        RevisionRoute.MODEL,
        [other_a, other_b],
    )
    expanded_panel = _persist_panel(
        other_ledger,
        _rubric([criterion]),
        [expanded],
    )
    with pytest.raises(RevisionCompilationError, match="goal branches"):
        RevisionTaskCompiler().compile(
            expanded_panel,
            _rubric([criterion]),
            other_graph,
        )
    assert goal_a.artifact_id != goal_b.artifact_id


def test_compiler_projects_material_fact_report_item_to_current_claim_task(tmp_path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    claim = _artifact(
        graph,
        run_dir,
        path="claims/goal-a.json",
        kind="claim",
        goal_id="goal-a",
        content='{"claim_id":"claim_method"}',
    )
    claim_metadata = dict(claim.metadata)
    claim_metadata["claim_ids"] = ["claim_method"]
    with graph.database.transaction() as connection:
        connection.execute(
            "UPDATE artifacts SET metadata_json = ? WHERE artifact_id = ?",
            (json.dumps(claim_metadata, sort_keys=True), claim.artifact_id),
        )
    claim = graph.current(RUN_ID, claim.logical_path)
    assert claim is not None
    model_criterion = _criterion("model.context", RevisionRoute.MODEL)
    fact_criterion = _criterion("fact.proposition", RevisionRoute.CLAIM)
    rubric = _rubric([model_criterion, fact_criterion])
    ledger.save_rubric(rubric)
    round_record = ledger.start_round(
        ReviewRound(
            round_id="review_round_revision_1",
            run_id=RUN_ID,
            round_number=1,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=ReviewRoundState.REVIEWING,
            case_ids=["case_model", "case_fact"],
            deterministic_results=[],
            blocked_roles=[],
            prior_round_id="",
            blocking_signature="",
            created_at="2026-07-21T00:00:00+00:00",
            updated_at="2026-07-21T00:10:00+00:00",
        )
    )
    packets = {}
    cases = {}
    for case_id, role, criterion_ids, claim_ids in (
        ("case_model", "model_reviewer", ["model.context"], []),
        ("case_fact", "fact_checker", ["fact.proposition"], ["claim_method"]),
    ):
        packet = ledger.save_packet(
            EvidencePacket(
                packet_id=f"packet_{case_id}",
                run_id=RUN_ID,
                round_id=round_record.round_id,
                case_id=case_id,
                reviewer_role=role,
                rubric_digest=rubric.digest,
                criterion_ids=criterion_ids,
                locators=[],
                frozen_cells=[],
                claim_ids=claim_ids,
                excerpts={},
                token_budget=2000,
                created_by_event_id=f"event_packet_{case_id}",
                created_at="2026-07-21T00:01:00+00:00",
            )
        )
        case = ledger.create_case(
            ReviewCase(
                case_id=case_id,
                run_id=RUN_ID,
                round_id=round_record.round_id,
                reviewer_role=role,
                criterion_ids=criterion_ids,
                packet_id=packet.packet_id,
                packet_digest=packet.digest,
                state=ReviewCaseState.PREPARED,
                assigned_task_id="",
                attempt_count=0,
                created_at="2026-07-21T00:01:00+00:00",
                updated_at="2026-07-21T00:01:00+00:00",
            )
        )
        ledger.assign_case(case.case_id, f"task_{case_id}", role)
        packets[role] = packet
        cases[role] = case
    model_verdict = ledger.submit_verdict(
        ReviewerVerdict(
            verdict_id="verdict_model_context",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id=cases["model_reviewer"].case_id,
            reviewer_role="model_reviewer",
            model_route="deepseek-v4-pro",
            rubric_digest=rubric.digest,
            packet_digest=packets["model_reviewer"].digest,
            attempt=1,
            findings=[
                ReviewFinding(
                    finding_id="finding_model_context",
                    criterion_id="model.context",
                    status=CriterionStatus.PASS,
                    normalized_score=0.9,
                    severity="info",
                    materiality=Materiality.MATERIAL,
                    confidence=0.9,
                    locator_ids=[],
                    actionable_gap="",
                    revision_route="",
                    affected_artifact_ids=[],
                    affected_versions={},
                )
            ],
            overall_status=CriterionStatus.PASS,
            confidence=0.9,
            rationale="The model context passes.",
            created_at="2026-07-21T00:05:00+00:00",
        ),
        "verdict:model-context",
    )
    fact_report = ledger.save_fact_report(
        FactCheckReport(
            report_id="fact_report_revision",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id=cases["fact_checker"].case_id,
            rubric_digest=rubric.digest,
            packet_digest=packets["fact_checker"].digest,
            items=[
                FactCheckItem(
                    claim_id="claim_method",
                    materiality=Materiality.MATERIAL,
                    status=CriterionStatus.UNVERIFIABLE,
                    bibliography_status=CriterionStatus.PASS,
                    proposition_status=CriterionStatus.UNVERIFIABLE,
                    locator_ids=[],
                    message="The source does not expose proposition support.",
                )
            ],
            created_at="2026-07-21T00:06:00+00:00",
        ),
        "fact-report:revision",
    )
    panel = ledger.save_panel_result(
        ReviewPanelResult(
            panel_id="panel_revision_round_1",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[],
            verdict_ids=[model_verdict.verdict_id],
            fact_report_id=fact_report.report_id,
            blocking_criterion_ids=["fact.proposition"],
            warning_ids=[],
            disagreements=[],
            disposition="revision_required",
            created_at="2026-07-21T00:10:00+00:00",
        )
    )

    tasks = RevisionTaskCompiler().compile(panel, rubric, graph)

    assert len(tasks) == 1
    assert tasks[0].route is RevisionRoute.CLAIM
    assert tasks[0].target_artifact_ids == [claim.artifact_id]
    assert tasks[0].finding_ids[0].startswith("fact_")


def test_compiler_builds_goal_dependencies_and_ready_returns_parallel_work(tmp_path):
    graph, goals, ledger, run_dir = _runtime(tmp_path)
    source = _artifact(
        graph,
        run_dir,
        path="contracts/problem.json",
        kind="problem_contract",
        goal_id="root",
        content=json.dumps({"project_type": "cumcm"}),
    )
    goals.save(
        GoalGraph(
            run_id=RUN_ID,
            revision=1,
            nodes=[
                GoalNode(
                    goal_id="goal-a",
                    title="A",
                    objective="Solve A.",
                    dependencies=[],
                    required_data=[],
                    acceptance_criteria=["A passes."],
                    expected_artifacts=[Path("models/goal-a.md")],
                ),
                GoalNode(
                    goal_id="goal-b",
                    title="B",
                    objective="Solve B.",
                    dependencies=[],
                    required_data=[],
                    acceptance_criteria=["B passes."],
                    expected_artifacts=[Path("models/goal-b.md")],
                ),
                GoalNode(
                    goal_id="goal-c",
                    title="C",
                    objective="Solve C from A.",
                    dependencies=["goal-a"],
                    required_data=[],
                    acceptance_criteria=["C passes."],
                    expected_artifacts=[Path("models/goal-c.md")],
                ),
            ],
            source_artifact_id=source.artifact_id,
            source_digest=source.digest,
        )
    )
    artifacts = {
        goal_id: _artifact(
            graph,
            run_dir,
            path=f"models/{goal_id}.md",
            kind="model",
            goal_id=goal_id,
        )
        for goal_id in ("goal-a", "goal-b", "goal-c")
    }
    criteria = [
        _criterion(f"model.{goal_id}", RevisionRoute.MODEL)
        for goal_id in artifacts
    ]
    findings = [
        _finding(
            criterion.criterion_id,
            RevisionRoute.MODEL,
            [artifacts[goal_id]],
            suffix=goal_id,
        )
        for criterion, goal_id in zip(criteria, artifacts)
    ]
    rubric = _rubric(criteria)
    panel = _persist_panel(ledger, rubric, findings)
    compiler = RevisionTaskCompiler()

    tasks = list(compiler.compile(panel, rubric, graph))
    by_goal = {task.goal_id: task for task in tasks}

    assert by_goal["goal-a"].prerequisite_task_ids == []
    assert by_goal["goal-b"].prerequisite_task_ids == []
    assert by_goal["goal-c"].prerequisite_task_ids == [by_goal["goal-a"].task_id]
    current_ids = {artifact.artifact_id for artifact in artifacts.values()}
    assert {task.goal_id for task in compiler.ready(tasks, set(), current_ids)} == {
        "goal-a",
        "goal-b",
    }
    assert {
        task.goal_id
        for task in compiler.ready(
            tasks,
            {by_goal["goal-a"].task_id},
            current_ids,
        )
    } == {"goal-b", "goal-c"}


def test_verify_requires_changed_current_replacements_for_every_target(tmp_path):
    graph, _, ledger, run_dir = _runtime(tmp_path)
    target = _artifact(
        graph,
        run_dir,
        path="models/goal-a.md",
        kind="model",
        goal_id="goal-a",
    )
    criterion = _criterion("model.derivation", RevisionRoute.MODEL)
    rubric = _rubric([criterion])
    panel = _persist_panel(
        ledger,
        rubric,
        [_finding("model.derivation", RevisionRoute.MODEL, [target])],
    )
    compiler = RevisionTaskCompiler()
    claimed = replace(
        compiler.compile(panel, rubric, graph)[0],
        state=RevisionTaskState.CLAIMED,
    )
    path = run_dir / target.logical_path
    path.write_text("repaired derivation", encoding="utf-8")
    replacement, _ = graph.register_replacement(
        RUN_ID,
        target.logical_path,
        target.kind,
        "event_revision_model",
        "revision task replaced the model",
        expected_artifact_id=target.artifact_id,
        expected_version=target.version,
    )

    completed = compiler.verify(claimed, [replacement])
    failed = compiler.verify(claimed, [target])

    assert completed.state is RevisionTaskState.COMPLETED
    assert failed.state is RevisionTaskState.FAILED


def _task(*, round_id: str, state: RevisionTaskState = RevisionTaskState.PENDING):
    return RevisionTask(
        task_id=f"task_{round_id}",
        run_id=RUN_ID,
        round_id=round_id,
        goal_id="goal-a",
        finding_ids=["finding_model"],
        route=RevisionRoute.MODEL,
        specialist_role="model_strategist",
        target_artifact_ids=["artifact_model"],
        target_versions={"artifact_model": 1},
        read_scopes=["/workspace/models/goal-a.md"],
        write_scopes=["/workspace/models/goal-a.md"],
        prerequisite_task_ids=[],
        acceptance_conditions=["The derivation passes."],
        invalidation_kinds=["experiment", "result", "claim", "section", "review", "package"],
        blocking=True,
        budget_account="tokens",
        budget_amount=2000,
        state=state,
        idempotency_key=f"revision:{round_id}",
        prerequisite_artifact_ids=[],
        target_digests={"artifact_model": DIGEST_A},
    )


def test_reconcile_attempts_creates_a_new_task_for_terminal_failure():
    compiler = RevisionTaskCompiler()
    baseline = _task(round_id="round_retry")
    failed = replace(baseline, state=RevisionTaskState.FAILED)

    active, created, retry_origins = compiler.reconcile_attempts(
        [baseline],
        [failed],
    )

    assert len(active) == len(created) == 1
    assert active[0] == created[0]
    assert active[0].state is RevisionTaskState.PENDING
    assert active[0].task_id != failed.task_id
    assert active[0].idempotency_key != failed.idempotency_key
    assert retry_origins == {active[0].task_id: failed.task_id}


def test_reconcile_attempts_remaps_dependencies_to_retry_tasks():
    compiler = RevisionTaskCompiler()
    first = _task(round_id="round_retry_graph")
    second = replace(
        first,
        task_id="task_round_retry_graph_second",
        goal_id="goal-b",
        finding_ids=["finding_second"],
        target_artifact_ids=["artifact_second"],
        target_versions={"artifact_second": 1},
        target_digests={"artifact_second": DIGEST_B},
        prerequisite_task_ids=[first.task_id],
        idempotency_key="revision:round_retry_graph:second",
    )

    active, created, _ = compiler.reconcile_attempts(
        [first, second],
        [
            replace(first, state=RevisionTaskState.FAILED),
            replace(second, state=RevisionTaskState.FAILED),
        ],
    )

    by_goal = {task.goal_id: task for task in active}
    assert len(created) == 2
    assert by_goal["goal-b"].prerequisite_task_ids == [by_goal["goal-a"].task_id]


def _revision_round(
    number: int,
    *,
    blocking_before: dict[str, str],
    blocking_after: dict[str, str],
    state: RevisionTaskState = RevisionTaskState.COMPLETED,
) -> RevisionRound:
    round_id = f"round_{number}"
    return RevisionRound(
        revision_round_id=f"revision_round_{number}",
        run_id=RUN_ID,
        round_id=round_id,
        round_number=number,
        starting_versions={"artifact_model": 1},
        rubric_digest=DIGEST_B,
        review_case_ids=[f"case_{number}"],
        tasks=[_task(round_id=round_id, state=state)],
        blocking_before=blocking_before,
        blocking_after=blocking_after,
        score_trajectory=[0.2, 0.3],
        disposition="completed" if not blocking_after else "in_progress",
    )


@pytest.mark.parametrize(
    ("current", "history", "evidence_available", "budget_available", "reason"),
    [
        (
            _revision_round(
                3,
                blocking_before={"model.derivation": "fail"},
                blocking_after={"model.derivation": "fail"},
            ),
            [],
            True,
            True,
            "round_limit",
        ),
        (
            _revision_round(
                2,
                blocking_before={"model.derivation": "fail"},
                blocking_after={"model.derivation": "fail"},
            ),
            [
                _revision_round(
                    1,
                    blocking_before={"model.derivation": "fail"},
                    blocking_after={"model.derivation": "fail"},
                )
            ],
            True,
            True,
            "repeated_blocking_signature",
        ),
        (
            _revision_round(
                1,
                blocking_before={"model.derivation": "fail"},
                blocking_after={"model.derivation": "fail"},
            ),
            [],
            False,
            True,
            "evidence_unavailable",
        ),
        (
            _revision_round(
                1,
                blocking_before={"model.derivation": "fail"},
                blocking_after={"model.derivation": "fail"},
            ),
            [],
            True,
            False,
            "budget_exhausted",
        ),
    ],
)
def test_revision_round_controller_stops_with_explicit_partial_reasons(
    current,
    history,
    evidence_available,
    budget_available,
    reason,
):
    decision = RevisionRoundController().evaluate(
        current,
        history,
        evidence_available=evidence_available,
        budget_available=budget_available,
    )

    assert decision.stop is True
    assert decision.runtime_status is RuntimeStatus.PARTIAL
    assert reason in decision.reason_codes
    assert not hasattr(decision, "next_tool")


def test_revision_round_controller_continues_only_when_blocking_set_shrinks():
    current = _revision_round(
        1,
        blocking_before={
            "model.derivation": "fail",
            "paper.explanation": "limited",
        },
        blocking_after={"paper.explanation": "limited"},
    )

    decision = RevisionRoundController().evaluate(
        current,
        [],
        evidence_available=True,
        budget_available=True,
    )

    assert decision.stop is False
    assert decision.runtime_status is RuntimeStatus.REVISION_REQUIRED
    assert decision.reason_codes == []
