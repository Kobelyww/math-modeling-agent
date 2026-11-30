from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.evidence_contracts import EvidencePacket
from agent_app.runtime.evidence_verification import LocalEvidenceVerifier
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore, GoalNode
from agent_app.runtime.review_contracts import ReviewCaseState
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    FactCheckItem,
    FactCheckReport,
    Materiality,
    ReviewFinding,
    ReviewCase,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
)
from agent_app.runtime.review_control import (
    ReviewAccessError,
    ReviewControlPlane,
)
from agent_app.runtime.review_ledger import ReviewLedger, ReviewLedgerConflict
from agent_app.runtime.review_rubric import RubricService, RubricServiceError


def test_rubric_problem_identity_infers_dynamic_subproblem_type_fields():
    artifact = SimpleNamespace(metadata={})
    payload = {
        "project_type": "cumcm",
        "subproblems": [
            {
                "primary_type": "statistics",
                "secondary_types": ["sampling_test"],
            },
            {
                "problem_type": "optimization",
                "secondary_types": ["simulation", "statistics"],
            },
        ],
    }

    project_type, problem_types = RubricService._problem_identity(
        artifact,
        payload,
    )

    assert project_type == "cumcm"
    assert problem_types == [
        "statistics",
        "sampling_test",
        "optimization",
        "simulation",
    ]


def test_rubric_problem_identity_falls_back_for_unclassified_generic_problem():
    artifact = SimpleNamespace(metadata={})

    _, problem_types = RubricService._problem_identity(
        artifact,
        {"project_type": "research", "subproblems": [{"id": "q1"}]},
    )

    assert problem_types == ["general_modeling"]


RUN_ID = "run_review_control"


def _node(goal_id: str, *, criteria: list[str], dependencies: list[str] | None = None):
    return GoalNode(
        goal_id=goal_id,
        title=f"Goal {goal_id}",
        objective=f"Solve {goal_id} with current evidence.",
        dependencies=dependencies or [],
        required_data=[Path(f"inputs/{goal_id}.csv")],
        acceptance_criteria=criteria,
        expected_artifacts=[Path(f"results/{goal_id}.csv")],
    )


def _goal_graph(source_artifact, *, revision: int = 1) -> GoalGraph:
    return GoalGraph(
        run_id=RUN_ID,
        revision=revision,
        nodes=[
            _node(
                "forecast-demand.v2",
                criteria=[
                    "Forecast error is reported on held-out data.",
                    "The forecast can be reproduced from the declared entrypoint.",
                ],
            ),
            _node(
                "allocate-crews",
                criteria=["The allocation satisfies every capacity constraint."],
                dependencies=["forecast-demand.v2"],
            ),
        ],
        source_artifact_id=source_artifact.artifact_id,
        source_digest=source_artifact.digest,
    )


def _write(run_dir: Path, relative_path: str, content: str) -> Path:
    path = run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _locator_spec(kind: str, selector: dict, *, role: str, unit: str = "") -> dict:
    return {
        "locator_kind": kind,
        "selector": selector,
        "unit": unit,
        "display_precision": 2 if kind == "csv_cell" else None,
        "evidence_role": role,
    }


def _register_artifact(
    graph: ArtifactGraph,
    run_dir: Path,
    *,
    path: str,
    kind: str,
    content: str,
    locator_specs: list[dict],
    metadata: dict | None = None,
):
    _write(run_dir, path, content)
    return graph.register_file(
        RUN_ID,
        Path(path),
        kind,
        f"event_{kind}",
        {
            "locator_specs": locator_specs,
            **(metadata or {}),
        },
    )


def _runtime(tmp_path, *, include_result: bool = True, contract_kinds: bool = False):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    graph = ArtifactGraph(database, events, run_dir)
    goals = GoalGraphStore(database, events)
    ledger = ReviewLedger(database, events)

    problem_payload = {
        "project_type": "cumcm",
        "problem_types": ["prediction", "optimization"],
        "subproblems": [
            {"id": "forecast-demand.v2", "problem_type": "prediction"},
            {"id": "allocate-crews", "problem_type": "optimization"},
        ],
    }
    problem = _register_artifact(
        graph,
        run_dir,
        path="contracts/problem_contract.json",
        kind="problem_contract",
        content=json.dumps(problem_payload),
        locator_specs=[
            _locator_spec(
                "json_pointer",
                {"pointer": "/subproblems/0"},
                role="problem_identity",
            )
        ],
        metadata={
            "project_type": "cumcm",
            "problem_types": ["prediction", "optimization"],
        },
    )
    goals.save(_goal_graph(problem))
    artifacts = {"problem_contract": problem}
    artifacts["model"] = _register_artifact(
        graph,
        run_dir,
        path="models/forecast.md",
        kind="model_contract" if contract_kinds else "model",
        content="Objective: minimize forecast loss. {#formula_forecast_objective}\n",
        locator_specs=[
            _locator_spec(
                "formula_id",
                {"id": "formula_forecast_objective"},
                role="model_formulation",
            )
        ],
    )
    artifacts["experiment"] = _register_artifact(
        graph,
        run_dir,
        path="experiments/forecast.json",
        kind="experiment_contract" if contract_kinds else "experiment",
        content='{"entrypoint":"src/forecast.py:run","seed":7}',
        locator_specs=[
            _locator_spec(
                "json_pointer",
                {"pointer": "/entrypoint"},
                role="experiment_reproducibility",
            )
        ],
    )
    if include_result:
        artifacts["frozen_result"] = _register_artifact(
            graph,
            run_dir,
            path="results/forecast.csv",
            kind="frozen_result",
            content="case,objective_value\nbase,123.456\n",
            locator_specs=[
                _locator_spec(
                    "csv_cell",
                    {
                        "row_key_column": "case",
                        "row_key": "base",
                        "column": "objective_value",
                    },
                    role="material_result",
                    unit="yuan",
                )
            ],
            metadata={
                "result_set_id": "result_set_forecast",
                "table_id": "table_forecast_results",
                "column_types": {"objective_value": "decimal"},
            },
        )
    artifacts["claim"] = _register_artifact(
        graph,
        run_dir,
        path="claims/forecast.json",
        kind="claim",
        content='{"claims":[{"claim_id":"claim_forecast"}]}',
        locator_specs=[
            _locator_spec(
                "json_pointer",
                {"pointer": "/claims/0"},
                role="claim_identity",
            )
        ],
        metadata={"claim_ids": ["claim_forecast"]},
    )
    artifacts["section"] = _register_artifact(
        graph,
        run_dir,
        path="paper/sections/20_forecast.md",
        kind="section",
        content="# Forecast Results\n\nThe current result is reported with evidence.\n",
        locator_specs=[
            _locator_spec(
                "markdown_block",
                {"heading": "Forecast Results", "paragraph_index": 0},
                role="paper_explanation",
            )
        ],
        metadata={"claim_ids": ["claim_forecast"]},
    )

    rubric_service = RubricService(
        goal_graph_store=goals,
        artifact_graph=graph,
        review_ledger=ledger,
    )
    control = ReviewControlPlane(
        review_ledger=ledger,
        rubric_service=rubric_service,
        artifact_graph=graph,
        goal_graph_store=goals,
        evidence_verifier=LocalEvidenceVerifier(RUN_ID, graph),
    )
    return control, rubric_service, ledger, goals, graph, run_dir, artifacts


def _packet_for_case(ledger: ReviewLedger, case_id: str) -> EvidencePacket:
    with ledger.database.connection() as connection:
        row = connection.execute(
            """
            SELECT packets.payload_json
            FROM review_packets AS packets
            JOIN review_cases AS cases ON cases.packet_id = packets.packet_id
            WHERE cases.review_case_id = ?
            """,
            (case_id,),
        ).fetchone()
    assert row is not None
    return EvidencePacket.from_json_dict(json.loads(row["payload_json"]))


def _verdict_for_case(
    case,
    packet: EvidencePacket,
    rubric_digest: str,
    *,
    verdict_id: str = "verdict_model_round_1",
    reviewer_role: str | None = None,
    packet_digest: str | None = None,
    finding_criterion_ids: list[str] | None = None,
    failing_locator_ids: list[str] | None = None,
    rationale: str = "The assigned criteria pass against the bounded packet.",
) -> ReviewerVerdict:
    criterion_ids = finding_criterion_ids or list(case.criterion_ids)
    findings = []
    for index, criterion_id in enumerate(criterion_ids):
        failing = index == 0 and failing_locator_ids is not None
        findings.append(
            ReviewFinding(
                finding_id=f"finding_{verdict_id}_{index}",
                criterion_id=criterion_id,
                status=CriterionStatus.FAIL if failing else CriterionStatus.PASS,
                normalized_score=0.2 if failing else 0.9,
                severity="error" if failing else "info",
                materiality=Materiality.MATERIAL,
                confidence=0.9,
                locator_ids=list(failing_locator_ids or []) if failing else [],
                actionable_gap="Repair the unsupported claim." if failing else "",
                revision_route="model" if failing else "",
                affected_artifact_ids=[],
                affected_versions={},
            )
        )
    return ReviewerVerdict(
        verdict_id=verdict_id,
        run_id=case.run_id,
        round_id=case.round_id,
        case_id=case.case_id,
        reviewer_role=reviewer_role or case.reviewer_role,
        model_route="deepseek-v4-pro",
        rubric_digest=rubric_digest,
        packet_digest=packet_digest or packet.digest,
        attempt=case.attempt_count + 1,
        findings=findings,
        overall_status=(
            CriterionStatus.FAIL
            if failing_locator_ids is not None
            else CriterionStatus.PASS
        ),
        confidence=0.9,
        rationale=rationale,
        created_at="2026-07-21T00:30:00+00:00",
    )


def _fact_report_for_case(
    case,
    packet: EvidencePacket,
    rubric_digest: str,
    *,
    report_id: str = "fact_report_round_1",
) -> FactCheckReport:
    return FactCheckReport(
        report_id=report_id,
        run_id=case.run_id,
        round_id=case.round_id,
        case_id=case.case_id,
        rubric_digest=rubric_digest,
        packet_digest=packet.digest,
        items=[
            FactCheckItem(
                claim_id=packet.claim_ids[0],
                materiality=Materiality.MATERIAL,
                status=CriterionStatus.PASS,
                bibliography_status=CriterionStatus.PASS,
                proposition_status=CriterionStatus.PASS,
                locator_ids=[packet.locators[0].locator_id],
                message="The claim identity and proposition support are current.",
            )
        ],
        created_at="2026-07-21T00:31:00+00:00",
    )


def _submit_round_outputs(
    control: ReviewControlPlane,
    ledger: ReviewLedger,
    preparation,
    *,
    failing_role: str = "",
) -> None:
    for case in preparation.ready_cases:
        task_id = f"task_{case.reviewer_role}"
        packet = _packet_for_case(ledger, case.case_id)
        control.assign_case(case.case_id, task_id, case.reviewer_role)
        if case.reviewer_role == "fact_checker":
            control.submit_fact_report(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=case.reviewer_role,
                packet_digest=packet.digest,
                report=_fact_report_for_case(
                    case,
                    packet,
                    preparation.rubric.digest,
                ),
                idempotency_key="fact-report:round1",
            )
            continue
        control.submit_verdict(
            case_id=case.case_id,
            task_id=task_id,
            reviewer_role=case.reviewer_role,
            packet_digest=packet.digest,
            verdict=_verdict_for_case(
                case,
                packet,
                preparation.rubric.digest,
                verdict_id=f"verdict_{case.reviewer_role}_round_1",
                failing_locator_ids=(
                    [packet.locators[0].locator_id]
                    if case.reviewer_role == failing_role
                    else None
                ),
            ),
            idempotency_key=f"verdict:{case.reviewer_role}:round1",
        )


def _disputed_runtime(tmp_path):
    control, service, ledger, _, _, run_dir, artifacts = _runtime(tmp_path)
    rubric = service.freeze(RUN_ID, 1)
    round_record = ledger.start_round(
        ReviewRound(
            round_id="round_disputed",
            run_id=RUN_ID,
            round_number=1,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=ReviewRoundState.REVIEWING,
            case_ids=[
                "case_disputed_model",
                "case_disputed_paper",
                "case_disputed_fact",
                "case_1_review_arbiter",
                "case_1_final_verifier",
            ],
            deterministic_results=[],
            blocked_roles=[],
            prior_round_id="",
            blocking_signature="",
            created_at="2026-07-21T00:00:00+00:00",
            updated_at="2026-07-21T00:20:00+00:00",
        )
    )
    model_locators, model_error = control._artifact_locators(
        "model_reviewer",
        artifacts["model"],
    )
    claim_locators, claim_error = control._artifact_locators(
        "fact_checker",
        artifacts["claim"],
    )
    assert model_error is None and claim_error is None

    specifications = (
        (
            "case_disputed_model",
            "model_reviewer",
            ["model.formulation"],
            model_locators,
            [],
        ),
        (
            "case_disputed_paper",
            "paper_reviewer",
            ["model.formulation"],
            model_locators,
            [],
        ),
        (
            "case_disputed_fact",
            "fact_checker",
            ["fact.proposition"],
            claim_locators,
            ["claim_forecast"],
        ),
    )
    cases = {}
    packets = {}
    for case_id, role, criterion_ids, locators, claim_ids in specifications:
        packet = EvidencePacket(
            packet_id=f"packet_{case_id}",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id=case_id,
            reviewer_role=role,
            rubric_digest=rubric.digest,
            criterion_ids=criterion_ids,
            locators=locators,
            frozen_cells=[],
            claim_ids=claim_ids,
            excerpts={locator.locator_id: "Current bounded evidence." for locator in locators},
            token_budget=2000,
            created_by_event_id=f"event_packet_{case_id}",
            created_at="2026-07-21T00:05:00+00:00",
        )
        case = ReviewCase(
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
            created_at="2026-07-21T00:05:00+00:00",
            updated_at="2026-07-21T00:05:00+00:00",
        )
        ledger.save_packet(packet)
        cases[role] = ledger.create_case(case)
        packets[role] = packet

    verdicts = []
    for role, failing in (("model_reviewer", False), ("paper_reviewer", True)):
        case = cases[role]
        packet = packets[role]
        task_id = f"task_{role}"
        control.assign_case(case.case_id, task_id, role)
        verdicts.append(
            control.submit_verdict(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=role,
                packet_digest=packet.digest,
                verdict=_verdict_for_case(
                    case,
                    packet,
                    rubric.digest,
                    verdict_id=f"verdict_disputed_{role}",
                    failing_locator_ids=(
                        [packet.locators[0].locator_id] if failing else None
                    ),
                ),
                idempotency_key=f"verdict:disputed:{role}",
            )
        )

    fact_case = cases["fact_checker"]
    fact_packet = packets["fact_checker"]
    control.assign_case(
        fact_case.case_id,
        "task_disputed_fact",
        "fact_checker",
    )
    control.submit_fact_report(
        case_id=fact_case.case_id,
        task_id="task_disputed_fact",
        reviewer_role="fact_checker",
        packet_digest=fact_packet.digest,
        report=_fact_report_for_case(fact_case, fact_packet, rubric.digest),
        idempotency_key="fact-report:disputed",
    )
    observation = control.aggregate_round(round_record.round_id)
    assert observation.panel_result.disposition == "arbitration_required"
    return (
        control,
        ledger,
        run_dir,
        artifacts,
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
    )


def _arbitration_for(
    rubric,
    round_record,
    packets,
    verdicts,
    observation,
    *,
    arbitration_id: str = "arbitration_disputed_round",
    criterion_id: str = "model.formulation",
) -> ArbitrationVerdict:
    disagreement = observation.panel_result.disagreements[0]
    return ArbitrationVerdict(
        arbitration_id=arbitration_id,
        run_id=RUN_ID,
        round_id=round_record.round_id,
        panel_id=observation.panel_result.panel_id,
        rubric_digest=rubric.digest,
        disagreement_ids=[disagreement.disagreement_id],
        original_verdict_ids=[verdict.verdict_id for verdict in verdicts],
        packet_digests=[
            packets[verdict.reviewer_role].digest for verdict in verdicts
        ],
        criterion_statuses={criterion_id: CriterionStatus.PASS},
        rationale="The frozen evidence supports the passing interpretation.",
        unresolved_criterion_ids=[],
        created_at="2026-07-21T00:40:00+00:00",
    )


def test_rubric_freezes_fixed_role_and_goal_acceptance_criteria(tmp_path):
    _, service, _, _, _, _, _ = _runtime(tmp_path)

    rubric = service.freeze(run_id=RUN_ID, round_number=1)
    replay = service.freeze(run_id=RUN_ID, round_number=1)

    assert replay == rubric
    assert {item.reviewer_role for item in rubric.criteria} >= {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    }
    assert all("forecast-demand" not in item.criterion_id for item in rubric.criteria)
    assert all("allocate-crews" not in item.criterion_id for item in rubric.criteria)
    assert len(
        [
            item
            for item in rubric.criteria
            if item.criterion_id.startswith("goal.acceptance.")
        ]
    ) == 3
    hard_gates = [item for item in rubric.criteria if item.hard_veto]
    assert hard_gates
    assert all(item.blocking for item in hard_gates)


def test_changed_problem_and_goal_digest_require_a_new_rubric_round(tmp_path):
    _, service, _, goals, graph, run_dir, _ = _runtime(tmp_path)
    first = service.freeze(run_id=RUN_ID, round_number=1)
    problem_path = run_dir / "contracts" / "problem_contract.json"
    payload = json.loads(problem_path.read_text(encoding="utf-8"))
    payload["problem_types"].append("statistics")
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    replacement = graph.register_file(
        RUN_ID,
        Path("contracts/problem_contract.json"),
        "problem_contract",
        "event_problem_contract_v2",
        {
            "locator_specs": [
                _locator_spec(
                    "json_pointer",
                    {"pointer": "/subproblems/0"},
                    role="problem_identity",
                )
            ],
            "project_type": "cumcm",
            "problem_types": ["prediction", "optimization", "statistics"],
        },
    )
    goals.save(_goal_graph(replacement, revision=2))

    with pytest.raises(RubricServiceError, match="new review round"):
        service.freeze(run_id=RUN_ID, round_number=1)
    second = service.freeze(run_id=RUN_ID, round_number=2)

    assert second.problem_contract_digest == replacement.digest
    assert second.goal_graph_digest != first.goal_graph_digest
    assert second.version == 2


def test_prepare_round_builds_mutually_isolated_role_packets(tmp_path):
    control, _, ledger, _, _, _, artifacts = _runtime(tmp_path)

    preparation = control.prepare_round(RUN_ID)

    assert {case.reviewer_role for case in preparation.ready_cases} == {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    }
    assert preparation.blocked_roles == []
    assert "next_tool" not in preparation.to_json_dict()
    artifact_kind_by_id = {
        artifact.artifact_id: kind for kind, artifact in artifacts.items()
    }
    expected_kinds = {
        "model_reviewer": {"problem_contract", "model"},
        "experiment_reviewer": {"experiment", "frozen_result"},
        "paper_reviewer": {"frozen_result", "claim", "section"},
        "fact_checker": {"claim"},
    }
    for case in preparation.ready_cases:
        packet = _packet_for_case(ledger, case.case_id)
        assert set(packet.criterion_ids) == {
            criterion.criterion_id
            for criterion in preparation.rubric.criteria
            if criterion.reviewer_role == case.reviewer_role
            and criterion.evaluation_mode.value != "deterministic"
        }
        assert {
            artifact_kind_by_id[locator.artifact_id] for locator in packet.locators
        } <= expected_kinds[case.reviewer_role]
        assert packet.token_budget <= 8000


def test_missing_result_blocks_only_result_dependent_reviewers(tmp_path):
    control, _, _, _, _, _, _ = _runtime(tmp_path, include_result=False)

    preparation = control.prepare_round(RUN_ID)

    assert set(preparation.blocked_roles) == {
        "experiment_reviewer",
        "paper_reviewer",
    }
    assert {case.reviewer_role for case in preparation.ready_cases} == {
        "model_reviewer",
        "fact_checker",
    }
    assert any(
        result.status == "fail" and "missing_artifact:frozen_result" in result.observed_value
        for result in preparation.deterministic_results
    )
    assert "missing_artifact:frozen_result" in preparation.revision_candidate_codes


def test_native_contract_artifact_kinds_are_reviewable(tmp_path):
    control, _, _, _, _, _, _ = _runtime(tmp_path, contract_kinds=True)

    preparation = control.prepare_round(RUN_ID)

    assert preparation.blocked_roles == []
    assert {case.reviewer_role for case in preparation.ready_cases} == {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    }


def test_aggregate_round_reports_preflight_blocked_roles(tmp_path):
    control, _, _, _, _, _, _ = _runtime(tmp_path, include_result=False)
    preparation = control.prepare_round(RUN_ID)

    with pytest.raises(ReviewAccessError, match="preflight-blocked roles") as error:
        control.aggregate_round(preparation.round_record.round_id)

    assert "experiment_reviewer" in str(error.value)
    assert "missing_artifact:frozen_result" in str(error.value)


def test_assigned_packet_read_is_bound_to_case_task_role_and_digest(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "paper_reviewer"
    )
    packet = _packet_for_case(ledger, case.case_id)
    assigned = control.assign_case(
        case.case_id,
        "task_paper_review",
        "paper_reviewer",
    )

    assert assigned.state is ReviewCaseState.ASSIGNED
    assert control.read_packet(
        case.case_id,
        "task_paper_review",
        "paper_reviewer",
        packet.digest,
    ) == packet
    for task_id, role, digest in (
        ("task_other", "paper_reviewer", packet.digest),
        ("task_paper_review", "model_reviewer", packet.digest),
        ("task_paper_review", "paper_reviewer", "f" * 64),
    ):
        with pytest.raises(ReviewAccessError):
            control.read_packet(case.case_id, task_id, role, digest)


def test_verdict_submission_is_bound_to_case_task_role_and_packet(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "model_reviewer"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_model_review", "model_reviewer")
    verdict = replace(
        _verdict_for_case(case, packet, preparation.rubric.digest),
        attempt=99,
    )

    for task_id, role, digest in (
        ("task_other", "model_reviewer", packet.digest),
        ("task_model_review", "paper_reviewer", packet.digest),
        ("task_model_review", "model_reviewer", "f" * 64),
    ):
        with pytest.raises(ReviewAccessError):
            control.submit_verdict(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=role,
                packet_digest=digest,
                verdict=verdict,
                idempotency_key="verdict:model:round1",
            )

    submitted = control.submit_verdict(
        case_id=case.case_id,
        task_id="task_model_review",
        reviewer_role="model_reviewer",
        packet_digest=packet.digest,
        verdict=verdict,
        idempotency_key="verdict:model:round1",
    )

    assert submitted.verdict_id == verdict.verdict_id
    assert submitted.attempt == 1
    assert control.submit_verdict(
        case_id=case.case_id,
        task_id="task_model_review",
        reviewer_role="model_reviewer",
        packet_digest=packet.digest,
        verdict=verdict,
        idempotency_key="verdict:model:round1",
    ) == submitted


def test_verdict_submission_rejects_stale_schema_scope_and_conflicting_replays(
    tmp_path,
):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "model_reviewer"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_model_review", "model_reviewer")
    verdict = _verdict_for_case(case, packet, preparation.rubric.digest)

    rejected = (
        _verdict_for_case(
            case,
            packet,
            "f" * 64,
            verdict_id="verdict_stale_rubric",
        ),
        _verdict_for_case(
            case,
            packet,
            preparation.rubric.digest,
            verdict_id="verdict_unknown_criterion",
            finding_criterion_ids=[
                "criterion.outside_rubric",
                *case.criterion_ids[1:],
            ],
        ),
        _verdict_for_case(
            case,
            packet,
            preparation.rubric.digest,
            verdict_id="verdict_external_locator",
            failing_locator_ids=["loc_outside_packet"],
        ),
    )
    for invalid in rejected:
        with pytest.raises(ReviewLedgerConflict):
            control.submit_verdict(
                case_id=case.case_id,
                task_id="task_model_review",
                reviewer_role="model_reviewer",
                packet_digest=packet.digest,
                verdict=invalid,
                idempotency_key=f"verdict:{invalid.verdict_id}",
            )

    submitted = control.submit_verdict(
        case_id=case.case_id,
        task_id="task_model_review",
        reviewer_role="model_reviewer",
        packet_digest=packet.digest,
        verdict=verdict,
        idempotency_key="verdict:model:round1",
    )
    with pytest.raises(ReviewLedgerConflict, match="immutable"):
        control.submit_verdict(
            case_id=case.case_id,
            task_id="task_model_review",
            reviewer_role="model_reviewer",
            packet_digest=packet.digest,
            verdict=_verdict_for_case(
                case,
                packet,
                preparation.rubric.digest,
                verdict_id="verdict_second",
            ),
            idempotency_key="verdict:model:second",
        )
    with pytest.raises(ReviewLedgerConflict, match="immutable"):
        control.submit_verdict(
            case_id=case.case_id,
            task_id="task_model_review",
            reviewer_role="model_reviewer",
            packet_digest=packet.digest,
            verdict=_verdict_for_case(
                case,
                packet,
                preparation.rubric.digest,
                rationale="Conflicting content under the original replay key.",
            ),
            idempotency_key="verdict:model:round1",
        )
    assert submitted.verdict_id == verdict.verdict_id


def test_verdict_submission_rejects_artifact_bytes_changed_after_packet_creation(
    tmp_path,
):
    control, _, ledger, _, _, run_dir, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "model_reviewer"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_model_review", "model_reviewer")
    verdict = _verdict_for_case(case, packet, preparation.rubric.digest)
    artifact_path = run_dir / packet.locators[0].logical_path
    artifact_path.write_text(
        artifact_path.read_text(encoding="utf-8") + "\nChanged during review.\n",
        encoding="utf-8",
    )

    with pytest.raises(ReviewAccessError, match="stale"):
        control.submit_verdict(
            case_id=case.case_id,
            task_id="task_model_review",
            reviewer_role="model_reviewer",
            packet_digest=packet.digest,
            verdict=verdict,
            idempotency_key="verdict:model:round1",
        )


def test_three_malformed_verdict_attempts_fail_case_without_inventing_a_verdict(
    tmp_path,
):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "model_reviewer"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_model_review", "model_reviewer")

    current = None
    for attempt in range(1, 4):
        current = control.record_attempt_failure(
            case_id=case.case_id,
            task_id="task_model_review",
            reviewer_role="model_reviewer",
            packet_digest=packet.digest,
            attempt_id=f"attempt_model_{attempt}",
            idempotency_key=f"attempt:model:round1:{attempt}",
            error={"code": "schema_error", "attempt": attempt},
        )

    assert current is not None
    assert current.state is ReviewCaseState.FAILED
    assert current.attempt_count == 3
    with ledger.database.connection() as connection:
        verdict_count = connection.execute(
            "SELECT COUNT(*) FROM reviewer_verdicts WHERE review_case_id = ?",
            (case.case_id,),
        ).fetchone()[0]
        failed_event = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type = 'review.case_failed'
            """,
            (RUN_ID,),
        ).fetchone()
    assert verdict_count == 0
    assert failed_event is not None
    assert "criterion_status" not in json.loads(failed_event["payload_json"])


def test_prepare_round_replaces_failed_round_and_carries_passing_outputs(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    first = control.prepare_round(RUN_ID)
    original_cases = {case.reviewer_role: case for case in first.ready_cases}
    original_packets = {
        role: _packet_for_case(ledger, case.case_id)
        for role, case in original_cases.items()
    }

    for role, case in original_cases.items():
        task_id = f"task_round_1_{role}"
        packet = original_packets[role]
        control.assign_case(case.case_id, task_id, role)
        if role == "fact_checker":
            control.submit_fact_report(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=role,
                packet_digest=packet.digest,
                report=_fact_report_for_case(case, packet, first.rubric.digest),
                idempotency_key="fact-report:failed-round:1",
            )
        elif role == "experiment_reviewer":
            control.submit_verdict(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=role,
                packet_digest=packet.digest,
                verdict=_verdict_for_case(
                    case,
                    packet,
                    first.rubric.digest,
                    verdict_id="verdict_experiment_failed_round_1",
                ),
                idempotency_key="verdict:experiment:failed-round:1",
            )

    model = original_cases["model_reviewer"]
    for attempt in range(1, 4):
        control.record_attempt_failure(
            case_id=model.case_id,
            task_id="task_round_1_model_reviewer",
            reviewer_role="model_reviewer",
            packet_digest=original_packets["model_reviewer"].digest,
            attempt_id=f"attempt_failed_round_1_{attempt}",
            idempotency_key=f"attempt:failed-round:1:{attempt}",
            error={"code": "schema_error", "attempt": attempt},
        )

    second = control.prepare_round(RUN_ID)

    assert second.round_record.round_number == 2
    assert second.round_record.prior_round_id == first.round_record.round_id
    assert {case.reviewer_role for case in second.ready_cases} == {
        "model_reviewer",
        "paper_reviewer",
    }
    with ledger.database.connection() as connection:
        first_round = connection.execute(
            "SELECT state FROM review_rounds WHERE round_id = ?",
            (first.round_record.round_id,),
        ).fetchone()
        old_rows = connection.execute(
            """
            SELECT reviewer_role, state, attempt_count, payload_json
            FROM review_cases WHERE round_id = ?
            """,
            (first.round_record.round_id,),
        ).fetchall()
        new_rows = connection.execute(
            """
            SELECT reviewer_role, state FROM review_cases WHERE round_id = ?
            """,
            (second.round_record.round_id,),
        ).fetchall()
    old_by_role = {row["reviewer_role"]: row for row in old_rows}
    assert first_round["state"] == ReviewRoundState.SUPERSEDED.value
    assert old_by_role["model_reviewer"]["state"] == ReviewCaseState.FAILED.value
    assert old_by_role["model_reviewer"]["attempt_count"] == 3
    assert old_by_role["paper_reviewer"]["state"] == ReviewCaseState.SUPERSEDED.value
    assert {
        row["reviewer_role"]: row["state"] for row in new_rows
    } == {
        "experiment_reviewer": ReviewCaseState.SUBMITTED.value,
        "fact_checker": ReviewCaseState.SUBMITTED.value,
        "model_reviewer": ReviewCaseState.PREPARED.value,
        "paper_reviewer": ReviewCaseState.PREPARED.value,
    }


def test_failed_review_recovery_stops_at_policy_round_limit(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)

    for round_number in range(1, 4):
        preparation = control.prepare_round(RUN_ID)
        assert preparation.round_record.round_number == round_number
        model = next(
            case
            for case in preparation.ready_cases
            if case.reviewer_role == "model_reviewer"
        )
        packet = _packet_for_case(ledger, model.case_id)
        task_id = f"task_limit_{round_number}_model"
        control.assign_case(model.case_id, task_id, model.reviewer_role)
        for attempt in range(1, 4):
            control.record_attempt_failure(
                case_id=model.case_id,
                task_id=task_id,
                reviewer_role=model.reviewer_role,
                packet_digest=packet.digest,
                attempt_id=f"attempt_limit_{round_number}_{attempt}",
                idempotency_key=f"attempt:limit:{round_number}:{attempt}",
                error={"code": "schema_error", "attempt": attempt},
            )

    for _ in range(2):
        with pytest.raises(ReviewAccessError, match="review_round_limit_exhausted"):
            control.prepare_round(RUN_ID)

    current = ledger.current_round(RUN_ID)
    assert current is not None
    assert current.round_number == 3
    assert current.state is ReviewRoundState.PARTIAL
    assert ledger.recovery_counts(RUN_ID).rounds == 3


def test_fact_report_is_role_bound_and_persisted_as_one_bounded_event(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "fact_checker"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_fact_check", "fact_checker")
    report = _fact_report_for_case(case, packet, preparation.rubric.digest)

    submitted = control.submit_fact_report(
        case_id=case.case_id,
        task_id="task_fact_check",
        reviewer_role="fact_checker",
        packet_digest=packet.digest,
        report=report,
        idempotency_key="fact-report:round1",
    )
    assert control.submit_fact_report(
        case_id=case.case_id,
        task_id="task_fact_check",
        reviewer_role="fact_checker",
        packet_digest=packet.digest,
        report=report,
        idempotency_key="fact-report:round1",
    ) == submitted

    with ledger.database.connection() as connection:
        rows = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type = 'review.fact_report_saved'
            """,
            (RUN_ID,),
        ).fetchall()
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload_json"])
    assert payload["report"]["report_id"] == report.report_id
    assert payload["digest"] == report.digest
    assert len(rows[0]["payload_json"].encode("utf-8")) < 131_072


def test_fact_report_rejects_secret_bearing_message_without_transitioning_case(
    tmp_path,
):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "fact_checker"
    )
    packet = _packet_for_case(ledger, case.case_id)
    control.assign_case(case.case_id, "task_fact_check", "fact_checker")
    report = _fact_report_for_case(case, packet, preparation.rubric.digest)
    secret_report = replace(
        report,
        items=[
            replace(
                report.items[0],
                message="Bearer secret-token-must-not-enter-the-ledger",
            )
        ],
    )

    with pytest.raises(ValueError, match="restricted"):
        control.submit_fact_report(
            case_id=case.case_id,
            task_id="task_fact_check",
            reviewer_role="fact_checker",
            packet_digest=packet.digest,
            report=secret_report,
            idempotency_key="fact-report:secret",
        )

    with ledger.database.connection() as connection:
        case_state = connection.execute(
            "SELECT state FROM review_cases WHERE review_case_id = ?",
            (case.case_id,),
        ).fetchone()[0]
        event_count = connection.execute(
            """
            SELECT COUNT(*) FROM events
            WHERE run_id = ? AND event_type = 'review.fact_report_saved'
            """,
            (RUN_ID,),
        ).fetchone()[0]
    assert case_state == ReviewCaseState.ASSIGNED.value
    assert event_count == 0


def test_round_reserves_final_verifier_identity_before_it_is_frozen(tmp_path):
    control, _, _, _, _, _, _ = _runtime(tmp_path)

    preparation = control.prepare_round(RUN_ID)

    final_case_id = "case_1_final_verifier"
    assert final_case_id in preparation.round_record.case_ids
    assert final_case_id not in {case.case_id for case in preparation.ready_cases}


def test_passing_aggregate_persists_panel_and_creates_one_final_verifier_case(
    tmp_path,
):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    _submit_round_outputs(control, ledger, preparation)

    observation = control.aggregate_round(preparation.round_record.round_id)
    replay = control.aggregate_round(preparation.round_record.round_id)

    assert replay == observation
    assert observation.panel_result.disposition == "passed"
    assert observation.final_verifier_case_id == "case_1_final_verifier"
    with ledger.database.connection() as connection:
        panel_count = connection.execute(
            "SELECT COUNT(*) FROM review_panel_results WHERE round_id = ?",
            (preparation.round_record.round_id,),
        ).fetchone()[0]
        row = connection.execute(
            """
            SELECT cases.payload_json AS case_json,
                   packets.payload_json AS packet_json
            FROM review_cases AS cases
            JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
            WHERE cases.review_case_id = ?
            """,
            (observation.final_verifier_case_id,),
        ).fetchone()
        final_verification_count = connection.execute(
            "SELECT COUNT(*) FROM final_verifications WHERE round_id = ?",
            (preparation.round_record.round_id,),
        ).fetchone()[0]
    assert panel_count == 1
    assert row is not None
    final_case_state = ReviewCaseState(json.loads(row["case_json"])["state"])
    final_packet = EvidencePacket.from_json_dict(json.loads(row["packet_json"]))
    assert final_case_state is ReviewCaseState.PREPARED
    assert final_packet.reviewer_role == "final_verifier"
    assert final_verification_count == 0


def test_blocking_aggregate_does_not_create_final_verifier_case(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    _submit_round_outputs(
        control,
        ledger,
        preparation,
        failing_role="model_reviewer",
    )

    observation = control.aggregate_round(preparation.round_record.round_id)

    assert observation.panel_result.disposition == "revision_required"
    assert observation.final_verifier_case_id == ""
    with ledger.database.connection() as connection:
        final_case_count = connection.execute(
            """
            SELECT COUNT(*) FROM review_cases
            WHERE review_case_id = 'case_1_final_verifier'
            """
        ).fetchone()[0]
    assert final_case_count == 0


def test_revision_required_round_cannot_advance_without_completed_tasks(tmp_path):
    control, _, ledger, _, _, _, _ = _runtime(tmp_path)
    preparation = control.prepare_round(RUN_ID)
    _submit_round_outputs(
        control,
        ledger,
        preparation,
        failing_role="model_reviewer",
    )
    control.aggregate_round(preparation.round_record.round_id)

    with pytest.raises(ReviewAccessError, match="revision tasks are unresolved"):
        control.prepare_round(RUN_ID)


def test_arbitration_is_limited_to_disputed_criteria_and_can_unlock_final_review(
    tmp_path,
):
    (
        control,
        _,
        _,
        _,
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
    ) = _disputed_runtime(tmp_path)
    assert observation.review_arbiter_case_id == "case_1_review_arbiter"
    assert observation.review_arbiter_case_id in round_record.case_ids
    with control.review_ledger.database.connection() as connection:
        arbiter_row = connection.execute(
            """
            SELECT cases.payload_json AS case_json,
                   packets.payload_json AS packet_json
            FROM review_cases AS cases
            JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
            WHERE cases.review_case_id = ?
            """,
            (observation.review_arbiter_case_id,),
        ).fetchone()
    assert arbiter_row is not None
    arbiter_case = ReviewCase.from_json_dict(json.loads(arbiter_row["case_json"]))
    arbiter_packet = EvidencePacket.from_json_dict(
        json.loads(arbiter_row["packet_json"])
    )
    assert arbiter_case.reviewer_role == "review_arbiter"
    assert arbiter_packet.criterion_ids == [
        observation.panel_result.disagreements[0].criterion_id
    ]
    control.assign_case(
        arbiter_case.case_id,
        "task_review_arbiter",
        "review_arbiter",
    )
    assert control.read_packet(
        arbiter_case.case_id,
        "task_review_arbiter",
        "review_arbiter",
        arbiter_packet.digest,
    ) == arbiter_packet
    invalid = _arbitration_for(
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
        arbitration_id="arbitration_outside_dispute",
        criterion_id="paper.explanation",
    )
    with pytest.raises(ReviewLedgerConflict, match="disputed criteria"):
        control.submit_arbitration(
            invalid,
            idempotency_key="arbitration:outside-dispute",
        )

    arbitration = _arbitration_for(
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
    )
    saved = control.submit_arbitration(
        arbitration,
        idempotency_key="arbitration:disputed-round",
    )
    assert control.submit_arbitration(
        arbitration,
        idempotency_key="arbitration:disputed-round",
    ) == saved

    resolved = control.aggregate_round(round_record.round_id)
    assert resolved.panel_result.disposition == "passed"
    assert resolved.panel_result.disagreements[0].resolved is True
    assert resolved.final_verifier_case_id == "case_1_final_verifier"


def test_arbitration_rejects_any_changed_referenced_artifact(tmp_path):
    (
        control,
        _,
        run_dir,
        artifacts,
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
    ) = _disputed_runtime(tmp_path)
    arbitration = _arbitration_for(
        rubric,
        round_record,
        packets,
        verdicts,
        observation,
    )
    model_path = run_dir / artifacts["model"].logical_path
    model_path.write_text(
        model_path.read_text(encoding="utf-8") + "\nChanged after review.\n",
        encoding="utf-8",
    )

    with pytest.raises(ReviewAccessError, match="stale"):
        control.submit_arbitration(
            arbitration,
            idempotency_key="arbitration:disputed-round",
        )
