from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool

from agent_app.deepagent.native_contracts import (
    TaskArtifactRef,
    TaskEnvelope,
    TaskEnvelopeCodec,
)
from agent_app.deepagent.native_middleware import TaskEnvelopeMiddleware
from agent_app.deepagent.native_review_tools import build_native_phase4_tools
from agent_app.deepagent.native_task_envelopes import build_task_envelope_tool
from agent_app.runtime import (
    ArtifactState,
    GoalEnvelope,
    NewRunEvent,
    RuntimeStatus,
    bootstrap_runtime,
)
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidencePacket,
)
from agent_app.runtime.evidence_verification import LocalEvidenceVerifier
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphCodec, GoalNode
from agent_app.runtime.paper_contracts import (
    PaperAssembly,
    SectionArtifact,
    SectionKind,
    SectionState,
    SymbolEntry,
)
from agent_app.runtime.review_control import ReviewControlPlane
from agent_app.runtime.review_control import ReviewAccessError
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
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
from agent_app.runtime.revision import RevisionRoundController, RevisionTaskCompiler
from agent_app.runtime.revision_contracts import (
    RevisionRound,
    RevisionRoute,
    RevisionTask,
    RevisionTaskState,
)
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceSource,
    ResearchPhase,
)
from agent_app.runtime.review_rubric import RubricService
from agent_app.runtime.review_aggregation import ReviewAggregator
from agent_app.runtime.source_snapshots import SourceSnapshotStore


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "phase4"
RUN_ID = "run_phase4_generic_integration"
NOW = "2026-07-22T08:00:00+00:00"


@dataclass(frozen=True)
class IntegrationEnvironment:
    services: Any
    control: ReviewControlPlane
    graph: GoalGraph
    artifacts: dict[str, dict[str, Any]]
    assembly: PaperAssembly


def _locator(
    locator_kind: str,
    selector: dict[str, Any],
    evidence_role: str,
    *,
    unit: str = "",
) -> dict[str, Any]:
    return {
        "locator_kind": locator_kind,
        "selector": selector,
        "unit": unit,
        "display_precision": 2 if locator_kind == "csv_cell" else None,
        "evidence_role": evidence_role,
    }


def _register(
    services,
    path: str,
    kind: str,
    content: str,
    *,
    metadata: dict[str, Any] | None = None,
):
    target = services.run_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return services.artifact_graph.register_file(
        services.run_id,
        Path(path),
        kind,
        f"event_fixture_{path.replace('/', '_').replace('.', '_')}",
        metadata or {},
    )


def _goal_graph(run_id: str, source) -> GoalGraph:
    payload = json.loads(
        (FIXTURE_ROOT / "five_goal_graph.json").read_text(encoding="utf-8")
    )
    nodes = [
        GoalNode(
            goal_id=item["goal_id"],
            title=item["title"],
            objective=item["objective"],
            dependencies=item["dependencies"],
            required_data=[Path(path) for path in item["required_data"]],
            acceptance_criteria=item["acceptance_criteria"],
            expected_artifacts=[Path(path) for path in item["expected_artifacts"]],
        )
        for item in payload["nodes"]
    ]
    return GoalGraph(
        run_id=run_id,
        revision=1,
        nodes=nodes,
        source_artifact_id=source.artifact_id,
        source_digest=source.digest,
    )


def _environment(tmp_path, run_id: str = RUN_ID) -> IntegrationEnvironment:
    problem_statement = (FIXTURE_ROOT / "non_b_prediction_problem.md").read_text(
        encoding="utf-8"
    )
    services = bootstrap_runtime(
        run_id,
        tmp_path / run_id,
        GoalEnvelope(
            run_id=run_id,
            objective=problem_statement,
            acceptance_criteria=["all material claims are evidence-bound"],
        ),
    )
    graph_payload = json.loads(
        (FIXTURE_ROOT / "five_goal_graph.json").read_text(encoding="utf-8")
    )
    problem_payload = {
        "project_type": "cumcm",
        "problem_types": ["data_analysis", "prediction", "optimization"],
        "subproblems": [
            {"id": item["goal_id"], "problem_type": "optimization"}
            for item in graph_payload["nodes"]
        ],
    }
    problem = _register(
        services,
        "contracts/problem_contract.json",
        "problem_contract",
        json.dumps(problem_payload, sort_keys=True),
        metadata={
            "project_type": "cumcm",
            "problem_types": problem_payload["problem_types"],
            "locator_specs": [
                _locator(
                    "json_pointer",
                    {"pointer": "/subproblems/0"},
                    "problem_identity",
                )
            ],
        },
    )
    graph = _goal_graph(run_id, problem)
    services.goal_graph_store.save(graph)

    artifacts: dict[str, dict[str, Any]] = {}
    sections: list[SectionArtifact] = []
    symbols: list[SymbolEntry] = []
    for index, goal_id in enumerate(graph.topological_order(), start=1):
        value = f"{100 + index}.25"
        claim_id = f"claim_{goal_id}"
        symbol_id = f"symbol_{goal_id}"
        model = _register(
            services,
            f"models/{goal_id}.md",
            "model",
            f"# Model\n\nThe formulation for {goal_id} is explicit.\n",
            metadata={
                "goal_id": goal_id,
                "locator_specs": [
                    _locator(
                        "markdown_block",
                        {"heading": "Model", "paragraph_index": 0},
                        "model_formulation",
                    )
                ],
            },
        )
        experiment = _register(
            services,
            f"experiments/{goal_id}.json",
            "experiment",
            json.dumps({"entrypoint": f"solve.py:{goal_id}", "seed": 7}),
            metadata={
                "goal_id": goal_id,
                "locator_specs": [
                    _locator(
                        "json_pointer",
                        {"pointer": "/entrypoint"},
                        "experiment_reproducibility",
                    )
                ],
            },
        )
        result = _register(
            services,
            f"results/{goal_id}.csv",
            "frozen_result",
            f"case,objective\nbase,{value}\n",
            metadata={
                "goal_id": goal_id,
                "result_set_id": f"result_set_{goal_id}",
                "table_id": f"table_{goal_id}",
                "column_types": {"objective": "decimal"},
                "locator_specs": [
                    _locator(
                        "csv_cell",
                        {
                            "row_key_column": "case",
                            "row_key": "base",
                            "column": "objective",
                        },
                        "material_result",
                        unit="unit",
                    )
                ],
            },
        )
        claim = _register(
            services,
            f"claims/{goal_id}.json",
            "claim",
            json.dumps({"claim_id": claim_id, "value": value}),
            metadata={
                "goal_id": goal_id,
                "claim_ids": [claim_id],
                "verified": True,
                "locator_specs": [
                    _locator(
                        "json_pointer",
                        {"pointer": "/claim_id"},
                        "claim_identity",
                    )
                ],
            },
        )
        symbol_payload = {
            "symbol_id": symbol_id,
            "symbol": f"x_{index}",
            "meaning": f"decision value for {goal_id}",
            "unit": "unit",
            "source_subproblem_id": goal_id,
            "definition_locator_id": f"loc_{symbol_id}_definition",
            "first_use_locator_id": f"loc_{symbol_id}_first_use",
            "used_in_section_ids": [f"section_{goal_id}"],
        }
        symbol_delta = _register(
            services,
            f"symbols/{goal_id}.json",
            "symbol_delta",
            json.dumps({"symbols": [symbol_payload]}),
            metadata={"goal_id": goal_id, "symbols": [symbol_payload]},
        )
        bundle = _register(
            services,
            f"subproblems/{goal_id}/solution_bundle.json",
            "solution_bundle",
            json.dumps(
                {
                    "goal_id": goal_id,
                    "claim_ids": [claim_id],
                    "experiment_conclusion_links": {claim_id: "supports"},
                }
            ),
            metadata={
                "goal_id": goal_id,
                "claim_ids": [claim_id],
                "experiment_conclusion_links": {claim_id: "supports"},
            },
        )
        section_path = Path(f"paper/sections/{index:02d}_{goal_id}.md")
        section_artifact = _register(
            services,
            section_path.as_posix(),
            "paper_section",
            (
                f"# {goal_id}\n\nThe verified objective is {value} unit. "
                f"formula_{goal_id} is reported in table_{goal_id}.\n"
            ),
            metadata={
                "goal_id": goal_id,
                "claim_ids": [claim_id],
                "symbol_ids": [symbol_id],
                "locator_specs": [
                    _locator(
                        "markdown_block",
                        {"heading": goal_id, "paragraph_index": 0},
                        "paper_explanation",
                    )
                ],
            },
        )
        for parent, child in (
            (model, experiment),
            (experiment, result),
            (result, claim),
            (claim, section_artifact),
        ):
            services.artifact_graph.add_dependency(
                parent.artifact_id,
                child.artifact_id,
            )
        section = SectionArtifact(
            section_id=f"section_{goal_id}",
            kind=SectionKind.SUBPROBLEM,
            subproblem_id=goal_id,
            logical_path=section_path,
            version=section_artifact.version,
            digest=section_artifact.digest,
            source_artifact_ids=[
                model.artifact_id,
                result.artifact_id,
                claim.artifact_id,
            ],
            source_versions={
                model.artifact_id: model.version,
                result.artifact_id: result.version,
                claim.artifact_id: claim.version,
            },
            claim_ids=[claim_id],
            symbol_ids=[symbol_id],
            citation_ids=[],
            formula_ids=[f"formula_{goal_id}"],
            table_ids=[f"table_{goal_id}"],
            figure_ids=[],
            locked_tokens=[value, f"formula_{goal_id}", f"table_{goal_id}"],
            writer_role="section_writer",
            created_by_event_id=f"event_section_{goal_id}_accepted",
            state=SectionState.ACCEPTED,
            model_route="section_writer:evidence_first",
            review_finding_ids=[],
        )
        symbol = SymbolEntry(**symbol_payload)
        sections.append(section)
        symbols.append(symbol)
        artifacts[goal_id] = {
            "model": model,
            "experiment": experiment,
            "result": result,
            "claim": claim,
            "symbol_delta": symbol_delta,
            "bundle": bundle,
            "section": section_artifact,
        }

    order = [section.section_id for section in sections]
    assembly = PaperAssembly(
        assembly_id="assembly_generic_five_goal",
        run_id=run_id,
        sections=sections,
        symbols=symbols,
        display_order=order,
        generation_order=order,
        markdown_path=Path("paper/paper.md"),
        latex_path=Path("paper/paper.tex"),
        created_by_event_id="event_generic_paper_assembled",
        created_at=NOW,
    )
    markdown = "\n\n".join(
        (services.run_dir / section.logical_path).read_text(encoding="utf-8")
        for section in sections
    )
    _register(services, "paper/paper.md", "paper_markdown", markdown)
    _register(
        services,
        "paper/paper.tex",
        "paper_latex",
        "\\documentclass{article}\n\\begin{document}\n"
        + "\n".join(f"\\section{{{item.subproblem_id}}}" for item in sections)
        + "\n\\end{document}\n",
    )
    manifest = assembly.to_json_dict()
    manifest["section_digests"] = assembly.section_digests
    assembly_artifact = _register(
        services,
        "paper/paper_assembly.json",
        "paper_assembly",
        json.dumps(manifest, sort_keys=True),
    )
    for goal_artifacts in artifacts.values():
        for parent in (
            goal_artifacts["section"],
            goal_artifacts["symbol_delta"],
            goal_artifacts["bundle"],
        ):
            services.artifact_graph.add_dependency(
                parent.artifact_id,
                assembly_artifact.artifact_id,
            )

    rubric_service = RubricService(
        goal_graph_store=services.goal_graph_store,
        artifact_graph=services.artifact_graph,
        review_ledger=services.review_ledger,
    )
    control = ReviewControlPlane(
        review_ledger=services.review_ledger,
        rubric_service=rubric_service,
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
        evidence_verifier=LocalEvidenceVerifier(run_id, services.artifact_graph),
    )
    return IntegrationEnvironment(
        services=services,
        control=control,
        graph=graph,
        artifacts=artifacts,
        assembly=assembly,
    )


def test_five_goal_native_paper_prepares_all_independent_review_roles(tmp_path):
    environment = _environment(tmp_path)

    preparation = environment.control.prepare_round(environment.services.run_id)

    assert preparation.blocked_roles == []
    assert {case.reviewer_role for case in preparation.ready_cases} == {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    }
    assert set(environment.graph.topological_order()) == {
        "sensor-audit",
        "estimate-demand",
        "allocate-resources",
        "stress-test",
        "policy-recommendation",
    }
    serialized = GoalGraphCodec.dumps(environment.graph).lower()
    assert not any(token in serialized for token in ("2024", "b_problem", "q1", "q4"))


def test_native_section_preparation_exposes_exact_input_artifact_references(tmp_path):
    environment = _environment(tmp_path, "run_phase4_section_inputs")
    for goal_id in environment.graph.topological_order():
        goal_artifacts = environment.artifacts[goal_id]
        model = goal_artifacts["model"]
        bundle_artifact = goal_artifacts["bundle"]
        attempt = environment.services.research_acceptance_ledger.start_attempt(
            run_id=environment.services.run_id,
            phase=ResearchPhase.GOAL_SOLUTION,
            scope_id=goal_id,
            input_artifacts=[
                AcceptanceArtifactRef(
                    artifact_id=model.artifact_id,
                    logical_path=model.logical_path,
                    version=model.version,
                    digest=model.digest,
                )
            ],
            direction_fingerprint="a" * 64,
            started_by_event_id=f"event_section_input_started_{goal_id}",
        )
        done = environment.services.research_acceptance_ledger.mark_done(
            attempt.attempt_id,
            output_artifacts=[
                AcceptanceArtifactRef(
                    artifact_id=bundle_artifact.artifact_id,
                    logical_path=bundle_artifact.logical_path,
                    version=bundle_artifact.version,
                    digest=bundle_artifact.digest,
                )
            ],
            completed_by_event_id=f"event_section_input_completed_{goal_id}",
        )
        environment.services.research_acceptance_ledger.accept(
            done.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id="deterministic:phase4_fixture",
            verifier_version="phase4_fixture.v1",
            policy_digest="b" * 64,
            packet_digest="c" * 64,
            findings=[],
        )
    bundle = build_native_phase4_tools(
        environment.services,
        legacy_tools=[],
        review_control=environment.control,
    )
    prepare = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "prepare_paper_sections"
    )

    result = prepare.invoke({"run_id": environment.services.run_id})

    assert result["assignments"]
    for assignment in result["assignments"]:
        references = assignment["input_artifacts"]
        assert references
        assert {item["artifact_id"] for item in references} == set(
            assignment["source_artifact_ids"]
        )
        assert all(item["logical_path"] and item["version"] >= 1 for item in references)
        assert all(len(item["digest"]) == 64 for item in references)


def test_task_envelope_builder_derives_immutable_reviewer_binding(tmp_path):
    environment = _environment(tmp_path, "run_phase4_review_envelope")
    preparation = environment.control.prepare_round(environment.services.run_id)
    case = next(
        item for item in preparation.ready_cases if item.reviewer_role == "model_reviewer"
    )
    packet = _packet_for_case(environment.services, case.case_id)
    tool = build_task_envelope_tool(
        environment.services,
        [
            {
                "name": "model_reviewer",
                "tools": [
                    StructuredTool.from_function(
                        name="read_review_packet",
                        description="Read packet",
                        func=lambda case_id: case_id,
                    ),
                    StructuredTool.from_function(
                        name="submit_review_verdict",
                        description="Submit verdict",
                        func=lambda case_id: case_id,
                    ),
                ],
            }
        ],
    )

    result = tool.invoke(
        {
            "run_id": environment.services.run_id,
            "subagent_type": "model_reviewer",
            "objective": "review the immutable model evidence",
            "review_case_id": case.case_id,
        }
    )
    envelope = TaskEnvelopeCodec.loads(result["canonical_description"])

    assert envelope.review_case_id == case.case_id
    assert envelope.rubric_digest == packet.rubric_digest
    assert envelope.packet_digest == packet.digest
    assert envelope.expected_output_type == "ReviewerVerdict"
    assert {item.artifact_id for item in envelope.input_artifacts} == {
        locator.artifact_id
        for locator in packet.locators
        if locator.artifact_id
    }
    assert envelope.write_scopes == []


def test_task_envelope_builder_derives_revision_scope_budget_and_targets(tmp_path):
    environment = _environment(tmp_path, "run_phase4_revision_envelope")
    preparation = environment.control.prepare_round(environment.services.run_id)
    goal_id = environment.graph.topological_order()[0]
    target = environment.artifacts[goal_id]["model"]
    revision = RevisionTask(
        task_id="revision_task_model_binding",
        run_id=environment.services.run_id,
        round_id=preparation.round_record.round_id,
        goal_id=goal_id,
        finding_ids=["finding_model_binding"],
        route=RevisionRoute.MODEL,
        specialist_role="model_strategist",
        target_artifact_ids=[target.artifact_id],
        target_versions={target.artifact_id: target.version},
        read_scopes=[f"/workspace/{target.logical_path.as_posix()}"],
        write_scopes=[f"/workspace/{target.logical_path.as_posix()}"],
        prerequisite_task_ids=[],
        acceptance_conditions=["the revised derivation is evidence-bound"],
        invalidation_kinds=["experiment", "result", "claim", "section", "review"],
        blocking=True,
        budget_account="review_revision_tokens",
        budget_amount=2400,
        state=RevisionTaskState.PENDING,
        idempotency_key="revision:model-binding",
        prerequisite_artifact_ids=[],
        target_digests={target.artifact_id: target.digest},
    )
    environment.services.review_ledger.save_revision_tasks([revision])
    tool = build_task_envelope_tool(
        environment.services,
        [{"name": "revision_integrator", "tools": []}],
    )

    result = tool.invoke(
        {
            "run_id": environment.services.run_id,
            "subagent_type": "revision_integrator",
            "objective": "apply the persisted model revision",
            "revision_task_id": revision.task_id,
        }
    )
    envelope = TaskEnvelopeCodec.loads(result["canonical_description"])

    assert envelope.revision_task_id == revision.task_id
    assert [item.artifact_id for item in envelope.input_artifacts] == [
        target.artifact_id
    ]
    assert envelope.read_scopes == revision.read_scopes
    assert envelope.write_scopes == revision.write_scopes
    assert envelope.acceptance_checks == revision.acceptance_conditions
    assert envelope.budget_account == revision.budget_account
    assert envelope.budget_amount == revision.budget_amount


class ScriptedToolCallingModel(BaseChatModel):
    responses: list[AIMessage]
    response_index: int = 0
    bound_tool_names: list[str] = []
    start_barrier: Any = None

    @property
    def _llm_type(self) -> str:
        return "phase4-scripted-tool-calling-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        del tool_choice, kwargs
        self.bound_tool_names = [
            tool.name if isinstance(tool, BaseTool) else str(tool)
            for tool in tools
        ]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del messages, stop, run_manager, kwargs
        if self.response_index == 0 and self.start_barrier is not None:
            self.start_barrier.wait(timeout=10)
        response = self.responses[self.response_index]
        self.response_index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


def _packet_for_case(services, case_id: str) -> EvidencePacket:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT packets.payload_json
            FROM review_cases AS cases
            JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
            WHERE cases.review_case_id = ?
            """,
            (case_id,),
        ).fetchone()
    assert row is not None
    return EvidencePacket.from_json_dict(json.loads(row["payload_json"]))


def _case_for_id(services, case_id: str) -> ReviewCase:
    with services.database.connection() as connection:
        row = connection.execute(
            "SELECT payload_json FROM review_cases WHERE review_case_id = ?",
            (case_id,),
        ).fetchone()
    assert row is not None
    return ReviewCase.from_json_dict(json.loads(row["payload_json"]))


def _passing_verdict(
    case: ReviewCase,
    packet: EvidencePacket,
    *,
    suffix: str,
) -> ReviewerVerdict:
    return ReviewerVerdict(
        verdict_id=f"verdict_{suffix}",
        run_id=case.run_id,
        round_id=case.round_id,
        case_id=case.case_id,
        reviewer_role=case.reviewer_role,
        model_route="deepseek-v4-pro",
        rubric_digest=packet.rubric_digest,
        packet_digest=packet.digest,
        attempt=1,
        findings=[
            ReviewFinding(
                finding_id=f"finding_{suffix}_{index}",
                criterion_id=criterion_id,
                status=CriterionStatus.PASS,
                normalized_score=0.95,
                severity="info",
                materiality=Materiality.MATERIAL,
                confidence=0.95,
                locator_ids=[],
                actionable_gap="",
                revision_route="",
                affected_artifact_ids=[],
                affected_versions={},
            )
            for index, criterion_id in enumerate(case.criterion_ids)
        ],
        overall_status=CriterionStatus.PASS,
        confidence=0.95,
        rationale="Every assigned criterion passes against current bounded evidence.",
        created_at=NOW,
    )


def _passing_fact_report(case: ReviewCase, packet: EvidencePacket) -> FactCheckReport:
    return FactCheckReport(
        report_id=f"fact_report_{case.round_id}",
        run_id=case.run_id,
        round_id=case.round_id,
        case_id=case.case_id,
        rubric_digest=packet.rubric_digest,
        packet_digest=packet.digest,
        items=[
            FactCheckItem(
                claim_id=claim_id,
                materiality=Materiality.MATERIAL,
                status=CriterionStatus.PASS,
                bibliography_status=CriterionStatus.PASS,
                proposition_status=CriterionStatus.PASS,
                locator_ids=[],
                message="The material claim is supported by current run evidence.",
            )
            for claim_id in packet.claim_ids
        ],
        created_at=NOW,
    )


def _task_envelope(
    services,
    case: ReviewCase,
    packet: EvidencePacket,
    task_id: str,
    expected_output_type: str,
) -> TaskEnvelope:
    by_artifact: dict[str, TaskArtifactRef] = {}
    for locator in packet.locators:
        if locator.logical_path is None or locator.artifact_version is None:
            continue
        by_artifact.setdefault(
            locator.artifact_id,
            TaskArtifactRef(
                artifact_id=locator.artifact_id,
                logical_path=locator.logical_path,
                version=locator.artifact_version,
                digest=locator.artifact_digest,
            ),
        )
    return TaskEnvelope(
        task_id=task_id,
        parent_run_id=services.run_id,
        subagent_type=case.reviewer_role,
        objective=f"Review the immutable packet for {case.reviewer_role}.",
        input_artifacts=list(by_artifact.values()),
        input_version_digest=packet.digest,
        expected_output_schema=expected_output_type,
        acceptance_checks=["submit one role-bound schema-valid output"],
        allowed_tools=["read_review_packet", "submit_review_verdict"],
        read_scopes=[
            f"/workspace/{item.logical_path.as_posix()}"
            for item in by_artifact.values()
        ],
        write_scopes=[],
        budget_account="review_tokens",
        budget_amount=2000,
        deadline_at="2026-07-22T09:00:00+00:00",
        review_case_id=case.case_id,
        rubric_digest=packet.rubric_digest,
        packet_digest=packet.digest,
        expected_output_type=expected_output_type,
    )


def _reviewer_model(
    case: ReviewCase,
    packet: EvidencePacket,
    task_id: str,
    *,
    barrier: Barrier | None = None,
) -> ScriptedToolCallingModel:
    expected = "FactCheckReport" if case.reviewer_role == "fact_checker" else "ReviewerVerdict"
    output = (
        _passing_fact_report(case, packet).to_json_dict()
        if case.reviewer_role == "fact_checker"
        else _passing_verdict(
            case,
            packet,
            suffix=f"{case.round_id}_{case.reviewer_role}",
        ).to_json_dict()
    )
    common = {
        "case_id": case.case_id,
        "task_id": task_id,
        "packet_digest": packet.digest,
    }
    return ScriptedToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_review_packet",
                        "args": common,
                        "id": f"call_read_{task_id}",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_review_verdict",
                        "args": {
                            **common,
                            "output": output,
                            "idempotency_key": f"submit:{task_id}",
                        },
                        "id": f"call_submit_{task_id}",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content=f"{expected} committed for {case.reviewer_role}"),
        ],
        start_barrier=barrier,
    )


def _run_review_tasks(
    environment: IntegrationEnvironment,
    role_tools,
    cases: Sequence[ReviewCase],
    *,
    concurrent: bool,
) -> dict[str, ScriptedToolCallingModel]:
    barrier = Barrier(len(cases)) if concurrent and len(cases) > 1 else None
    task_calls = []
    subagents = []
    models: dict[str, ScriptedToolCallingModel] = {}
    for case in cases:
        packet = _packet_for_case(environment.services, case.case_id)
        task_id = f"task_{case.round_id}_{case.reviewer_role}"
        expected = (
            "FactCheckReport"
            if case.reviewer_role == "fact_checker"
            else "ReviewerVerdict"
        )
        envelope = _task_envelope(
            environment.services,
            case,
            packet,
            task_id,
            expected,
        )
        model = _reviewer_model(
            case,
            packet,
            task_id,
            barrier=barrier,
        )
        models[case.reviewer_role] = model
        runnable = create_deep_agent(
            model=model,
            tools=list(role_tools[case.reviewer_role]),
            backend=StateBackend(),
            name=f"scripted-{case.reviewer_role}",
        )
        subagents.append(
            {
                "name": case.reviewer_role,
                "description": f"Run isolated {case.reviewer_role} review",
                "runnable": runnable,
            }
        )
        task_calls.append(
            {
                "name": "task",
                "args": {
                    "description": TaskEnvelopeCodec.dumps(envelope),
                    "subagent_type": case.reviewer_role,
                },
                "id": f"call_task_{task_id}",
                "type": "tool_call",
            }
        )
    coordinator_model = ScriptedToolCallingModel(
        responses=[
            AIMessage(content="", tool_calls=task_calls),
            AIMessage(content="all requested reviews committed"),
        ]
    )
    coordinator = create_deep_agent(
        model=coordinator_model,
        tools=[],
        backend=StateBackend(),
        subagents=subagents,
        middleware=[TaskEnvelopeMiddleware(environment.services)],
        name="scripted-review-coordinator",
    )
    coordinator.invoke(
        {"messages": [HumanMessage(content="run all independent review tasks")]}
    )
    assert coordinator_model.response_index == 2
    return models


def _legacy_package_tool(
    environment: IntegrationEnvironment,
    raw_calls: list[str],
) -> StructuredTool:
    def raw_package(run_id: str):
        raw_calls.append(run_id)
        (environment.services.run_dir / "final_synthesis.md").write_text(
            "# Final Synthesis\n",
            encoding="utf-8",
        )
        (environment.services.run_dir / "run.json").write_text(
            json.dumps({"run_id": run_id}),
            encoding="utf-8",
        )
        (environment.services.run_dir / "package_audit.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "submission_artifact_paths": [
                        "paper.md",
                        "paper.tex",
                        "review_report.md",
                    ],
                }
            ),
            encoding="utf-8",
        )
        return {
            "final_synthesis_path": str(
                environment.services.run_dir / "final_synthesis.md"
            ),
            "run_json_path": str(environment.services.run_dir / "run.json"),
            "package_audit_path": str(
                environment.services.run_dir / "package_audit.json"
            ),
        }

    return StructuredTool.from_function(
        name="package_submission",
        description="legacy package implementation",
        func=raw_package,
    )


def test_five_goal_native_tasks_review_verify_and_guard_package(tmp_path):
    environment = _environment(tmp_path, "run_phase4_full_pass")
    raw_calls: list[str] = []
    raw_tool = _legacy_package_tool(environment, raw_calls)
    bundle = build_native_phase4_tools(
        environment.services,
        legacy_tools=[raw_tool],
        review_control=environment.control,
    )
    preparation = environment.control.prepare_round(environment.services.run_id)

    models = _run_review_tasks(
        environment,
        bundle.role_tools,
        preparation.ready_cases,
        concurrent=True,
    )

    assert all(model.response_index == 3 for model in models.values())
    assert all(
        {"read_review_packet", "submit_review_verdict"} <= set(model.bound_tool_names)
        for model in models.values()
    )
    aggregate_tool = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "aggregate_review_round"
    )
    aggregate = aggregate_tool.invoke(
        {
            "run_id": environment.services.run_id,
            "round_id": preparation.round_record.round_id,
        }
    )
    assert aggregate["panel_result"]["disposition"] == "passed"
    final_reference = next(
        item
        for item in aggregate["delegation_cases"]
        if item["reviewer_role"] == "final_verifier"
    )
    final_case = _case_for_id(environment.services, final_reference["case_id"])
    _run_review_tasks(
        environment,
        bundle.role_tools,
        [final_case],
        concurrent=False,
    )

    verify_tool = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "run_final_verification"
    )
    verification = verify_tool.invoke({"run_id": environment.services.run_id})
    assert verification["package_allowed"] is True

    package_tool = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "package_submission"
    )
    package = package_tool.invoke({"run_id": environment.services.run_id})
    audit = json.loads(
        (environment.services.run_dir / "package_audit.json").read_text(
            encoding="utf-8"
        )
    )

    assert raw_calls == [environment.services.run_id]
    assert package["package_audit_path"] == "package_audit.json"
    assert audit["final_verification_id"] == verification["verification_id"]
    assert audit["artifact_versions"] == verification["artifact_versions"]
    assert (environment.services.run_dir / "paper.md").is_file()
    assert (environment.services.run_dir / "paper.tex").is_file()


def _failure_criterion(
    criterion_id: str,
    route: RevisionRoute,
    reviewer_role: str,
) -> RubricCriterion:
    return RubricCriterion(
        criterion_id=criterion_id,
        title=criterion_id,
        requirement=f"Repair {criterion_id} against current evidence.",
        reviewer_role=reviewer_role,
        evaluation_mode=EvaluationMode.HYBRID,
        weight=1.0,
        blocking=True,
        hard_veto=False,
        materiality=Materiality.MATERIAL,
        required_evidence_kinds=[],
        pass_rule=f"{criterion_id} is correct and current.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route=route.value,
        affected_artifact_kinds=[
            "model",
            "experiment",
            "result",
            "claim",
            "paper_section",
            "review",
            "package",
        ],
    )


def _persist_failure_panel(
    environment: IntegrationEnvironment,
    criterion: RubricCriterion,
    targets: Sequence[Any],
):
    services = environment.services
    source = services.artifact_graph.current(
        services.run_id,
        Path("contracts/problem_contract.json"),
    )
    assert source is not None
    rubric = services.review_ledger.save_rubric(
        RubricDefinition(
            rubric_id="rubric_integration_failure_round_1",
            run_id=services.run_id,
            round_number=1,
            version=1,
            problem_contract_digest=source.digest,
            goal_graph_digest=environment.graph.digest,
            project_type="cumcm",
            problem_types=["optimization"],
            criteria=[criterion],
            policy=ReviewPolicy(),
            sources=["fixed:phase4-integration"],
            rationale="Focused integration failure fixture.",
            created_by_event_id="event_integration_failure_rubric",
            created_at=NOW,
        )
    )
    round_record = services.review_ledger.start_round(
        ReviewRound(
            round_id="review_round_integration_failure_1",
            run_id=services.run_id,
            round_number=1,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=ReviewRoundState.REVIEWING,
            case_ids=["case_integration_failure"],
            deterministic_results=[],
            blocked_roles=[],
            prior_round_id="",
            blocking_signature="",
            created_at=NOW,
            updated_at=NOW,
        )
    )
    packet = services.review_ledger.save_packet(
        EvidencePacket(
            packet_id="packet_integration_failure",
            run_id=services.run_id,
            round_id=round_record.round_id,
            case_id="case_integration_failure",
            reviewer_role=criterion.reviewer_role,
            rubric_digest=rubric.digest,
            criterion_ids=[criterion.criterion_id],
            locators=[],
            frozen_cells=[],
            claim_ids=[],
            excerpts={},
            token_budget=2000,
            created_by_event_id="event_integration_failure_packet",
            created_at=NOW,
        )
    )
    case = services.review_ledger.create_case(
        ReviewCase(
            case_id=packet.case_id,
            run_id=services.run_id,
            round_id=round_record.round_id,
            reviewer_role=criterion.reviewer_role,
            criterion_ids=[criterion.criterion_id],
            packet_id=packet.packet_id,
            packet_digest=packet.digest,
            state=ReviewCaseState.PREPARED,
            assigned_task_id="",
            attempt_count=0,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    services.review_ledger.assign_case(
        case.case_id,
        "task_integration_failure",
        case.reviewer_role,
    )
    finding = ReviewFinding(
        finding_id="finding_integration_failure",
        criterion_id=criterion.criterion_id,
        status=CriterionStatus.FAIL,
        normalized_score=0.1,
        severity="error",
        materiality=Materiality.MATERIAL,
        confidence=0.95,
        locator_ids=["loc_integration_failure"],
        actionable_gap=f"Repair only {criterion.revision_route} scoped artifacts.",
        revision_route=criterion.revision_route,
        affected_artifact_ids=[item.artifact_id for item in targets],
        affected_versions={item.artifact_id: item.version for item in targets},
    )
    verdict = services.review_ledger.submit_verdict(
        ReviewerVerdict(
            verdict_id="verdict_integration_failure",
            run_id=services.run_id,
            round_id=round_record.round_id,
            case_id=case.case_id,
            reviewer_role=case.reviewer_role,
            model_route="deepseek-v4-pro",
            rubric_digest=rubric.digest,
            packet_digest=packet.digest,
            attempt=1,
            findings=[finding],
            overall_status=CriterionStatus.FAIL,
            confidence=0.95,
            rationale="The focused defect is material and reproducible.",
            created_at=NOW,
        ),
        "verdict:integration-failure",
    )
    panel = services.review_ledger.save_panel_result(
        ReviewPanelResult(
            panel_id="panel_integration_failure",
            run_id=services.run_id,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[],
            verdict_ids=[verdict.verdict_id],
            fact_report_id="fact_report_integration_placeholder",
            blocking_criterion_ids=[criterion.criterion_id],
            warning_ids=[],
            disagreements=[],
            disposition="revision_required",
            created_at=NOW,
        )
    )
    return rubric, round_record, panel


class ExperimentCallRecorder:
    def __init__(self, environment: IntegrationEnvironment) -> None:
        self.environment = environment
        self.calls: list[str] = []

    def rerun(self, goal_id: str, model) -> Any:
        self.calls.append(goal_id)
        current = self.environment.services.artifact_graph.current(
            self.environment.services.run_id,
            Path(f"experiments/{goal_id}.json"),
        )
        assert current is not None
        path = self.environment.services.run_dir / current.logical_path
        path.write_text(
            json.dumps({"entrypoint": f"solve.py:{goal_id}", "seed": 11}),
            encoding="utf-8",
        )
        replacement, _ = self.environment.services.artifact_graph.register_replacement(
            self.environment.services.run_id,
            current.logical_path,
            current.kind,
            f"event_rerun_{goal_id}",
            "dependent experiment reran after model repair",
            expected_artifact_id=current.artifact_id,
            expected_version=current.version,
            expected_digest=current.digest,
        )
        self.environment.services.artifact_graph.add_dependency(
            model.artifact_id,
            replacement.artifact_id,
        )
        return replacement


def test_model_repair_invalidates_only_dependent_release_branch(tmp_path):
    environment = _environment(tmp_path, "run_phase4_model_repair")
    target_goal = "sensor-audit"
    unrelated_goal = "estimate-demand"
    target = environment.artifacts[target_goal]
    unrelated = environment.artifacts[unrelated_goal]
    panel_projection = _register(
        environment.services,
        "review/panel_projection.json",
        "review",
        '{"disposition":"passed"}',
    )
    verification_projection = _register(
        environment.services,
        "review/final_projection.json",
        "final_verification_projection",
        '{"package_allowed":true}',
    )
    package_projection = _register(
        environment.services,
        "package/baseline_audit.json",
        "package",
        '{"status":"verified"}',
    )
    for parent, child in (
        (target["section"], panel_projection),
        (panel_projection, verification_projection),
        (verification_projection, package_projection),
    ):
        environment.services.artifact_graph.add_dependency(
            parent.artifact_id,
            child.artifact_id,
        )
    criterion = _failure_criterion(
        "model.derivation",
        RevisionRoute.MODEL,
        "model_reviewer",
    )
    rubric, _, panel = _persist_failure_panel(
        environment,
        criterion,
        [target["model"]],
    )
    compiler = RevisionTaskCompiler()
    task = compiler.compile(
        panel,
        rubric,
        environment.services.artifact_graph,
    )[0]

    model_path = environment.services.run_dir / target["model"].logical_path
    model_path.write_text(
        "# Model\n\nRepaired derivation with explicit constraints.\n",
        encoding="utf-8",
    )
    replacement, _ = environment.services.artifact_graph.register_replacement(
        environment.services.run_id,
        target["model"].logical_path,
        target["model"].kind,
        "event_model_repaired",
        "model derivation was repaired",
        expected_artifact_id=target["model"].artifact_id,
        expected_version=target["model"].version,
        expected_digest=target["model"].digest,
    )
    completed = compiler.verify(
        replace(task, state=RevisionTaskState.CLAIMED),
        [replacement],
    )
    recorder = ExperimentCallRecorder(environment)
    recorder.rerun(target_goal, replacement)

    assert task.route is RevisionRoute.MODEL
    assert completed.state is RevisionTaskState.COMPLETED
    assert recorder.calls == [target_goal]
    for artifact in (
        target["result"],
        target["claim"],
        target["section"],
        panel_projection,
        verification_projection,
        package_projection,
    ):
        assert environment.services.artifact_graph.current(
            environment.services.run_id,
            artifact.logical_path,
        ).state is ArtifactState.STALE
    assert all(
        environment.services.artifact_graph.current(
            environment.services.run_id,
            artifact.logical_path,
        ).state is ArtifactState.VALID
        for artifact in unrelated.values()
    )


def test_paper_number_repair_skips_experiment_and_targets_re_review_roles(tmp_path):
    environment = _environment(tmp_path, "run_phase4_paper_repair")
    goal_id = "estimate-demand"
    artifacts = environment.artifacts[goal_id]
    criterion = _failure_criterion(
        "paper.numeric_copy",
        RevisionRoute.PAPER_VALUE,
        "paper_reviewer",
    )
    rubric, round_record, panel = _persist_failure_panel(
        environment,
        criterion,
        [artifacts["claim"], artifacts["section"]],
    )
    compiler = RevisionTaskCompiler()
    tasks = list(
        compiler.compile(panel, rubric, environment.services.artifact_graph)
    )
    environment.services.review_ledger.save_revision_tasks(tasks)
    for task in tasks:
        environment.services.review_ledger.update_revision_task(
            replace(task, state=RevisionTaskState.CLAIMED)
        )
        environment.services.review_ledger.update_revision_task(
            replace(task, state=RevisionTaskState.COMPLETED)
        )

    experiment_calls: list[str] = []
    environment.services.review_ledger.transition_round(
        round_record.round_id,
        ReviewRoundState.REVISION_REQUIRED,
    )
    next_round = environment.control.prepare_round(environment.services.run_id)

    assert len(tasks) == 1
    assert tasks[0].route is RevisionRoute.PAPER_VALUE
    assert set(tasks[0].target_artifact_ids) == {
        artifacts["claim"].artifact_id,
        artifacts["section"].artifact_id,
    }
    assert "experiment" not in tasks[0].invalidation_kinds
    assert "result" not in tasks[0].invalidation_kinds
    assert experiment_calls == []
    assert {case.reviewer_role for case in next_round.ready_cases} == {
        "paper_reviewer",
        "fact_checker",
    }
    assert environment.services.artifact_graph.current(
        environment.services.run_id,
        artifacts["result"].logical_path,
    ).state is ArtifactState.VALID


def test_targeted_section_re_review_carries_current_roles_through_package(tmp_path):
    environment = _environment(tmp_path, "run_phase4_targeted_release")
    raw_calls: list[str] = []
    bundle = build_native_phase4_tools(
        environment.services,
        legacy_tools=[_legacy_package_tool(environment, raw_calls)],
        review_control=environment.control,
    )
    first = environment.control.prepare_round(environment.services.run_id)
    target_section = environment.artifacts["estimate-demand"]["section"]

    for case in first.ready_cases:
        packet = _packet_for_case(environment.services, case.case_id)
        task_id = f"task_{case.round_id}_{case.reviewer_role}"
        environment.control.assign_case(case.case_id, task_id, case.reviewer_role)
        if case.reviewer_role == "fact_checker":
            environment.control.submit_fact_report(
                case_id=case.case_id,
                task_id=task_id,
                reviewer_role=case.reviewer_role,
                packet_digest=packet.digest,
                report=_passing_fact_report(case, packet),
                idempotency_key=f"submit:{task_id}",
            )
            continue

        verdict = _passing_verdict(
            case,
            packet,
            suffix=f"{case.round_id}_{case.reviewer_role}",
        )
        if case.reviewer_role == "paper_reviewer":
            target_locator_id = next(
                locator.locator_id
                for locator in packet.locators
                if locator.artifact_id == target_section.artifact_id
            )
            findings = [
                replace(
                    finding,
                    status=CriterionStatus.FAIL,
                    normalized_score=0.1,
                    severity="error",
                    locator_ids=[target_locator_id],
                    actionable_gap="Expand the affected derivation section.",
                    revision_route=RevisionRoute.SECTION.value,
                    affected_artifact_ids=[target_section.artifact_id],
                    affected_versions={
                        target_section.artifact_id: target_section.version
                    },
                )
                if finding.criterion_id == "paper.explanation"
                else finding
                for finding in verdict.findings
            ]
            verdict = replace(
                verdict,
                findings=findings,
                overall_status=CriterionStatus.FAIL,
                rationale="One section needs a local explanation repair.",
            )
        environment.control.submit_verdict(
            case_id=case.case_id,
            task_id=task_id,
            reviewer_role=case.reviewer_role,
            packet_digest=packet.digest,
            verdict=verdict,
            idempotency_key=f"submit:{task_id}",
        )

    first_panel = environment.control.aggregate_round(first.round_record.round_id)
    assert first_panel.panel_result.disposition == "revision_required"
    tasks = RevisionTaskCompiler().compile(
        first_panel.panel_result,
        first.rubric,
        environment.services.artifact_graph,
    )
    environment.services.review_ledger.save_revision_tasks(tasks)
    for task in tasks:
        environment.services.review_ledger.update_revision_task(
            replace(task, state=RevisionTaskState.CLAIMED)
        )
        environment.services.review_ledger.update_revision_task(
            replace(task, state=RevisionTaskState.COMPLETED)
        )

    second = environment.control.prepare_round(environment.services.run_id)
    assert {case.reviewer_role for case in second.ready_cases} == {"paper_reviewer"}
    _run_review_tasks(
        environment,
        bundle.role_tools,
        second.ready_cases,
        concurrent=False,
    )
    second_panel = environment.control.aggregate_round(second.round_record.round_id)
    assert second_panel.panel_result.disposition == "passed"

    final_case = _case_for_id(
        environment.services,
        second_panel.final_verifier_case_id,
    )
    _run_review_tasks(
        environment,
        bundle.role_tools,
        [final_case],
        concurrent=False,
    )
    verify_tool = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "run_final_verification"
    )
    verification = verify_tool.invoke({"run_id": environment.services.run_id})
    assert verification["package_allowed"] is True

    package_tool = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "package_submission"
    )
    package_tool.invoke({"run_id": environment.services.run_id})
    assert raw_calls == [environment.services.run_id]


def _aggregation_inputs(run_id: str):
    criterion = _failure_criterion(
        "model.context",
        RevisionRoute.MODEL,
        "model_reviewer",
    )
    rubric = RubricDefinition(
        rubric_id=f"rubric_{run_id}_facts",
        run_id=run_id,
        round_number=1,
        version=1,
        problem_contract_digest="a" * 64,
        goal_graph_digest="b" * 64,
        project_type="cumcm",
        problem_types=["research"],
        criteria=[criterion],
        policy=ReviewPolicy(),
        sources=["fixed:fact-integration"],
        rationale="Fact materiality integration fixture.",
        created_by_event_id="event_fact_integration_rubric",
        created_at=NOW,
    )
    round_record = ReviewRound(
        round_id=f"round_{run_id}_facts",
        run_id=run_id,
        round_number=1,
        rubric_id=rubric.rubric_id,
        rubric_digest=rubric.digest,
        state=ReviewRoundState.REVIEWING,
        case_ids=["case_fact_integration_model", "case_fact_integration_fact"],
        deterministic_results=[],
        blocked_roles=[],
        prior_round_id="",
        blocking_signature="",
        created_at=NOW,
        updated_at=NOW,
    )
    verdict = ReviewerVerdict(
        verdict_id=f"verdict_{run_id}_model",
        run_id=run_id,
        round_id=round_record.round_id,
        case_id="case_fact_integration_model",
        reviewer_role="model_reviewer",
        model_route="deepseek-v4-pro",
        rubric_digest=rubric.digest,
        packet_digest="c" * 64,
        attempt=1,
        findings=[
            ReviewFinding(
                finding_id="finding_fact_integration_model_pass",
                criterion_id=criterion.criterion_id,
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
        rationale="The local model context passes.",
        created_at=NOW,
    )
    return rubric, round_record, verdict


def _external_fact_report(
    run_id: str,
    round_record: ReviewRound,
    rubric: RubricDefinition,
    *,
    materiality: Materiality,
    status: CriterionStatus,
) -> FactCheckReport:
    return FactCheckReport(
        report_id=f"fact_report_{run_id}_{materiality.value}_{status.value}",
        run_id=run_id,
        round_id=round_record.round_id,
        case_id="case_fact_integration_fact",
        rubric_digest=rubric.digest,
        packet_digest="d" * 64,
        items=[
            FactCheckItem(
                claim_id=f"claim_external_{materiality.value}",
                materiality=materiality,
                status=status,
                bibliography_status=(
                    CriterionStatus.PASS
                    if status is CriterionStatus.PASS
                    else status
                ),
                proposition_status=status,
                locator_ids=[],
                message="External proposition availability is explicit.",
            )
        ],
        created_at=NOW,
    )


def test_external_fact_materiality_and_snapshot_resolution_preserve_local_result(
    tmp_path,
):
    environment = _environment(tmp_path, "run_phase4_external_facts")
    store = SourceSnapshotStore(
        environment.services.run_dir,
        environment.services.review_ledger,
    )
    local_result = environment.artifacts["sensor-audit"]["result"]
    local_identity = (
        local_result.artifact_id,
        local_result.version,
        local_result.digest,
    )
    rubric, round_record, verdict = _aggregation_inputs(environment.services.run_id)

    material_status = store.materiality_disposition(
        Materiality.MATERIAL,
        source_available=False,
    )
    background_status = store.materiality_disposition(
        Materiality.BACKGROUND,
        source_available=False,
    )
    material_panel = ReviewAggregator().aggregate(
        round_record,
        rubric,
        [],
        [verdict],
        _external_fact_report(
            environment.services.run_id,
            round_record,
            rubric,
            materiality=Materiality.MATERIAL,
            status=material_status,
        ),
    )
    background_panel = ReviewAggregator().aggregate(
        round_record,
        rubric,
        [],
        [verdict],
        _external_fact_report(
            environment.services.run_id,
            round_record,
            rubric,
            materiality=Materiality.BACKGROUND,
            status=background_status,
        ),
    )

    assert material_panel.disposition == "revision_required"
    assert "fact.proposition" in material_panel.blocking_criterion_ids
    assert background_panel.disposition == "passed"
    assert background_panel.warning_ids == ["claim_external_background"]
    assert all(
        "claim_external_background" not in section.claim_ids
        for section in environment.assembly.sections
        if section.kind in {SectionKind.ABSTRACT, SectionKind.CONCLUSION}
    )

    content = "The bounded method reduces measured error under condition C."
    snapshot = store.capture(
        run_id=environment.services.run_id,
        source_id="source_bounded_method",
        canonical_uri="https://example.org/bounded-method",
        title="Bounded method",
        authors=["A. Researcher"],
        year=2025,
        content=content,
        retrieved_at=NOW,
    )
    proposition = store.verify_proposition(
        snapshot.snapshot_id,
        "reduces measured error under condition C",
        0,
        len(content),
        snapshot.content_digest,
    )
    bibliography = store.verify_bibliography(
        snapshot,
        {
            "title": "Bounded method",
            "authors": ["A. Researcher"],
            "year": 2025,
            "canonical_uri": "https://example.org/bounded-method",
        },
    )
    resolved_panel = ReviewAggregator().aggregate(
        round_record,
        rubric,
        [],
        [verdict],
        _external_fact_report(
            environment.services.run_id,
            round_record,
            rubric,
            materiality=Materiality.MATERIAL,
            status=CriterionStatus.PASS,
        ),
    )
    current_result = environment.services.artifact_graph.current(
        environment.services.run_id,
        local_result.logical_path,
    )

    assert proposition.status == CriterionStatus.PASS.value
    assert bibliography.status == CriterionStatus.PASS.value
    assert resolved_panel.disposition == "passed"
    assert (
        current_result.artifact_id,
        current_result.version,
        current_result.digest,
    ) == local_identity


def _disagreement_verdict(
    run_id: str,
    round_record: ReviewRound,
    rubric: RubricDefinition,
    *,
    suffix: str,
    status: CriterionStatus,
    score: float,
) -> ReviewerVerdict:
    adverse = status is not CriterionStatus.PASS
    return ReviewerVerdict(
        verdict_id=f"verdict_disagreement_{suffix}",
        run_id=run_id,
        round_id=round_record.round_id,
        case_id=f"case_disagreement_{suffix}",
        reviewer_role=(
            "model_reviewer" if suffix == "model" else "paper_reviewer"
        ),
        model_route="deepseek-v4-pro",
        rubric_digest=rubric.digest,
        packet_digest=("e" if suffix == "model" else "f") * 64,
        attempt=1,
        findings=[
            ReviewFinding(
                finding_id=f"finding_disagreement_{suffix}",
                criterion_id="model.formulation",
                status=status,
                normalized_score=score,
                severity="error" if adverse else "info",
                materiality=Materiality.MATERIAL,
                confidence=0.9,
                locator_ids=[f"loc_disagreement_{suffix}"] if adverse else [],
                actionable_gap="Repair the disputed formulation." if adverse else "",
                revision_route="model" if adverse else "",
                affected_artifact_ids=[],
                affected_versions={},
            )
        ],
        overall_status=status,
        confidence=0.9,
        rationale="The role reports its independent bounded judgment.",
        created_at=NOW,
    )


def test_arbitration_cannot_override_hard_gate_and_round_policy_is_bounded(tmp_path):
    run_id = "run_phase4_disagreement"
    hard_criterion = RubricCriterion(
        criterion_id="evidence.current_artifact",
        title="Current evidence",
        requirement="Every material artifact identity is current.",
        reviewer_role="fact_checker",
        evaluation_mode=EvaluationMode.DETERMINISTIC,
        weight=1.0,
        blocking=True,
        hard_veto=True,
        materiality=Materiality.MATERIAL,
        required_evidence_kinds=[],
        pass_rule="Every current artifact identity matches.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route="paper_value",
        affected_artifact_kinds=["claim", "paper_section"],
    )
    disputed_criterion = _failure_criterion(
        "model.formulation",
        RevisionRoute.MODEL,
        "model_reviewer",
    )
    rubric = RubricDefinition(
        rubric_id="rubric_phase4_disagreement",
        run_id=run_id,
        round_number=1,
        version=1,
        problem_contract_digest="a" * 64,
        goal_graph_digest="b" * 64,
        project_type="cumcm",
        problem_types=["optimization"],
        criteria=[hard_criterion, disputed_criterion],
        policy=ReviewPolicy(),
        sources=["fixed:disagreement-integration"],
        rationale="Disagreement and hard gate integration fixture.",
        created_by_event_id="event_disagreement_rubric",
        created_at=NOW,
    )
    hard_check = DeterministicCheckResult(
        check_id="check_disagreement_hard_gate",
        criterion_id=hard_criterion.criterion_id,
        status=CriterionStatus.FAIL.value,
        blocking=True,
        expected_value="current artifact identity",
        observed_value="stale artifact identity",
        comparison_rule="exact",
        locator_ids=["loc_hard_gate"],
        message="The deterministic current-artifact gate failed.",
    )
    round_record = ReviewRound(
        round_id="round_phase4_disagreement",
        run_id=run_id,
        round_number=1,
        rubric_id=rubric.rubric_id,
        rubric_digest=rubric.digest,
        state=ReviewRoundState.REVIEWING,
        case_ids=["case_disagreement_model", "case_disagreement_paper"],
        deterministic_results=[hard_check],
        blocked_roles=[],
        prior_round_id="",
        blocking_signature="",
        created_at=NOW,
        updated_at=NOW,
    )
    verdicts = [
        _disagreement_verdict(
            run_id,
            round_record,
            rubric,
            suffix="model",
            status=CriterionStatus.PASS,
            score=0.95,
        ),
        _disagreement_verdict(
            run_id,
            round_record,
            rubric,
            suffix="paper",
            status=CriterionStatus.FAIL,
            score=0.10,
        ),
    ]
    fact_report = FactCheckReport(
        report_id="fact_report_disagreement",
        run_id=run_id,
        round_id=round_record.round_id,
        case_id="case_disagreement_fact",
        rubric_digest=rubric.digest,
        packet_digest="1" * 64,
        items=[
            FactCheckItem(
                claim_id="claim_disagreement_context",
                materiality=Materiality.MATERIAL,
                status=CriterionStatus.PASS,
                bibliography_status=CriterionStatus.PASS,
                proposition_status=CriterionStatus.PASS,
                locator_ids=[],
                message="The context claim passes.",
            )
        ],
        created_at=NOW,
    )
    aggregator = ReviewAggregator()
    initial = aggregator.aggregate(
        round_record,
        rubric,
        [hard_check],
        verdicts,
        fact_report,
    )
    disagreement = initial.disagreements[0]
    arbitration = ArbitrationVerdict(
        arbitration_id="arbitration_phase4_disagreement",
        run_id=run_id,
        round_id=round_record.round_id,
        panel_id=initial.panel_id,
        rubric_digest=rubric.digest,
        disagreement_ids=[disagreement.disagreement_id],
        original_verdict_ids=[item.verdict_id for item in verdicts],
        packet_digests=[item.packet_digest for item in verdicts],
        criterion_statuses={
            disputed_criterion.criterion_id: CriterionStatus.PASS
        },
        rationale="The scoped evidence resolves only the reviewer disagreement.",
        unresolved_criterion_ids=[],
        created_at=NOW,
    )
    resolved = aggregator.aggregate(
        round_record,
        rubric,
        [hard_check],
        verdicts,
        fact_report,
        arbitration,
    )

    assert initial.disposition == "arbitration_required"
    assert resolved.disagreements[0].resolved is True
    assert disputed_criterion.criterion_id not in resolved.blocking_criterion_ids
    assert hard_criterion.criterion_id in resolved.blocking_criterion_ids
    assert resolved.disposition == "revision_required"

    environment = _environment(tmp_path, "run_phase4_bounded_rounds")
    criterion = _failure_criterion(
        "model.derivation",
        RevisionRoute.MODEL,
        "model_reviewer",
    )
    failure_rubric, _, failure_panel = _persist_failure_panel(
        environment,
        criterion,
        [environment.artifacts["sensor-audit"]["model"]],
    )
    base_task = RevisionTaskCompiler().compile(
        failure_panel,
        failure_rubric,
        environment.services.artifact_graph,
    )[0]

    def bounded_round(number: int) -> RevisionRound:
        round_id = f"bounded_round_{number}"
        task = replace(
            base_task,
            task_id=f"bounded_task_{number}",
            round_id=round_id,
            state=RevisionTaskState.COMPLETED,
            idempotency_key=f"bounded:{number}",
        )
        return RevisionRound(
            revision_round_id=f"bounded_revision_round_{number}",
            run_id=base_task.run_id,
            round_id=round_id,
            round_number=number,
            starting_versions=dict(base_task.target_versions),
            rubric_digest=failure_rubric.digest,
            review_case_ids=[f"bounded_case_{number}"],
            tasks=[task],
            blocking_before={"model.derivation": "fail"},
            blocking_after={"model.derivation": "fail"},
            score_trajectory=[0.2, 0.2],
            disposition="in_progress",
        )

    controller = RevisionRoundController()
    first = bounded_round(1)
    repeated = controller.evaluate(
        bounded_round(2),
        [first],
        evidence_available=True,
        budget_available=True,
    )
    terminal = controller.evaluate(
        bounded_round(3),
        [],
        evidence_available=True,
        budget_available=True,
    )

    assert repeated.stop is True
    assert repeated.runtime_status is RuntimeStatus.PARTIAL
    assert "repeated_blocking_signature" in repeated.reason_codes
    assert terminal.stop is True
    assert terminal.runtime_status is RuntimeStatus.PARTIAL
    assert "round_limit" in terminal.reason_codes


def _review_control_for_services(services) -> ReviewControlPlane:
    rubric_service = RubricService(
        goal_graph_store=services.goal_graph_store,
        artifact_graph=services.artifact_graph,
        review_ledger=services.review_ledger,
    )
    return ReviewControlPlane(
        review_ledger=services.review_ledger,
        rubric_service=rubric_service,
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
        evidence_verifier=LocalEvidenceVerifier(
            services.run_id,
            services.artifact_graph,
        ),
    )


def test_restart_replays_committed_verdict_and_stale_packet_is_superseded(tmp_path):
    environment = _environment(tmp_path, "run_phase4_restart_replay")
    bundle = build_native_phase4_tools(
        environment.services,
        review_control=environment.control,
    )
    preparation = environment.control.prepare_round(environment.services.run_id)
    model_case = next(
        case
        for case in preparation.ready_cases
        if case.reviewer_role == "model_reviewer"
    )
    models = _run_review_tasks(
        environment,
        bundle.role_tools,
        [model_case],
        concurrent=False,
    )
    model = models["model_reviewer"]
    provider_response_count = model.response_index
    packet = _packet_for_case(environment.services, model_case.case_id)
    task_id = f"task_{model_case.round_id}_{model_case.reviewer_role}"
    output = _passing_verdict(
        model_case,
        packet,
        suffix=f"{model_case.round_id}_{model_case.reviewer_role}",
    ).to_json_dict()

    reopened = bootstrap_runtime(
        environment.services.run_id,
        environment.services.run_dir,
        environment.services.goal,
    )
    reopened_control = _review_control_for_services(reopened)
    reopened_bundle = build_native_phase4_tools(
        reopened,
        review_control=reopened_control,
    )
    submit_tool = next(
        tool
        for tool in reopened_bundle.role_tools["model_reviewer"]
        if tool.name == "submit_review_verdict"
    )
    replay = submit_tool.invoke(
        {
            "case_id": model_case.case_id,
            "task_id": task_id,
            "packet_digest": packet.digest,
            "output": output,
            "idempotency_key": f"submit:{task_id}",
        }
    )
    with reopened.database.connection() as connection:
        verdict_count = connection.execute(
            "SELECT COUNT(*) FROM reviewer_verdicts WHERE review_case_id = ?",
            (model_case.case_id,),
        ).fetchone()[0]

    assert replay["verdict_id"] == output["verdict_id"]
    assert verdict_count == 1
    assert model.response_index == provider_response_count

    stale_environment = _environment(tmp_path, "run_phase4_stale_packet")
    stale_bundle = build_native_phase4_tools(
        stale_environment.services,
        review_control=stale_environment.control,
    )
    stale_preparation = stale_environment.control.prepare_round(
        stale_environment.services.run_id
    )
    stale_case = next(
        case
        for case in stale_preparation.ready_cases
        if case.reviewer_role == "experiment_reviewer"
    )
    stale_packet = _packet_for_case(
        stale_environment.services,
        stale_case.case_id,
    )
    stale_task_id = f"task_{stale_case.round_id}_{stale_case.reviewer_role}"
    stale_environment.services.event_ledger.append(
        NewRunEvent(
            event_id="event_stale_packet_task_started",
            run_id=stale_environment.services.run_id,
            event_type="subagent.started",
            actor_id="task_envelope_middleware",
            payload={
                "task_id": stale_task_id,
                "subagent_type": stale_case.reviewer_role,
                "review_case_id": stale_case.case_id,
                "packet_digest": stale_packet.digest,
                "rubric_digest": stale_preparation.rubric.digest,
                "expected_output_type": "ReviewerVerdict",
            },
        )
    )
    stale_environment.control.assign_case(
        stale_case.case_id,
        stale_task_id,
        stale_case.reviewer_role,
    )
    changed_locator = stale_packet.locators[0]
    changed = stale_environment.services.artifact_graph.current(
        stale_environment.services.run_id,
        changed_locator.logical_path,
    )
    assert changed is not None
    changed_path = stale_environment.services.run_dir / changed.logical_path
    changed_path.write_text(
        changed_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    stale_environment.services.artifact_graph.register_replacement(
        stale_environment.services.run_id,
        changed.logical_path,
        changed.kind,
        "event_packet_input_replaced",
        "review packet input changed during review",
        expected_artifact_id=changed.artifact_id,
        expected_version=changed.version,
        expected_digest=changed.digest,
    )
    stale_submit = next(
        tool
        for tool in stale_bundle.role_tools["experiment_reviewer"]
        if tool.name == "submit_review_verdict"
    )
    stale_output = _passing_verdict(
        stale_case,
        stale_packet,
        suffix="stale_experiment",
    ).to_json_dict()

    with pytest.raises(ReviewAccessError, match="stale"):
        stale_submit.invoke(
            {
                "case_id": stale_case.case_id,
                "task_id": stale_task_id,
                "packet_digest": stale_packet.digest,
                "output": stale_output,
                "idempotency_key": "submit:stale-experiment",
            }
        )

    assert _case_for_id(
        stale_environment.services,
        stale_case.case_id,
    ).state is ReviewCaseState.SUPERSEDED
