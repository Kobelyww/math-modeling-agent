from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence
from uuid import uuid4

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from agent_app.deepagent.native_package import build_verified_package_tool
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.evidence_verification import LocalEvidenceVerifier
from agent_app.runtime.final_verification import (
    FinalVerificationError,
    FinalVerificationService,
)
from agent_app.runtime.paper_composition import (
    PaperCompositionError,
    PaperCompositionService,
)
from agent_app.runtime.paper_contracts import (
    PaperContractError,
    SectionAssignment,
    SectionSubmission,
)
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    FactCheckReport,
    ReviewContractError,
    ReviewerVerdict,
    RubricDefinition,
)
from agent_app.runtime.review_control import ReviewAccessError, ReviewControlPlane
from agent_app.runtime.review_rubric import RubricService
from agent_app.runtime.revision import RevisionTaskCompiler
from agent_app.runtime.revision_contracts import RevisionTask
from agent_app.runtime.research_acceptance_contracts import ResearchPhase


_NATIVE_MONOLITH_NAMES = frozenset(
    {
        "draft_competition_paper",
        "review_submission",
        "package_submission",
    }
)
_NATIVE_COORDINATOR_LEGACY_NAMES = frozenset({"ingest_inputs"})
_REVIEWER_ROLES = (
    "model_reviewer",
    "experiment_reviewer",
    "paper_reviewer",
    "fact_checker",
    "review_arbiter",
    "final_verifier",
)


@dataclass(frozen=True)
class NativePhase4ToolBundle:
    coordinator_tools: Sequence[BaseTool]
    role_tools: Mapping[str, Sequence[BaseTool]]

    def __post_init__(self) -> None:
        coordinator_tools = tuple(self.coordinator_tools)
        if not all(isinstance(tool, BaseTool) for tool in coordinator_tools):
            raise TypeError("coordinator_tools must contain BaseTool values")
        role_tools = {
            role: tuple(tools) for role, tools in self.role_tools.items()
        }
        if any(
            not isinstance(role, str)
            or not role
            or not all(isinstance(tool, BaseTool) for tool in tools)
            for role, tools in role_tools.items()
        ):
            raise TypeError("role_tools must map roles to BaseTool sequences")
        object.__setattr__(self, "coordinator_tools", coordinator_tools)
        object.__setattr__(self, "role_tools", MappingProxyType(role_tools))


class _StrictToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ActiveRunInput(_StrictToolInput):
    run_id: str = Field(min_length=1)


class ReviewRoundInput(ActiveRunInput):
    round_id: str = Field(min_length=1)


class VerifyRevisionTaskInput(ActiveRunInput):
    revision_task_id: str = Field(min_length=1)
    observed_artifact_ids: list[str]


class ReadReviewPacketInput(_StrictToolInput):
    case_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    packet_digest: str = Field(min_length=64, max_length=64)


class SubmitReviewVerdictInput(ReadReviewPacketInput):
    output: dict[str, Any]
    idempotency_key: str = Field(min_length=1)


class DraftPaperSectionInput(_StrictToolInput):
    task_id: str = Field(min_length=1)
    claim_ids: list[str] = Field(
        description="Verified claim IDs actually used in the bound section."
    )
    symbol_ids: list[str] = Field(
        description="Governed symbol IDs actually used in the bound section."
    )
    citation_ids: list[str] = Field(
        description="Approved citation IDs actually used in the bound section."
    )
    formula_ids: list[str] = Field(
        description="Formula IDs written verbatim in the bound Markdown file."
    )
    table_ids: list[str] = Field(
        description="Table IDs written verbatim in the bound Markdown file."
    )
    figure_ids: list[str] = Field(
        description="Figure IDs written verbatim in the bound Markdown file."
    )
    locked_tokens: list[str] = Field(
        description=(
            "Material numeric tokens and every formula, table, or figure ID that "
            "already appears verbatim in the bound Markdown file."
        )
    )


def _unaccepted_goal_ids(
    services: RuntimeServices,
    run_id: str,
    graph: Any | None,
) -> list[str]:
    if graph is None:
        return []
    return [
        node.goal_id
        for node in graph.nodes
        if services.research_acceptance_ledger.current_acceptance(
            run_id,
            ResearchPhase.GOAL_SOLUTION,
            node.goal_id,
        )
        is None
    ]


def build_native_phase4_tools(
    services: RuntimeServices,
    *,
    legacy_tools: Sequence[BaseTool | Any] = (),
    review_control: ReviewControlPlane | Any | None = None,
    paper_composition: PaperCompositionService | Any | None = None,
    revision_compiler: RevisionTaskCompiler | Any | None = None,
    final_verification_service: FinalVerificationService | Any | None = None,
) -> NativePhase4ToolBundle:
    active_control = review_control or _build_review_control(services)
    active_paper = paper_composition or PaperCompositionService(
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
        event_ledger=services.event_ledger,
    )
    active_compiler = revision_compiler or RevisionTaskCompiler()
    active_final_verification = final_verification_service or FinalVerificationService(
        review_ledger=services.review_ledger,
        artifact_graph=services.artifact_graph,
        event_ledger=services.event_ledger,
    )

    def prepare_paper_sections(run_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        graph = services.goal_graph_store.current(run_id)
        if graph is None:
            raise ValueError("active run has no current GoalGraph")
        unaccepted_goal_ids = _unaccepted_goal_ids(services, run_id, graph)
        if unaccepted_goal_ids:
            joined = ", ".join(unaccepted_goal_ids)
            return {
                "ok": False,
                "code": "research_not_ready",
                "message": (
                    "paper section preparation requires accepted goal solutions for: "
                    f"{joined}"
                ),
                "repairable": True,
                "unaccepted_goal_ids": unaccepted_goal_ids,
                "required_action": (
                    "Repair or complete every listed goal solution and obtain a current "
                    "research.accepted verdict before preparing paper sections."
                ),
            }
        assignments = list(active_paper.prepare_early_assignments(run_id))
        unavailable_goal_ids: list[str] = []
        for goal_id in graph.topological_order():
            try:
                assignments.append(
                    active_paper.prepare_subproblem_assignment(run_id, goal_id)
                )
            except PaperCompositionError:
                unavailable_goal_ids.append(goal_id)
        assignments.extend(active_paper.prepare_final_assignments(run_id))
        unique = {
            assignment.assignment_id: assignment
            for assignment in assignments
            if _assignment_requires_writer(services, assignment)
        }
        return {
            "ok": True,
            "assignments": [
                _section_assignment_payload(services, assignment)
                for assignment in unique.values()
            ],
            "unavailable_goal_ids": unavailable_goal_ids,
        }

    def prepare_review_round(run_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        graph = services.goal_graph_store.current(run_id)
        unaccepted_goal_ids = _unaccepted_goal_ids(services, run_id, graph)
        if unaccepted_goal_ids:
            joined = ", ".join(unaccepted_goal_ids)
            return {
                "ok": False,
                "code": "research_not_ready",
                "message": (
                    "review preparation requires accepted goal solutions for: "
                    f"{joined}"
                ),
                "repairable": True,
                "unaccepted_goal_ids": unaccepted_goal_ids,
                "required_action": (
                    "Repair or complete every listed goal solution and obtain a current "
                    "research.accepted verdict before preparing reviewers."
                ),
            }
        try:
            preparation = active_control.prepare_round(run_id)
        except ReviewAccessError as exc:
            message = str(exc)
            if message.startswith("review_round_limit_exhausted:"):
                return {
                    "ok": False,
                    "code": "review_round_limit_exhausted",
                    "message": message,
                    "repairable": False,
                    "required_action": (
                        "Stop automatic reviewer retries and surface the partial "
                        "review state."
                    ),
                }
            raise
        return _public_contract(preparation)

    def aggregate_review_round(run_id: str, round_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        try:
            observation = active_control.aggregate_round(round_id)
        except ReviewAccessError as exc:
            return {
                "ok": False,
                "code": "review_round_not_ready",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Complete or re-delegate every unresolved review case, then "
                    "call aggregate_review_round again."
                ),
            }
        payload = _public_contract(observation)
        case_ids = [
            observation.review_arbiter_case_id,
            observation.final_verifier_case_id,
        ]
        payload["delegation_cases"] = [
            _review_case_reference(services, case_id)
            for case_id in case_ids
            if case_id
        ]
        return payload

    def compile_revision_tasks(run_id: str, round_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        resolved_round_id = round_id
        if round_id.strip().lower() == "latest":
            current_round = services.review_ledger.current_round(run_id)
            if current_round is None:
                return {
                    "ok": False,
                    "code": "review_round_not_ready",
                    "message": "no review round exists for the active run",
                    "repairable": True,
                    "required_action": (
                        "Complete all research goals, assemble the paper, and prepare a "
                        "review round before compiling revision tasks."
                    ),
                }
            resolved_round_id = current_round.round_id
        try:
            observation = active_control.aggregate_round(resolved_round_id)
        except ReviewAccessError as exc:
            return {
                "ok": False,
                "code": "review_round_not_ready",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Complete and aggregate the cited review round before compiling "
                    "revision tasks."
                ),
            }
        panel = observation.panel_result
        rubric = _rubric_for_round(services, resolved_round_id)
        compiled = tuple(
            active_compiler.compile(panel, rubric, services.artifact_graph)
        )
        prior_attempts = _revision_tasks_for_round(services, resolved_round_id)
        active, created, retry_origins = active_compiler.reconcile_attempts(
            compiled,
            prior_attempts,
        )
        services.review_ledger.save_revision_tasks(created)
        for retry_task_id, failed_task_id in retry_origins.items():
            services.event_ledger.append(
                NewRunEvent(
                    event_id=f"event_{uuid4().hex}",
                    run_id=run_id,
                    event_type="revision.task_retry_scheduled",
                    actor_id="native_revision_control",
                    payload={
                        "failed_revision_task_id": failed_task_id,
                        "revision_task_id": retry_task_id,
                        "round_id": resolved_round_id,
                    },
                    idempotency_key=f"revision-retry:{retry_task_id}",
                )
            )
        return {
            "ok": True,
            "round_id": resolved_round_id,
            "revision_tasks": [task.to_json_dict() for task in active],
            "affected_reviewer_roles": list(
                active_compiler.affected_reviewer_roles(active)
            ),
        }

    def verify_revision_task(
        run_id: str,
        revision_task_id: str,
        observed_artifact_ids: list[str],
    ) -> dict[str, Any]:
        _require_active_run(services, run_id)
        task = _revision_task(services, revision_task_id)
        if task.run_id != run_id:
            raise ValueError("revision task does not belong to the active run")
        current = {
            artifact.artifact_id: artifact
            for artifact in services.artifact_graph.list_current(
                run_id,
                include_stale=True,
            )
        }
        unknown = sorted(set(observed_artifact_ids) - set(current))
        if unknown:
            raise ValueError(
                "observed artifact IDs are not current: " + ", ".join(unknown)
            )
        verified = active_compiler.verify(
            task,
            [current[artifact_id] for artifact_id in observed_artifact_ids],
        )
        saved = services.review_ledger.update_revision_task(verified)
        return {"ok": True, "revision_task": saved.to_json_dict()}

    def assemble_paper(run_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        try:
            assembly = active_paper.assemble(run_id)
        except PaperCompositionError as exc:
            return {
                "ok": False,
                "code": "paper_not_ready",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Call prepare_paper_sections, complete every returned assignment, "
                    "then call assemble_paper again."
                ),
            }
        return {
            "ok": True,
            "assembly": assembly.to_json_dict(),
        }

    def run_final_verification(run_id: str) -> dict[str, Any]:
        _require_active_run(services, run_id)
        try:
            verification = active_final_verification.verify(run_id)
        except FinalVerificationError as exc:
            return {
                "ok": False,
                "code": "final_verification_not_ready",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Complete review aggregation and every required revision before "
                    "calling run_final_verification again."
                ),
            }
        return _public_contract(verification)

    raw_package_tools = [
        tool for tool in legacy_tools if _tool_name(tool) == "package_submission"
    ]
    if len(raw_package_tools) > 1:
        raise ValueError("native runtime requires exactly one raw package tool")
    guarded_package = (
        build_verified_package_tool(
            services,
            raw_package_tools[0],
            final_verification_service=active_final_verification,
        )
        if raw_package_tools
        else None
    )

    native_coordinator_tools = [
        StructuredTool.from_function(
            name="prepare_paper_sections",
            description=(
                "Return only currently eligible evidence-bound section assignments "
                "for the active run without drafting any section."
            ),
            func=prepare_paper_sections,
            args_schema=ActiveRunInput,
        ),
        StructuredTool.from_function(
            name="prepare_review_round",
            description=(
                "Freeze the current rubric and prepare independent immutable review "
                "cases and evidence packets."
            ),
            func=prepare_review_round,
            args_schema=ActiveRunInput,
        ),
        StructuredTool.from_function(
            name="aggregate_review_round",
            description=(
                "Aggregate a completed independent review round without weakening "
                "deterministic hard gates."
            ),
            func=aggregate_review_round,
            args_schema=ReviewRoundInput,
        ),
        StructuredTool.from_function(
            name="compile_revision_tasks",
            description=(
                "Compile the current blocking review findings into minimal immutable "
                "revision tasks."
            ),
            func=compile_revision_tasks,
            args_schema=ReviewRoundInput,
        ),
        StructuredTool.from_function(
            name="verify_revision_task",
            description=(
                "Verify one claimed revision task against current replacement "
                "artifacts and persist its terminal state."
            ),
            func=verify_revision_task,
            args_schema=VerifyRevisionTaskInput,
        ),
        StructuredTool.from_function(
            name="assemble_paper",
            description=(
                "Deterministically assemble accepted evidence-first sections without "
                "a whole-paper model rewrite."
            ),
            func=assemble_paper,
            args_schema=ActiveRunInput,
        ),
        StructuredTool.from_function(
            name="run_final_verification",
            description=(
                "Run the deterministic final release checks and write immutable "
                "verification plus compatibility review projections."
            ),
            func=run_final_verification,
            args_schema=ActiveRunInput,
        ),
    ]
    filtered_legacy = [
        tool
        for tool in legacy_tools
        if _tool_name(tool) in _NATIVE_COORDINATOR_LEGACY_NAMES
    ]
    coordinator_tools = [*filtered_legacy, *native_coordinator_tools]
    if guarded_package is not None:
        coordinator_tools.append(guarded_package)
    _require_unique_tool_names(coordinator_tools, "coordinator")

    role_tools = {
        role: _build_reviewer_tools(services, active_control, role)
        for role in _REVIEWER_ROLES
    }
    role_tools["section_writer"] = (
        _build_section_writer_tool(services, active_paper),
    )
    return NativePhase4ToolBundle(
        coordinator_tools=coordinator_tools,
        role_tools=role_tools,
    )


def _build_review_control(services: RuntimeServices) -> ReviewControlPlane:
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


def _build_reviewer_tools(
    services: RuntimeServices,
    review_control: ReviewControlPlane | Any,
    actor_role: str,
) -> tuple[BaseTool, BaseTool]:
    def read_review_packet(
        case_id: str,
        task_id: str,
        packet_digest: str,
    ) -> dict[str, Any]:
        binding = _require_task_binding(
            services,
            task_id=task_id,
            subagent_type=actor_role,
            review_case_id=case_id,
            packet_digest=packet_digest,
        )
        packet = review_control.read_packet(
            case_id,
            task_id,
            actor_role,
            packet_digest,
        )
        rubric_digest = getattr(packet, "rubric_digest", "")
        if rubric_digest and rubric_digest != binding.get("rubric_digest"):
            raise ValueError("review packet rubric does not match the bound task")
        if actor_role == "review_arbiter":
            return _arbitration_context(services, packet)
        payload = _public_contract(packet)
        if actor_role == "fact_checker":
            payload["expected_output_schema"] = {
                "type": "FactCheckReport",
                "required_fields": [
                    "report_id",
                    "run_id",
                    "round_id",
                    "case_id",
                    "rubric_digest",
                    "packet_digest",
                    "items",
                    "created_at",
                ],
                "item_required_fields": [
                    "claim_id",
                    "materiality",
                    "status",
                    "bibliography_status",
                    "proposition_status",
                    "locator_ids",
                    "message",
                ],
                "materiality_values": ["material", "background"],
                "status_values": [
                    "pass",
                    "fail",
                    "limited",
                    "unverifiable",
                    "not_applicable",
                ],
                "rules": [
                    "items must be nonempty and claim_id values must be unique",
                    "status must equal the worse of bibliography_status and proposition_status",
                    "created_at must be an ISO-8601 timestamp with timezone",
                ],
            }
        else:
            payload["expected_output_schema"] = _reviewer_verdict_schema()
            payload["assigned_criteria"] = _assigned_reviewer_criteria(
                services,
                packet,
            )
        return payload

    def submit_review_verdict(
        case_id: str,
        task_id: str,
        packet_digest: str,
        output: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        binding = _require_task_binding(
            services,
            task_id=task_id,
            subagent_type=actor_role,
            review_case_id=case_id,
            packet_digest=packet_digest,
        )
        try:
            if actor_role == "fact_checker":
                _require_expected_output(binding, "FactCheckReport")
                report = FactCheckReport.from_json_dict(output)
                saved = review_control.submit_fact_report(
                    case_id=case_id,
                    task_id=task_id,
                    reviewer_role=actor_role,
                    packet_digest=packet_digest,
                    report=report,
                    idempotency_key=idempotency_key,
                )
            elif actor_role == "review_arbiter":
                review_control.read_packet(
                    case_id,
                    task_id,
                    actor_role,
                    packet_digest,
                )
                _require_expected_output(binding, "ArbitrationVerdict")
                verdict = ArbitrationVerdict.from_json_dict(output)
                saved = review_control.submit_arbitration(
                    verdict,
                    idempotency_key=idempotency_key,
                )
            else:
                _require_expected_output(binding, "ReviewerVerdict")
                verdict = ReviewerVerdict.from_json_dict(output)
                saved = review_control.submit_verdict(
                    case_id=case_id,
                    task_id=task_id,
                    reviewer_role=actor_role,
                    packet_digest=packet_digest,
                    verdict=verdict,
                    idempotency_key=idempotency_key,
                )
        except (ReviewContractError, TypeError) as exc:
            return {
                "success": False,
                "code": "invalid_review_submission",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Read the bound review packet again, construct every field of "
                    f"the expected {binding.get('expected_output_type')} contract, "
                    "then call submit_review_verdict again."
                ),
            }
        return _public_contract(saved)

    return (
        StructuredTool.from_function(
            name="read_review_packet",
            description=(
                f"Read only the immutable evidence packet assigned to this "
                f"{actor_role} task."
            ),
            func=read_review_packet,
            args_schema=ReadReviewPacketInput,
        ),
        StructuredTool.from_function(
            name="submit_review_verdict",
            description=(
                f"Submit exactly one schema-valid {actor_role} output for the bound "
                "case and packet."
            ),
            func=submit_review_verdict,
            args_schema=SubmitReviewVerdictInput,
        ),
    )


def _reviewer_verdict_schema() -> dict[str, Any]:
    status_values = [
        "pass",
        "fail",
        "limited",
        "unverifiable",
        "not_applicable",
    ]
    return {
        "type": "ReviewerVerdict",
        "required_fields": [
            "verdict_id",
            "run_id",
            "round_id",
            "case_id",
            "reviewer_role",
            "model_route",
            "rubric_digest",
            "packet_digest",
            "attempt",
            "findings",
            "overall_status",
            "confidence",
            "rationale",
            "created_at",
        ],
        "status_values": status_values,
        "finding": {
            "required_fields": [
                "finding_id",
                "criterion_id",
                "status",
                "normalized_score",
                "severity",
                "materiality",
                "confidence",
                "locator_ids",
                "actionable_gap",
                "revision_route",
                "affected_artifact_ids",
                "affected_versions",
            ],
            "status_values": status_values,
            "severity_values": ["info", "warning", "error", "critical"],
            "materiality_values": ["material", "background"],
            "normalized_score_type": "number in [0,1] or null",
            "confidence_type": "number in [0,1]",
            "affected_versions_type": "object<string, positive integer>",
        },
        "rules": [
            "findings must cover exactly every criterion_id assigned by the case",
            "for every adverse finding copy revision_route exactly from assigned_criteria",
            "affected_versions keys must exactly equal affected_artifact_ids",
            "fail or limited findings require at least one packet locator_id",
            "fail, limited, or unverifiable findings require nonblank actionable_gap and revision_route",
            "revision_route must match ^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$ with no slash or spaces",
            "overall_status must be fail when any finding fails",
            "created_at must be an ISO-8601 timestamp with timezone",
        ],
    }


def _assigned_reviewer_criteria(
    services: RuntimeServices,
    packet: Any,
) -> list[dict[str, Any]]:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT payload_json FROM review_rubrics
            WHERE run_id = ? AND digest = ?
            ORDER BY round_number DESC LIMIT 1
            """,
            (services.run_id, packet.rubric_digest),
        ).fetchone()
    if row is None:
        return []
    rubric = RubricDefinition.from_json_dict(json.loads(row["payload_json"]))
    by_id = {criterion.criterion_id: criterion for criterion in rubric.criteria}
    return [
        {
            "criterion_id": criterion_id,
            "revision_route": by_id[criterion_id].revision_route,
            "affected_artifact_kinds": list(
                by_id[criterion_id].affected_artifact_kinds
            ),
        }
        for criterion_id in packet.criterion_ids
        if criterion_id in by_id
    ]


def _build_section_writer_tool(
    services: RuntimeServices,
    paper_composition: PaperCompositionService | Any,
) -> BaseTool:
    def draft_paper_section(
        task_id: str,
        claim_ids: list[str],
        symbol_ids: list[str],
        citation_ids: list[str],
        formula_ids: list[str],
        table_ids: list[str],
        figure_ids: list[str],
        locked_tokens: list[str],
    ) -> dict[str, Any]:
        binding = _require_task_binding(
            services,
            task_id=task_id,
            subagent_type="section_writer",
        )
        _require_expected_output(binding, "SectionArtifact", allow_blank=True)
        assignment = _require_section_assignment(
            services,
            str(binding.get("section_assignment_id", "")),
        )
        try:
            contract = SectionSubmission(
                assignment_id=assignment.assignment_id,
                section_id=assignment.section_id,
                writer_role=assignment.writer_role,
                source_versions=assignment.source_versions,
                markdown=_read_bound_section_markdown(services, assignment),
                claim_ids=claim_ids,
                symbol_ids=symbol_ids,
                citation_ids=citation_ids,
                formula_ids=formula_ids,
                table_ids=table_ids,
                figure_ids=figure_ids,
                locked_tokens=locked_tokens,
            )
            drafted = paper_composition.submit_section(contract)
        except (PaperContractError, PaperCompositionError) as exc:
            return {
                "success": False,
                "code": "invalid_section_submission",
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Repair the bound Markdown or submit only governed IDs and locked "
                    "tokens that already appear in it, then call draft_paper_section again."
                ),
            }
        return _public_contract(paper_composition.accept_section(drafted.section_id))

    return StructuredTool.from_function(
        name="draft_paper_section",
        description=(
            "Finalize exactly one bound paper section. First write the complete Markdown "
            "to the sole TaskEnvelope write_scope, then call this tool with only governed "
            "IDs and locked tokens. Assignment metadata and source versions are recovered "
            "from the task binding and cannot be overridden. If the result code is "
            "invalid_section_submission, repair the Markdown or metadata and retry."
        ),
        func=draft_paper_section,
        args_schema=DraftPaperSectionInput,
    )


def _require_section_assignment(
    services: RuntimeServices,
    assignment_id: str,
) -> SectionAssignment:
    if not assignment_id:
        raise ValueError("section writer task has no assignment binding")
    assignment = None
    sequence_id = 0
    while True:
        page = services.event_ledger.list_after(
            services.run_id,
            sequence_id,
            limit=1000,
        )
        if not page:
            break
        for event in page:
            sequence_id = max(sequence_id, event.sequence_id)
            if event.event_type != "paper.section_assigned":
                continue
            payload = event.payload.get("assignment")
            if not isinstance(payload, dict):
                continue
            candidate = SectionAssignment.from_json_dict(payload)
            if candidate.assignment_id == assignment_id:
                assignment = candidate
        if len(page) < 1000:
            break
    if assignment is None:
        raise ValueError("bound section assignment does not exist")
    if assignment.run_id != services.run_id:
        raise ValueError("bound section assignment does not belong to the active run")
    return assignment


def _read_bound_section_markdown(
    services: RuntimeServices,
    assignment: SectionAssignment,
) -> str:
    run_dir = services.run_dir.resolve()
    target = services.run_dir / assignment.logical_path
    if target.is_symlink():
        raise ValueError("bound section path must not be a symlink")
    resolved = target.resolve()
    try:
        resolved.relative_to(run_dir)
    except ValueError as exc:
        raise ValueError("bound section path escapes the active run") from exc
    if not resolved.is_file():
        raise ValueError(
            "bound section Markdown must be written before draft_paper_section"
        )
    return resolved.read_text(encoding="utf-8")


def _require_task_binding(
    services: RuntimeServices,
    *,
    task_id: str,
    subagent_type: str,
    review_case_id: str = "",
    packet_digest: str = "",
    section_assignment_id: str = "",
) -> dict[str, Any]:
    binding = None
    sequence_id = 0
    while True:
        page = services.event_ledger.list_after(
            services.run_id,
            sequence_id,
            limit=1000,
        )
        if not page:
            break
        for event in page:
            if (
                event.event_type == "subagent.started"
                and event.payload.get("task_id") == task_id
            ):
                binding = event.payload
        sequence_id = page[-1].sequence_id
        if len(page) < 1000:
            break
    if binding is None or binding.get("subagent_type") != subagent_type:
        raise ValueError("task is not bound to this subagent role")
    expected = {
        "review_case_id": review_case_id,
        "packet_digest": packet_digest,
        "section_assignment_id": section_assignment_id,
    }
    for field, value in expected.items():
        if value and binding.get(field) != value:
            raise ValueError(f"task {field} does not match its bound assignment")
    return binding


def _assignment_requires_writer(services: RuntimeServices, assignment: Any) -> bool:
    latest = None
    sequence_id = 0
    while True:
        page = services.event_ledger.list_after(
            services.run_id,
            sequence_id,
            limit=1000,
        )
        if not page:
            break
        for event in page:
            if event.event_type not in {
                "paper.section_drafted",
                "paper.section_accepted",
            }:
                continue
            section = event.payload.get("section")
            if isinstance(section, dict) and section.get("section_id") == assignment.section_id:
                latest = section
        sequence_id = page[-1].sequence_id
        if len(page) < 1000:
            break
    if latest is None or latest.get("source_versions") != assignment.source_versions:
        return True
    artifact = services.artifact_graph.current(
        services.run_id,
        assignment.logical_path,
    )
    if artifact is None or artifact.state.value != "valid":
        return True
    return latest.get("state") not in {"draft", "reviewed", "accepted"}


def _section_assignment_payload(
    services: RuntimeServices,
    assignment: Any,
) -> dict[str, Any]:
    current = {
        artifact.artifact_id: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
        if artifact.state.value == "valid"
    }
    input_artifacts: list[dict[str, Any]] = []
    for artifact_id in assignment.source_artifact_ids:
        artifact = current.get(artifact_id)
        if artifact is None:
            raise ValueError(
                f"section assignment source artifact is not current: {artifact_id}"
            )
        if assignment.source_versions.get(artifact_id) != artifact.version:
            raise ValueError(
                f"section assignment source version is not current: {artifact_id}"
            )
        input_artifacts.append(
            {
                "artifact_id": artifact.artifact_id,
                "logical_path": artifact.logical_path.as_posix(),
                "version": artifact.version,
                "digest": artifact.digest,
            }
        )
    payload = assignment.to_json_dict()
    payload["input_artifacts"] = input_artifacts
    return payload


def _require_expected_output(
    binding: Mapping[str, Any],
    expected: str,
    *,
    allow_blank: bool = False,
) -> None:
    actual = binding.get("expected_output_type")
    if allow_blank and not actual:
        return
    if actual != expected:
        raise ValueError(
            f"task expected_output_type must be {expected}, got {actual or '<blank>'}"
        )


def _rubric_for_round(
    services: RuntimeServices,
    round_id: str,
) -> RubricDefinition:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT rubrics.payload_json
            FROM review_rounds AS rounds
            JOIN review_rubrics AS rubrics ON rubrics.rubric_id = rounds.rubric_id
            WHERE rounds.round_id = ?
            """,
            (round_id,),
        ).fetchone()
    if row is None:
        raise ValueError("review round or rubric does not exist")
    return RubricDefinition.from_json_dict(json.loads(row["payload_json"]))


def _review_case_reference(
    services: RuntimeServices,
    case_id: str,
) -> dict[str, Any]:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT cases.payload_json AS case_json,
                   packets.payload_json AS packet_json
            FROM review_cases AS cases
            JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
            WHERE cases.review_case_id = ?
            """,
            (case_id,),
        ).fetchone()
    if row is None:
        raise ValueError("prepared review delegation case does not exist")
    case = json.loads(row["case_json"])
    packet = json.loads(row["packet_json"])
    return {
        "case_id": case["case_id"],
        "reviewer_role": case["reviewer_role"],
        "packet_digest": case["packet_digest"],
        "rubric_digest": packet["rubric_digest"],
        "expected_output_type": (
            "ArbitrationVerdict"
            if case["reviewer_role"] == "review_arbiter"
            else "ReviewerVerdict"
        ),
    }


def _arbitration_context(
    services: RuntimeServices,
    packet: Any,
) -> dict[str, Any]:
    with services.database.connection() as connection:
        panel_row = connection.execute(
            """
            SELECT payload_json FROM review_panel_results
            WHERE round_id = ?
            """,
            (packet.round_id,),
        ).fetchone()
        verdict_rows = connection.execute(
            """
            SELECT payload_json FROM reviewer_verdicts
            WHERE round_id = ? ORDER BY reviewer_role, verdict_id
            """,
            (packet.round_id,),
        ).fetchall()
    if panel_row is None:
        raise ValueError("review arbiter packet has no persisted panel")
    return {
        "packet": _public_contract(packet),
        "panel_result": json.loads(panel_row["payload_json"]),
        "verdicts": [json.loads(row["payload_json"]) for row in verdict_rows],
    }


def _revision_task(
    services: RuntimeServices,
    revision_task_id: str,
) -> RevisionTask:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT payload_json FROM revision_tasks
            WHERE revision_task_id = ?
            """,
            (revision_task_id,),
        ).fetchone()
    if row is None:
        raise ValueError("revision task does not exist")
    return RevisionTask.from_json_dict(json.loads(row["payload_json"]))


def _revision_tasks_for_round(
    services: RuntimeServices,
    round_id: str,
) -> tuple[RevisionTask, ...]:
    with services.database.connection() as connection:
        rows = connection.execute(
            """
            SELECT payload_json FROM revision_tasks
            WHERE run_id = ? AND round_id = ?
            ORDER BY created_at, revision_task_id
            """,
            (services.run_id, round_id),
        ).fetchall()
    return tuple(
        RevisionTask.from_json_dict(json.loads(row["payload_json"]))
        for row in rows
    )


def _require_active_run(services: RuntimeServices, run_id: str) -> None:
    if run_id != services.run_id:
        raise ValueError("run_id does not match the active run")


def _public_contract(value: Any) -> dict[str, Any]:
    serializer = getattr(value, "to_json_dict", None)
    if not callable(serializer):
        raise TypeError("native tool result must expose to_json_dict")
    payload = serializer()
    if not isinstance(payload, dict):
        raise TypeError("native tool contract serialization must return an object")
    return payload


def _tool_name(tool: BaseTool | Any) -> str:
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name.strip():
        if isinstance(tool, dict):
            name = tool.get("name")
        else:
            name = getattr(tool, "__name__", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("legacy tools must have nonblank names")
    return name


def _require_unique_tool_names(tools: Sequence[Any], label: str) -> None:
    names = [_tool_name(tool) for tool in tools]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"duplicate {label} tool names: " + ", ".join(duplicates)
        )


__all__ = [
    "NativePhase4ToolBundle",
    "build_native_phase4_tools",
]
