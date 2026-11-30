from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

from agent_app.deepagent.native_contracts import (
    TaskArtifactRef,
    TaskEnvelope,
    TaskEnvelopeCodec,
)
from agent_app.deepagent.native_task_leases import TaskLeaseService, TaskLeaseState
from agent_app.deepagent.native_submission_artifacts import (
    SUBMISSION_ARTIFACT_ORDER,
    current_valid_submission_artifact,
    submission_relative_path,
)
from agent_app.domain.serialization import to_json_dict
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import canonical_json
from agent_app.runtime.evidence_contracts import EvidencePacket, EvidenceSource
from agent_app.runtime.model_plan_acceptance import ModelPlanAcceptanceVerifier
from agent_app.runtime.paper_contracts import SectionAssignment
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceDisposition,
    ResearchPhase,
)
from agent_app.runtime.revision_contracts import RevisionTask, RevisionTaskState


class _PrepareTaskEnvelopeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(min_length=1)
    subagent_type: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    input_paths: list[str] = Field(default_factory=list)
    acceptance_checks: list[str] = Field(default_factory=list)
    goal_id: str = ""
    review_case_id: str = ""
    revision_task_id: str = ""
    section_assignment_id: str = ""


class TaskEnvelopeNotReady(ValueError):
    pass


class TaskEnvelopeRequestError(ValueError):
    pass


class TaskEnvelopeRoleTerminated(ValueError):
    def __init__(self, subagent_type: str, timeout_count: int) -> None:
        super().__init__(
            f"{subagent_type} reached its consecutive model timeout budget"
        )
        self.subagent_type = subagent_type
        self.timeout_count = timeout_count


class TaskEnvelopeScopeTerminated(ValueError):
    def __init__(
        self,
        message: str,
        *,
        verdict_id: str,
        reason: str,
        rejected_attempts: int,
    ) -> None:
        super().__init__(message)
        self.verdict_id = verdict_id
        self.reason = reason
        self.rejected_attempts = rejected_attempts


def build_task_envelope_tool(
    services: RuntimeServices,
    subagents: Sequence[dict[str, Any]],
) -> BaseTool:
    allowed_tools = _allowed_tools_by_role(subagents)

    def prepare_task_envelope(
        run_id: str,
        subagent_type: str,
        objective: str,
        input_paths: list[str] | None = None,
        acceptance_checks: list[str] | None = None,
        goal_id: str = "",
        review_case_id: str = "",
        revision_task_id: str = "",
        section_assignment_id: str = "",
    ) -> dict[str, Any]:
        if run_id != services.run_id:
            raise ValueError("run_id does not match the active run")
        if subagent_type not in allowed_tools:
            raise ValueError(f"unknown subagent_type: {subagent_type}")
        objective = objective.strip()
        if not objective:
            raise ValueError("objective must be nonblank")
        try:
            _require_resume_next_action(
                services,
                subagent_type=subagent_type,
                goal_id=goal_id.strip(),
            )
            _require_role_active(services, subagent_type)
            refs = _resolve_input_paths(services, input_paths or [])
            binding = _binding_context(
                services,
                subagent_type=subagent_type,
                goal_id=goal_id.strip(),
                review_case_id=review_case_id.strip(),
                revision_task_id=revision_task_id.strip(),
                section_assignment_id=section_assignment_id.strip(),
            )
            objective = str(binding.get("bound_objective") or objective).strip()
        except TaskEnvelopeNotReady as exc:
            raise ToolException(_not_ready_error(exc)) from exc
        except TaskEnvelopeScopeTerminated as exc:
            raise ToolException(_scope_terminated_error(exc)) from exc
        except TaskEnvelopeRoleTerminated as exc:
            raise ToolException(_role_terminated_error(exc)) from exc
        except TaskEnvelopeRequestError as exc:
            raise ToolException(_invalid_request_error(exc)) from exc
        binding_id = next(
            (
                value
                for value in (
                    binding["review_case_id"],
                    binding["revision_task_id"],
                    binding["section_assignment_id"],
                )
                if value
            ),
            "",
        )
        refs = (
            list(binding["input_artifacts"])
            if binding_id
            else _merge_refs(refs, binding["input_artifacts"])
        )
        checks = [item.strip() for item in (acceptance_checks or []) if item.strip()]
        if not checks:
            checks = list(binding["acceptance_checks"])
        if subagent_type in {
            "model_strategist",
            "problem_analyst",
            "experiment_runner",
        }:
            checks = list(
                dict.fromkeys([*checks, *binding["acceptance_checks"]])
            )
        if not checks:
            checks = ["return a schema-valid result bound to current input versions"]
        artifact_read_scopes = [
            f"/workspace/{item.logical_path.as_posix()}" for item in refs
        ]
        read_scopes = list(
            dict.fromkeys([*binding["read_scopes"], *artifact_read_scopes])
        )
        acceptance_verdict_ids = list(
            binding.get("acceptance_verdict_ids", [])
        )
        input_version_digest = hashlib.sha256(
            canonical_json(
                {
                    "artifacts": [to_json_dict(item) for item in refs],
                    "acceptance_verdict_ids": acceptance_verdict_ids,
                }
            ).encode("utf-8")
        ).hexdigest()
        envelope_seed = {
            "parent_run_id": services.run_id,
            "subagent_type": subagent_type,
            "objective": objective,
            "input_artifacts": [to_json_dict(item) for item in refs],
            "input_version_digest": input_version_digest,
            "acceptance_checks": checks,
            "allowed_tools": allowed_tools[subagent_type],
            "read_scopes": read_scopes,
            "write_scopes": binding["write_scopes"],
            "goal_id": binding["goal_id"],
            "review_case_id": binding["review_case_id"],
            "revision_task_id": binding["revision_task_id"],
            "section_assignment_id": binding["section_assignment_id"],
            "rubric_digest": binding["rubric_digest"],
            "packet_digest": binding["packet_digest"],
            "expected_output_type": binding["expected_output_type"],
        }
        fingerprint = hashlib.sha256(
            canonical_json(envelope_seed).encode("utf-8")
        ).hexdigest()
        task_fingerprint = (
            hashlib.sha256(
                canonical_json(
                    {
                        "subagent_type": subagent_type,
                        "binding_id": binding_id,
                        "input_version_digest": input_version_digest,
                        "rubric_digest": binding["rubric_digest"],
                        "packet_digest": binding["packet_digest"],
                    }
                ).encode("utf-8")
            ).hexdigest()
            if binding_id
            else fingerprint
        )
        task_id = f"task_{_safe_token(subagent_type)}_{task_fingerprint[:20]}"
        if binding["review_case_id"]:
            task_id = _assigned_review_task_id(
                services,
                binding["review_case_id"],
            ) or task_id
        task_id = _fresh_task_id_after_failed_attempt(services, task_id)
        envelope = TaskEnvelope(
            task_id=task_id,
            parent_run_id=services.run_id,
            subagent_type=subagent_type,
            objective=objective,
            input_artifacts=refs,
            input_version_digest=input_version_digest,
            expected_output_schema="SubagentResult",
            acceptance_checks=checks,
            allowed_tools=allowed_tools[subagent_type],
            read_scopes=read_scopes,
            write_scopes=binding["write_scopes"],
            budget_account=binding["budget_account"],
            budget_amount=binding["budget_amount"],
            deadline_at=_run_deadline(services),
            goal_id=binding["goal_id"],
            review_case_id=binding["review_case_id"],
            revision_task_id=binding["revision_task_id"],
            section_assignment_id=binding["section_assignment_id"],
            rubric_digest=binding["rubric_digest"],
            packet_digest=binding["packet_digest"],
            expected_output_type=binding["expected_output_type"],
        )
        preparation_fingerprint = hashlib.sha256(
            (
                f"{fingerprint}:{task_id}:"
                f"{_latest_resume_directive_sequence(services)}"
            ).encode("utf-8")
        ).hexdigest()
        services.event_ledger.append(
            NewRunEvent(
                event_id=(
                    f"event_task_envelope_prepared_{preparation_fingerprint[:24]}"
                ),
                run_id=services.run_id,
                event_type="task.envelope_prepared",
                actor_id="task_envelope_builder",
                payload={"task_envelope": to_json_dict(envelope)},
                idempotency_key=(
                    f"task-envelope-prepared:{preparation_fingerprint}"
                ),
            )
        )
        return {
            "ok": True,
            "task_envelope": to_json_dict(envelope),
            "canonical_description": TaskEnvelopeCodec.dumps(envelope),
        }

    return StructuredTool.from_function(
        name="prepare_task_envelope",
        description=(
            "Compile a short delegation intent into the only canonical TaskEnvelope "
            "accepted by the task tool. Always call this immediately before task and "
            "pass canonical_description unchanged as task.description."
        ),
        func=prepare_task_envelope,
        args_schema=_PrepareTaskEnvelopeInput,
        handle_tool_error=True,
    )


def _fresh_task_id_after_failed_attempt(
    services: RuntimeServices,
    base_task_id: str,
) -> str:
    leases = TaskLeaseService(services)
    candidate = base_task_id
    retry = 0
    while True:
        lease = leases.project(candidate)
        if lease is None or lease.state is TaskLeaseState.ACTIVE:
            return candidate
        retry += 1
        candidate = f"{base_task_id}_retry_{retry}"


def _latest_resume_directive_sequence(services: RuntimeServices) -> int:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id
            FROM events
            WHERE run_id = ? AND event_type = 'run.resume_next_action_bound'
            """,
            (services.run_id,),
        ).fetchone()
    return int(row["sequence_id"])


def _assigned_review_task_id(
    services: RuntimeServices,
    review_case_id: str,
) -> str:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT state, assigned_task_id FROM review_cases
            WHERE run_id = ? AND review_case_id = ?
            """,
            (services.run_id, review_case_id),
        ).fetchone()
    if row is None or row["state"] != "assigned":
        return ""
    return str(row["assigned_task_id"]).strip()


def _require_resume_next_action(
    services: RuntimeServices,
    *,
    subagent_type: str,
    goal_id: str,
) -> None:
    with services.database.connection() as connection:
        directive = connection.execute(
            """
            SELECT sequence_id, payload_json FROM events
            WHERE run_id = ? AND event_type = 'run.resume_next_action_bound'
            ORDER BY sequence_id DESC LIMIT 1
            """,
            (services.run_id,),
        ).fetchone()
        if directive is None:
            return
        consumed = connection.execute(
            """
            SELECT 1 FROM events
            WHERE run_id = ? AND event_type = 'task.envelope_prepared'
              AND sequence_id > ?
            LIMIT 1
            """,
            (services.run_id, int(directive["sequence_id"])),
        ).fetchone()
    if consumed is not None:
        return
    payload = json.loads(directive["payload_json"])
    required_role = str(payload.get("role") or "")
    required_goal_id = str(payload.get("goal_id") or "")
    if subagent_type != required_role or goal_id != required_goal_id:
        raise TaskEnvelopeRequestError(
            "resume next action requires "
            f"subagent_type={required_role!r}, goal_id={required_goal_id!r}"
        )


def _require_role_active(services: RuntimeServices, subagent_type: str) -> None:
    if (
        subagent_type in {"data_auditor", "research_scout"}
        and subagent_type in _completed_subagent_roles(services)
    ):
        raise TaskEnvelopeNotReady(
            f"{subagent_type} already completed for the current problem contract; "
            "prepare problem_analyst instead"
        )
    with services.database.connection() as connection:
        exhausted = connection.execute(
            """
            SELECT sequence_id, payload_json FROM events
            WHERE run_id = ?
              AND event_type = 'subagent.timeout_budget_exhausted'
              AND json_extract(payload_json, '$.subagent_type') = ?
            ORDER BY sequence_id DESC LIMIT 1
            """,
            (services.run_id, subagent_type),
        ).fetchone()
        if exhausted is None:
            return
        completed = connection.execute(
            """
            SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id FROM events
            WHERE run_id = ?
              AND event_type = 'subagent.completed'
              AND json_extract(payload_json, '$.subagent_type') = ?
            """,
            (services.run_id, subagent_type),
        ).fetchone()
        reset_sequence = int(completed["sequence_id"])
        resumed = connection.execute(
            """
            SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id FROM events
            WHERE run_id = ?
              AND event_type = 'run.resume_next_action_bound'
              AND json_extract(payload_json, '$.role') = ?
            """,
            (services.run_id, subagent_type),
        ).fetchone()
        reset_sequence = max(reset_sequence, int(resumed["sequence_id"]))
        if subagent_type == "model_strategist":
            repair = connection.execute(
                """
                SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id FROM events
                WHERE run_id = ?
                  AND event_type = 'model_plan.repair_packet_created'
                """,
                (services.run_id,),
            ).fetchone()
            reset_sequence = max(reset_sequence, int(repair["sequence_id"]))
    if reset_sequence > int(exhausted["sequence_id"]):
        return
    payload = json.loads(exhausted["payload_json"])
    if subagent_type == "model_strategist":
        repair = services.artifact_graph.current(
            services.run_id,
            Path("contracts/model_plan_repair_packet.json"),
        )
        exhausted_packet_digest = str(payload.get("repair_packet_digest", ""))
        if repair is not None and exhausted_packet_digest != repair.digest:
            return
    raise TaskEnvelopeRoleTerminated(
        subagent_type,
        int(payload.get("timeout_count", 0)),
    )


def _allowed_tools_by_role(
    subagents: Sequence[dict[str, Any]],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for spec in subagents:
        role = spec.get("name")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("subagent specs must have nonblank names")
        if role in result:
            raise ValueError(f"duplicate subagent spec: {role}")
        result[role] = [_tool_name(tool) for tool in spec.get("tools", [])]
    return result


def _tool_name(tool: BaseTool | Any) -> str:
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("subagent tools must have nonblank names")
    return name.strip()


def _resolve_input_paths(
    services: RuntimeServices,
    input_paths: Sequence[str],
) -> list[TaskArtifactRef]:
    current = {
        artifact.logical_path: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
    }
    refs: list[TaskArtifactRef] = []
    seen: set[str] = set()
    for raw_path in input_paths:
        try:
            path = _run_relative_path(raw_path, run_dir=services.run_dir)
        except ValueError as exc:
            raise TaskEnvelopeRequestError(str(exc)) from exc
        artifact = current.get(path)
        if artifact is None:
            raise TaskEnvelopeRequestError(
                f"input path is not a current artifact: {path.as_posix()}"
            )
        if artifact.artifact_id in seen:
            continue
        seen.add(artifact.artifact_id)
        refs.append(
            TaskArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
        )
    return refs


def _binding_context(
    services: RuntimeServices,
    *,
    subagent_type: str,
    goal_id: str,
    review_case_id: str,
    revision_task_id: str,
    section_assignment_id: str,
) -> dict[str, Any]:
    empty = {
        "input_artifacts": [],
        "read_scopes": [],
        "write_scopes": [],
        "acceptance_checks": [],
        "budget_account": "native_subagents",
        "budget_amount": 0,
        "goal_id": "",
        "review_case_id": "",
        "revision_task_id": "",
        "section_assignment_id": "",
        "rubric_digest": "",
        "packet_digest": "",
        "expected_output_type": "",
    }
    reviewer_roles = {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    }
    experiment_roles = {"experiment_runner", "experiment_optimizer"}
    if subagent_type == "model_goal_strategist":
        if not goal_id:
            raise ValueError("goal_id is required for model goal drafting")
        if review_case_id or revision_task_id or section_assignment_id:
            raise ValueError("model goal drafting cannot use review, revision, or section bindings")
        return _model_goal_strategist_binding(services, empty, goal_id)
    if subagent_type in experiment_roles:
        if not goal_id:
            raise ValueError("goal_id is required for experiment tasks")
        if review_case_id or revision_task_id or section_assignment_id:
            raise ValueError("experiment tasks cannot use review, revision, or section bindings")
        return _experiment_binding(services, goal_id)
    if goal_id:
        raise TaskEnvelopeRequestError(
            "goal_id is only valid for model goal drafting or experiment tasks"
        )
    if subagent_type in reviewer_roles:
        if not review_case_id:
            raise ValueError("review_case_id is required for reviewer tasks")
        if revision_task_id or section_assignment_id:
            raise ValueError("reviewer tasks cannot use revision or section bindings")
        return _review_binding(services, subagent_type, review_case_id)
    if review_case_id:
        raise ValueError("review_case_id is only valid for reviewer tasks")
    if subagent_type == "problem_analyst":
        return _problem_analyst_binding(services, empty)
    if subagent_type == "model_strategist":
        return _model_strategist_binding(services, empty)
    if subagent_type == "section_writer":
        if not section_assignment_id:
            raise ValueError("section_assignment_id is required for section writer tasks")
        if revision_task_id:
            raise ValueError("section writer tasks cannot use revision bindings")
        return _section_binding(services, section_assignment_id)
    if section_assignment_id:
        raise ValueError("section_assignment_id is only valid for section writer tasks")
    if subagent_type == "revision_integrator":
        if not revision_task_id:
            raise ValueError("revision_task_id is required for revision tasks")
        return _revision_binding(services, revision_task_id)
    if revision_task_id:
        raise ValueError("revision_task_id is only valid for revision tasks")
    return empty


def _model_strategist_binding(
    services: RuntimeServices,
    empty: dict[str, Any],
) -> dict[str, Any]:
    reanalysis = _model_plan_reanalysis_verdict(services)
    if reanalysis is not None:
        raise TaskEnvelopeNotReady(
            "model planning is blocked until problem analysis repairs GoalGraph "
            f"dependencies required by verdict {reanalysis.verdict_id}"
        )
    accepted = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    if accepted is not None:
        raise TaskEnvelopeNotReady(
            "model planning is already accepted by verdict "
            f"{accepted.verdict_id}; prepare ready experiment tasks instead"
        )
    required_roles = ("data_auditor", "research_scout")
    completed_roles = _completed_subagent_roles(services)
    missing = [role for role in required_roles if role not in completed_roles]
    if missing:
        raise TaskEnvelopeNotReady(
            "model strategist requires completed supporting roles: "
            + ", ".join(missing)
        )
    analysis = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    if analysis is None:
        raise TaskEnvelopeNotReady(
            "model strategist requires current accepted problem analysis"
        )
    graph = services.goal_graph_store.current(services.run_id)
    if graph is None:
        raise TaskEnvelopeNotReady(
            "model strategist requires a current accepted GoalGraph"
        )
    from agent_app.deepagent.native_model_plan_tools import (  # noqa: PLC0415
        current_model_goal_draft_matches,
    )

    missing_goal_ids = [
        goal_id
        for goal_id in graph.topological_order()
        if not current_model_goal_draft_matches(services, graph, goal_id)
    ]
    if missing_goal_ids:
        raise TaskEnvelopeNotReady(
            "model strategist requires current schema-valid drafts for goal IDs: "
            + ", ".join(missing_goal_ids)
        )
    manifest_checks = _model_plan_manifest_checks(services)
    repair_ref, repair_checks = _current_model_plan_repair(services)
    bound_objective = ""
    if repair_ref is not None:
        bound_objective = _model_plan_repair_objective(services)
    if repair_ref is None:
        repair_ref, repair_checks = _current_model_plan_draft(services)
    if repair_ref is None:
        raise TaskEnvelopeNotReady(
            "model strategist requires all model_goal_strategist drafts to be "
            "assembled into model_plan_brief.json"
        )
    return {
        **empty,
        "input_artifacts": [repair_ref] if repair_ref is not None else [],
        "read_scopes": (
            [f"/workspace/{repair_ref.logical_path.as_posix()}"]
            if repair_ref is not None
            else []
        ),
        "acceptance_checks": [
            "data audit and research evidence are complete before model planning",
            "the run-wide model plan covers every current GoalGraph node",
            *manifest_checks,
            *repair_checks,
        ],
        "bound_objective": bound_objective,
    }


def _model_goal_strategist_binding(
    services: RuntimeServices,
    empty: dict[str, Any],
    goal_id: str,
) -> dict[str, Any]:
    if services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    ) is not None:
        raise TaskEnvelopeNotReady("model planning is already accepted")
    analysis = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    if analysis is None:
        raise TaskEnvelopeNotReady(
            "model goal drafting requires current accepted problem analysis"
        )
    graph = services.goal_graph_store.current(services.run_id)
    if graph is None:
        raise TaskEnvelopeNotReady("model goal drafting requires a current GoalGraph")
    nodes = {node.goal_id: node for node in graph.nodes}
    if goal_id not in nodes:
        raise TaskEnvelopeRequestError(f"unknown GoalGraph goal_id: {goal_id}")
    from agent_app.deepagent.native_model_plan_tools import (  # noqa: PLC0415
        current_model_goal_draft_matches,
    )

    if current_model_goal_draft_matches(services, graph, goal_id):
        raise TaskEnvelopeNotReady(f"model goal draft is already current: {goal_id}")
    problem = services.artifact_graph.current(
        services.run_id,
        Path("contracts/problem_contract.json"),
    )
    if problem is None:
        raise TaskEnvelopeNotReady("model goal drafting requires problem_contract.json")
    node = nodes[goal_id]
    return {
        **empty,
        "goal_id": goal_id,
        "bound_objective": (
            "Use the following accepted source-language GoalGraph objective verbatim "
            "as the sole problem scope. Do not translate it, replace it with a generic "
            "template, or invent missing parameter values:\n" + node.objective
        ),
        "input_artifacts": [
            TaskArtifactRef(
                artifact_id=problem.artifact_id,
                logical_path=problem.logical_path,
                version=problem.version,
                digest=problem.digest,
            )
        ],
        "read_scopes": [f"/workspace/{problem.logical_path.as_posix()}"],
        "acceptance_checks": [
            f"model_goal_id={goal_id}",
            "model_goal_dependencies="
            + json.dumps(list(node.dependencies), ensure_ascii=False, separators=(",", ":")),
            "submit exactly one complete schema-valid goal plan via draft_model_goal",
            "write the plan in the same language as the bound GoalGraph objective",
            (
                "variables, parameters, and parameter_sources must be JSON objects "
                "whose keys and values are nonblank strings; objective_functions, "
                "constraints, formulas, validation_checks, and "
                "experiment_to_conclusion_links must be arrays of nonblank strings; "
                "algorithm must be one nonblank string"
            ),
            (
                "experiment_to_conclusion_links describe what a future verified run "
                "will support; never claim computed numerical outcomes in planning"
            ),
            (
                "for one-sided confidence bounds, compare the relevant tail "
                "probability with alpha=1-confidence, never with confidence itself"
            ),
            *(
                [
                    "closed-loop multi-scenario results must include scenario_id",
                    (
                        "closed-loop cost recursion must distinguish returned-product "
                        "disassembly and component reuse from discard and component "
                        "repurchase; final-product inspection does not eliminate the "
                        "disassembly decision for defective products returned by users"
                    ),
                    (
                        "recovered component defect rates must use Bayesian conditional "
                        "posteriors P(component i defective | product defective) for "
                        "both components; never reuse fresh-procurement prior rates. "
                        "These component marginals can overlap when both components are "
                        "defective and must not be forced to sum to one; use separate "
                        "mutually exclusive cause shares for source attribution"
                    ),
                ]
                if all(
                    term in node.objective
                    for term in ("零配件", "不合格品", "调换", "拆解")
                )
                else []
            ),
        ],
    }


def _model_plan_manifest_checks(services: RuntimeServices) -> list[str]:
    graph = services.goal_graph_store.current(services.run_id)
    if graph is None:
        raise TaskEnvelopeNotReady(
            "model strategist requires a current accepted GoalGraph"
        )
    nodes = {node.goal_id: node for node in graph.nodes}
    manifest = [
        {
            "id": goal_id,
            "dependencies": list(nodes[goal_id].dependencies),
        }
        for goal_id in graph.topological_order()
    ]
    return [
        "immutable_goal_graph_manifest="
        + json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        (
            "copy every id and dependencies array from the immutable GoalGraph "
            "manifest verbatim into problem_brief.subproblems"
        ),
    ]


def _current_model_plan_repair(
    services: RuntimeServices,
) -> tuple[TaskArtifactRef | None, list[str]]:
    relative_path = Path("contracts/model_plan_repair_packet.json")
    artifact = services.artifact_graph.current(services.run_id, relative_path)
    graph = services.goal_graph_store.current(services.run_id)
    if artifact is None or graph is None:
        return None, []
    target = services.run_dir / relative_path
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, []
    if payload.get("goal_graph_digest") != graph.digest:
        return None, []
    repair_goal_ids = payload.get("repair_goal_ids")
    if not isinstance(repair_goal_ids, list) or not all(
        isinstance(goal_id, str) and goal_id for goal_id in repair_goal_ids
    ):
        return None, []
    return (
        TaskArtifactRef(
            artifact_id=artifact.artifact_id,
            logical_path=artifact.logical_path,
            version=artifact.version,
            digest=artifact.digest,
        ),
        [
            "model_plan_repair_mode=true",
            "model_plan_repair_goal_ids="
            + json.dumps(repair_goal_ids, ensure_ascii=False, separators=(",", ":")),
            (
                "read the bound model_plan_repair_packet and submit only repaired "
                "goal objects from repair_goal_ids; plan_model merges immutable "
                "unlisted goals locally"
            ),
        ],
    )


def _model_plan_repair_objective(services: RuntimeServices) -> str:
    path = services.run_dir / "contracts" / "model_plan_repair_packet.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    embedded = {
        "repair_goal_ids": payload.get("repair_goal_ids", []),
        "message": payload.get("message", ""),
        "goal_graph_manifest": payload.get("goal_graph_manifest", []),
        "repair_goal_objects": payload.get("repair_goal_objects", []),
        "canonical_goal_skeletons": payload.get("canonical_goal_skeletons", {}),
    }
    return (
        "Repair the current model plan using the embedded canonical repair packet "
        "below. Submit only repair_goal_ids to plan_model, preserve every manifest "
        "dependency verbatim, change the cited defective content, and do not invent "
        "another domain or dataset. Embedded repair packet JSON: "
        + json.dumps(embedded, ensure_ascii=False, separators=(",", ":"))
    )


def _current_model_plan_draft(
    services: RuntimeServices,
) -> tuple[TaskArtifactRef | None, list[str]]:
    relative_path = Path("model_plan_brief.json")
    artifact = services.artifact_graph.current(services.run_id, relative_path)
    graph = services.goal_graph_store.current(services.run_id)
    if artifact is None or graph is None:
        return None, []
    target = services.run_dir / relative_path
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, []
    raw_items = payload.get("subproblems")
    if not isinstance(raw_items, list):
        return None, []
    nodes = {node.goal_id: node for node in graph.nodes}
    item_ids = [
        item.get("id") if isinstance(item, dict) else None for item in raw_items
    ]
    if item_ids != list(graph.topological_order()):
        return None, []
    for item in raw_items:
        goal_id = item["id"]
        if item.get("dependencies") != list(nodes[goal_id].dependencies):
            return None, []
    return (
        TaskArtifactRef(
            artifact_id=artifact.artifact_id,
            logical_path=artifact.logical_path,
            version=artifact.version,
            digest=artifact.digest,
        ),
        [
            "model_plan_draft_mode=true",
            (
                "read the bound model_plan_brief.json and call plan_model with its "
                "complete content before doing any new model derivation"
            ),
        ],
    )


def _problem_analyst_binding(
    services: RuntimeServices,
    empty: dict[str, Any],
) -> dict[str, Any]:
    reanalysis = _model_plan_reanalysis_verdict(services)
    accepted = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    if accepted is not None and reanalysis is None:
        raise TaskEnvelopeNotReady(
            "problem analysis is already accepted by verdict "
            f"{accepted.verdict_id}; prepare model planning instead"
        )
    required_roles = ("data_auditor", "research_scout")
    completed_roles = _completed_subagent_roles(services)
    missing = [role for role in required_roles if role not in completed_roles]
    if missing:
        raise TaskEnvelopeNotReady(
            "problem analyst requires completed supporting roles: "
            + ", ".join(missing)
        )
    repair_checks = []
    if reanalysis is not None:
        dependency_repairs = _current_goal_dependency_repairs(services)
        repair_checks = [
            "problem_analysis_repair_mode=true",
            f"superseded_model_plan_verdict_id={reanalysis.verdict_id}",
            *[
                f"required_goal_graph_repair={change}"
                for change in reanalysis.required_changes
            ],
            *[
                (
                    f"required_goal_ancestor_reachability={goal_id}:"
                    f"{','.join(reference_ids)}"
                )
                for goal_id, reference_ids in sorted(dependency_repairs.items())
            ],
            (
                "old accepted_goal_dependencies are a rejected snapshot; do not "
                "copy them when they conflict with required_goal_ancestor_reachability"
            ),
            (
                "revise the ProblemContract and GoalGraph so every model input "
                "reference is reachable through accepted dependencies"
            ),
        ]
    return {
        **empty,
        "acceptance_checks": [
            "data audit and research evidence are final before problem analysis",
            "the accepted problem contract binds those current evidence versions",
            *repair_checks,
        ],
    }


def _model_plan_reanalysis_verdict(services: RuntimeServices) -> Any | None:
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    if attempt is None or not attempt.verdict_id:
        return None
    verdict = services.research_acceptance_ledger.get_verdict(attempt.verdict_id)
    if verdict is None or verdict.disposition is not AcceptanceDisposition.REJECTED:
        return None
    # Illegal references normally belong to the model contract and must be
    # repaired by the strategist. Only an explicit dependency verdict may
    # authorize changing the accepted problem decomposition.
    reanalysis_codes = {"goal_graph_dependency_required"}
    if not any(finding.code in reanalysis_codes for finding in verdict.findings):
        return None
    return verdict


def _current_goal_dependency_repairs(
    services: RuntimeServices,
) -> dict[str, list[str]]:
    graph = services.goal_graph_store.current(services.run_id)
    if graph is None:
        return {}
    model_contracts: dict[str, dict[str, Any]] = {}
    for node in graph.nodes:
        path = services.run_dir / "contracts" / "models" / f"{node.goal_id}.json"
        if not path.is_file() or path.is_symlink():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            model_contracts[node.goal_id] = payload
    return ModelPlanAcceptanceVerifier().non_ancestor_goal_references(
        graph,
        model_contracts,
    )


def _completed_subagent_roles(services: RuntimeServices) -> set[str]:
    completed: set[str] = set()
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
            if event.event_type == "subagent.completed":
                completed.add(str(event.payload.get("subagent_type", "")))
        sequence_id = page[-1].sequence_id
        if len(page) < 1000:
            break
    return completed


def _experiment_binding(
    services: RuntimeServices,
    goal_id: str,
) -> dict[str, Any]:
    planning_verdict = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    if planning_verdict is None:
        raise TaskEnvelopeNotReady(
            "experiment tasks require current accepted model planning"
        )
    graph = services.goal_graph_store.current(services.run_id)
    if graph is None:
        raise ValueError("active run has no current GoalGraph")
    node = next((item for item in graph.nodes if item.goal_id == goal_id), None)
    if node is None:
        raise ValueError(f"goal_id is not present in the current GoalGraph: {goal_id}")
    accepted = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.GOAL_SOLUTION,
        goal_id,
    )
    if accepted is not None:
        raise TaskEnvelopeNotReady(
            f"goal {goal_id} is already accepted by verdict {accepted.verdict_id}; "
            "prepare the next ready goal or begin paper writing"
        )
    termination = services.research_acceptance_ledger.scope_termination(
        services.run_id,
        ResearchPhase.GOAL_SOLUTION,
        goal_id,
    )
    if termination is not None:
        raise TaskEnvelopeScopeTerminated(
            f"goal scope {goal_id} reached evidence-backed partial termination "
            f"because {termination.reason.value}",
            verdict_id=termination.verdict_id,
            reason=termination.reason.value,
            rejected_attempts=termination.rejected_attempts,
        )
    dependency_goal_ids = _ancestor_goal_ids(graph, node.goal_id)
    dependency_verdicts = []
    missing_dependencies = []
    for dependency_id in dependency_goal_ids:
        verdict = services.research_acceptance_ledger.current_acceptance(
            services.run_id,
            ResearchPhase.GOAL_SOLUTION,
            dependency_id,
        )
        if verdict is None:
            missing_dependencies.append(dependency_id)
        else:
            dependency_verdicts.append(verdict)
    if missing_dependencies:
        raise TaskEnvelopeNotReady(
            "experiment task requires accepted dependency goals: "
            + ", ".join(missing_dependencies)
        )
    staged_artifacts = []
    next_target = ""
    for filename in SUBMISSION_ARTIFACT_ORDER:
        artifact = current_valid_submission_artifact(services, goal_id, filename)
        if artifact is None:
            next_target = filename
            break
        staged_artifacts.append(
            TaskArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
        )
    checks = list(node.acceptance_criteria)
    checks.append("the governed goal solution package passes deterministic validation")
    checks.append(
        f"model planning verdict {planning_verdict.verdict_id} remains current"
    )
    checks.extend(
        f"dependency {verdict.scope_id} verdict {verdict.verdict_id} remains current"
        for verdict in dependency_verdicts
    )
    acceptance_scopes = [
        f"/acceptance/model_planning/{planning_verdict.verdict_id}",
        *[
            (
                f"/acceptance/goal_solution/{verdict.scope_id}/"
                f"{verdict.verdict_id}"
            )
            for verdict in dependency_verdicts
        ],
    ]
    acceptance_verdict_ids = [
        planning_verdict.verdict_id,
        *[verdict.verdict_id for verdict in dependency_verdicts],
    ]
    input_artifacts = _merge_refs(
        _experiment_input_refs(
            services, node, dependency_goal_ids=dependency_goal_ids
        ),
        staged_artifacts,
    )
    if next_target:
        checks.append(f"submission_target={next_target}")
        output_type = "GoalSubmissionArtifactDraft"
        write_scopes = [
            f"/workspace/{submission_relative_path(goal_id, next_target).as_posix()}"
        ]
        bound_objective = (
            f"Create or repair only {next_target} for goal {goal_id}. Read the bound "
            "accepted contracts and current earlier submission artifacts, write the "
            "target inside its exact scope, and return after it is complete. Do not "
            "call execute_goal_solver in this artifact-draft phase."
        )
    else:
        output_type = "GoalSolutionExecution"
        write_scopes = [f"/workspace/experiments/{goal_id}/submission/**"]
        bound_objective = (
            f"Execute and validate the complete staged solution for goal {goal_id} by "
            "calling execute_goal_solver with the unchanged task_id. Repair staged "
            "artifacts only when execution diagnostics require it."
        )
    return {
        "input_artifacts": input_artifacts,
        "read_scopes": acceptance_scopes,
        "write_scopes": write_scopes,
        "acceptance_checks": list(dict.fromkeys(checks)),
        "acceptance_verdict_ids": acceptance_verdict_ids,
        "budget_account": "native_subagents",
        "budget_amount": 0,
        "goal_id": goal_id,
        "review_case_id": "",
        "revision_task_id": "",
        "section_assignment_id": "",
        "rubric_digest": "",
        "packet_digest": "",
        "expected_output_type": output_type,
        "bound_objective": bound_objective,
    }


def _not_ready_error(exc: TaskEnvelopeNotReady) -> str:
    return json.dumps(
        {
            "ok": False,
            "code": "task_envelope_not_ready",
            "message": str(exc),
            "repairable": True,
            "required_action": (
                "Satisfy the cited accepted predecessor and call "
                "prepare_task_envelope again."
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _scope_terminated_error(exc: TaskEnvelopeScopeTerminated) -> str:
    return json.dumps(
        {
            "ok": False,
            "code": "task_envelope_scope_terminated",
            "message": str(exc),
            "repairable": False,
            "verdict_id": exc.verdict_id,
            "reason": exc.reason,
            "rejected_attempts": exc.rejected_attempts,
            "required_action": (
                "Report the partial outcome and continue only independently valid work."
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _role_terminated_error(exc: TaskEnvelopeRoleTerminated) -> str:
    return json.dumps(
        {
            "ok": False,
            "code": "task_envelope_role_terminated",
            "message": str(exc),
            "repairable": False,
            "subagent_type": exc.subagent_type,
            "timeout_count": exc.timeout_count,
            "required_action": (
                "Report an evidence-backed partial outcome and do not prepare or "
                "delegate this specialist again."
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _invalid_request_error(exc: TaskEnvelopeRequestError) -> str:
    return json.dumps(
        {
            "ok": False,
            "code": "invalid_task_envelope_request",
            "message": str(exc),
            "repairable": True,
            "required_action": (
                "Repair the cited prepare_task_envelope arguments and call it again."
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _ancestor_goal_ids(graph: Any, goal_id: str) -> list[str]:
    nodes = {item.goal_id: item for item in graph.nodes}
    ancestors: set[str] = set()

    def visit(current_id: str) -> None:
        current = nodes.get(current_id)
        if current is None:
            raise ValueError(f"GoalGraph dependency does not exist: {current_id}")
        for dependency_id in current.dependencies:
            if dependency_id in ancestors:
                continue
            ancestors.add(dependency_id)
            visit(dependency_id)

    visit(goal_id)
    return [item for item in graph.topological_order() if item in ancestors]


def _experiment_input_refs(
    services: RuntimeServices,
    node: Any,
    *,
    dependency_goal_ids: Sequence[str] | None = None,
) -> list[TaskArtifactRef]:
    context_paths = {
        Path("contracts/problem_contract.json"),
        Path("contracts/models") / f"{node.goal_id}.json",
        Path("contracts/experiments") / f"{node.goal_id}.json",
        Path("question.md"),
        Path("tables.json"),
        Path("data_audit.md"),
        Path("evidence_notes.md"),
        *node.required_data,
    }
    dependency_kinds = {
        "frozen_result",
        "result_interpretation",
        "claim",
        "symbol_delta",
        "solution_bundle",
    }
    dependency_goal_ids = set(dependency_goal_ids or node.dependencies)
    selected = []
    for artifact in services.artifact_graph.list_current(services.run_id):
        path = artifact.logical_path
        artifact_goal_id = artifact.metadata.get("goal_id") or artifact.metadata.get(
            "subproblem_id"
        )
        if (
            path in context_paths
            or path.parts[:2] == ("inputs", "data")
            or (
                artifact_goal_id in dependency_goal_ids
                and artifact.kind in dependency_kinds
            )
        ):
            selected.append(
                TaskArtifactRef(
                    artifact_id=artifact.artifact_id,
                    logical_path=artifact.logical_path,
                    version=artifact.version,
                    digest=artifact.digest,
                )
            )
    return sorted(selected, key=lambda item: item.logical_path.as_posix())


def _section_binding(
    services: RuntimeServices,
    assignment_id: str,
) -> dict[str, Any]:
    with services.database.connection() as connection:
        rows = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type = 'paper.section_assigned'
            ORDER BY sequence_id DESC
            """,
            (services.run_id,),
        ).fetchall()
    assignment = None
    for row in rows:
        payload = json.loads(row["payload_json"])
        candidate = payload.get("assignment")
        if isinstance(candidate, dict) and candidate.get("assignment_id") == assignment_id:
            assignment = SectionAssignment.from_json_dict(candidate)
            break
    if assignment is None:
        raise ValueError("section_assignment_id does not exist")
    if assignment.run_id != services.run_id:
        raise ValueError("section assignment does not belong to the active run")
    refs = _current_refs_by_id(
        services,
        assignment.source_artifact_ids,
        expected_versions=assignment.source_versions,
    )
    return {
        "input_artifacts": refs,
        "read_scopes": [],
        "write_scopes": [f"/workspace/{assignment.logical_path.as_posix()}"],
        "acceptance_checks": [],
        "budget_account": "native_subagents",
        "budget_amount": 0,
        "goal_id": "",
        "review_case_id": "",
        "revision_task_id": "",
        "section_assignment_id": assignment.assignment_id,
        "rubric_digest": "",
        "packet_digest": "",
        "expected_output_type": "SectionArtifact",
    }


def _review_binding(
    services: RuntimeServices,
    subagent_type: str,
    review_case_id: str,
) -> dict[str, Any]:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT cases.reviewer_role, packets.payload_json
            FROM review_cases AS cases
            JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
            WHERE cases.run_id = ? AND cases.review_case_id = ?
            """,
            (services.run_id, review_case_id),
        ).fetchone()
    if row is None:
        raise ValueError("review_case_id does not exist")
    if row["reviewer_role"] != subagent_type:
        raise ValueError("review case role does not match subagent_type")
    packet = EvidencePacket.from_json_dict(json.loads(row["payload_json"]))
    refs = _merge_refs(
        [],
        [
            TaskArtifactRef(
                artifact_id=locator.artifact_id,
                logical_path=locator.logical_path,
                version=locator.artifact_version,
                digest=locator.artifact_digest,
            )
            for locator in packet.locators
            if locator.source_type is EvidenceSource.ARTIFACT
            and locator.logical_path is not None
            and locator.artifact_version is not None
        ],
    )
    _validate_current_refs(services, refs)
    expected_output_type = {
        "fact_checker": "FactCheckReport",
        "review_arbiter": "ArbitrationVerdict",
    }.get(subagent_type, "ReviewerVerdict")
    return {
        "input_artifacts": refs,
        "read_scopes": [],
        "write_scopes": [],
        "acceptance_checks": [],
        "budget_account": "native_subagents",
        "budget_amount": 0,
        "goal_id": "",
        "review_case_id": review_case_id,
        "revision_task_id": "",
        "section_assignment_id": "",
        "rubric_digest": packet.rubric_digest,
        "packet_digest": packet.digest,
        "expected_output_type": expected_output_type,
    }


def _revision_binding(
    services: RuntimeServices,
    revision_task_id: str,
) -> dict[str, Any]:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT payload_json FROM revision_tasks
            WHERE run_id = ? AND revision_task_id = ?
            """,
            (services.run_id, revision_task_id),
        ).fetchone()
    if row is None:
        raise ValueError("revision_task_id does not exist")
    task = RevisionTask.from_json_dict(json.loads(row["payload_json"]))
    if task.state is not RevisionTaskState.PENDING:
        raise ValueError("revision task is not pending")
    refs = _current_refs_by_id(
        services,
        task.target_artifact_ids,
        expected_versions=task.target_versions,
        expected_digests=task.target_digests,
    )
    refs = _merge_refs(
        refs,
        _current_refs_by_id(services, task.prerequisite_artifact_ids),
    )
    return {
        "input_artifacts": refs,
        "read_scopes": list(task.read_scopes),
        "write_scopes": list(task.write_scopes),
        "acceptance_checks": list(task.acceptance_conditions),
        "budget_account": task.budget_account,
        "budget_amount": task.budget_amount,
        "goal_id": "",
        "review_case_id": "",
        "revision_task_id": task.task_id,
        "section_assignment_id": "",
        "rubric_digest": "",
        "packet_digest": "",
        "expected_output_type": "",
    }


def _current_refs_by_id(
    services: RuntimeServices,
    artifact_ids: Sequence[str],
    *,
    expected_versions: dict[str, int] | None = None,
    expected_digests: dict[str, str] | None = None,
) -> list[TaskArtifactRef]:
    current = {
        artifact.artifact_id: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
    }
    refs = []
    for artifact_id in artifact_ids:
        artifact = current.get(artifact_id)
        if artifact is None:
            raise ValueError(f"bound artifact is not current: {artifact_id}")
        if (
            expected_versions is not None
            and expected_versions.get(artifact_id) != artifact.version
        ):
            raise ValueError(f"bound artifact version is not current: {artifact_id}")
        if (
            expected_digests is not None
            and expected_digests.get(artifact_id) != artifact.digest
        ):
            raise ValueError(f"bound artifact digest is not current: {artifact_id}")
        refs.append(
            TaskArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
        )
    return refs


def _validate_current_refs(
    services: RuntimeServices,
    refs: Sequence[TaskArtifactRef],
) -> None:
    current = {
        artifact.artifact_id: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
    }
    for ref in refs:
        artifact = current.get(ref.artifact_id)
        if (
            artifact is None
            or artifact.logical_path != ref.logical_path
            or artifact.version != ref.version
            or artifact.digest != ref.digest
        ):
            raise ValueError(f"review evidence is not current: {ref.artifact_id}")


def _merge_refs(
    first: Sequence[TaskArtifactRef],
    second: Sequence[TaskArtifactRef],
) -> list[TaskArtifactRef]:
    by_id: dict[str, TaskArtifactRef] = {}
    for ref in [*first, *second]:
        existing = by_id.get(ref.artifact_id)
        if existing is not None and existing != ref:
            raise ValueError(f"conflicting artifact reference: {ref.artifact_id}")
        by_id.setdefault(ref.artifact_id, ref)
    return list(by_id.values())


def _run_relative_path(value: str, *, run_dir: Path | None = None) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("input paths must be nonblank strings")
    normalized = value.strip().replace("\\", "/")
    if normalized.startswith("/workspace/"):
        normalized = normalized.removeprefix("/workspace/")
    elif PurePosixPath(normalized).is_absolute() and run_dir is not None:
        candidate = Path(normalized).resolve()
        try:
            normalized = candidate.relative_to(run_dir.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("input paths must stay within /workspace") from exc
    path = PurePosixPath(normalized)
    if path.is_absolute() or path == PurePosixPath(".") or ".." in path.parts:
        raise ValueError("input paths must stay within /workspace")
    return Path(*path.parts)


def _run_deadline(services: RuntimeServices) -> str:
    with services.database.connection() as connection:
        row = connection.execute(
            """
            SELECT created_at FROM events
            WHERE run_id = ? AND event_type = 'run.created'
            ORDER BY sequence_id LIMIT 1
            """,
            (services.run_id,),
        ).fetchone()
    if row is None:
        raise ValueError("active run has no creation event")
    created_at = datetime.fromisoformat(row["created_at"])
    return (created_at + timedelta(hours=24)).replace(microsecond=0).isoformat()


def _safe_token(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)
