from __future__ import annotations

import asyncio
import csv
import hashlib
import inspect
import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextvars import copy_context
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_app.deepagent.native_contracts import (
    TaskEnvelope,
    TaskEnvelopeCodec,
    TaskEnvelopeValidationError,
)
from agent_app.deepagent.native_task_leases import (
    TaskLeaseRevokedError,
    TaskLeaseService,
    TaskLeaseState,
    bound_task_context,
    current_task_id,
)
from agent_app.deepagent.native_submission_artifacts import (
    current_valid_submission_artifact,
)
from agent_app.deepagent.native_model_plan_tools import (
    current_model_goal_draft_matches,
    persist_semantic_model_plan_repair_packet,
)
from agent_app.runtime.artifact_readiness import (
    ArtifactReadinessEvaluator,
    ToolReadinessRegistry,
)
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion, NewRunEvent
from agent_app.runtime.database import canonical_json
from agent_app.runtime.goal_graph import (
    GoalGraph,
    GoalGraphProjector,
    GoalGraphValidationError,
)
from agent_app.runtime.model_plan_acceptance import ModelPlanAcceptanceVerifier
from agent_app.runtime.problem_decomposition import (
    explicit_subproblem_heading_count,
)
from agent_app.runtime.research_acceptance import ResearchAcceptanceConflict
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceDisposition,
    AcceptanceFinding,
    AcceptanceSource,
    AcceptanceVerdict,
    AttemptState,
    ResearchPhase,
    ResearchPhaseAttempt,
)
from agent_app.runtime.revision_contracts import RevisionTask, RevisionTaskState


MAX_TASK_DESCRIPTION_CHARS = 64 * 1024
MAX_EVENT_TEXT_CHARS = 1000
MAX_TOOL_RESULT_CHARS = 1024 * 1024
MAX_CONSECUTIVE_SUBAGENT_TIMEOUTS = 3
MAX_RESULT_VALUES = 5000

_SOLUTION_CONTRACT_FIELDS = (
    "model_derivation_path",
    "algorithm_path",
    "solver_path",
    "result_path",
    "result_interpretation_path",
    "symbol_delta_path",
    "claim_delta_path",
)
_SAFE_ID_TOKEN = re.compile(r"[^A-Za-z0-9_-]+")

_PROBLEM_ANALYSIS_POLICY = {
    "policy_id": "problem_analysis.v2",
    "problem_contract": "current_versioned_artifact",
    "goal_graph": "nonempty_acyclic_projection",
    "source_binding": "exact_artifact_id_and_digest",
    "decomposition": "one_explicit_numbered_question_per_goal",
}
_PROBLEM_ANALYSIS_POLICY_DIGEST = hashlib.sha256(
    canonical_json(_PROBLEM_ANALYSIS_POLICY).encode("utf-8")
).hexdigest()
_GOAL_SOLUTION_POLICY = {
    "policy_id": "goal_solution.v1",
    "execution": "governed_solver",
    "required_artifacts": [
        "algorithm",
        "claim",
        "derivation",
        "frozen_result",
        "implementation",
        "result_interpretation",
        "solution_bundle",
        "symbol_delta",
    ],
    "claim_evidence": "verified",
    "solution_status": "complete",
}
_GOAL_SOLUTION_POLICY_DIGEST = hashlib.sha256(
    canonical_json(_GOAL_SOLUTION_POLICY).encode("utf-8")
).hexdigest()
_RESEARCH_PHASE_BY_TOOL = {
    "analyze_problem": ResearchPhase.PROBLEM_ANALYSIS,
    "plan_model": ResearchPhase.MODEL_PLANNING,
    "execute_goal_solver": ResearchPhase.GOAL_SOLUTION,
}


class TaskGoalAlreadyAccepted(ValueError):
    pass

DOMAIN_TOOL_NAMES = frozenset(
    {
        "ingest_inputs",
        "analyze_problem",
        "audit_data",
        "retrieve_evidence",
        "draft_model_goal",
        "plan_model",
        "run_experiment",
        "draft_competition_paper",
        "review_submission",
        "package_submission",
        "register_experiment_objective",
        "register_candidate_idea",
        "run_experiment_trial",
        "execute_goal_solver",
        "prepare_paper_sections",
        "prepare_review_round",
        "aggregate_review_round",
        "compile_revision_tasks",
        "verify_revision_task",
        "assemble_paper",
        "run_final_verification",
        "read_review_packet",
        "submit_review_verdict",
        "draft_paper_section",
    }
)
FILESYSTEM_MUTATION_TOOL_NAMES = frozenset({"write_file", "edit_file"})
OBSERVED_TOOL_NAMES = DOMAIN_TOOL_NAMES | FILESYSTEM_MUTATION_TOOL_NAMES
_SERIALIZED_SHARED_ARTIFACT_TOOLS = frozenset(
    {"retrieve_evidence", "write_file", "edit_file"}
)

_WORKSPACE_PREFIX = "/workspace"
_PROTECTED_WORKSPACE_PARTS = frozenset({".runtime", ".git", ".env"})


class NativeModelDeadlineMiddleware(AgentMiddleware):
    """Enforce a wall-clock deadline around each complete model call."""

    def __init__(
        self,
        services: RuntimeServices,
        *,
        timeout_seconds: float,
    ) -> None:
        super().__init__()
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive")
        self.services = services
        self.timeout_seconds = float(timeout_seconds)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        outcomes: Queue[tuple[bool, Any]] = Queue(maxsize=1)
        context = copy_context()

        def invoke() -> None:
            try:
                outcomes.put((True, context.run(handler, request)))
            except BaseException as exc:
                outcomes.put((False, exc))

        Thread(
            target=invoke,
            name=f"native-model-deadline-{self.services.run_id}",
            daemon=True,
        ).start()
        try:
            succeeded, value = outcomes.get(timeout=self.timeout_seconds)
        except Empty:
            self._record_timeout()
            raise TimeoutError(self._timeout_message()) from None
        if succeeded:
            return value
        raise value


    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        outcomes: Queue[tuple[bool, Any]] = Queue(maxsize=1)
        context = copy_context()

        def invoke() -> None:
            try:
                value = context.run(handler, request)
                if inspect.isawaitable(value):
                    value = asyncio.run(value)
                outcomes.put((True, value))
            except BaseException as exc:
                outcomes.put((False, exc))

        Thread(
            target=invoke,
            name=f"native-async-model-deadline-{self.services.run_id}",
            daemon=True,
        ).start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_seconds
        while True:
            try:
                succeeded, value = outcomes.get_nowait()
                if succeeded:
                    return value
                raise value
            except Empty:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    self._record_timeout()
                    raise TimeoutError(self._timeout_message()) from None
                await asyncio.sleep(min(0.01, remaining))

    def _record_timeout(self) -> None:
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="model.request_timed_out",
                actor_id="native_model_deadline",
                payload={"timeout_seconds": self.timeout_seconds},
            )
        )

    def _timeout_message(self) -> str:
        return f"model request exceeded {self.timeout_seconds:g} seconds"


class NativeRequiredToolMiddleware(AgentMiddleware):
    """Force a bounded specialist to enter its sole domain tool."""

    def __init__(
        self,
        tool_name: str,
        *,
        services: RuntimeServices | None = None,
        success_phase: ResearchPhase | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be nonblank")
        self.tool_name = tool_name.strip()
        self.services = services
        self.success_phase = success_phase

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        completed = self._completed_response()
        if completed is not None:
            return completed
        self._record_binding()
        result = handler(request.override(tool_choice="required"))
        self._record_outcome(result)
        if self._requires_forced_continuation(result):
            self._record_forced_continuation()
            result = handler(self._continuation_request(request, result))
            self._record_outcome(result)
        return result

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        completed = self._completed_response()
        if completed is not None:
            return completed
        self._record_binding()
        result = handler(request.override(tool_choice="required"))
        if inspect.isawaitable(result):
            result = await result
        self._record_outcome(result)
        if self._requires_forced_continuation(result):
            self._record_forced_continuation()
            result = handler(self._continuation_request(request, result))
            if inspect.isawaitable(result):
                result = await result
            self._record_outcome(result)
        return result

    def _completed_response(self) -> ModelResponse | None:
        if self.services is None:
            return None
        task_id = current_task_id()
        if not task_id:
            return None
        if self.success_phase is not None:
            accepted = self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                self.success_phase,
                "",
            )
            if accepted is None:
                return None
        else:
            with self.services.database.connection() as connection:
                row = connection.execute(
                    """
                    SELECT 1 FROM events
                    WHERE run_id = ?
                      AND event_type = 'model_plan.goal_draft_created'
                      AND json_extract(payload_json, '$.task_id') = ?
                    LIMIT 1
                    """,
                    (self.services.run_id, task_id),
                ).fetchone()
            if row is None:
                return None
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="model.required_tool_short_circuited",
                actor_id="native_required_tool",
                payload={
                    "task_id": task_id,
                    "tool": self.tool_name,
                    "success_phase": (
                        self.success_phase.value if self.success_phase else ""
                    ),
                },
            )
        )
        return ModelResponse(
            result=[AIMessage(content="Required tool output persisted and validated.")]
        )

    def _continuation_request(self, request: Any, result: Any) -> Any:
        response_messages = list(result.result)
        last_message = response_messages[-1] if response_messages else None
        if getattr(last_message, "invalid_tool_calls", None):
            response_messages = []
        return request.override(
            messages=[
                *request.messages,
                *response_messages,
                HumanMessage(
                    content=(
                        f"Call the only available tool `{self.tool_name}` now. "
                        "Do not explain, defer, read files, or return plain text."
                    )
                ),
            ],
            tool_choice="required",
        )

    @staticmethod
    def _requires_forced_continuation(result: Any) -> bool:
        messages = getattr(result, "result", None)
        if not isinstance(messages, list) or not messages:
            return False
        message = messages[-1]
        return isinstance(message, AIMessage) and not getattr(
            message,
            "tool_calls",
            None,
        )

    def _record_forced_continuation(self) -> None:
        if self.services is None:
            return
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="model.required_tool_continuation",
                actor_id="native_required_tool",
                payload={
                    "task_id": current_task_id(),
                    "tool": self.tool_name,
                },
            )
        )

    def _record_binding(self) -> None:
        if self.services is None:
            return
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="model.required_tool_bound",
                actor_id="native_required_tool",
                payload={
                    "task_id": current_task_id(),
                    "tool": self.tool_name,
                },
            )
        )

    def _record_outcome(self, result: Any) -> None:
        if self.services is None:
            return
        messages = getattr(result, "result", None)
        message = messages[-1] if isinstance(messages, list) and messages else result
        tool_calls = getattr(message, "tool_calls", None) or []
        invalid_tool_calls = getattr(message, "invalid_tool_calls", None) or []
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="model.required_tool_outcome",
                actor_id="native_required_tool",
                payload={
                    "task_id": current_task_id(),
                    "tool": self.tool_name,
                    "tool_call_names": [
                        str(call.get("name", ""))
                        for call in tool_calls
                        if isinstance(call, Mapping)
                    ],
                    "invalid_tool_call_count": len(invalid_tool_calls),
                    "content_preview": _bounded_text(
                        str(getattr(message, "content", ""))
                    )[:500],
                },
            )
        )


class NativeWorkspacePathMiddleware(AgentMiddleware):
    """Translate DeepAgent virtual paths for host-backed domain tools."""

    def __init__(self, services: RuntimeServices) -> None:
        super().__init__()
        self.run_id = services.run_id
        self.run_dir = Path(services.run_dir).resolve()

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._rewrite_request(request))

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        return await handler(self._rewrite_request(request))

    def _rewrite_request(self, request: Any) -> Any:
        tool_call = request.tool_call
        if tool_call.get("name") not in DOMAIN_TOOL_NAMES:
            return request
        rewritten_args = self._rewrite_value(tool_call.get("args"))
        if isinstance(rewritten_args, dict) and "run_id" in rewritten_args:
            rewritten_args["run_id"] = self.run_id
        rewritten_call = {
            **tool_call,
            "args": rewritten_args,
        }
        return request.override(tool_call=rewritten_call)

    def _rewrite_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._rewrite_path(value)
        if isinstance(value, list):
            return [self._rewrite_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._rewrite_value(item) for item in value)
        if isinstance(value, dict):
            return {key: self._rewrite_value(item) for key, item in value.items()}
        return value

    def _rewrite_path(self, value: str) -> str:
        if value == _WORKSPACE_PREFIX:
            relative_parts: list[str] = []
        elif value.startswith(f"{_WORKSPACE_PREFIX}/"):
            relative_parts = value[len(_WORKSPACE_PREFIX) + 1 :].split("/")
        else:
            return value

        if ".." in relative_parts:
            raise ValueError("workspace path traversal targets a protected location")
        protected = sorted(_PROTECTED_WORKSPACE_PARTS.intersection(relative_parts))
        if protected:
            raise ValueError(
                "workspace path targets protected component: " + ", ".join(protected)
            )
        return self.run_dir.joinpath(*relative_parts).as_posix()


class TaskEnvelopeMiddleware(AgentMiddleware):
    def __init__(
        self,
        services: RuntimeServices,
        *,
        task_timeout_seconds_by_role: Mapping[str, float] | None = None,
        model_plan_repair_timeout_seconds: float = 180.0,
    ) -> None:
        super().__init__()
        self.services = services
        self.task_leases = TaskLeaseService(services)
        timeouts = dict(task_timeout_seconds_by_role or {})
        for role, timeout in timeouts.items():
            if (
                not isinstance(role, str)
                or not role.strip()
                or isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or timeout <= 0
            ):
                raise ValueError("task role timeouts must map nonblank roles to positive seconds")
        self.task_timeout_seconds_by_role = {
            role.strip(): float(timeout) for role, timeout in timeouts.items()
        }
        if (
            isinstance(model_plan_repair_timeout_seconds, bool)
            or not isinstance(model_plan_repair_timeout_seconds, (int, float))
            or model_plan_repair_timeout_seconds <= 0
        ):
            raise ValueError("model plan repair timeout must be positive")
        self.model_plan_repair_timeout_seconds = float(
            model_plan_repair_timeout_seconds
        )

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if request.tool_call.get("name") != "task":
            return handler(request)

        envelope, invalid_response = self._prepare_request(request)
        if invalid_response is not None:
            return invalid_response
        if envelope is None:  # pragma: no cover - validation returns one branch
            raise RuntimeError("task envelope validation returned no result")
        binding_rejection = self._bind_or_reject(envelope, request)
        if binding_rejection is not None:
            return binding_rejection
        event_payload = _task_event_payload(envelope)
        started = self._append_event(
            "subagent.started",
            event_payload,
            request,
        )
        try:
            result = self._run_task_handler(envelope, request, handler)
            self._require_bound_output(envelope)
        except Exception as exc:
            accepted_result = self._accepted_task_result(
                request,
                envelope,
                event_payload,
                started.event_id,
            )
            if accepted_result is not None:
                return accepted_result
            if self._is_total_task_timeout(exc):
                self.task_leases.revoke(
                    envelope.task_id,
                    reason_code="task_deadline_exceeded",
                    causation_id=started.event_id,
                )
            self._record_handler_failure(
                request,
                envelope,
                event_payload,
                started.event_id,
                exc,
            )
            if isinstance(exc, TimeoutError):
                return self._timeout_response(request, envelope, exc)
            if isinstance(exc, ModelCallLimitExceededError):
                return self._step_budget_response(request, envelope, exc)
            raise
        self._record_completion(
            request,
            event_payload,
            started.event_id,
            result,
        )
        return result

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if request.tool_call.get("name") != "task":
            return await handler(request)

        envelope, invalid_response = self._prepare_request(request)
        if invalid_response is not None:
            return invalid_response
        if envelope is None:  # pragma: no cover - validation returns one branch
            raise RuntimeError("task envelope validation returned no result")
        binding_rejection = self._bind_or_reject(envelope, request)
        if binding_rejection is not None:
            return binding_rejection
        event_payload = _task_event_payload(envelope)
        started = self._append_event(
            "subagent.started",
            event_payload,
            request,
        )
        try:
            result = await self._run_async_task_handler(envelope, request, handler)
            self._require_bound_output(envelope)
        except BaseException as exc:
            accepted_result = self._accepted_task_result(
                request,
                envelope,
                event_payload,
                started.event_id,
            )
            if accepted_result is not None:
                return accepted_result
            if self._is_total_task_timeout(exc):
                self.task_leases.revoke(
                    envelope.task_id,
                    reason_code="task_deadline_exceeded",
                    causation_id=started.event_id,
                )
            self._record_handler_failure(
                request,
                envelope,
                event_payload,
                started.event_id,
                exc,
            )
            if isinstance(exc, TimeoutError):
                return self._timeout_response(request, envelope, exc)
            if isinstance(exc, ModelCallLimitExceededError):
                return self._step_budget_response(request, envelope, exc)
            raise
        self._record_completion(
            request,
            event_payload,
            started.event_id,
            result,
        )
        return result

    def _accepted_task_result(
        self,
        request: Any,
        envelope: TaskEnvelope,
        event_payload: dict[str, Any],
        started_event_id: str,
    ) -> ToolMessage | None:
        if envelope.subagent_type == "model_strategist":
            phase = ResearchPhase.MODEL_PLANNING
            scope_id = ""
        elif envelope.subagent_type == "problem_analyst":
            phase = ResearchPhase.PROBLEM_ANALYSIS
            scope_id = ""
        elif envelope.subagent_type == "experiment_runner" and envelope.goal_id:
            phase = ResearchPhase.GOAL_SOLUTION
            scope_id = envelope.goal_id
        else:
            return None
        verdict = self.services.research_acceptance_ledger.current_acceptance(
            self.services.run_id,
            phase,
            scope_id,
        )
        if verdict is None:
            return None
        self.task_leases.revoke(
            envelope.task_id,
            reason_code="research_accepted",
            causation_id=started_event_id,
        )
        result = ToolMessage(
            content=_canonical_json(
                {
                    "ok": True,
                    "code": "research_accepted_during_subagent",
                    "status": "accepted",
                    "verdict_id": verdict.verdict_id,
                    "task_id": envelope.task_id,
                    "required_action": (
                        "Advance to the next workflow phase; do not re-delegate "
                        "this accepted research scope."
                    ),
                }
            ),
            tool_call_id=_tool_call_id(request),
        )
        self._record_completion(
            request,
            event_payload,
            started_event_id,
            result,
        )
        return result

    def _run_task_handler(
        self,
        envelope: TaskEnvelope,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        timeout = self._task_timeout(envelope)
        if timeout is None:
            with bound_task_context(envelope.task_id):
                return handler(request)
        outcomes: Queue[tuple[bool, Any]] = Queue(maxsize=1)
        context = copy_context()

        def invoke() -> None:
            try:
                def run_bound() -> Any:
                    with bound_task_context(envelope.task_id):
                        return handler(request)

                outcomes.put((True, context.run(run_bound)))
            except BaseException as exc:
                outcomes.put((False, exc))

        Thread(
            target=invoke,
            name=f"native-task-deadline-{self.services.run_id}",
            daemon=True,
        ).start()
        try:
            succeeded, value = outcomes.get(timeout=timeout)
        except Empty:
            raise TimeoutError(
                f"{envelope.subagent_type} exceeded its {timeout:g} second total task deadline"
            ) from None
        if succeeded:
            return value
        raise value

    async def _run_async_task_handler(
        self,
        envelope: TaskEnvelope,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        timeout = self._task_timeout(envelope)
        if timeout is None:
            with bound_task_context(envelope.task_id):
                return await handler(request)
        outcomes: Queue[tuple[bool, Any]] = Queue(maxsize=1)
        context = copy_context()

        def invoke() -> None:
            try:
                def run_bound() -> Any:
                    with bound_task_context(envelope.task_id):
                        return handler(request)

                value = context.run(run_bound)
                if inspect.isawaitable(value):
                    value = asyncio.run(value)
                outcomes.put((True, value))
            except BaseException as exc:
                outcomes.put((False, exc))

        Thread(
            target=invoke,
            name=f"native-async-task-deadline-{self.services.run_id}",
            daemon=True,
        ).start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                succeeded, value = outcomes.get_nowait()
                if succeeded:
                    return value
                raise value
            except Empty:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{envelope.subagent_type} exceeded its {timeout:g} second total task deadline"
                    ) from None
                await asyncio.sleep(min(0.01, remaining))

    def _task_timeout(self, envelope: TaskEnvelope) -> float | None:
        timeout = self.task_timeout_seconds_by_role.get(envelope.subagent_type)
        if (
            envelope.subagent_type == "model_strategist"
            and any(
                mode in envelope.acceptance_checks
                for mode in (
                    "model_plan_repair_mode=true",
                    "model_plan_draft_mode=true",
                )
            )
        ):
            if timeout is None:
                return self.model_plan_repair_timeout_seconds
            return min(timeout, self.model_plan_repair_timeout_seconds)
        return timeout

    @staticmethod
    def _is_total_task_timeout(exc: BaseException) -> bool:
        return isinstance(exc, TimeoutError) and "total task deadline" in str(exc)

    @staticmethod
    def _timeout_response(
        request: Any,
        envelope: TaskEnvelope,
        exc: BaseException,
    ) -> ToolMessage:
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": False,
                    "code": "subagent_timeout",
                    "message": _bounded_text(str(exc)),
                    "repairable": True,
                    "task_id": envelope.task_id,
                    "required_action": (
                        "Re-delegate the same bound task using a freshly prepared "
                        "TaskEnvelope; do not advance the workflow phase."
                    ),
                }
            ),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    @staticmethod
    def _step_budget_response(
        request: Any,
        envelope: TaskEnvelope,
        exc: BaseException,
    ) -> ToolMessage:
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": False,
                    "code": "subagent_step_budget_exhausted",
                    "message": _bounded_text(str(exc)),
                    "repairable": True,
                    "task_id": envelope.task_id,
                    "required_action": (
                        "Inspect the latest tool error and re-delegate one focused "
                        "repair task; do not broaden the objective or advance the phase."
                    ),
                }
            ),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    def _prepare_request(
        self,
        request: Any,
    ) -> tuple[TaskEnvelope | None, ToolMessage | None]:
        args = request.tool_call.get("args")
        selected_type = args.get("subagent_type") if isinstance(args, dict) else None
        description = args.get("description") if isinstance(args, dict) else None
        envelope, error = self._validate(description, selected_type)
        if error is not None:
            code, message = error
            self._append_event(
                "subagent.failed",
                {
                    "code": code,
                    "message": _bounded_text(message),
                    "subagent_type": _bounded_text(selected_type),
                    "repairable": True,
                },
                request,
            )
            return (
                None,
                ToolMessage(
                    content=_canonical_json(
                        {
                            "ok": False,
                            "code": code,
                            "message": _bounded_text(message),
                            "repairable": True,
                        }
                    ),
                    tool_call_id=_tool_call_id(request),
                    status="error",
                ),
            )
        resume_sequence = self._latest_resume_directive_sequence()
        prepared = self._prepared_envelope(
            envelope.task_id,
            after_sequence=resume_sequence,
        )
        if resume_sequence and prepared is None:
            payload = {
                "ok": False,
                "code": "fresh_task_envelope_required",
                "message": (
                    "resume-bound tasks require a task envelope prepared after the "
                    "latest run.resume_next_action_bound event"
                ),
                "repairable": True,
                "required_action": (
                    "Call prepare_task_envelope for the bound resume action, then "
                    "delegate its canonical_description unchanged."
                ),
            }
            return (
                None,
                ToolMessage(
                    content=_canonical_json(payload),
                    tool_call_id=_tool_call_id(request),
                    status="error",
                ),
            )
        if prepared is not None:
            if prepared.subagent_type != envelope.subagent_type:
                raise ValueError("prepared task envelope role does not match task request")
            envelope = prepared
        envelope = self._refresh_terminal_envelope(envelope)
        if isinstance(args, dict):
            args["description"] = TaskEnvelopeCodec.dumps(envelope)
        timeout_count = self._consecutive_timeout_count(envelope.subagent_type)
        if timeout_count >= MAX_CONSECUTIVE_SUBAGENT_TIMEOUTS:
            repair_packet_digest = next(
                (
                    artifact.digest
                    for artifact in envelope.input_artifacts
                    if artifact.logical_path
                    == Path("contracts/model_plan_repair_packet.json")
                ),
                "",
            )
            payload = {
                "ok": False,
                "code": "task_timeout_budget_exhausted",
                "message": (
                    f"{envelope.subagent_type} reached the consecutive task timeout "
                    "budget"
                ),
                "repairable": False,
                "subagent_type": envelope.subagent_type,
                "timeout_count": timeout_count,
                "input_version_digest": envelope.input_version_digest,
                "repair_packet_digest": repair_packet_digest,
                "required_action": (
                    "Stop delegating this specialist and report an evidence-backed "
                    "partial outcome."
                ),
            }
            self._append_event(
                "subagent.timeout_budget_exhausted",
                payload,
                request,
            )
            return (
                None,
                ToolMessage(
                    content=_canonical_json(payload),
                    tool_call_id=_tool_call_id(request),
                    status="error",
                ),
            )
        return envelope, None

    def _refresh_terminal_envelope(self, envelope: TaskEnvelope) -> TaskEnvelope:
        base_task_id = envelope.task_id.split("_retry_", 1)[0]
        candidate = base_task_id
        retry = 0
        while True:
            lease = self.task_leases.project(candidate)
            if lease is None or lease.state is TaskLeaseState.ACTIVE:
                break
            retry += 1
            candidate = f"{base_task_id}_retry_{retry}"
        if candidate == envelope.task_id:
            return envelope
        refreshed = replace(envelope, task_id=candidate)
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="task.envelope_refreshed_after_terminal",
                actor_id="task_envelope_middleware",
                payload={
                    "previous_task_id": envelope.task_id,
                    "task_envelope": json.loads(TaskEnvelopeCodec.dumps(refreshed)),
                    "task_id": candidate,
                },
            )
        )
        return refreshed

    def _prepared_envelope(
        self,
        task_id: str,
        *,
        after_sequence: int = 0,
    ) -> TaskEnvelope | None:
        prepared = None
        sequence_id = after_sequence
        while True:
            events = self.services.event_ledger.list_after(
                self.services.run_id,
                sequence_id,
                limit=1000,
            )
            if not events:
                break
            for event in events:
                if event.event_type != "task.envelope_prepared":
                    continue
                payload = event.payload.get("task_envelope")
                if not isinstance(payload, dict) or payload.get("task_id") != task_id:
                    continue
                prepared = TaskEnvelopeCodec.loads(_canonical_json(payload))
            sequence_id = events[-1].sequence_id
            if len(events) < 1000:
                break
        return prepared

    def _latest_resume_directive_sequence(self) -> int:
        with self.services.database.connection() as connection:
            row = connection.execute(
                """
                SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id
                FROM events
                WHERE run_id = ?
                  AND event_type = 'run.resume_next_action_bound'
                """,
                (self.services.run_id,),
            ).fetchone()
        return int(row["sequence_id"])

    def _consecutive_timeout_count(self, subagent_type: str) -> int:
        with self.services.database.connection() as connection:
            completed = connection.execute(
                """
                SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id
                FROM events
                WHERE run_id = ?
                  AND event_type = 'subagent.completed'
                  AND json_extract(payload_json, '$.subagent_type') = ?
                """,
                (self.services.run_id, subagent_type),
            ).fetchone()
            reset_sequence = int(completed["sequence_id"])
            resumed = connection.execute(
                """
                SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id
                FROM events
                WHERE run_id = ?
                  AND event_type = 'run.resume_next_action_bound'
                  AND json_extract(payload_json, '$.role') = ?
                """,
                (self.services.run_id, subagent_type),
            ).fetchone()
            reset_sequence = max(reset_sequence, int(resumed["sequence_id"]))
            row = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM events
                WHERE run_id = ?
                  AND sequence_id > ?
                  AND event_type = 'subagent.failed'
                  AND json_extract(payload_json, '$.subagent_type') = ?
                  AND (
                      json_extract(payload_json, '$.message') LIKE
                          'model request exceeded % seconds'
                      OR json_extract(payload_json, '$.message') LIKE
                          '% exceeded its % second total task deadline'
                  )
                """,
                (
                    self.services.run_id,
                    reset_sequence,
                    subagent_type,
                ),
            ).fetchone()
        return int(row["count"])

    def _record_handler_failure(
        self,
        request: Any,
        envelope: TaskEnvelope,
        event_payload: dict[str, Any],
        started_event_id: str,
        exc: Exception,
    ) -> None:
        if envelope.review_case_id:
            call_id = _tool_call_id(request)
            self.services.review_ledger.record_attempt_failure(
                envelope.review_case_id,
                f"attempt_{envelope.task_id}_{call_id}",
                f"task-handler:{envelope.task_id}:{call_id}",
                {
                    "code": "subagent_handler_failed",
                    "message": _bounded_text(str(exc)),
                    "error_type": type(exc).__name__,
                },
            )
        self._append_event(
            "subagent.failed",
            {
                **event_payload,
                "message": _bounded_text(str(exc)),
            },
            request,
            causation_id=started_event_id,
        )

    def _bind_or_reject(
        self,
        envelope: TaskEnvelope,
        request: Any,
    ) -> ToolMessage | None:
        try:
            self._validate_research_acceptance_binding(envelope)
            if envelope.review_case_id:
                self.services.review_ledger.assign_case(
                    envelope.review_case_id,
                    envelope.task_id,
                    envelope.subagent_type,
                )
            if envelope.revision_task_id:
                self._claim_revision_task(envelope)
        except Exception as exc:
            already_accepted = isinstance(exc, TaskGoalAlreadyAccepted)
            payload = {
                "ok": False,
                "code": (
                    "goal_already_accepted"
                    if already_accepted
                    else "task_binding_failed"
                ),
                "message": _bounded_text(str(exc)),
                "repairable": not already_accepted,
            }
            if already_accepted:
                payload["required_action"] = (
                    "Do not replay this task. Prepare the next ready goal or begin "
                    "paper writing."
                )
            self._append_event(
                "subagent.failed",
                {
                    **_task_event_payload(envelope),
                    "code": payload["code"],
                    "message": payload["message"],
                    "repairable": True,
                },
                request,
            )
            return ToolMessage(
                content=_canonical_json(payload),
                tool_call_id=_tool_call_id(request),
                status="error",
            )
        return None

    def _require_bound_output(self, envelope: TaskEnvelope) -> None:
        if envelope.subagent_type == "experiment_runner":
            if envelope.expected_output_type == "GoalSubmissionArtifactDraft":
                marker = next(
                    (
                        item
                        for item in envelope.acceptance_checks
                        if item.startswith("submission_target=")
                    ),
                    "",
                )
                target = marker.partition("=")[2].strip()
                if not target:
                    raise ValueError(
                        "artifact-draft experiment task has no submission target"
                    )
                artifact = current_valid_submission_artifact(
                    self.services, envelope.goal_id, target
                )
                if artifact is None:
                    raise ValueError(
                        "experiment_runner returned without a valid current "
                        f"submission artifact for {envelope.goal_id}: {target}"
                    )
                return
            accepted = self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                ResearchPhase.GOAL_SOLUTION,
                envelope.goal_id,
            )
            if accepted is None:
                raise ValueError(
                    "experiment_runner returned without an accepted "
                    f"execute_goal_solver verdict for {envelope.goal_id}"
                )
            return
        if envelope.subagent_type == "model_goal_strategist":
            graph = self.services.goal_graph_store.current(self.services.run_id)
            if (
                graph is None
                or not current_model_goal_draft_matches(
                    self.services,
                    graph,
                    envelope.goal_id,
                )
            ):
                raise ValueError(
                    "model_goal_strategist returned without calling "
                    f"draft_model_goal for {envelope.goal_id}"
                )
            return
        if (
            envelope.subagent_type == "model_strategist"
            and any(
                marker in envelope.acceptance_checks
                for marker in (
                    "model_plan_draft_mode=true",
                    "model_plan_repair_mode=true",
                )
            )
        ):
            accepted = self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                ResearchPhase.MODEL_PLANNING,
                "",
            )
            if accepted is None:
                raise ValueError(
                    "model_strategist returned without accepted plan_model output"
                )
            return
        if not envelope.review_case_id:
            return
        with self.services.database.connection() as connection:
            row = connection.execute(
                "SELECT state FROM review_cases WHERE review_case_id = ?",
                (envelope.review_case_id,),
            ).fetchone()
        if row is None:
            raise ValueError("bound review case does not exist")
        if row["state"] != "submitted":
            raise ValueError(
                f"{envelope.expected_output_type} was not committed for "
                f"review case {envelope.review_case_id}"
            )

    def _validate_research_acceptance_binding(
        self,
        envelope: TaskEnvelope,
    ) -> None:
        if envelope.subagent_type not in {
            "experiment_runner",
            "experiment_optimizer",
        }:
            return
        accepted_goal = self.services.research_acceptance_ledger.current_acceptance(
            self.services.run_id,
            ResearchPhase.GOAL_SOLUTION,
            envelope.goal_id,
        )
        if accepted_goal is not None:
            raise TaskGoalAlreadyAccepted(
                f"goal {envelope.goal_id} is already accepted by verdict "
                f"{accepted_goal.verdict_id}"
            )
        planning = self.services.research_acceptance_ledger.current_acceptance(
            self.services.run_id,
            ResearchPhase.MODEL_PLANNING,
            "",
        )
        if planning is None:
            raise ValueError("task requires current accepted model planning")
        planning_prefix = "/acceptance/model_planning/"
        planning_scopes = [
            scope
            for scope in envelope.read_scopes
            if scope.startswith(planning_prefix)
        ]
        expected_planning_scope = planning_prefix + planning.verdict_id
        if not planning_scopes:
            raise ValueError("task envelope is missing model planning verdict binding")
        if planning_scopes != [expected_planning_scope]:
            raise ValueError("task envelope contains a stale model planning verdict")

        graph = self.services.goal_graph_store.current(self.services.run_id)
        if graph is None:
            raise ValueError("task acceptance binding requires a current GoalGraph")
        node = next(
            (item for item in graph.nodes if item.goal_id == envelope.goal_id),
            None,
        )
        if node is None:
            raise ValueError("task goal_id is not present in the current GoalGraph")
        dependency_verdicts = []
        for dependency_id in _ancestor_goal_ids(graph, node.goal_id):
            verdict = self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                ResearchPhase.GOAL_SOLUTION,
                dependency_id,
            )
            if verdict is None:
                raise ValueError(
                    "task requires current accepted dependency goal: "
                    + dependency_id
                )
            dependency_verdicts.append(verdict)
        dependency_prefix = "/acceptance/goal_solution/"
        dependency_scopes = [
            scope
            for scope in envelope.read_scopes
            if scope.startswith(dependency_prefix)
        ]
        expected_dependency_scopes = [
            (
                f"{dependency_prefix}{verdict.scope_id}/"
                f"{verdict.verdict_id}"
            )
            for verdict in dependency_verdicts
        ]
        if dependency_scopes != expected_dependency_scopes:
            raise ValueError(
                "task envelope contains missing or stale dependency verdict bindings"
            )
        verdict_ids = [
            planning.verdict_id,
            *[verdict.verdict_id for verdict in dependency_verdicts],
        ]
        expected_digest = hashlib.sha256(
            _canonical_json(
                {
                    "artifacts": [
                        {
                            "artifact_id": item.artifact_id,
                            "logical_path": item.logical_path.as_posix(),
                            "version": item.version,
                            "digest": item.digest,
                        }
                        for item in envelope.input_artifacts
                    ],
                    "acceptance_verdict_ids": verdict_ids,
                }
            ).encode("utf-8")
        ).hexdigest()
        if envelope.input_version_digest != expected_digest:
            raise ValueError(
                "task input digest is not bound to current acceptance verdicts"
            )

    def _claim_revision_task(self, envelope: TaskEnvelope) -> RevisionTask:
        with self.services.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM revision_tasks
                WHERE revision_task_id = ?
                """,
                (envelope.revision_task_id,),
            ).fetchone()
            if row is None:
                raise ValueError("revision_task_id does not exist")
            task = RevisionTask.from_json_dict(json.loads(row["payload_json"]))
            if task.run_id != envelope.parent_run_id:
                raise ValueError("revision task does not belong to the active run")
            owner_row = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'revision.task_claimed'
                  AND json_extract(payload_json, '$.revision_task_id') = ?
                ORDER BY sequence_id DESC LIMIT 1
                """,
                (task.run_id, task.task_id),
            ).fetchone()
            if owner_row is not None:
                owner = json.loads(owner_row["payload_json"]).get("task_id")
                if owner != envelope.task_id:
                    raise ValueError("revision task is already claimed by another task")
                if task.state is not RevisionTaskState.CLAIMED:
                    raise ValueError("revision task claim state is inconsistent")
                return task
            if task.state is not RevisionTaskState.PENDING:
                raise ValueError("revision task is not pending")

            claimed = replace(task, state=RevisionTaskState.CLAIMED)
            now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            connection.execute(
                """
                UPDATE revision_tasks
                SET state = ?, payload_json = ?, digest = ?, updated_at = ?
                WHERE revision_task_id = ? AND state = ?
                """,
                (
                    claimed.state.value,
                    canonical_json(claimed.to_json_dict()),
                    claimed.digest,
                    now,
                    claimed.task_id,
                    RevisionTaskState.PENDING.value,
                ),
            )
            self.services.event_ledger._append_in_transaction(
                connection,
                NewRunEvent(
                    event_id=f"event_{uuid4().hex}",
                    run_id=claimed.run_id,
                    event_type="revision.task_claimed",
                    actor_id="task_envelope_middleware",
                    payload={
                        "revision_task_id": claimed.task_id,
                        "task_id": envelope.task_id,
                        "state": claimed.state.value,
                        "digest": claimed.digest,
                    },
                    idempotency_key=f"revision-task:{claimed.task_id}:claimed",
                ),
            )
            return claimed

    def _record_completion(
        self,
        request: Any,
        event_payload: dict[str, Any],
        started_event_id: str,
        result: Any,
    ) -> None:
        self._append_event(
            "subagent.completed",
            {
                **event_payload,
                "result_type": type(result).__name__,
            },
            request,
            causation_id=started_event_id,
        )

    def _validate(
        self,
        description: Any,
        selected_type: Any,
    ) -> tuple[TaskEnvelope | None, tuple[str, str] | None]:
        if not isinstance(description, str):
            return None, (
                "invalid_task_envelope",
                "task description must be a canonical JSON string",
            )
        if len(description) > MAX_TASK_DESCRIPTION_CHARS:
            return None, (
                "task_envelope_too_large",
                f"task description exceeds {MAX_TASK_DESCRIPTION_CHARS} characters",
            )
        if not isinstance(selected_type, str) or not selected_type.strip():
            return None, (
                "invalid_task_envelope",
                "subagent_type must be a nonblank string",
            )
        try:
            envelope = TaskEnvelopeCodec.loads(description)
        except TaskEnvelopeValidationError as exc:
            return None, ("invalid_task_envelope", str(exc))
        if envelope.subagent_type != selected_type:
            return None, (
                "subagent_type_mismatch",
                "task envelope subagent_type does not match the selected subagent",
            )
        if envelope.parent_run_id != self.services.run_id:
            return None, (
                "parent_run_mismatch",
                "task envelope parent_run_id does not match the active run",
            )
        if TaskEnvelopeCodec.dumps(envelope) != description:
            return None, (
                "noncanonical_task_envelope",
                "task description must use canonical TaskEnvelope JSON",
            )
        return envelope, None

    def _append_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        request: Any,
        *,
        causation_id: str = "",
    ):
        call_id = _tool_call_id(request)
        return self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type=event_type,
                actor_id="task_envelope_middleware",
                payload=payload,
                correlation_id=call_id,
                causation_id=causation_id,
            )
        )


class NativeArtifactReadinessMiddleware(AgentMiddleware):
    def __init__(
        self,
        services: RuntimeServices,
        registry: ToolReadinessRegistry | None = None,
    ) -> None:
        super().__init__()
        self.services = services
        self.registry = registry or ToolReadinessRegistry.default()
        self.evaluator = ArtifactReadinessEvaluator(
            registry=self.registry,
            artifact_graph=services.artifact_graph,
            goal_graph_store=services.goal_graph_store,
        )

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        rejection = self._evaluate(request)
        if rejection is not None:
            return rejection
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        rejection = self._evaluate(request)
        if rejection is not None:
            return rejection
        return await handler(request)

    def _evaluate(self, request: Any) -> ToolMessage | None:
        tool_name = request.tool_call.get("name")
        if tool_name == "ingest_inputs" and self.services.artifact_graph.current(
            self.services.run_id,
            Path("contracts/problem_contract.json"),
        ) is not None:
            payload = {
                "ok": False,
                "code": "inputs_already_ingested",
                "repairable": False,
                "message": (
                    "the active run already has a versioned problem contract; "
                    "continue from current artifacts instead of ingesting again"
                ),
            }
            self._append_rejection(request, tool_name, payload)
            return ToolMessage(
                content=_canonical_json(payload),
                tool_call_id=_tool_call_id(request),
                status="error",
            )
        if self.registry.get(tool_name) is None:
            return None
        args = request.tool_call.get("args")
        args = args if isinstance(args, dict) else {}
        run_id = args.get("run_id")
        if run_id != self.services.run_id:
            payload = {
                "ok": False,
                "code": "active_run_mismatch",
                "repairable": True,
                "message": "tool run_id does not match the active native runtime",
            }
            self._append_rejection(request, tool_name, payload)
            return ToolMessage(
                content=_canonical_json(payload),
                tool_call_id=_tool_call_id(request),
                status="error",
            )

        raw_versions = args.get("artifact_versions")
        artifact_versions = raw_versions if isinstance(raw_versions, dict) else {}
        raw_goal_id = args.get("goal_id")
        goal_id = raw_goal_id if isinstance(raw_goal_id, str) else None
        report = self.evaluator.evaluate(
            self.services.run_id,
            tool_name,
            artifact_versions=artifact_versions,
            goal_id=goal_id,
        )
        if report.eligible:
            return None
        payload = {
            "ok": False,
            "code": report.code,
            "repairable": True,
            "precondition_report": report.to_json_dict(),
        }
        self._append_rejection(request, tool_name, payload)
        return ToolMessage(
            content=_canonical_json(payload),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    def _append_rejection(
        self,
        request: Any,
        tool_name: str,
        payload: dict[str, Any],
    ) -> None:
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="tool.precondition_rejected",
                actor_id="native_artifact_readiness_middleware",
                payload={
                    "tool": tool_name,
                    "report": _bounded_value(payload),
                },
                correlation_id=_tool_call_id(request),
            )
        )


class NativeToolObservationMiddleware(AgentMiddleware):
    def __init__(self, services: RuntimeServices) -> None:
        super().__init__()
        self.services = services
        self.task_leases = TaskLeaseService(services)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        tool_name = request.tool_call.get("name")
        if tool_name not in OBSERVED_TOOL_NAMES:
            return handler(request)
        lease_rejection = self._lease_rejection(request, tool_name)
        if lease_rejection is not None:
            return lease_rejection
        accepted = self._accepted_research_result(request, tool_name)
        if accepted is not None:
            return accepted
        if tool_name in _SERIALIZED_SHARED_ARTIFACT_TOOLS:
            with self.services.shared_artifact_tool_lock:
                return self._wrap_observed_tool_call(request, handler)
        return self._wrap_observed_tool_call(request, handler)

    def _wrap_observed_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        tool_name = request.tool_call.get("name")
        artifact_snapshot = self._current_artifact_snapshot()
        goal_graph_snapshot = self.services.goal_graph_store.current(
            self.services.run_id
        )
        started = self._append_event(
            "tool.started",
            {
                "tool": tool_name,
                "arguments": _bounded_value(request.tool_call.get("args", {})),
            },
            request,
        )
        try:
            research_attempt = self._start_research_attempt(
                tool_name,
                request,
                started.event_id,
            )
        except ResearchAcceptanceConflict as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "admission",
                exc,
            )
            return self._research_admission_rejection(request, exc)
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "admission",
                exc,
            )
            raise
        try:
            result = handler(request)
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "execution",
                exc,
                research_attempt,
            )
            raise

        try:
            observed_result = self._observe_result(
                request,
                tool_name,
                started.event_id,
                result,
                artifact_snapshot,
                goal_graph_snapshot,
                research_attempt,
            )
        except GoalGraphValidationError as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "observation",
                exc,
                research_attempt,
            )
            if tool_name == "analyze_problem":
                return self._problem_decomposition_error(request, exc)
            raise
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "observation",
                exc,
                research_attempt,
            )
            raise
        return result if observed_result is None else observed_result

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        tool_name = request.tool_call.get("name")
        if tool_name not in OBSERVED_TOOL_NAMES:
            return await handler(request)
        lease_rejection = self._lease_rejection(request, tool_name)
        if lease_rejection is not None:
            return lease_rejection
        accepted = self._accepted_research_result(request, tool_name)
        if accepted is not None:
            return accepted
        if tool_name in _SERIALIZED_SHARED_ARTIFACT_TOOLS:
            async with self.services.shared_async_artifact_tool_lock:
                return await self._awrap_observed_tool_call(request, handler)
        return await self._awrap_observed_tool_call(request, handler)

    def _accepted_research_result(
        self,
        request: Any,
        tool_name: str,
    ) -> ToolMessage | None:
        if tool_name == "analyze_problem":
            if not self._has_active_subagent("problem_analyst"):
                return None
            phase = ResearchPhase.PROBLEM_ANALYSIS
            scope_id = ""
            accepted_label = "problem analysis"
            required_action = (
                "Do not call analyze_problem again or replace the accepted problem "
                "artifacts. Return SubagentResult with status completed."
            )
        elif tool_name == "plan_model":
            if not self._has_active_subagent("model_strategist"):
                return None
            phase = ResearchPhase.MODEL_PLANNING
            scope_id = ""
            accepted_label = "model planning"
            required_action = (
                "Do not call plan_model again. Return SubagentResult with "
                "status completed."
            )
        elif tool_name == "execute_goal_solver":
            binding = self._goal_execution_binding(request)
            phase = ResearchPhase.GOAL_SOLUTION
            scope_id = str(binding["goal_id"])
            accepted_label = f"goal solution {scope_id}"
            required_action = (
                "Do not call execute_goal_solver again or modify this goal's "
                "artifacts. Return SubagentResult with status completed."
            )
        else:
            return None
        verdict = self.services.research_acceptance_ledger.current_acceptance(
            self.services.run_id,
            phase,
            scope_id,
        )
        if verdict is None:
            return None
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": True,
                    "code": "research_already_accepted",
                    "status": "accepted",
                    "verdict_id": verdict.verdict_id,
                    "message": f"Current {accepted_label} is already accepted.",
                    "required_action": required_action,
                }
            ),
            tool_call_id=_tool_call_id(request),
        )

    def _has_active_subagent(self, subagent_type: str) -> bool:
        active_task_ids: set[str] = set()
        for event in self.services.event_ledger.list_after(self.services.run_id):
            if event.payload.get("subagent_type") != subagent_type:
                continue
            task_id = event.payload.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                continue
            if event.event_type == "subagent.started":
                active_task_ids.add(task_id)
            elif event.event_type in {"subagent.completed", "subagent.failed"}:
                active_task_ids.discard(task_id)
        return bool(active_task_ids)

    async def _awrap_observed_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        tool_name = request.tool_call.get("name")
        artifact_snapshot = self._current_artifact_snapshot()
        goal_graph_snapshot = self.services.goal_graph_store.current(
            self.services.run_id
        )
        started = self._append_event(
            "tool.started",
            {
                "tool": tool_name,
                "arguments": _bounded_value(request.tool_call.get("args", {})),
            },
            request,
        )
        try:
            research_attempt = self._start_research_attempt(
                tool_name,
                request,
                started.event_id,
            )
        except ResearchAcceptanceConflict as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "admission",
                exc,
            )
            return self._research_admission_rejection(request, exc)
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "admission",
                exc,
            )
            raise
        try:
            result = await handler(request)
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "execution",
                exc,
                research_attempt,
            )
            raise
        try:
            observed_result = self._observe_result(
                request,
                tool_name,
                started.event_id,
                result,
                artifact_snapshot,
                goal_graph_snapshot,
                research_attempt,
            )
        except GoalGraphValidationError as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "observation",
                exc,
                research_attempt,
            )
            if tool_name == "analyze_problem":
                return self._problem_decomposition_error(request, exc)
            raise
        except Exception as exc:
            self._record_failure(
                request,
                tool_name,
                started.event_id,
                "observation",
                exc,
                research_attempt,
            )
            raise
        return result if observed_result is None else observed_result

    def _observe_result(
        self,
        request: Any,
        tool_name: str,
        started_event_id: str,
        result: Any,
        artifact_snapshot: dict[Path, ArtifactVersion],
        goal_graph_snapshot: GoalGraph | None,
        research_attempt: ResearchPhaseAttempt | None,
    ) -> Any | None:
        task_id = current_task_id()
        if task_id:
            try:
                self.task_leases.require_active(task_id)
            except TaskLeaseRevokedError:
                discarded = self._append_event(
                    "subagent.late_result_discarded",
                    {
                        "task_id": task_id,
                        "tool": tool_name,
                        "result_summary": _parse_tool_result(result)[1],
                    },
                    request,
                    causation_id=started_event_id,
                )
                self._mark_research_failed(
                    research_attempt,
                    "late result discarded after task lease revocation",
                    discarded.event_id,
                )
                return self._task_lease_revoked_message(request, task_id)
        parsed, result_summary = _parse_tool_result(result)
        failure_message = _tool_result_failure(result, parsed)
        if failure_message is not None:
            failed = self._append_event(
                "tool.failed",
                {
                    "tool": tool_name,
                    "phase": "result",
                    "message": failure_message,
                    "result_summary": result_summary,
                },
                request,
                causation_id=started_event_id,
            )
            if (
                research_attempt is not None
                and research_attempt.phase is ResearchPhase.GOAL_SOLUTION
            ):
                if (
                    isinstance(parsed, dict)
                    and parsed.get("rejection_class") == "infrastructure"
                ):
                    self._mark_research_failed(
                        research_attempt,
                        failure_message,
                        failed.event_id,
                    )
                    return ToolMessage(
                        content=_canonical_json(parsed),
                        tool_call_id=_tool_call_id(request),
                        status="error",
                    )
                return self._record_goal_solution_rejection(
                    request,
                    research_attempt,
                    parsed,
                    failure_message,
                    failed.event_id,
                )
            self._mark_research_failed(
                research_attempt,
                failure_message,
                failed.event_id,
            )
            return None
        artifact_paths, rejected = self._discover_artifact_paths(parsed)
        mutation_paths, mutation_rejected = self._discover_mutation_paths(request)
        artifact_paths = sorted(
            {*artifact_paths, *mutation_paths},
            key=lambda path: path.as_posix(),
        )
        rejected = sorted({*rejected, *mutation_rejected})
        artifact_paths = self._expand_solution_artifact_paths(artifact_paths)
        post_tool_artifacts = {
            path: self.services.artifact_graph.current(
                self.services.run_id,
                path,
            )
            for path in artifact_paths
        }
        problem_contract_path = Path("contracts/problem_contract.json")
        problem_contract: dict[str, Any] | None = None
        current_goal_graph = None
        if problem_contract_path in artifact_paths:
            raw_contract = json.loads(
                (self.services.run_dir / problem_contract_path).read_text(
                    encoding="utf-8"
                )
            )
            if not isinstance(raw_contract, dict):
                raise ValueError("problem contract must be a JSON object")
            problem_contract = raw_contract
            current_goal_graph = self.services.goal_graph_store.current(
                self.services.run_id
            )
        completed_event_id = f"event_{uuid4().hex}"
        with self.services.database.transaction() as connection:
            completed = self.services.event_ledger._append_in_transaction(
                connection,
                NewRunEvent(
                    event_id=completed_event_id,
                    run_id=self.services.run_id,
                    event_type="tool.completed",
                    actor_id="native_tool_observation_middleware",
                    payload={
                        "tool": tool_name,
                        "result_summary": result_summary,
                        "artifact_paths": [path.as_posix() for path in artifact_paths],
                        "rejected_artifact_count": len(rejected),
                        "rejected_artifact_reasons": sorted(
                            {reason for _, reason in rejected}
                        ),
                    },
                    correlation_id=_tool_call_id(request),
                    causation_id=started_event_id,
                ),
            )
            registered_artifacts = {}
            for relative_path in artifact_paths:
                prior = artifact_snapshot.get(relative_path)
                post_tool = post_tool_artifacts.get(relative_path)
                transactional_current = (
                    self.services.artifact_graph._current_in_transaction(
                        connection,
                        self.services.run_id,
                        relative_path,
                    )
                )
                post_tool_is_current = (
                    post_tool is not None
                    and transactional_current is not None
                    and transactional_current.artifact_id == post_tool.artifact_id
                    and transactional_current.state is ArtifactState.VALID
                )
                if post_tool_is_current and (
                    prior is None or post_tool.artifact_id != prior.artifact_id
                ) and hashlib.sha256(
                    (self.services.run_dir / relative_path).read_bytes()
                ).hexdigest() == post_tool.digest:
                    registered_artifacts[relative_path] = post_tool
                    continue
                if (
                    post_tool_is_current
                    and prior is not None
                    and post_tool.artifact_id == prior.artifact_id
                    and hashlib.sha256(
                        (self.services.run_dir / relative_path).read_bytes()
                    ).hexdigest()
                    == prior.digest
                ):
                    registered_artifacts[relative_path] = post_tool
                    continue
                kind, metadata = _native_artifact_projection(
                    self.services.run_dir,
                    relative_path,
                    tool_name,
                )
                if prior is None:
                    registered_artifacts[relative_path] = (
                        self.services.artifact_graph._register_file_in_transaction(
                            connection,
                            self.services.run_id,
                            relative_path,
                            kind,
                            completed.event_id,
                            metadata,
                        )
                    )
                elif (
                    transactional_current is not None
                    and transactional_current.state is not ArtifactState.VALID
                ):
                    registered_artifacts[relative_path] = (
                        self.services.artifact_graph._register_file_in_transaction(
                            connection,
                            self.services.run_id,
                            relative_path,
                            kind,
                            completed.event_id,
                            metadata,
                        )
                    )
                else:
                    replacement, _ = (
                        self.services.artifact_graph._register_replacement_in_transaction(
                            connection,
                            self.services.run_id,
                            relative_path,
                            kind,
                            completed.event_id,
                            f"native tool {tool_name} replaced {relative_path.as_posix()}",
                            metadata,
                            expected_artifact_id=prior.artifact_id,
                            expected_version=prior.version,
                            expected_digest=prior.digest,
                        )
                    )
                    registered_artifacts[relative_path] = replacement
            # A later parent replacement can invalidate an unchanged child that
            # sorted earlier in artifact_paths. Stabilize every declared output
            # before rebuilding dependency edges.
            for relative_path in artifact_paths:
                transactional_current = (
                    self.services.artifact_graph._current_in_transaction(
                        connection,
                        self.services.run_id,
                        relative_path,
                    )
                )
                if (
                    transactional_current is not None
                    and transactional_current.state is ArtifactState.VALID
                ):
                    registered_artifacts[relative_path] = transactional_current
                    continue
                kind, metadata = _native_artifact_projection(
                    self.services.run_dir,
                    relative_path,
                    tool_name,
                )
                registered_artifacts[relative_path] = (
                    self.services.artifact_graph._register_file_in_transaction(
                        connection,
                        self.services.run_id,
                        relative_path,
                        kind,
                        completed.event_id,
                        metadata,
                    )
                )
            current_artifacts = {**artifact_snapshot, **registered_artifacts}
            for parent_path, child_path in _native_dependency_paths(
                current_artifacts
            ):
                self.services.artifact_graph._add_dependency_in_transaction(
                    connection,
                    current_artifacts[parent_path].artifact_id,
                    current_artifacts[child_path].artifact_id,
                )
            if problem_contract is not None:
                source = registered_artifacts[problem_contract_path]
                if (
                    current_goal_graph is not None
                    and current_goal_graph.source_digest == source.digest
                ):
                    revision = current_goal_graph.revision
                else:
                    revision = (
                        1
                        if current_goal_graph is None
                        else current_goal_graph.revision + 1
                    )
                graph = GoalGraphProjector.project(
                    run_id=self.services.run_id,
                    revision=revision,
                    source_artifact_id=source.artifact_id,
                    source_digest=source.digest,
                    problem_contract=problem_contract,
                )
                self.services.goal_graph_store._save_in_transaction(
                    connection,
                    graph,
                )

        if research_attempt is None:
            if tool_name in FILESYSTEM_MUTATION_TOOL_NAMES:
                return self._result_with_registered_artifacts(
                    request,
                    result,
                    parsed,
                    registered_artifacts,
                )
            return None
        output_refs = [
            _acceptance_artifact_ref(artifact)
            for _, artifact in sorted(
                registered_artifacts.items(),
                key=lambda item: item[0].as_posix(),
            )
        ]
        done = self.services.research_acceptance_ledger.mark_done(
            research_attempt.attempt_id,
            output_artifacts=output_refs,
            completed_by_event_id=completed.event_id,
        )
        verdict = self._verify_research_attempt(
            done,
            goal_graph_snapshot=goal_graph_snapshot,
        )
        return self._result_with_research_verdict(
            request,
            parsed,
            verdict,
        )

    def _start_research_attempt(
        self,
        tool_name: str,
        request: Any,
        started_event_id: str,
    ) -> ResearchPhaseAttempt | None:
        phase = _RESEARCH_PHASE_BY_TOOL.get(tool_name)
        if phase is None:
            return None
        if phase is ResearchPhase.GOAL_SOLUTION:
            binding = self._goal_execution_binding(request)
            scope_id = str(binding["goal_id"])
            input_artifacts = [
                AcceptanceArtifactRef.from_json_dict(item)
                for item in binding["input_artifacts"]
            ]
            direction_fingerprint = self._goal_direction_fingerprint(scope_id)
        else:
            scope_id = ""
            input_artifacts = self._research_input_refs(phase)
            direction_fingerprint = hashlib.sha256(
                _canonical_json(
                    {
                        "tool": tool_name,
                        "arguments": _bounded_value(
                            request.tool_call.get("args", {})
                        ),
                    }
                ).encode("utf-8")
            ).hexdigest()
        return self.services.research_acceptance_ledger.start_attempt(
            run_id=self.services.run_id,
            phase=phase,
            scope_id=scope_id,
            input_artifacts=input_artifacts,
            direction_fingerprint=direction_fingerprint,
            started_by_event_id=started_event_id,
            verifier_policy_digest=(
                ModelPlanAcceptanceVerifier().policy_digest
                if phase is ResearchPhase.MODEL_PLANNING
                else ""
            ),
        )

    def _goal_execution_binding(self, request: Any) -> dict[str, Any]:
        args = request.tool_call.get("args")
        task_id = args.get("task_id") if isinstance(args, dict) else None
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("execute_goal_solver requires a bound task_id")
        binding = None
        sequence_id = 0
        while True:
            events = self.services.event_ledger.list_after(
                self.services.run_id,
                sequence_id,
                limit=1000,
            )
            if not events:
                break
            for event in events:
                if (
                    event.event_type == "subagent.started"
                    and event.payload.get("task_id") == task_id
                ):
                    binding = event.payload
            sequence_id = events[-1].sequence_id
            if len(events) < 1000:
                break
        if binding is None or binding.get("subagent_type") != "experiment_runner":
            raise ValueError("goal solver task_id has no experiment runner binding")
        goal_id = binding.get("goal_id")
        raw_artifacts = binding.get("input_artifacts")
        if not isinstance(goal_id, str) or not goal_id:
            raise ValueError("goal solver binding has no goal_id")
        if not isinstance(raw_artifacts, list):
            raise ValueError("goal solver binding has no input artifacts")
        self._validate_goal_execution_acceptance(binding)
        return binding

    def _validate_goal_execution_acceptance(self, binding: dict[str, Any]) -> None:
        planning = self.services.research_acceptance_ledger.current_acceptance(
            self.services.run_id,
            ResearchPhase.MODEL_PLANNING,
            "",
        )
        if planning is None:
            raise ValueError("goal solver requires current accepted model planning")
        read_scopes = binding.get("read_scopes")
        if not isinstance(read_scopes, list):
            raise ValueError("goal solver binding has no acceptance read scopes")
        if f"/acceptance/model_planning/{planning.verdict_id}" not in read_scopes:
            raise ValueError("goal solver binding contains a stale planning verdict")
        graph = self.services.goal_graph_store.current(self.services.run_id)
        goal_id = str(binding["goal_id"])
        if graph is None:
            raise ValueError("goal solver requires a current GoalGraph")
        node = next((item for item in graph.nodes if item.goal_id == goal_id), None)
        if node is None:
            raise ValueError("goal solver goal_id is not present in the GoalGraph")
        for dependency_id in node.dependencies:
            verdict = self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                ResearchPhase.GOAL_SOLUTION,
                dependency_id,
            )
            expected_scope = (
                f"/acceptance/goal_solution/{dependency_id}/"
                f"{verdict.verdict_id if verdict is not None else ''}"
            )
            if verdict is None or expected_scope not in read_scopes:
                raise ValueError(
                    "goal solver dependency acceptance is missing or stale: "
                    + dependency_id
                )

    def _goal_direction_fingerprint(self, goal_id: str) -> str:
        stage = self.services.run_dir / "experiments" / goal_id / "submission"
        strategy = {}
        for name in ("model_derivation.md", "algorithm.md", "solver.py"):
            path = stage / name
            if path.is_file() and not path.is_symlink():
                strategy[name] = " ".join(
                    path.read_text(encoding="utf-8", errors="replace").split()
                )
            else:
                strategy[name] = ""
        return hashlib.sha256(
            _canonical_json(
                {
                    "goal_id": goal_id,
                    "strategy": strategy,
                }
            ).encode("utf-8")
        ).hexdigest()

    def _research_input_refs(
        self,
        phase: ResearchPhase,
    ) -> list[AcceptanceArtifactRef]:
        refs: list[AcceptanceArtifactRef] = []
        for artifact in self.services.artifact_graph.list_current(
            self.services.run_id
        ):
            path = artifact.logical_path
            if phase is ResearchPhase.PROBLEM_ANALYSIS:
                if path in {
                    Path("contracts/problem_contract.json"),
                    Path("problem_brief.md"),
                    Path("modeling_report.md"),
                }:
                    continue
                if (
                    artifact.kind in {
                        "model_contract",
                        "experiment_contract",
                        "model_plan_repair_packet",
                    }
                    or path
                    in {
                        Path("contracts/modeling_plan.json"),
                        Path("contracts/solver_strategies.json"),
                        Path("model_plan_brief.json"),
                    }
                ):
                    continue
            if phase is ResearchPhase.MODEL_PLANNING and (
                artifact.kind in {"model_contract", "experiment_contract"}
                or path.parts[:1]
                in {
                    ("experiments",),
                    ("subproblems",),
                    ("results",),
                    ("paper",),
                    ("reports",),
                }
                or path
                in {
                    Path("contracts/modeling_plan.json"),
                    Path("contracts/solver_strategies.json"),
                    Path("model_plan.json"),
                    Path("modeling_report.md"),
                }
            ):
                continue
            refs.append(_acceptance_artifact_ref(artifact))
        return refs

    def _verify_research_attempt(
        self,
        attempt: ResearchPhaseAttempt,
        *,
        goal_graph_snapshot: GoalGraph | None,
    ) -> AcceptanceVerdict:
        if attempt.phase is ResearchPhase.PROBLEM_ANALYSIS:
            return self._verify_problem_analysis(attempt)
        if attempt.phase is ResearchPhase.MODEL_PLANNING:
            return self._verify_model_plan(attempt, goal_graph_snapshot)
        if attempt.phase is ResearchPhase.GOAL_SOLUTION:
            return self._verify_goal_solution(attempt)
        raise ValueError(f"unsupported research phase: {attempt.phase.value}")

    def _verify_problem_analysis(
        self,
        attempt: ResearchPhaseAttempt,
    ) -> AcceptanceVerdict:
        graph = self.services.goal_graph_store.current(self.services.run_id)
        problem_ref = next(
            (
                item
                for item in attempt.output_artifacts
                if item.logical_path == Path("contracts/problem_contract.json")
            ),
            None,
        )
        findings: list[AcceptanceFinding] = []
        if problem_ref is None:
            findings.append(
                AcceptanceFinding(
                    code="problem_contract_missing",
                    message=(
                        "Problem analysis did not produce a versioned problem contract."
                    ),
                    artifact_ids=[],
                )
            )
        if graph is None:
            findings.append(
                AcceptanceFinding(
                    code="goal_graph_missing",
                    message="Problem analysis did not produce a valid GoalGraph.",
                    artifact_ids=[],
                )
            )
        elif problem_ref is not None and (
            graph.source_artifact_id != problem_ref.artifact_id
            or graph.source_digest != problem_ref.digest
        ):
            findings.append(
                AcceptanceFinding(
                    code="goal_graph_source_mismatch",
                    message=(
                        "The GoalGraph is not bound to the exact problem contract output."
                    ),
                    artifact_ids=[problem_ref.artifact_id],
                )
            )
        if graph is not None:
            collapsed_goal_ids = [
                node.goal_id
                for node in graph.nodes
                if explicit_subproblem_heading_count(node.objective) > 1
            ]
            if collapsed_goal_ids:
                findings.append(
                    AcceptanceFinding(
                        code="collapsed_subproblem_decomposition",
                        message=(
                            "Problem analysis collapsed multiple numbered question "
                            "headings into goals: "
                            + ", ".join(collapsed_goal_ids)
                            + ". Emit one contract subproblem per numbered question."
                        ),
                        artifact_ids=(
                            [problem_ref.artifact_id]
                            if problem_ref is not None
                            else []
                        ),
                    )
                )
            prior_model_attempt = self.services.research_acceptance_ledger.latest_attempt(
                self.services.run_id,
                ResearchPhase.MODEL_PLANNING,
                "",
            )
            prior_model_verdict = (
                self.services.research_acceptance_ledger.get_verdict(
                    prior_model_attempt.verdict_id
                )
                if prior_model_attempt is not None and prior_model_attempt.verdict_id
                else None
            )
            if prior_model_verdict is not None and any(
                item.code == "non_ancestor_goal_reference"
                for item in prior_model_verdict.findings
            ):
                model_contracts = {}
                for node in graph.nodes:
                    model_path = (
                        self.services.run_dir
                        / "contracts"
                        / "models"
                        / f"{node.goal_id}.json"
                    )
                    if model_path.is_file() and not model_path.is_symlink():
                        model_contracts[node.goal_id] = _read_json_object(model_path)
                violations = ModelPlanAcceptanceVerifier().non_ancestor_goal_references(
                    graph,
                    model_contracts,
                )
                if violations:
                    rendered = "; ".join(
                        f"{goal_id} -> {goal_ids}"
                        for goal_id, goal_ids in sorted(violations.items())
                    )
                    findings.append(
                        AcceptanceFinding(
                            code="goal_graph_repair_incomplete",
                            message=(
                                "Reanalyzed GoalGraph still leaves model inputs outside "
                                f"their ancestor closure: {rendered}."
                            ),
                            artifact_ids=(
                                [problem_ref.artifact_id]
                                if problem_ref is not None
                                else []
                            ),
                        )
                    )
        packet_digest = hashlib.sha256(
            _canonical_json(
                {
                    "policy_digest": _PROBLEM_ANALYSIS_POLICY_DIGEST,
                    "goal_graph_digest": graph.digest if graph is not None else "",
                    "output_artifacts": [
                        item.to_json_dict() for item in attempt.output_artifacts
                    ],
                }
            ).encode("utf-8")
        ).hexdigest()
        if not findings:
            return self.services.research_acceptance_ledger.accept(
                attempt.attempt_id,
                source=AcceptanceSource.DETERMINISTIC,
                verifier_id="deterministic:problem_analysis_acceptance",
                verifier_version="problem_analysis.v2",
                policy_digest=_PROBLEM_ANALYSIS_POLICY_DIGEST,
                packet_digest=packet_digest,
                findings=[],
            )
        required_changes = [item.message for item in findings]
        rejection_fingerprint = hashlib.sha256(
            _canonical_json(
                {
                    "findings": [item.to_json_dict() for item in findings],
                    "required_changes": required_changes,
                }
            ).encode("utf-8")
        ).hexdigest()
        return self.services.research_acceptance_ledger.reject(
            attempt.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id="deterministic:problem_analysis_acceptance",
            verifier_version="problem_analysis.v2",
            policy_digest=_PROBLEM_ANALYSIS_POLICY_DIGEST,
            packet_digest=packet_digest,
            findings=findings,
            required_changes=required_changes,
            rejection_fingerprint=rejection_fingerprint,
        )

    def _verify_model_plan(
        self,
        attempt: ResearchPhaseAttempt,
        accepted_graph: GoalGraph | None,
    ) -> AcceptanceVerdict:
        verifier = ModelPlanAcceptanceVerifier()
        analysis_acceptance = (
            self.services.research_acceptance_ledger.current_acceptance(
                self.services.run_id,
                ResearchPhase.PROBLEM_ANALYSIS,
                "",
            )
        )
        candidate_graph = self.services.goal_graph_store.current(self.services.run_id)
        if analysis_acceptance is None or accepted_graph is None or candidate_graph is None:
            finding = AcceptanceFinding(
                code="problem_analysis_not_accepted",
                message=(
                    "Model planning requires a current accepted problem analysis and "
                    "GoalGraph."
                ),
                artifact_ids=[],
            )
            required_changes = [
                "Complete and accept problem analysis before model planning."
            ]
            packet_digest = hashlib.sha256(
                _canonical_json(
                    {
                        "policy_digest": verifier.policy_digest,
                        "output_artifacts": [
                            item.to_json_dict() for item in attempt.output_artifacts
                        ],
                    }
                ).encode("utf-8")
            ).hexdigest()
            rejection_fingerprint = hashlib.sha256(
                _canonical_json(
                    {
                        "findings": [finding.to_json_dict()],
                        "required_changes": required_changes,
                    }
                ).encode("utf-8")
            ).hexdigest()
            return self.services.research_acceptance_ledger.reject(
                attempt.attempt_id,
                source=AcceptanceSource.DETERMINISTIC,
                verifier_id=verifier.verifier_id,
                verifier_version=verifier.verifier_version,
                policy_digest=verifier.policy_digest,
                packet_digest=packet_digest,
                findings=[finding],
                required_changes=required_changes,
                rejection_fingerprint=rejection_fingerprint,
            )

        model_contracts: dict[
            str,
            tuple[AcceptanceArtifactRef, dict[str, Any]],
        ] = {}
        experiment_contracts: dict[
            str,
            tuple[AcceptanceArtifactRef, dict[str, Any]],
        ] = {}
        for artifact in self.services.artifact_graph.list_current(
            self.services.run_id
        ):
            if artifact.kind not in {"model_contract", "experiment_contract"}:
                continue
            goal_id = artifact.metadata.get("goal_id")
            if not isinstance(goal_id, str) or not goal_id:
                goal_id = artifact.logical_path.stem
            entry = (
                _acceptance_artifact_ref(artifact),
                _read_json_object(self.services.run_dir / artifact.logical_path),
            )
            if artifact.kind == "model_contract":
                model_contracts[goal_id] = entry
            else:
                experiment_contracts[goal_id] = entry
        verification = verifier.verify(
            accepted_graph=accepted_graph,
            candidate_graph=candidate_graph,
            model_contracts=model_contracts,
            experiment_contracts=experiment_contracts,
        )
        if verification.accepted:
            return self.services.research_acceptance_ledger.accept(
                attempt.attempt_id,
                source=AcceptanceSource.DETERMINISTIC,
                verifier_id=verifier.verifier_id,
                verifier_version=verifier.verifier_version,
                policy_digest=verification.policy_digest,
                packet_digest=verification.packet_digest,
                findings=verification.findings,
            )
        goal_id_by_artifact_id = {
            ref.artifact_id: goal_id
            for goal_id, (ref, _payload) in [
                *model_contracts.items(),
                *experiment_contracts.items(),
            ]
        }
        repair_goal_ids = sorted(
            {
                goal_id_by_artifact_id[artifact_id]
                for finding in verification.findings
                for artifact_id in finding.artifact_ids
                if artifact_id in goal_id_by_artifact_id
            }
        )
        persist_semantic_model_plan_repair_packet(
            self.services,
            graph=candidate_graph,
            repair_goal_ids=repair_goal_ids,
            message=" ".join(finding.message for finding in verification.findings),
        )
        return self.services.research_acceptance_ledger.reject(
            attempt.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id=verifier.verifier_id,
            verifier_version=verifier.verifier_version,
            policy_digest=verification.policy_digest,
            packet_digest=verification.packet_digest,
            findings=verification.findings,
            required_changes=verification.required_changes,
            rejection_fingerprint=verification.rejection_fingerprint,
        )

    def _verify_goal_solution(
        self,
        attempt: ResearchPhaseAttempt,
    ) -> AcceptanceVerdict:
        current_by_id = {
            artifact.artifact_id: artifact
            for artifact in self.services.artifact_graph.list_current(
                self.services.run_id
            )
        }
        artifacts = [
            current_by_id[item.artifact_id]
            for item in attempt.output_artifacts
            if item.artifact_id in current_by_id
        ]
        kinds = {artifact.kind for artifact in artifacts}
        required_kinds = set(_GOAL_SOLUTION_POLICY["required_artifacts"])
        findings: list[AcceptanceFinding] = []
        missing_kinds = sorted(required_kinds - kinds)
        if missing_kinds:
            findings.append(
                AcceptanceFinding(
                    code="goal_solution_artifacts_missing",
                    message=(
                        "Goal solution is missing governed artifact kinds: "
                        + ", ".join(missing_kinds)
                    ),
                    artifact_ids=[],
                )
            )
        wrong_scope = sorted(
            artifact.artifact_id
            for artifact in artifacts
            if artifact.metadata.get("goal_id") not in {None, "", attempt.scope_id}
        )
        if wrong_scope:
            findings.append(
                AcceptanceFinding(
                    code="goal_solution_scope_mismatch",
                    message="Goal solution outputs include artifacts from another goal.",
                    artifact_ids=wrong_scope,
                )
            )
        claims = [artifact for artifact in artifacts if artifact.kind == "claim"]
        if claims and not all(
            artifact.metadata.get("verified") is True for artifact in claims
        ):
            findings.append(
                AcceptanceFinding(
                    code="goal_solution_claim_unverified",
                    message="Goal solution claims are not bound to supported evidence.",
                    artifact_ids=[artifact.artifact_id for artifact in claims],
                )
            )
        bundles = [
            artifact for artifact in artifacts if artifact.kind == "solution_bundle"
        ]
        if bundles and not all(
            artifact.metadata.get("status") == "complete" for artifact in bundles
        ):
            findings.append(
                AcceptanceFinding(
                    code="goal_solution_bundle_incomplete",
                    message="Goal solution bundle is not marked complete.",
                    artifact_ids=[artifact.artifact_id for artifact in bundles],
                )
            )
        packet_digest = hashlib.sha256(
            _canonical_json(
                {
                    "policy_digest": _GOAL_SOLUTION_POLICY_DIGEST,
                    "scope_id": attempt.scope_id,
                    "output_artifacts": [
                        item.to_json_dict() for item in attempt.output_artifacts
                    ],
                }
            ).encode("utf-8")
        ).hexdigest()
        if not findings:
            return self.services.research_acceptance_ledger.accept(
                attempt.attempt_id,
                source=AcceptanceSource.DETERMINISTIC,
                verifier_id="deterministic:goal_solution_acceptance",
                verifier_version="goal_solution.v1",
                policy_digest=_GOAL_SOLUTION_POLICY_DIGEST,
                packet_digest=packet_digest,
                findings=[],
            )
        required_changes = [item.message for item in findings]
        rejection_fingerprint = hashlib.sha256(
            _canonical_json(
                {
                    "finding_codes": [item.code for item in findings],
                    "required_changes": required_changes,
                }
            ).encode("utf-8")
        ).hexdigest()
        return self.services.research_acceptance_ledger.reject(
            attempt.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id="deterministic:goal_solution_acceptance",
            verifier_version="goal_solution.v1",
            policy_digest=_GOAL_SOLUTION_POLICY_DIGEST,
            packet_digest=packet_digest,
            findings=findings,
            required_changes=required_changes,
            rejection_fingerprint=rejection_fingerprint,
        )

    def _record_goal_solution_rejection(
        self,
        request: Any,
        attempt: ResearchPhaseAttempt,
        parsed: Any,
        failure_message: str,
        completed_by_event_id: str,
    ) -> ToolMessage:
        payload = parsed if isinstance(parsed, dict) else {}
        rejection_class = (
            "scientific_strategy"
            if payload.get("rejection_class") == "scientific_strategy"
            else "artifact_repair"
        )
        required_changes = _normalized_required_changes(
            payload.get("required_fixes")
        )
        if not required_changes:
            required_changes = [failure_message]
        report_relative = (
            Path("reports")
            / "research_acceptance"
            / f"{attempt.attempt_id}.json"
        )
        report_path = self.services.run_dir / report_relative
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "run_id": self.services.run_id,
            "attempt_id": attempt.attempt_id,
            "phase": attempt.phase.value,
            "scope_id": attempt.scope_id,
            "execution_status": payload.get("execution_status", "failed"),
            "rejection_class": rejection_class,
            "message": failure_message,
            "required_fixes": required_changes,
            "quality_report": _bounded_value(payload.get("quality_report", {})),
        }
        temporary = report_path.with_name(
            f".{report_path.name}.{uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(
                report_payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(report_path)
        artifact = self.services.artifact_graph.register_file(
            self.services.run_id,
            report_relative,
            "research_rejection_report",
            completed_by_event_id,
            {
                "goal_id": attempt.scope_id,
                "attempt_id": attempt.attempt_id,
            },
        )
        report_ref = _acceptance_artifact_ref(artifact)
        done = self.services.research_acceptance_ledger.mark_done(
            attempt.attempt_id,
            output_artifacts=[report_ref],
            completed_by_event_id=completed_by_event_id,
        )
        finding = AcceptanceFinding(
            code=(
                "goal_solution_scientific_strategy_failed"
                if rejection_class == "scientific_strategy"
                else "goal_solution_artifact_repair_failed"
            ),
            message=failure_message,
            artifact_ids=[artifact.artifact_id],
        )
        packet_digest = hashlib.sha256(
            _canonical_json(report_ref.to_json_dict()).encode("utf-8")
        ).hexdigest()
        fingerprint_seed = {
            "finding_code": finding.code,
            "required_changes": required_changes,
        }
        if rejection_class == "artifact_repair":
            fingerprint_seed["attempt_id"] = attempt.attempt_id
        rejection_fingerprint = hashlib.sha256(
            _canonical_json(fingerprint_seed).encode("utf-8")
        ).hexdigest()
        verdict = self.services.research_acceptance_ledger.reject(
            done.attempt_id,
            source=AcceptanceSource.DETERMINISTIC,
            verifier_id="deterministic:goal_solution_quality",
            verifier_version="goal_solution.v1",
            policy_digest=_GOAL_SOLUTION_POLICY_DIGEST,
            packet_digest=packet_digest,
            findings=[finding],
            required_changes=required_changes,
            rejection_fingerprint=rejection_fingerprint,
        )
        return self._result_with_research_verdict(request, parsed, verdict)

    @staticmethod
    def _research_admission_rejection(
        request: Any,
        exc: ResearchAcceptanceConflict,
    ) -> ToolMessage:
        message = str(exc)
        code = (
            "partial_termination_required"
            if "partial termination" in message
            else "structural_pivot_required"
        )
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": False,
                    "success": False,
                    "code": code,
                    "message": message,
                    "repairable": code == "structural_pivot_required",
                }
            ),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    @staticmethod
    def _problem_decomposition_error(
        request: Any,
        exc: GoalGraphValidationError,
    ) -> ToolMessage:
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": False,
                    "success": False,
                    "code": "invalid_problem_decomposition",
                    "message": str(exc),
                    "repairable": True,
                    "required_action": (
                        "Repair the numbered decomposition and call "
                        "analyze_problem again."
                    ),
                }
            ),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    @staticmethod
    def _result_with_registered_artifacts(
        request: Any,
        result: Any,
        parsed: Any,
        registered_artifacts: dict[Path, ArtifactVersion],
    ) -> ToolMessage:
        original_content = getattr(result, "content", result)
        payload = {
            "ok": True,
            "original_result": (
                parsed if parsed is not None else _bounded_value(original_content)
            ),
            "registered_artifacts": [
                {
                    "artifact_id": artifact.artifact_id,
                    "digest": artifact.digest,
                    "kind": artifact.kind,
                    "logical_path": path.as_posix(),
                    "version": artifact.version,
                }
                for path, artifact in sorted(
                    registered_artifacts.items(),
                    key=lambda item: item[0].as_posix(),
                )
            ],
        }
        return ToolMessage(
            content=_canonical_json(payload),
            tool_call_id=_tool_call_id(request),
            status="success",
        )

    @staticmethod
    def _result_with_research_verdict(
        request: Any,
        parsed: Any,
        verdict: AcceptanceVerdict,
    ) -> ToolMessage:
        acceptance = {
            "accepted": verdict.disposition is AcceptanceDisposition.ACCEPTED,
            "attempt_id": verdict.attempt_id,
            "disposition": verdict.disposition.value,
            "done": True,
            "finding_codes": [item.code for item in verdict.findings],
            "phase": verdict.phase.value,
            "pivot_directive": verdict.pivot_directive.value,
            "required_changes": list(verdict.required_changes),
            "scope_id": verdict.scope_id,
            "verdict_id": verdict.verdict_id,
        }
        if verdict.disposition is AcceptanceDisposition.ACCEPTED:
            payload = dict(parsed) if isinstance(parsed, dict) else {"result": parsed}
            payload["research_acceptance"] = acceptance
            status = "success"
        else:
            payload = {
                "ok": False,
                "success": False,
                "code": "research_acceptance_rejected",
                "message": "Research output was completed but not accepted.",
                "original_result": parsed,
                "research_acceptance": acceptance,
            }
            status = "error"
        return ToolMessage(
            content=_canonical_json(payload),
            tool_call_id=_tool_call_id(request),
            status=status,
        )

    def _current_artifact_snapshot(self) -> dict[Path, ArtifactVersion]:
        return {
            artifact.logical_path: artifact
            for artifact in self.services.artifact_graph.list_current(
                self.services.run_id,
                include_stale=True,
            )
        }

    def _lease_rejection(
        self,
        request: Any,
        tool_name: str,
    ) -> ToolMessage | None:
        task_id = current_task_id()
        if not task_id:
            return None
        try:
            self.task_leases.require_active(task_id)
        except TaskLeaseRevokedError:
            self._append_event(
                "subagent.late_result_discarded",
                {"task_id": task_id, "tool": tool_name, "phase": "admission"},
                request,
            )
            return self._task_lease_revoked_message(request, task_id)
        return None

    @staticmethod
    def _task_lease_revoked_message(request: Any, task_id: str) -> ToolMessage:
        return ToolMessage(
            content=_canonical_json(
                {
                    "ok": False,
                    "code": "task_lease_revoked",
                    "repairable": False,
                    "task_id": task_id,
                    "required_action": (
                        "Discard this late result and prepare a new task envelope."
                    ),
                }
            ),
            tool_call_id=_tool_call_id(request),
            status="error",
        )

    def _record_failure(
        self,
        request: Any,
        tool_name: str,
        started_event_id: str,
        phase: str,
        exc: Exception,
        research_attempt: ResearchPhaseAttempt | None = None,
    ) -> None:
        failed = self._append_event(
            "tool.failed",
            {
                "tool": tool_name,
                "phase": phase,
                "message": _bounded_text(str(exc)),
            },
            request,
            causation_id=started_event_id,
        )
        self._mark_research_failed(
            research_attempt,
            str(exc),
            failed.event_id,
        )

    def _mark_research_failed(
        self,
        attempt: ResearchPhaseAttempt | None,
        message: str,
        completed_by_event_id: str,
    ) -> None:
        if attempt is None:
            return
        current = self.services.research_acceptance_ledger.get_attempt(
            attempt.attempt_id
        )
        if current is None or current.state is not AttemptState.RUNNING:
            return
        self.services.research_acceptance_ledger.mark_failed(
            current.attempt_id,
            failure_message=message,
            completed_by_event_id=completed_by_event_id,
        )

    def _discover_artifact_paths(
        self,
        value: Any,
    ) -> tuple[list[Path], list[tuple[str, str]]]:
        accepted: set[Path] = set()
        rejected: set[tuple[str, str]] = set()
        for raw in _walk_strings(value):
            outcome = self._classify_path(raw)
            if outcome is None:
                continue
            relative_path, reason = outcome
            if reason is None and relative_path is not None:
                accepted.add(relative_path)
            elif reason is not None:
                rejected.add((_path_fingerprint(raw), reason))
        return sorted(accepted, key=lambda path: path.as_posix()), sorted(rejected)

    def _discover_mutation_paths(
        self,
        request: Any,
    ) -> tuple[list[Path], list[tuple[str, str]]]:
        if request.tool_call.get("name") not in FILESYSTEM_MUTATION_TOOL_NAMES:
            return [], []
        args = request.tool_call.get("args")
        raw = args.get("file_path") if isinstance(args, dict) else None
        if not isinstance(raw, str):
            return [], []
        translated = self._translate_workspace_path(raw)
        if translated is None:
            return [], [(_path_fingerprint(raw), "outside_run")]
        outcome = self._classify_path(translated)
        if outcome is None:
            return [], []
        relative_path, reason = outcome
        if reason is not None:
            return [], [(_path_fingerprint(raw), reason)]
        return ([relative_path] if relative_path is not None else []), []

    def _translate_workspace_path(self, raw: str) -> str | None:
        if raw == _WORKSPACE_PREFIX:
            relative_parts: list[str] = []
        elif raw.startswith(f"{_WORKSPACE_PREFIX}/"):
            relative_parts = raw[len(_WORKSPACE_PREFIX) + 1 :].split("/")
        else:
            return raw
        if ".." in relative_parts or _PROTECTED_WORKSPACE_PARTS.intersection(
            relative_parts
        ):
            return None
        return self.services.run_dir.joinpath(*relative_parts).as_posix()

    def _expand_solution_artifact_paths(
        self,
        artifact_paths: list[Path],
    ) -> list[Path]:
        expanded = set(artifact_paths)
        contracts = [
            path
            for path in artifact_paths
            if _is_solution_contract_path(path)
        ]
        for contract_path in contracts:
            payload = _read_json_object(self.services.run_dir / contract_path)
            candidates = [payload.get(field) for field in _SOLUTION_CONTRACT_FIELDS]
            analysis_path = contract_path.with_name("analysis.md")
            if (self.services.run_dir / analysis_path).is_file():
                candidates.append(analysis_path.as_posix())
            for raw in candidates:
                if not isinstance(raw, str):
                    continue
                outcome = self._classify_path(raw)
                if outcome is None:
                    continue
                relative_path, reason = outcome
                if reason is None and relative_path is not None:
                    expanded.add(relative_path)
        return sorted(expanded, key=lambda path: path.as_posix())

    def _classify_path(self, raw: str) -> tuple[Path | None, str | None] | None:
        if (
            not raw
            or len(raw) > 4096
            or "\x00" in raw
            or "\n" in raw
            or "\r" in raw
            or "://" in raw
            or raw.startswith("~")
        ):
            return None
        path = Path(raw)
        candidate = path if path.is_absolute() else self.services.run_dir / path
        try:
            exists = candidate.exists() or candidate.is_symlink()
        except OSError:
            return None
        if not exists:
            return None

        run_dir = self.services.run_dir
        try:
            lexical_relative = candidate.relative_to(run_dir)
        except ValueError:
            try:
                candidate.resolve(strict=True)
            except (OSError, RuntimeError):
                return None
            return None, "outside_run"

        cursor = run_dir
        for part in lexical_relative.parts:
            cursor /= part
            if cursor.is_symlink():
                return None, "symlink"
        if ".runtime" in lexical_relative.parts:
            return None, "private_runtime"
        try:
            resolved = candidate.resolve(strict=True)
            resolved_relative = resolved.relative_to(run_dir)
        except ValueError:
            return None, "outside_run"
        except (OSError, RuntimeError):
            return None
        if ".runtime" in resolved_relative.parts:
            return None, "private_runtime"
        if not resolved.is_file():
            return None
        return Path(*resolved_relative.parts), None

    def _append_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        request: Any,
        *,
        causation_id: str = "",
    ):
        return self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type=event_type,
                actor_id="native_tool_observation_middleware",
                payload=payload,
                correlation_id=_tool_call_id(request),
                causation_id=causation_id,
            )
        )


def _task_event_payload(envelope: TaskEnvelope) -> dict[str, Any]:
    return {
        "task_id": envelope.task_id,
        "subagent_type": envelope.subagent_type,
        "objective": _bounded_text(envelope.objective),
        "input_version_digest": envelope.input_version_digest,
        "read_scopes": list(envelope.read_scopes),
        "write_scopes": list(envelope.write_scopes),
        "budget_account": envelope.budget_account,
        "budget_amount": envelope.budget_amount,
        "goal_id": envelope.goal_id,
        "input_artifacts": [
            {
                "artifact_id": item.artifact_id,
                "logical_path": item.logical_path.as_posix(),
                "version": item.version,
                "digest": item.digest,
            }
            for item in envelope.input_artifacts
        ],
        "review_case_id": envelope.review_case_id,
        "revision_task_id": envelope.revision_task_id,
        "section_assignment_id": envelope.section_assignment_id,
        "rubric_digest": envelope.rubric_digest,
        "packet_digest": envelope.packet_digest,
        "expected_output_type": envelope.expected_output_type,
    }


def _parse_tool_result(result: Any) -> tuple[Any, dict[str, Any]]:
    content = getattr(result, "content", result)
    if isinstance(content, str):
        if len(content) > MAX_TOOL_RESULT_CHARS:
            return None, {
                "type": "oversized_text",
                "size": len(content),
                "parsed": False,
            }
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return None, {
                "type": "text",
                "size": len(content),
                "parsed": False,
            }
    elif isinstance(content, (dict, list)):
        parsed = content
    else:
        return None, {"type": type(content).__name__, "parsed": False}

    if isinstance(parsed, dict):
        summary: dict[str, Any] = {
            "type": "object",
            "keys": sorted(str(key) for key in parsed)[:50],
            "parsed": True,
        }
    elif isinstance(parsed, list):
        summary = {"type": "array", "items": len(parsed), "parsed": True}
    else:
        summary = {"type": type(parsed).__name__, "parsed": True}
    return parsed, summary


def _tool_result_failure(result: Any, parsed: Any) -> str | None:
    status = getattr(result, "status", None)
    failed = status == "error"
    if isinstance(parsed, dict):
        failed = failed or parsed.get("ok") is False or parsed.get("success") is False
        for field in ("execution_status", "status", "state"):
            value = parsed.get(field)
            if isinstance(value, str) and value.strip().lower() in {
                "cancelled",
                "error",
                "failed",
                "needs_recovery",
            }:
                failed = True
        if failed:
            for field in ("message", "summary", "stderr", "error"):
                value = parsed.get(field)
                if isinstance(value, str) and value.strip():
                    return _bounded_text(value)
    if failed:
        return "tool returned an unsuccessful result"
    return None


def _walk_strings(value: Any) -> Iterator[str]:
    stack = [value]
    visited = 0
    while stack and visited < MAX_RESULT_VALUES:
        current = stack.pop()
        visited += 1
        if isinstance(current, str):
            yield current
        elif isinstance(current, dict):
            stack.extend(reversed(list(current.values())))
        elif isinstance(current, (list, tuple)):
            stack.extend(reversed(current))


def _bounded_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 4:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _bounded_text(value)
    if isinstance(value, dict):
        return {
            str(key)[:100]: _bounded_value(item, depth=depth + 1)
            for key, item in list(value.items())[:30]
        }
    if isinstance(value, (list, tuple)):
        return [_bounded_value(item, depth=depth + 1) for item in value[:30]]
    return _bounded_text(repr(value))


def _bounded_text(value: Any) -> str:
    if not isinstance(value, str):
        value = "" if value is None else str(value)
    return value[:MAX_EVENT_TEXT_CHARS]


def _normalized_required_changes(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    normalized = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _tool_call_id(request: Any) -> str:
    value = request.tool_call.get("id")
    return value if isinstance(value, str) and value.strip() else "unknown_tool_call"


def _artifact_kind(relative_path: Path) -> str:
    return {
        ".csv": "result",
        ".json": "json",
        ".md": "markdown",
        ".py": "python",
        ".tex": "latex",
        ".pdf": "pdf",
        ".zip": "package",
    }.get(relative_path.suffix.lower(), relative_path.suffix.lstrip(".") or "file")


def _acceptance_artifact_ref(artifact: ArtifactVersion) -> AcceptanceArtifactRef:
    return AcceptanceArtifactRef(
        artifact_id=artifact.artifact_id,
        logical_path=artifact.logical_path,
        version=artifact.version,
        digest=artifact.digest,
    )


def _native_artifact_projection(
    run_dir: Path,
    relative_path: Path,
    observed_tool: str,
) -> tuple[str, dict[str, Any]]:
    metadata: dict[str, Any] = {"observed_tool": observed_tool}
    parts = relative_path.parts
    if relative_path == Path("contracts/problem_contract.json"):
        payload = _read_json_object(run_dir / relative_path)
        metadata["locator_specs"] = _json_locator_specs(
            payload,
            "/project_type",
            "problem_identity",
        )
        return "problem_contract", metadata
    if len(parts) == 3 and parts[:2] == ("contracts", "models"):
        payload = _read_json_object(run_dir / relative_path)
        goal_id = _goal_id(payload, relative_path.stem)
        metadata.update(
            {
                "goal_id": goal_id,
                "subproblem_id": goal_id,
                "locator_specs": _json_locator_specs(
                    payload,
                    "/subproblem_id",
                    "model_formulation",
                ),
            }
        )
        return "model_contract", metadata
    if len(parts) == 3 and parts[:2] == ("contracts", "experiments"):
        payload = _read_json_object(run_dir / relative_path)
        goal_id = _goal_id(payload, relative_path.stem)
        metadata.update(
            {
                "goal_id": goal_id,
                "subproblem_id": goal_id,
                "experiment_conclusion_links": payload.get(
                    "experiment_to_conclusion_links",
                    [],
                ),
                "locator_specs": _json_locator_specs(
                    payload,
                    "/subproblem_id",
                    "experiment_reproducibility",
                ),
            }
        )
        return "experiment_contract", metadata
    if len(parts) >= 3 and parts[0] == "subproblems":
        goal_id = parts[1]
        metadata.update({"goal_id": goal_id, "subproblem_id": goal_id})
        filename = relative_path.name
        if filename == "solution_contract.json":
            payload = _read_json_object(run_dir / relative_path)
            claims = _claim_payload(
                run_dir / Path(str(payload.get("claim_delta_path", "")))
            )
            claim_ids = _supported_claim_ids(claims)
            metadata.update(
                {
                    "claim_ids": claim_ids,
                    "experiment_conclusion_links": {
                        claim_id: "supports" for claim_id in claim_ids
                    },
                    "status": payload.get("status", ""),
                    "locator_specs": _json_locator_specs(
                        payload,
                        "/subproblem_id",
                        "solution_identity",
                    ),
                }
            )
            return "solution_bundle", metadata
        if filename == "result.csv":
            metadata.update(
                _csv_evidence_metadata(
                    run_dir / relative_path,
                    goal_id,
                    require_rows=True,
                )
            )
            return "frozen_result", metadata
        if filename == "claim_delta.json":
            claims = _claim_payload(run_dir / relative_path)
            claim_ids = [
                str(item["claim_id"])
                for item in claims
                if isinstance(item.get("claim_id"), str) and item["claim_id"]
            ]
            metadata.update(
                {
                    "claim_ids": claim_ids,
                    "verified": bool(claim_ids)
                    and set(claim_ids) == set(_supported_claim_ids(claims)),
                    "locator_specs": (
                        [_json_pointer_locator("/0/claim_id", "claim_identity")]
                        if claim_ids
                        else []
                    ),
                }
            )
            return "claim", metadata
        if filename == "symbol_delta.json":
            metadata["symbols"] = _native_symbol_payload(
                _read_json_list(run_dir / relative_path),
                goal_id,
            )
            return "symbol_delta", metadata
        return {
            "analysis.md": "analysis",
            "model_derivation.md": "derivation",
            "algorithm.md": "algorithm",
            "solver.py": "implementation",
            "result_interpretation.md": "result_interpretation",
        }.get(filename, _artifact_kind(relative_path)), metadata
    if parts and parts[0] == "results" and relative_path.suffix.lower() == ".csv":
        metadata.update(
            _csv_evidence_metadata(
                run_dir / relative_path,
                "",
                require_rows=True,
            )
        )
        return "result", metadata
    return _artifact_kind(relative_path), metadata


def _native_dependency_paths(
    artifacts: dict[Path, ArtifactVersion],
) -> tuple[tuple[Path, Path], ...]:
    by_goal: dict[str, dict[str, list[Path]]] = {}
    problem_paths = [
        path for path, artifact in artifacts.items() if artifact.kind == "problem_contract"
    ]
    for path, artifact in artifacts.items():
        goal_id = artifact.metadata.get("goal_id")
        if not isinstance(goal_id, str) or not goal_id:
            continue
        by_goal.setdefault(goal_id, {}).setdefault(artifact.kind, []).append(path)
    dependencies: set[tuple[Path, Path]] = set()
    for kinds in by_goal.values():
        models = kinds.get("model_contract", []) + kinds.get("model", [])
        experiments = kinds.get("experiment_contract", []) + kinds.get(
            "experiment", []
        )
        results = kinds.get("frozen_result", [])
        claims = kinds.get("claim", [])
        symbols = kinds.get("symbol_delta", [])
        bundles = kinds.get("solution_bundle", [])
        dependencies.update((parent, child) for parent in problem_paths for child in models)
        dependencies.update((parent, child) for parent in models for child in experiments)
        dependencies.update((parent, child) for parent in experiments for child in results)
        dependencies.update((parent, child) for parent in results for child in claims)
        dependencies.update(
            (parent, child)
            for parent in [*models, *experiments, *results, *claims, *symbols]
            for child in bundles
        )
    return tuple(
        sorted(
            (pair for pair in dependencies if pair[0] != pair[1]),
            key=lambda pair: (pair[0].as_posix(), pair[1].as_posix()),
        )
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"governed JSON artifact must contain an object: {path.name}")
    return payload


def _read_json_list(path: Path) -> list[Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"governed JSON artifact must contain a list: {path.name}")
    return payload


def _claim_payload(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [item for item in _read_json_list(path) if isinstance(item, dict)]


def _supported_claim_ids(claims: list[dict[str, Any]]) -> list[str]:
    return [
        str(item["claim_id"])
        for item in claims
        if item.get("status") in {"supported", "limited"}
        and isinstance(item.get("claim_id"), str)
        and item["claim_id"]
        and isinstance(item.get("evidence"), list)
        and bool(item["evidence"])
    ]


def _goal_id(payload: dict[str, Any], fallback: str) -> str:
    value = payload.get("subproblem_id")
    return value.strip() if isinstance(value, str) and value.strip() else fallback


def _json_locator_specs(
    payload: dict[str, Any],
    pointer: str,
    evidence_role: str,
) -> list[dict[str, Any]]:
    key = pointer.removeprefix("/")
    return [_json_pointer_locator(pointer, evidence_role)] if key in payload else []


def _json_pointer_locator(pointer: str, evidence_role: str) -> dict[str, Any]:
    return {
        "locator_kind": "json_pointer",
        "selector": {"pointer": pointer},
        "unit": "",
        "display_precision": None,
        "evidence_role": evidence_role,
    }


def _csv_evidence_metadata(
    path: Path,
    goal_id: str,
    *,
    require_rows: bool = False,
) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    metadata: dict[str, Any] = {
        "result_set_id": f"result_set_{_safe_id(goal_id or path.stem)}",
        "table_id": f"table_{_safe_id(goal_id or path.stem)}",
        "locator_specs": [],
    }
    if require_rows and not rows:
        raise ValueError("result CSV must contain at least one data row")
    if not rows or not fieldnames:
        return metadata
    row = rows[0]
    column = next(
        (
            name
            for name in ("objective_value", "estimate", "decision", "value")
            if name in fieldnames
        ),
        fieldnames[0],
    )
    unique_key_columns = [
        name
        for name in fieldnames
        if name != column
        and all(str(item.get(name, "")) for item in rows)
        and len({str(item.get(name, "")) for item in rows}) == len(rows)
    ]
    row_key_column = next(
        (
            name
            for name in ("id", "case", "subproblem_id")
            if name in unique_key_columns
        ),
        unique_key_columns[0] if unique_key_columns else "",
    )
    if not row_key_column:
        return metadata
    value = str(row.get(column, ""))
    numeric = _finite_decimal(value)
    metadata["column_types"] = {column: "decimal" if numeric else "text"}
    metadata["comparison_rules"] = {
        column: "display_rounding" if numeric else "exact"
    }
    metadata["locator_specs"] = [
        {
            "locator_kind": "csv_cell",
            "selector": {
                "row_key_column": row_key_column,
                "row_key": str(row.get(row_key_column, "")),
                "column": column,
            },
            "unit": "",
            "display_precision": 6 if numeric else None,
            "evidence_role": "material_result",
        }
    ]
    return metadata


def _finite_decimal(value: str) -> bool:
    try:
        return Decimal(value).is_finite()
    except InvalidOperation:
        return False


def _native_symbol_payload(
    values: list[Any],
    goal_id: str,
) -> list[dict[str, Any]]:
    symbols: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        symbol = item.get("symbol")
        meaning = item.get("meaning")
        if not isinstance(symbol, str) or not symbol.strip():
            continue
        if not isinstance(meaning, str) or not meaning.strip():
            continue
        token = hashlib.sha256(
            f"{goal_id}\0{symbol}\0{meaning}".encode("utf-8")
        ).hexdigest()[:12]
        symbol_id = f"symbol_{_safe_id(goal_id)}_{token}"
        symbols.append(
            {
                "symbol_id": symbol_id,
                "symbol": symbol.strip(),
                "meaning": meaning.strip(),
                "unit": str(item.get("unit", "")),
                "source_subproblem_id": goal_id,
                "definition_locator_id": f"loc_{symbol_id}_definition",
                "first_use_locator_id": f"loc_{symbol_id}_first_use",
            }
        )
    return symbols


def _ancestor_goal_ids(graph: GoalGraph, goal_id: str) -> list[str]:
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


def _safe_id(value: str) -> str:
    normalized = _SAFE_ID_TOKEN.sub("_", value.strip()).strip("_")
    return normalized or "artifact"


def _is_solution_contract_path(path: Path) -> bool:
    return (
        len(path.parts) == 3
        and path.parts[0] == "subproblems"
        and path.name == "solution_contract.json"
    )


def _path_fingerprint(raw: str) -> str:
    import hashlib

    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
