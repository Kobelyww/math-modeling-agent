from __future__ import annotations

import asyncio
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError

from agent_app.deepagent.native_contracts import (
    TaskArtifactRef,
    TaskEnvelope,
    TaskEnvelopeCodec,
)
from agent_app.deepagent.native_middleware import (
    MAX_TASK_DESCRIPTION_CHARS,
    NativeModelDeadlineMiddleware,
    NativeRequiredToolMiddleware,
    NativeToolObservationMiddleware,
    NativeWorkspacePathMiddleware,
    TaskEnvelopeMiddleware,
    _csv_evidence_metadata,
)
from agent_app.deepagent.native_task_leases import (
    TaskLeaseService,
    bound_task_context,
)
from agent_app.runtime import GoalEnvelope, RuntimeStatus, bootstrap_runtime
from agent_app.runtime.artifact_graph import ArtifactVersionConflict
from agent_app.runtime.contracts import ArtifactState, NewRunEvent
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceDisposition,
    AcceptanceSource,
    AttemptState,
    ResearchPhase,
)


DIGEST = hashlib.sha256(b"problem").hexdigest()


def test_required_tool_middleware_forces_sync_tool_choice(tmp_path):
    services = _services(tmp_path)
    middleware = NativeRequiredToolMiddleware(
        "draft_model_goal",
        services=services,
    )
    request = SimpleNamespace(
        override=lambda **changes: SimpleNamespace(**changes),
    )

    result = middleware.wrap_model_call(request, lambda bound: bound.tool_choice)

    assert result == "required"
    event = _events(services, "model.required_tool_bound")[-1]
    assert event.payload["tool"] == "draft_model_goal"


@pytest.mark.asyncio
async def test_required_tool_middleware_forces_async_tool_choice():
    middleware = NativeRequiredToolMiddleware("draft_model_goal")
    request = SimpleNamespace(
        override=lambda **changes: SimpleNamespace(**changes),
    )

    async def handler(bound):
        return bound.tool_choice

    result = await middleware.awrap_model_call(request, handler)

    assert result == "required"


def test_required_tool_middleware_retries_plain_ai_response_once():
    middleware = NativeRequiredToolMiddleware("draft_model_goal")
    request = SimpleNamespace(
        messages=[HumanMessage(content="draft q2")],
        override=lambda **changes: SimpleNamespace(**changes),
    )
    requests = []

    def handler(bound):
        requests.append(bound)
        if len(requests) == 1:
            return SimpleNamespace(result=[AIMessage(content="I will prepare it.")])
        return SimpleNamespace(
            result=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "draft_model_goal",
                            "args": {"goal_id": "q2", "goal_plan": {}},
                            "id": "call_q2",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    result = middleware.wrap_model_call(request, handler)

    assert len(requests) == 2
    assert requests[1].tool_choice == "required"
    assert "Call the only available tool" in requests[1].messages[-1].content
    assert result.result[-1].tool_calls[0]["name"] == "draft_model_goal"


def test_required_tool_middleware_retries_invalid_tool_call_once():
    middleware = NativeRequiredToolMiddleware("draft_model_goal")
    request = SimpleNamespace(
        messages=[HumanMessage(content="draft q2")],
        override=lambda **changes: SimpleNamespace(**changes),
    )
    requests = []

    def handler(bound):
        requests.append(bound)
        if len(requests) == 1:
            return SimpleNamespace(
                result=[
                    AIMessage(
                        content="",
                        invalid_tool_calls=[
                            {
                                "name": "draft_model_goal",
                                "args": "{invalid",
                                "id": "invalid_q2",
                                "error": "invalid JSON",
                                "type": "invalid_tool_call",
                            }
                        ],
                    )
                ]
            )
        return SimpleNamespace(
            result=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "draft_model_goal",
                            "args": {"goal_id": "q2", "goal_plan": {}},
                            "id": "valid_q2",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    result = middleware.wrap_model_call(request, handler)

    assert len(requests) == 2
    assert len(requests[1].messages) == 2
    assert result.result[-1].tool_calls[0]["id"] == "valid_q2"


def test_required_tool_middleware_short_circuits_after_goal_draft(tmp_path):
    services = _services(tmp_path)
    middleware = NativeRequiredToolMiddleware(
        "draft_model_goal",
        services=services,
    )
    task_id = "task_q2_draft"
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_q2_draft_created",
            run_id=services.run_id,
            event_type="model_plan.goal_draft_created",
            actor_id="test",
            payload={"task_id": task_id, "goal_id": "q2"},
        )
    )
    calls = []
    request = SimpleNamespace()

    with bound_task_context(task_id):
        result = middleware.wrap_model_call(
            request,
            lambda forwarded: calls.append(forwarded),
        )

    assert calls == []
    assert result.result[-1].content == "Required tool output persisted and validated."
    event = _events(services, "model.required_tool_short_circuited")[-1]
    assert event.payload["task_id"] == task_id


def test_required_tool_middleware_short_circuits_after_phase_acceptance(tmp_path):
    services = _services(tmp_path)
    middleware = NativeRequiredToolMiddleware(
        "plan_model",
        services=services,
        success_phase=ResearchPhase.MODEL_PLANNING,
    )
    _observe_problem_analysis(services, NativeToolObservationMiddleware(services))
    _observe_model_plan(
        services,
        NativeToolObservationMiddleware(services),
        call_id="accepted_for_short_circuit",
    )
    calls = []

    with bound_task_context("task_model_strategist"):
        result = middleware.wrap_model_call(
            SimpleNamespace(),
            lambda forwarded: calls.append(forwarded),
        )

    assert calls == []
    assert result.result[-1].content == "Required tool output persisted and validated."
    event = _events(services, "model.required_tool_short_circuited")[-1]
    assert event.payload["success_phase"] == "model_planning"


def test_model_deadline_middleware_enforces_sync_wall_clock_timeout(tmp_path):
    services = _services(tmp_path)
    middleware = NativeModelDeadlineMiddleware(services, timeout_seconds=0.02)
    started = time.monotonic()

    with pytest.raises(TimeoutError, match="exceeded 0.02 seconds"):
        middleware.wrap_model_call(
            SimpleNamespace(),
            lambda _request: time.sleep(0.2),
        )

    assert time.monotonic() - started < 0.15
    event = _events(services, "model.request_timed_out")[-1]
    assert event.payload["timeout_seconds"] == 0.02


def test_accepted_model_plan_is_idempotent_and_cannot_be_overwritten(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, middleware)
    _observe_model_plan(services, middleware, call_id="accepted_plan")
    accepted = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert accepted is not None
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_active_strategist",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": "task_active_strategist",
                "subagent_type": "model_strategist",
            },
        )
    )
    attempt_before = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    calls = []

    result = middleware.wrap_tool_call(
        _request("plan_model", {"run_id": services.run_id}, call_id="repeat_plan"),
        lambda request: calls.append(request),
    )

    payload = json.loads(result.content)
    assert payload["ok"] is True
    assert payload["code"] == "research_already_accepted"
    assert payload["verdict_id"] == accepted.verdict_id
    assert calls == []
    assert services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    ) == attempt_before
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    ) == accepted


def test_accepted_problem_analysis_is_idempotent_within_active_subagent(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, middleware)
    accepted = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    assert accepted is not None
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_active_problem_analyst",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": "task_active_problem_analyst",
                "subagent_type": "problem_analyst",
            },
        )
    )
    attempt_before = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    calls = []

    result = middleware.wrap_tool_call(
        _request(
            "analyze_problem",
            {"run_id": services.run_id},
            call_id="repeat_problem_analysis",
        ),
        lambda request: calls.append(request),
    )

    payload = json.loads(result.content)
    assert payload["ok"] is True
    assert payload["code"] == "research_already_accepted"
    assert payload["verdict_id"] == accepted.verdict_id
    assert calls == []
    assert services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) == attempt_before
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) == accepted


@pytest.mark.asyncio
async def test_model_deadline_middleware_enforces_async_wall_clock_timeout(tmp_path):
    services = _services(tmp_path)
    middleware = NativeModelDeadlineMiddleware(services, timeout_seconds=0.02)

    async def blocked(_request):
        await asyncio.sleep(0.2)

    with pytest.raises(TimeoutError, match="exceeded 0.02 seconds"):
        await middleware.awrap_model_call(SimpleNamespace(), blocked)

    event = _events(services, "model.request_timed_out")[-1]
    assert event.payload["timeout_seconds"] == 0.02


@pytest.mark.asyncio
async def test_async_model_deadline_survives_blocking_provider_handler(tmp_path):
    services = _services(tmp_path)
    middleware = NativeModelDeadlineMiddleware(services, timeout_seconds=0.02)
    started = time.monotonic()

    async def synchronously_blocked(_request):
        time.sleep(0.2)

    with pytest.raises(TimeoutError, match="exceeded 0.02 seconds"):
        await middleware.awrap_model_call(
            SimpleNamespace(),
            synchronously_blocked,
        )

    assert time.monotonic() - started < 0.15
    event = _events(services, "model.request_timed_out")[-1]
    assert event.payload["timeout_seconds"] == 0.02


def _services(tmp_path, run_id: str = "run_native_middleware"):
    run_dir = tmp_path / run_id
    goal = GoalEnvelope(
        run_id=run_id,
        objective="solve the competition problem",
        constraints=["use verified artifacts"],
        acceptance_criteria=["submission package passes"],
    )
    return bootstrap_runtime(run_id, run_dir, goal)


class _Request(SimpleNamespace):
    def override(self, **overrides):
        values = dict(self.__dict__)
        values.update(overrides)
        return _Request(**values)


def _request(
    name: str,
    args: dict,
    *,
    call_id: str = "call_1",
):
    return _Request(
        tool_call={
            "name": name,
            "args": args,
            "id": call_id,
            "type": "tool_call",
        }
    )


def test_workspace_path_middleware_maps_nested_domain_arguments_to_run_dir(tmp_path):
    services = _services(tmp_path)
    middleware = NativeWorkspacePathMiddleware(services)
    request = _request(
        "audit_data",
        {
            "run_id": services.run_id,
            "file_paths": ["/workspace/inputs/data/observations.csv"],
            "metadata": {"contract": "/workspace/contracts/problem_contract.json"},
        },
    )
    seen = []

    middleware.wrap_tool_call(
        request,
        lambda forwarded: seen.append(forwarded) or ToolMessage(
            content="ok",
            tool_call_id="call_1",
        ),
    )

    expected_root = services.run_dir.as_posix()
    assert request.tool_call["args"]["file_paths"] == [
        "/workspace/inputs/data/observations.csv"
    ]
    assert seen[0].tool_call["args"] == {
        "run_id": services.run_id,
        "file_paths": [f"{expected_root}/inputs/data/observations.csv"],
        "metadata": {
            "contract": f"{expected_root}/contracts/problem_contract.json"
        },
    }


def test_workspace_path_middleware_binds_domain_tool_run_id(tmp_path):
    services = _services(tmp_path)
    middleware = NativeWorkspacePathMiddleware(services)
    request = _request(
        "audit_data",
        {
            "run_id": "task_data_auditor_wrong_identity",
            "file_paths": ["/workspace/inputs/data/observations.csv"],
        },
    )
    seen = []

    middleware.wrap_tool_call(
        request,
        lambda forwarded: seen.append(forwarded) or ToolMessage(
            content="ok",
            tool_call_id="call_1",
        ),
    )

    assert seen[0].tool_call["args"]["run_id"] == services.run_id


def test_workspace_path_middleware_rejects_private_runtime_paths(tmp_path):
    services = _services(tmp_path)
    middleware = NativeWorkspacePathMiddleware(services)

    with pytest.raises(ValueError, match="protected"):
        middleware.wrap_tool_call(
            _request(
                "audit_data",
                {
                    "run_id": services.run_id,
                    "file_paths": ["/workspace/.runtime/runtime.sqlite3"],
                },
            ),
            lambda request: request,
        )


def _envelope(**overrides) -> TaskEnvelope:
    values = {
        "task_id": "task_q1_model",
        "parent_run_id": "run_native_middleware",
        "subagent_type": "model_strategist",
        "objective": "derive candidate models for q1",
        "input_artifacts": [
            TaskArtifactRef(
                artifact_id="artifact_problem",
                logical_path=Path("contracts/problem.json"),
                version=1,
                digest=DIGEST,
            )
        ],
        "input_version_digest": DIGEST,
        "expected_output_schema": "SubagentResult",
        "acceptance_checks": ["derivation is dimensionally consistent"],
        "allowed_tools": ["plan_model"],
        "read_scopes": ["/workspace/contracts/**"],
        "write_scopes": ["/workspace/candidates/q1/**"],
        "budget_account": "tokens",
        "budget_amount": 4000,
        "deadline_at": "2026-07-21T22:00:00+08:00",
    }
    values.update(overrides)
    return TaskEnvelope(**values)


def _events(services, *event_types: str):
    expected = set(event_types)
    return [
        event
        for event in services.event_ledger.list_after(services.run_id)
        if event.event_type in expected
    ]


def test_model_goal_task_rejects_stale_or_invalid_existing_draft(
    tmp_path,
    monkeypatch,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    graph = SimpleNamespace(digest=DIGEST)
    monkeypatch.setattr(services.goal_graph_store, "current", lambda run_id: graph)
    monkeypatch.setattr(
        services.artifact_graph,
        "current",
        lambda run_id, logical_path: SimpleNamespace(
            metadata={"goal_graph_digest": DIGEST}
        ),
    )
    monkeypatch.setattr(
        "agent_app.deepagent.native_middleware.current_model_goal_draft_matches",
        lambda services, graph, goal_id: False,
        raising=False,
    )
    envelope = _envelope(
        task_id="task_q3_model_goal",
        subagent_type="model_goal_strategist",
        goal_id="q3",
        allowed_tools=["draft_model_goal"],
    )

    with pytest.raises(ValueError, match="without calling draft_model_goal for q3"):
        middleware.wrap_tool_call(
            _request(
                "task",
                {
                    "description": TaskEnvelopeCodec.dumps(envelope),
                    "subagent_type": "model_goal_strategist",
                },
            ),
            lambda _request: ToolMessage(content="done", tool_call_id="call_1"),
        )


def _observe_problem_analysis(
    services,
    middleware: NativeToolObservationMiddleware,
    *,
    call_id: str = "call_analyze_problem",
):
    contract_path = services.run_dir / "contracts" / "problem_contract.json"

    def handler(_request):
        contract_path.parent.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(
            json.dumps(
                {
                    "subproblems": [
                        {
                            "id": "q1",
                            "question_text": "Estimate demand from observations.",
                            "dependencies": [],
                            "expected_outputs": ["results/q1_result.csv"],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return ToolMessage(
            content=json.dumps({"problem_contract_path": str(contract_path)}),
            tool_call_id=call_id,
        )

    return middleware.wrap_tool_call(
        _request(
            "analyze_problem",
            {"run_id": services.run_id},
            call_id=call_id,
        ),
        handler,
    )


def _write_model_plan_contracts(services, *, valid: bool):
    model_path = services.run_dir / "contracts" / "models" / "q1.json"
    experiment_path = (
        services.run_dir / "contracts" / "experiments" / "q1.json"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    if valid:
        model = {
            "subproblem_id": "q1",
            "variables": {"y_t": "demand at time t"},
            "parameters": {
                "alpha": "estimated smoothing coefficient selected by validation"
            },
            "assumptions": ["observations use a consistent unit"],
            "objective_functions": ["minimize rolling validation MAE"],
            "constraints": ["0 < alpha <= 1"],
            "algorithm": "rolling-origin exponential smoothing with alpha selected by MAE",
            "formulas": ["y_hat[t+1] = alpha*y[t] + (1-alpha)*y_hat[t]"],
            "limitations": ["structural breaks require refitting"],
            "result_files": ["results/q1_result.csv"],
            "experiment_to_claim_links": [
                "q1_holdout_mae supports the bounded demand forecast claim"
            ],
        }
        experiment = {
            "subproblem_id": "q1",
            "entrypoint": "subproblems/q1/solver.py",
            "input_files": ["inputs/data/observations.csv"],
            "output_schemas": {
                "results/q1_result.csv": [
                    "time",
                    "estimate",
                    "lower_bound",
                    "upper_bound",
                    "absolute_error",
                ]
            },
            "validation_checks": ["report rolling-origin MAE"],
            "rerun_conditions": ["rerun when source observations change"],
            "experiment_to_conclusion_links": [
                "q1_holdout_mae bounds the demand forecast conclusion"
            ],
        }
    else:
        model = {
            "subproblem_id": "q1",
            "objective_functions": [],
            "formulas": [],
            "algorithm": "generated_solver using generated Python",
        }
        experiment = {
            "subproblem_id": "q1",
            "output_schemas": {
                "results/q1_result.csv": [
                    "subproblem_id",
                    "problem_type",
                    "model",
                    "solver_mode",
                    "status",
                ]
            },
            "validation_checks": [],
            "rerun_conditions": [],
            "experiment_to_conclusion_links": [],
        }
    model_path.write_text(json.dumps(model), encoding="utf-8")
    experiment_path.write_text(json.dumps(experiment), encoding="utf-8")
    return model_path, experiment_path


def _observe_model_plan(
    services,
    middleware: NativeToolObservationMiddleware,
    *,
    call_id: str,
):
    model_path, experiment_path = _write_model_plan_contracts(services, valid=True)
    return middleware.wrap_tool_call(
        _request(
            "plan_model",
            {"run_id": services.run_id, "problem_brief": {"plan_items": ["q1"]}},
            call_id=call_id,
        ),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_paths": {"q1": str(model_path)},
                    "experiment_contract_paths": {"q1": str(experiment_path)},
                }
            ),
            tool_call_id=call_id,
        ),
    )


def _experiment_envelope(
    services,
    verdict_id: str | None,
    *,
    expected_output_type: str = "GoalSolutionExecution",
    acceptance_checks: list[str] | None = None,
) -> TaskEnvelope:
    refs = [
        TaskArtifactRef(
            artifact_id=artifact.artifact_id,
            logical_path=artifact.logical_path,
            version=artifact.version,
            digest=artifact.digest,
        )
        for artifact in services.artifact_graph.list_current(services.run_id)
    ]
    verdict_ids = [verdict_id] if verdict_id else []
    input_digest = hashlib.sha256(
        json.dumps(
            {
                "acceptance_verdict_ids": verdict_ids,
                "artifacts": [
                    {
                        "artifact_id": item.artifact_id,
                        "digest": item.digest,
                        "logical_path": item.logical_path.as_posix(),
                        "version": item.version,
                    }
                    for item in refs
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    acceptance_scopes = (
        [f"/acceptance/model_planning/{verdict_id}"] if verdict_id else []
    )
    return _envelope(
        task_id="task_q1_execution",
        subagent_type="experiment_runner",
        input_artifacts=refs,
        input_version_digest=input_digest,
        acceptance_checks=(
            acceptance_checks or ["execute only from current accepted planning"]
        ),
        allowed_tools=["execute_goal_solver"],
        read_scopes=[
            *acceptance_scopes,
            *[f"/workspace/{item.logical_path.as_posix()}" for item in refs],
        ],
        write_scopes=["/workspace/experiments/q1/submission/**"],
        goal_id="q1",
        expected_output_type=expected_output_type,
    )


def test_experiment_artifact_draft_requires_valid_current_target(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_for_draft")
    planning = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert planning is not None
    envelope = _experiment_envelope(
        services,
        planning.verdict_id,
        expected_output_type="GoalSubmissionArtifactDraft",
        acceptance_checks=["submission_target=solver.py"],
    )
    middleware = TaskEnvelopeMiddleware(services)

    with pytest.raises(ValueError, match="without a valid current submission artifact"):
        middleware.wrap_tool_call(
            _request(
                "task",
                {
                    "description": TaskEnvelopeCodec.dumps(envelope),
                    "subagent_type": "experiment_runner",
                },
                call_id="call_missing_draft",
            ),
            lambda _request: ToolMessage(
                content='{"status":"completed"}',
                tool_call_id="call_missing_draft",
            ),
        )

    def write_solver(_request):
        path = services.run_dir / "experiments" / "q1" / "submission" / "solver.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "def solve():\n    return 1\n\n" + "# implemented numerical step\n" * 30,
            encoding="utf-8",
        )
        services.artifact_graph.register_file(
            services.run_id,
            Path("experiments/q1/submission/solver.py"),
            "goal_submission",
            "event_solver_draft",
        )
        return ToolMessage(content='{"status":"completed"}', tool_call_id="call_draft")

    result = middleware.wrap_tool_call(
        _request(
            "task",
            {
                "description": TaskEnvelopeCodec.dumps(envelope),
                "subagent_type": "experiment_runner",
            },
            call_id="call_draft",
        ),
        write_solver,
    )
    assert result.content == '{"status":"completed"}'


def test_task_envelope_middleware_forwards_unchanged_canonical_description(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    description = TaskEnvelopeCodec.dumps(_envelope())
    request = _request(
        "task",
        {
            "description": description,
            "subagent_type": "model_strategist",
        },
    )
    seen = []

    def handler(forwarded):
        seen.append(forwarded)
        return ToolMessage(content='{"status":"completed"}', tool_call_id="call_1")

    result = middleware.wrap_tool_call(request, handler)

    assert result.content == '{"status":"completed"}'
    assert seen == [request]
    events = _events(
        services,
        "subagent.started",
        "subagent.completed",
        "subagent.failed",
    )
    assert [event.event_type for event in events] == [
        "subagent.started",
        "subagent.completed",
    ]
    assert events[0].payload["task_id"] == "task_q1_model"
    assert events[0].payload["subagent_type"] == "model_strategist"


def test_task_envelope_middleware_restores_server_prepared_envelope(tmp_path):
    services = _services(tmp_path)
    envelope = _envelope()
    canonical = TaskEnvelopeCodec.dumps(envelope)
    for index in range(501):
        services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_noise_{index}",
                run_id=services.run_id,
                event_type="test.noise",
                actor_id="test",
                payload={"index": index},
            )
        )
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_prepared_envelope",
            run_id=services.run_id,
            event_type="task.envelope_prepared",
            actor_id="test",
            payload={"task_envelope": json.loads(canonical)},
            idempotency_key=f"task-envelope-prepared:{envelope.task_id}",
        )
    )
    tampered = _envelope(objective="LLM-truncated objective")
    seen = []

    TaskEnvelopeMiddleware(services).wrap_tool_call(
        _request(
            "task",
            {
                "description": TaskEnvelopeCodec.dumps(tampered),
                "subagent_type": envelope.subagent_type,
            },
        ),
        lambda request: seen.append(request)
        or ToolMessage(content="completed", tool_call_id="call_1"),
    )

    assert seen[0].tool_call["args"]["description"] == canonical


def test_task_envelope_middleware_refreshes_replayed_failed_task(tmp_path):
    services = _services(tmp_path)
    envelope = _envelope()
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_replayed_task_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": envelope.task_id,
                "subagent_type": envelope.subagent_type,
            },
        )
    )
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_replayed_task_failed",
            run_id=services.run_id,
            event_type="subagent.failed",
            actor_id="test",
            payload={
                "task_id": envelope.task_id,
                "subagent_type": envelope.subagent_type,
                "message": "previous attempt failed",
            },
        )
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(envelope),
            "subagent_type": envelope.subagent_type,
        },
    )
    seen = []

    TaskEnvelopeMiddleware(services).wrap_tool_call(
        request,
        lambda forwarded: seen.append(forwarded)
        or ToolMessage(content="completed", tool_call_id="call_1"),
    )

    refreshed = TaskEnvelopeCodec.loads(seen[0].tool_call["args"]["description"])
    assert refreshed.task_id == f"{envelope.task_id}_retry_1"
    started = _events(services, "subagent.started")[-1]
    assert started.payload["task_id"] == refreshed.task_id
    event = _events(services, "task.envelope_refreshed_after_terminal")[-1]
    assert event.payload["previous_task_id"] == envelope.task_id


def test_task_envelope_middleware_refreshes_replayed_completed_task(tmp_path):
    services = _services(tmp_path)
    envelope = _envelope()
    terminal_payload = {
        "task_id": envelope.task_id,
        "subagent_type": envelope.subagent_type,
    }
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_replayed_completed_task_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload=terminal_payload,
        )
    )
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_replayed_completed_task_finished",
            run_id=services.run_id,
            event_type="subagent.completed",
            actor_id="test",
            payload=terminal_payload,
        )
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(envelope),
            "subagent_type": envelope.subagent_type,
        },
    )
    seen = []

    TaskEnvelopeMiddleware(services).wrap_tool_call(
        request,
        lambda forwarded: seen.append(forwarded)
        or ToolMessage(content="completed", tool_call_id="call_1"),
    )

    refreshed = TaskEnvelopeCodec.loads(seen[0].tool_call["args"]["description"])
    assert refreshed.task_id == f"{envelope.task_id}_retry_1"


def test_task_envelope_middleware_enforces_total_sync_subagent_deadline(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(
        services,
        task_timeout_seconds_by_role={"model_strategist": 0.02},
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )
    started = time.monotonic()

    result = middleware.wrap_tool_call(
        request,
        lambda _request: time.sleep(0.2),
    )

    assert time.monotonic() - started < 0.15
    payload = json.loads(result.content)
    assert payload["code"] == "subagent_timeout"
    assert "total task deadline" in payload["message"]
    failed = _events(services, "subagent.failed")[-1]
    assert "total task deadline" in failed.payload["message"]


def test_model_plan_repair_uses_independent_short_task_deadline(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(
        services,
        task_timeout_seconds_by_role={"model_strategist": 300.0},
        model_plan_repair_timeout_seconds=180.0,
    )

    assert middleware._task_timeout(_envelope()) == 300.0
    assert middleware._task_timeout(
        _envelope(
            acceptance_checks=[
                "model_plan_repair_mode=true",
                "model_plan_repair_goal_ids=[\"q5\"]",
            ]
        )
    ) == 180.0
    assert middleware._task_timeout(
        _envelope(acceptance_checks=["model_plan_draft_mode=true"])
    ) == 180.0


@pytest.mark.asyncio
async def test_task_envelope_middleware_enforces_total_async_subagent_deadline(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(
        services,
        task_timeout_seconds_by_role={"model_strategist": 0.02},
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    async def looping_subagent(_request):
        await asyncio.sleep(0.2)

    started = time.monotonic()
    result = await middleware.awrap_tool_call(request, looping_subagent)

    assert time.monotonic() - started < 0.15
    payload = json.loads(result.content)
    assert payload["code"] == "subagent_timeout"
    assert "total task deadline" in payload["message"]
    failed = _events(services, "subagent.failed")[-1]
    assert "total task deadline" in failed.payload["message"]


def test_task_envelope_middleware_returns_repairable_step_budget_error(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    def exhausted(_request):
        raise ModelCallLimitExceededError(12, 12, None, 12)

    result = middleware.wrap_tool_call(request, exhausted)

    payload = json.loads(result.content)
    assert payload["code"] == "subagent_step_budget_exhausted"
    assert payload["repairable"] is True
    assert payload["task_id"] == "task_q1_model"
    failed = _events(services, "subagent.failed")[-1]
    assert "run limit" in failed.payload["message"]


def test_task_envelope_treats_post_acceptance_step_exhaustion_as_completed(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    def accepted_then_exhausted(_request):
        observation = NativeToolObservationMiddleware(services)
        _observe_problem_analysis(services, observation)
        _observe_model_plan(services, observation, call_id="accepted_inside_task")
        raise ModelCallLimitExceededError(12, 12, None, 12)

    result = middleware.wrap_tool_call(request, accepted_then_exhausted)
    payload = json.loads(result.content)

    assert payload["code"] == "research_accepted_during_subagent"
    assert payload["status"] == "accepted"
    assert payload["verdict_id"]
    assert _events(services, "subagent.failed") == []
    assert [
        event.event_type
        for event in _events(
            services,
            "subagent.started",
            "subagent.completed",
            "subagent.lease_revoked",
        )
    ] == ["subagent.started", "subagent.lease_revoked", "subagent.completed"]


def test_async_task_cancellation_is_recorded_before_propagation(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    async def cancelled(_request):
        raise asyncio.CancelledError("parallel task cancelled")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(middleware.awrap_tool_call(request, cancelled))

    events = _events(services, "subagent.started", "subagent.failed")
    assert [event.event_type for event in events] == [
        "subagent.started",
        "subagent.failed",
    ]
    assert "parallel task cancelled" in events[-1].payload["message"]


def test_task_envelope_event_persists_goal_and_input_version_binding(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_for_task_event")
    planning = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert planning is not None
    middleware = TaskEnvelopeMiddleware(services)
    envelope = _experiment_envelope(services, planning.verdict_id)

    with pytest.raises(ValueError, match="accepted execute_goal_solver verdict"):
        middleware.wrap_tool_call(
            _request(
                "task",
                {
                    "description": TaskEnvelopeCodec.dumps(envelope),
                    "subagent_type": "experiment_runner",
                },
            ),
            lambda _request: ToolMessage(
                content='{"status":"completed"}',
                tool_call_id="call_1",
            ),
        )

    started = _events(services, "subagent.started")[-1]
    assert started.payload["goal_id"] == "q1"
    assert started.payload["input_artifacts"] == [
        {
            "artifact_id": item.artifact_id,
            "logical_path": item.logical_path.as_posix(),
            "version": item.version,
            "digest": item.digest,
        }
        for item in envelope.input_artifacts
    ]


@pytest.mark.parametrize(
    "description,subagent_type,code",
    [
        ("not-json", "model_strategist", "invalid_task_envelope"),
        ("[]", "model_strategist", "invalid_task_envelope"),
        (
            json.dumps(
                {
                    **json.loads(TaskEnvelopeCodec.dumps(_envelope())),
                    "unknown": True,
                }
            ),
            "model_strategist",
            "invalid_task_envelope",
        ),
        (
            TaskEnvelopeCodec.dumps(_envelope()),
            "research_scout",
            "subagent_type_mismatch",
        ),
        (
            json.dumps(
                json.loads(TaskEnvelopeCodec.dumps(_envelope())),
                indent=2,
            ),
            "model_strategist",
            "noncanonical_task_envelope",
        ),
        (
            "x" * (MAX_TASK_DESCRIPTION_CHARS + 1),
            "model_strategist",
            "task_envelope_too_large",
        ),
    ],
)
def test_invalid_task_envelope_returns_machine_readable_observation(
    tmp_path,
    description,
    subagent_type,
    code,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    handler_called = False

    def handler(_request):
        nonlocal handler_called
        handler_called = True
        raise AssertionError("invalid task must not reach handler")

    result = middleware.wrap_tool_call(
        _request(
            "task",
            {"description": description, "subagent_type": subagent_type},
        ),
        handler,
    )
    payload = json.loads(result.content)

    assert handler_called is False
    assert result.status == "error"
    assert payload["ok"] is False
    assert payload["code"] == code
    assert payload["repairable"] is True
    assert len(payload["message"]) <= 1000
    failed = _events(services, "subagent.failed")[-1]
    assert failed.payload["code"] == code


def test_task_envelope_middleware_records_handler_failure_and_reraises(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    with pytest.raises(RuntimeError, match="subagent failed"):
        middleware.wrap_tool_call(
            request,
            lambda _request: (_ for _ in ()).throw(RuntimeError("subagent failed")),
        )

    assert [
        event.event_type
        for event in _events(
            services,
            "subagent.started",
            "subagent.completed",
            "subagent.failed",
        )
    ] == ["subagent.started", "subagent.failed"]


def test_task_envelope_middleware_returns_repairable_timeout_observation(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    result = middleware.wrap_tool_call(
        request,
        lambda _request: (_ for _ in ()).throw(
            TimeoutError("model request exceeded 120 seconds")
        ),
    )
    payload = json.loads(result.content)

    assert result.status == "error"
    assert payload["code"] == "subagent_timeout"
    assert payload["repairable"] is True
    assert payload["task_id"] == "task_q1_model"
    assert [
        event.event_type
        for event in _events(services, "subagent.started", "subagent.failed")
    ] == ["subagent.started", "subagent.failed"]


def test_task_envelope_middleware_stops_after_three_consecutive_timeouts(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )
    handler_calls = 0

    def timed_out(_request):
        nonlocal handler_calls
        handler_calls += 1
        raise TimeoutError("model request exceeded 120 seconds")

    for _ in range(3):
        result = middleware.wrap_tool_call(request, timed_out)
        assert json.loads(result.content)["code"] == "subagent_timeout"

    exhausted = middleware.wrap_tool_call(request, timed_out)
    payload = json.loads(exhausted.content)

    assert handler_calls == 3
    assert exhausted.status == "error"
    assert payload["code"] == "task_timeout_budget_exhausted"
    assert payload["repairable"] is False
    assert payload["subagent_type"] == "model_strategist"
    assert payload["timeout_count"] == 3
    assert _events(services, "subagent.timeout_budget_exhausted")

    services.event_ledger.append(
        NewRunEvent(
            event_id="event_new_model_repair_packet",
            run_id=services.run_id,
            event_type="model_plan.repair_packet_created",
            actor_id="test",
            payload={"repair_goal_ids": ["q1"], "goal_graph_digest": DIGEST},
        )
    )
    still_exhausted = middleware.wrap_tool_call(request, timed_out)
    assert json.loads(still_exhausted.content)["code"] == (
        "task_timeout_budget_exhausted"
    )
    assert handler_calls == 3


def test_task_envelope_middleware_counts_total_task_deadline_timeouts(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )
    handler_calls = 0

    def timed_out(_request):
        nonlocal handler_calls
        handler_calls += 1
        raise TimeoutError(
            "model_strategist exceeded its 300 second total task deadline"
        )

    for _ in range(3):
        result = middleware.wrap_tool_call(request, timed_out)
        assert json.loads(result.content)["code"] == "subagent_timeout"

    exhausted = middleware.wrap_tool_call(request, timed_out)
    payload = json.loads(exhausted.content)

    assert handler_calls == 3
    assert payload["code"] == "task_timeout_budget_exhausted"
    assert payload["repairable"] is False
    assert payload["timeout_count"] == 3


def test_explicit_resume_requires_fresh_envelope_before_timeout_retry(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )
    handler_calls = 0

    def timed_out(_request):
        nonlocal handler_calls
        handler_calls += 1
        raise TimeoutError(
            "model_strategist exceeded its 300 second total task deadline"
        )

    for _ in range(3):
        middleware.wrap_tool_call(request, timed_out)
    assert json.loads(
        middleware.wrap_tool_call(request, timed_out).content
    )["code"] == "task_timeout_budget_exhausted"

    services.event_ledger.append(
        NewRunEvent(
            event_id="event_explicit_model_resume",
            run_id=services.run_id,
            event_type="run.resume_next_action_bound",
            actor_id="competition_paper_runner",
            payload={"role": "model_strategist", "goal_id": ""},
        )
    )

    reset_retry = middleware.wrap_tool_call(request, timed_out)

    assert json.loads(reset_retry.content)["code"] == "fresh_task_envelope_required"
    assert handler_calls == 3


def test_task_timeout_revokes_lease_before_returning(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(
        services,
        task_timeout_seconds_by_role={"model_strategist": 0.01},
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    result = middleware.wrap_tool_call(
        request,
        lambda _request: time.sleep(0.2),
    )
    events = services.event_ledger.list_after(services.run_id)
    event_types = [event.event_type for event in events]

    assert json.loads(result.content)["code"] == "subagent_timeout"
    assert event_types.index("subagent.lease_revoked") < event_types.index(
        "subagent.failed"
    )


def test_tool_observation_discards_result_revoked_during_execution(tmp_path):
    services = _services(tmp_path)
    leases = TaskLeaseService(services)
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_late_task_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="test",
            payload={
                "task_id": "task_late",
                "subagent_type": "experiment_runner",
            },
        )
    )
    result_path = services.run_dir / "results" / "late.csv"
    result_path.parent.mkdir(parents=True)
    middleware = NativeToolObservationMiddleware(services)

    def handler(_request):
        result_path.write_text("case,value\nbase,1\n", encoding="utf-8")
        leases.revoke(
            "task_late",
            reason_code="task_deadline_exceeded",
            causation_id="event_late_timeout",
        )
        return ToolMessage(
            content=json.dumps({"result_path": str(result_path)}),
            tool_call_id="call_late",
        )

    with bound_task_context("task_late"):
        result = middleware.wrap_tool_call(
            _request(
                "run_experiment",
                {"run_id": services.run_id},
                call_id="call_late",
            ),
            handler,
        )

    payload = json.loads(result.content)
    assert payload["code"] == "task_lease_revoked"
    assert payload["repairable"] is False
    assert services.artifact_graph.current(
        services.run_id,
        Path("results/late.csv"),
    ) is None
    assert _events(services, "subagent.late_result_discarded")


@pytest.mark.asyncio
async def test_async_task_timeout_returns_repairable_observation(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    async def timed_out(_request):
        raise TimeoutError("model request exceeded 120 seconds")

    result = await middleware.awrap_tool_call(request, timed_out)
    payload = json.loads(result.content)

    assert result.status == "error"
    assert payload["code"] == "subagent_timeout"
    assert payload["repairable"] is True


def test_task_envelope_middleware_assigns_review_case_and_records_failed_attempt(
    tmp_path,
    monkeypatch,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    assignments = []
    attempts = []
    monkeypatch.setattr(
        services.review_ledger,
        "assign_case",
        lambda case_id, task_id, reviewer_role: assignments.append(
            (case_id, task_id, reviewer_role)
        ),
    )
    monkeypatch.setattr(
        services.review_ledger,
        "record_attempt_failure",
        lambda case_id, attempt_id, idempotency_key, error: attempts.append(
            (case_id, attempt_id, idempotency_key, error)
        ),
    )
    envelope = _envelope(
        task_id="task_model_review",
        subagent_type="model_reviewer",
        review_case_id="case_model_review",
        rubric_digest=DIGEST,
        packet_digest=DIGEST,
        expected_output_type="ReviewerVerdict",
        allowed_tools=["read_review_packet", "submit_review_verdict"],
        write_scopes=[],
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(envelope),
            "subagent_type": "model_reviewer",
        },
        call_id="call_model_review",
    )

    def handler(_request):
        assert assignments == [
            ("case_model_review", "task_model_review", "model_reviewer")
        ]
        raise RuntimeError("reviewer output was malformed")

    with pytest.raises(RuntimeError, match="malformed"):
        middleware.wrap_tool_call(request, handler)

    assert len(attempts) == 1
    assert attempts[0][0] == "case_model_review"
    assert attempts[0][1].startswith("attempt_task_model_review_")
    assert attempts[0][2].startswith("task-handler:task_model_review:")
    assert attempts[0][3]["code"] == "subagent_handler_failed"
    assert not _events(services, "review.verdict_saved")


def test_review_task_cannot_complete_without_committed_bound_output(
    tmp_path,
    monkeypatch,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    attempts = []
    monkeypatch.setattr(
        services.review_ledger,
        "assign_case",
        lambda case_id, task_id, reviewer_role: None,
    )
    monkeypatch.setattr(
        services.review_ledger,
        "record_attempt_failure",
        lambda case_id, attempt_id, idempotency_key, error: attempts.append(error),
    )
    envelope = _envelope(
        task_id="task_model_review",
        subagent_type="model_reviewer",
        review_case_id="case_model_review",
        rubric_digest=DIGEST,
        packet_digest=DIGEST,
        expected_output_type="ReviewerVerdict",
        allowed_tools=["read_review_packet", "submit_review_verdict"],
        write_scopes=[],
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(envelope),
            "subagent_type": "model_reviewer",
        },
    )

    with pytest.raises(ValueError, match="bound review case does not exist"):
        middleware.wrap_tool_call(
            request,
            lambda _request: ToolMessage(content="done", tool_call_id="call_1"),
        )

    assert len(attempts) == 1
    assert [
        event.event_type
        for event in _events(services, "subagent.started", "subagent.completed", "subagent.failed")
    ] == ["subagent.started", "subagent.failed"]


def test_task_envelope_middleware_claims_revision_before_handler(
    tmp_path,
    monkeypatch,
):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    claimed = []
    monkeypatch.setattr(
        middleware,
        "_claim_revision_task",
        lambda envelope: claimed.append((envelope.revision_task_id, envelope.task_id)),
        raising=False,
    )
    envelope = _envelope(
        task_id="task_revision_model",
        subagent_type="revision_integrator",
        revision_task_id="revision_model_q1",
    )
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(envelope),
            "subagent_type": "revision_integrator",
        },
    )

    middleware.wrap_tool_call(request, lambda _request: "completed")

    assert claimed == [("revision_model_q1", "task_revision_model")]


def test_task_envelope_middleware_ignores_non_task_tools(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request("plan_model", {"run_id": services.run_id})
    result = ToolMessage(content="ok", tool_call_id="call_1")

    assert middleware.wrap_tool_call(request, lambda forwarded: result) is result
    assert _events(services, "subagent.started", "subagent.completed") == []


def test_task_envelope_middleware_supports_async_agent_execution(tmp_path):
    services = _services(tmp_path)
    middleware = TaskEnvelopeMiddleware(services)
    request = _request(
        "task",
        {
            "description": TaskEnvelopeCodec.dumps(_envelope()),
            "subagent_type": "model_strategist",
        },
    )

    async def run():
        async def handler(_request):
            return ToolMessage(content="async-result", tool_call_id="call_1")

        return await middleware.awrap_tool_call(request, handler)

    result = asyncio.run(run())

    assert result.content == "async-result"
    assert [
        event.event_type
        for event in _events(services, "subagent.started", "subagent.completed")
    ] == ["subagent.started", "subagent.completed"]


def test_experiment_task_envelope_requires_current_planning_verdict_binding(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_for_binding")
    middleware = TaskEnvelopeMiddleware(services)
    handler_called = False

    def handler(_request):
        nonlocal handler_called
        handler_called = True
        return ToolMessage(content="completed", tool_call_id="call_task_missing_verdict")

    result = middleware.wrap_tool_call(
        _request(
            "task",
            {
                "description": TaskEnvelopeCodec.dumps(
                    _experiment_envelope(services, None)
                ),
                "subagent_type": "experiment_runner",
            },
            call_id="call_task_missing_verdict",
        ),
        handler,
    )

    payload = json.loads(result.content)
    assert handler_called is False
    assert result.status == "error"
    assert payload["code"] == "task_binding_failed"
    assert "model planning verdict" in payload["message"]


def test_experiment_task_envelope_rejects_superseded_planning_verdict(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_first")
    first = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert first is not None
    stale_envelope = _experiment_envelope(services, first.verdict_id)
    _observe_model_plan(services, observer, call_id="call_plan_second")
    current = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert current is not None and current.verdict_id != first.verdict_id
    middleware = TaskEnvelopeMiddleware(services)
    handler_called = False

    def handler(_request):
        nonlocal handler_called
        handler_called = True
        return ToolMessage(content="completed", tool_call_id="call_task_stale_verdict")

    result = middleware.wrap_tool_call(
        _request(
            "task",
            {
                "description": TaskEnvelopeCodec.dumps(stale_envelope),
                "subagent_type": "experiment_runner",
            },
            call_id="call_task_stale_verdict",
        ),
        handler,
    )

    payload = json.loads(result.content)
    assert handler_called is False
    assert result.status == "error"
    assert payload["code"] == "task_binding_failed"
    assert "stale model planning verdict" in payload["message"]


def test_experiment_task_envelope_rejects_replayed_accepted_goal(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_for_accepted_goal")
    planning = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert planning is not None
    envelope = _experiment_envelope(services, planning.verdict_id)
    result_path = services.run_dir / "subproblems" / "q1" / "result.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text("decision,objective,estimate,diagnostic\nq1,1,1,ok\n")
    artifact = services.artifact_graph.register_file(
        services.run_id,
        Path("subproblems/q1/result.csv"),
        "frozen_result",
        "event_accepted_q1_result",
        {"goal_id": "q1"},
    )
    ref = AcceptanceArtifactRef(
        artifact_id=artifact.artifact_id,
        logical_path=artifact.logical_path,
        version=artifact.version,
        digest=artifact.digest,
    )
    attempt = services.research_acceptance_ledger.start_attempt(
        run_id=services.run_id,
        phase=ResearchPhase.GOAL_SOLUTION,
        scope_id="q1",
        input_artifacts=[],
        direction_fingerprint="d" * 64,
        started_by_event_id="event_q1_started",
    )
    done = services.research_acceptance_ledger.mark_done(
        attempt.attempt_id,
        output_artifacts=[ref],
        completed_by_event_id="event_q1_done",
    )
    verdict = services.research_acceptance_ledger.accept(
        done.attempt_id,
        source=AcceptanceSource.DETERMINISTIC,
        verifier_id="deterministic:goal_solution",
        verifier_version="goal_solution.v1",
        policy_digest="a" * 64,
        packet_digest="b" * 64,
        findings=[],
    )
    middleware = TaskEnvelopeMiddleware(services)
    calls = []

    response = middleware.wrap_tool_call(
        _request(
            "task",
            {
                "description": TaskEnvelopeCodec.dumps(envelope),
                "subagent_type": "experiment_runner",
            },
            call_id="call_replayed_q1",
        ),
        lambda request: calls.append(request),
    )

    payload = json.loads(response.content)
    assert calls == []
    assert response.status == "error"
    assert payload["code"] == "goal_already_accepted"
    assert payload["repairable"] is False
    assert verdict.verdict_id in payload["message"]
    assert "Do not replay" in payload["required_action"]


def test_goal_solver_replay_after_acceptance_returns_terminal_verdict(tmp_path):
    services = _services(tmp_path)
    observer = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, observer)
    _observe_model_plan(services, observer, call_id="call_plan_for_solver_replay")
    planning = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    assert planning is not None
    envelope = _experiment_envelope(services, planning.verdict_id)
    with pytest.raises(ValueError, match="accepted execute_goal_solver verdict"):
        TaskEnvelopeMiddleware(services).wrap_tool_call(
            _request(
                "task",
                {
                    "description": TaskEnvelopeCodec.dumps(envelope),
                    "subagent_type": "experiment_runner",
                },
                call_id="call_bound_solver_task",
            ),
            lambda _request: ToolMessage(
                content='{"status":"completed"}',
                tool_call_id="call_bound_solver_task",
            ),
        )
    result_path = services.run_dir / "subproblems" / "q1" / "result.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        "decision,objective,estimate,diagnostic\nq1,1,1,ok\n",
        encoding="utf-8",
    )
    artifact = services.artifact_graph.register_file(
        services.run_id,
        Path("subproblems/q1/result.csv"),
        "frozen_result",
        "event_solver_replay_result",
        {"goal_id": "q1"},
    )
    attempt = services.research_acceptance_ledger.start_attempt(
        run_id=services.run_id,
        phase=ResearchPhase.GOAL_SOLUTION,
        scope_id="q1",
        input_artifacts=[],
        direction_fingerprint="d" * 64,
        started_by_event_id="event_solver_replay_started",
    )
    done = services.research_acceptance_ledger.mark_done(
        attempt.attempt_id,
        output_artifacts=[
            AcceptanceArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
        ],
        completed_by_event_id="event_solver_replay_done",
    )
    verdict = services.research_acceptance_ledger.accept(
        done.attempt_id,
        source=AcceptanceSource.DETERMINISTIC,
        verifier_id="deterministic:goal_solution",
        verifier_version="goal_solution.v1",
        policy_digest="a" * 64,
        packet_digest="b" * 64,
        findings=[],
    )
    latest_attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.GOAL_SOLUTION,
        "q1",
    )
    calls = []

    response = observer.wrap_tool_call(
        _request(
            "execute_goal_solver",
            {"task_id": envelope.task_id},
            call_id="call_replayed_solver",
        ),
        lambda request: calls.append(request),
    )

    payload = json.loads(response.content)
    assert calls == []
    assert payload["ok"] is True
    assert payload["code"] == "research_already_accepted"
    assert payload["verdict_id"] == verdict.verdict_id
    assert services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.GOAL_SOLUTION,
        "q1",
    ) == latest_attempt


def test_tool_observation_registers_recursive_real_run_files_transactionally(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    result_path = services.run_dir / "results" / "q1.csv"
    report_path = services.run_dir / "reports" / "q1.md"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True)
    result_path.write_text("x,y\n1,2\n", encoding="utf-8")
    report_path.write_text("# Result\n", encoding="utf-8")
    payload = {
        "result": {
            "primary_path": str(result_path),
            "supporting": ["reports/q1.md", str(result_path)],
        }
    }
    request = _request("run_experiment", {"run_id": services.run_id})

    response = middleware.wrap_tool_call(
        request,
        lambda _request: ToolMessage(
            content=json.dumps(payload),
            tool_call_id="call_1",
        ),
    )

    assert response.content == json.dumps(payload)
    artifacts = services.artifact_graph.list_current(services.run_id)
    assert [item.logical_path.as_posix() for item in artifacts] == [
        "reports/q1.md",
        "results/q1.csv",
    ]
    runtime_events = _events(
        services,
        "tool.started",
        "tool.completed",
        "artifact.versioned",
    )
    assert [event.event_type for event in runtime_events] == [
        "tool.started",
        "tool.completed",
        "artifact.versioned",
        "artifact.versioned",
    ]
    assert runtime_events[1].payload["artifact_paths"] == [
        "reports/q1.md",
        "results/q1.csv",
    ]
    assert all(
        artifact.produced_by_event_id == runtime_events[1].event_id
        for artifact in artifacts
    )


def test_tool_observation_reuses_artifact_registered_inside_domain_tool(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    paper_path = services.run_dir / "paper" / "paper.md"
    paper_path.parent.mkdir(parents=True)
    paper_path.write_text("# Previous Paper\n", encoding="utf-8")
    prior = services.artifact_graph.register_file(
        services.run_id,
        Path("paper/paper.md"),
        "paper_markdown",
        "event_domain_tool_registered_previous_paper",
    )

    def handler(_request):
        paper_path.write_text("# Governed Paper\n", encoding="utf-8")
        services.artifact_graph.register_replacement(
            services.run_id,
            Path("paper/paper.md"),
            "paper_markdown",
            "event_domain_tool_registered_paper",
            "domain tool assembled a current paper",
            expected_artifact_id=prior.artifact_id,
            expected_version=prior.version,
            expected_digest=prior.digest,
        )
        return ToolMessage(
            content=json.dumps({"paper_path": str(paper_path)}),
            tool_call_id="call_internal_registration",
        )

    middleware.wrap_tool_call(
        _request(
            "assemble_paper",
            {"run_id": services.run_id},
            call_id="call_internal_registration",
        ),
        handler,
    )

    artifacts = services.artifact_graph.list_current(services.run_id)
    assert len(artifacts) == 1
    assert artifacts[0].logical_path == Path("paper/paper.md")
    assert artifacts[0].kind == "paper_markdown"


def test_tool_observation_reuses_unchanged_current_domain_artifact(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    paper_path = services.run_dir / "paper" / "paper.md"
    paper_path.parent.mkdir(parents=True)
    paper_path.write_text("# Governed Paper\n", encoding="utf-8")
    prior = services.artifact_graph.register_file(
        services.run_id,
        Path("paper/paper.md"),
        "paper_markdown",
        "event_domain_tool_registered_paper",
    )

    middleware.wrap_tool_call(
        _request(
            "assemble_paper",
            {"run_id": services.run_id},
            call_id="call_idempotent_assembly",
        ),
        lambda _request: ToolMessage(
            content=json.dumps({"paper_path": str(paper_path)}),
            tool_call_id="call_idempotent_assembly",
        ),
    )

    current = services.artifact_graph.current(
        services.run_id,
        Path("paper/paper.md"),
    )
    assert current == prior


def test_problem_analysis_completion_records_independent_acceptance(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)

    result = _observe_problem_analysis(services, middleware)

    payload = json.loads(result.content)
    acceptance = payload["research_acceptance"]
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    verdict = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    graph = services.goal_graph_store.current(services.run_id)

    assert attempt is not None and attempt.state is AttemptState.ACCEPTED
    assert verdict is not None
    assert verdict.disposition is AcceptanceDisposition.ACCEPTED
    assert verdict.verdict_id == acceptance["verdict_id"]
    assert acceptance["done"] is True
    assert acceptance["accepted"] is True
    assert graph is not None and graph.topological_order() == ("q1",)
    assert [item.logical_path.as_posix() for item in attempt.output_artifacts] == [
        "contracts/problem_contract.json"
    ]
    research_events = _events(
        services,
        "research.attempt_started",
        "research.attempt_done",
        "research.accepted",
    )
    assert [event.event_type for event in research_events] == [
        "research.attempt_started",
        "research.attempt_done",
        "research.accepted",
    ]


def test_problem_analysis_inputs_exclude_artifacts_the_tool_replaces(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    for relative_path in (
        Path("contracts/problem_contract.json"),
        Path("problem_brief.md"),
        Path("modeling_report.md"),
    ):
        target = services.run_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prior analysis\n", encoding="utf-8")
        services.artifact_graph.register_file(
            services.run_id,
            relative_path,
            (
                "problem_contract"
                if relative_path == Path("contracts/problem_contract.json")
                else "markdown"
            ),
            f"event_seed_{relative_path.name}",
        )

    _observe_problem_analysis(services, middleware)

    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )
    assert attempt is not None
    input_paths = {item.logical_path for item in attempt.input_artifacts}
    assert Path("contracts/problem_contract.json") not in input_paths
    assert Path("problem_brief.md") not in input_paths
    assert Path("modeling_report.md") not in input_paths
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) is not None


def test_model_planning_inputs_exclude_artifacts_the_tool_replaces(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    seeded = (
        (Path("contracts/models/q1.json"), "model_contract"),
        (Path("contracts/experiments/q1.json"), "experiment_contract"),
        (Path("contracts/solver_strategies.json"), "json"),
        (Path("model_plan.json"), "json"),
        (Path("modeling_report.md"), "markdown"),
        (Path("model_plan_brief.json"), "model_plan_draft"),
    )
    for relative_path, kind in seeded:
        target = services.run_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n", encoding="utf-8")
        services.artifact_graph.register_file(
            services.run_id,
            relative_path,
            kind,
            f"event_seed_{relative_path.name}_{kind}",
        )

    input_paths = {
        item.logical_path
        for item in middleware._research_input_refs(ResearchPhase.MODEL_PLANNING)
    }

    assert Path("contracts/models/q1.json") not in input_paths
    assert Path("contracts/experiments/q1.json") not in input_paths
    assert Path("contracts/solver_strategies.json") not in input_paths
    assert Path("model_plan.json") not in input_paths
    assert Path("modeling_report.md") not in input_paths
    assert Path("model_plan_brief.json") in input_paths


def test_model_planning_inputs_exclude_downstream_solution_artifacts(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    seeded = (
        Path("experiments/q2/submission/solver.py"),
        Path("subproblems/q1/result.csv"),
        Path("results/q1_result.csv"),
        Path("paper/paper.md"),
        Path("reports/research_acceptance/q1.json"),
    )
    for relative_path in seeded:
        target = services.run_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("downstream\n", encoding="utf-8")
        services.artifact_graph.register_file(
            services.run_id,
            relative_path,
            "text",
            f"event_seed_{relative_path.name}",
        )

    input_paths = {
        item.logical_path
        for item in middleware._research_input_refs(ResearchPhase.MODEL_PLANNING)
    }

    assert not input_paths.intersection(seeded)


def test_problem_analysis_rejects_collapsed_markdown_subproblem_decomposition(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract_path = services.run_dir / "contracts" / "problem_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(
            {
                "subproblems": [
                    {
                        "id": "q1",
                        "question_text": (
                            "**问题 1：** Audit sensor observations.\n\n"
                            "**问题 2：** Estimate regional demand.\n\n"
                            "**问题 3：** Allocate resources using 问题 1 and 问题 2."
                        ),
                        "dependencies": [],
                        "expected_outputs": ["results/q1_result.csv"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = middleware.wrap_tool_call(
        _request(
            "analyze_problem",
            {"run_id": services.run_id},
            call_id="call_collapsed_problem_analysis",
        ),
        lambda _request: ToolMessage(
            content=json.dumps({"problem_contract_path": str(contract_path)}),
            tool_call_id="call_collapsed_problem_analysis",
        ),
    )

    payload = json.loads(result.content)
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )

    assert result.status == "error"
    assert payload["code"] == "research_acceptance_rejected"
    assert payload["research_acceptance"]["done"] is True
    assert payload["research_acceptance"]["accepted"] is False
    assert "collapsed_subproblem_decomposition" in payload[
        "research_acceptance"
    ]["finding_codes"]
    assert attempt is not None and attempt.state is AttemptState.REJECTED
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) is None


def test_problem_reanalysis_rejects_unchanged_illegal_model_dependencies(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract_path = services.run_dir / "contracts" / "problem_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)

    def write_problem_contract():
        contract_path.write_text(
            json.dumps(
                {
                    "subproblems": [
                        {
                            "id": "q1",
                            "question_text": "Estimate baseline demand.",
                            "dependencies": [],
                            "expected_outputs": ["results/q1_result.csv"],
                        },
                        {
                            "id": "q2",
                            "question_text": "Optimize capacity allocation.",
                            "dependencies": [],
                            "expected_outputs": ["results/q2_result.csv"],
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

    write_problem_contract()
    first_analysis = middleware.wrap_tool_call(
        _request("analyze_problem", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps({"problem_contract_path": str(contract_path)}),
            tool_call_id="call_1",
        ),
    )
    assert json.loads(first_analysis.content)["research_acceptance"]["accepted"] is True

    models_dir = services.run_dir / "contracts" / "models"
    experiments_dir = services.run_dir / "contracts" / "experiments"
    models_dir.mkdir(parents=True)
    experiments_dir.mkdir(parents=True)
    for goal_id in ("q1", "q2"):
        model = {
            "subproblem_id": goal_id,
                "variables": {"x": "capacity allocation decision"},
            "parameters": {"capacity": "available capacity"},
                "parameter_sources": ["output from q1"] if goal_id == "q2" else [],
            "assumptions": ["capacity is nonnegative"],
            "objective_functions": ["minimize unmet demand over x"],
            "constraints": ["0 <= x <= capacity"],
            "algorithm": "bounded one-dimensional optimization",
            "formulas": ["unmet = max(0, capacity - x)"],
            "limitations": ["single-period approximation"],
            "result_files": [f"results/{goal_id}_result.csv"],
            "experiment_to_claim_links": [
                f"{goal_id}_result supports the allocation conclusion"
            ],
        }
        experiment = {
            "subproblem_id": goal_id,
            "entrypoint": f"subproblems/{goal_id}/solver.py",
            "input_files": ["inputs/data/observations.csv"],
            "output_schemas": {
                f"results/{goal_id}_result.csv": ["decision", "objective_value"]
            },
            "validation_checks": ["verify capacity feasibility"],
            "rerun_conditions": ["rerun when observations change"],
            "experiment_to_conclusion_links": [
                f"{goal_id}_result supports the allocation conclusion"
            ],
        }
        (models_dir / f"{goal_id}.json").write_text(
            json.dumps(model), encoding="utf-8"
        )
        (experiments_dir / f"{goal_id}.json").write_text(
            json.dumps(experiment), encoding="utf-8"
        )

    plan_result = middleware.wrap_tool_call(
        _request("plan_model", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_paths": {
                        goal_id: str(models_dir / f"{goal_id}.json")
                        for goal_id in ("q1", "q2")
                    },
                    "experiment_contract_paths": {
                        goal_id: str(experiments_dir / f"{goal_id}.json")
                        for goal_id in ("q1", "q2")
                    },
                }
            ),
            tool_call_id="call_1",
        ),
    )
    assert "non_ancestor_goal_reference" in json.loads(plan_result.content)[
        "research_acceptance"
    ]["finding_codes"]
    repair_packet = json.loads(
        (
            services.run_dir / "contracts" / "model_plan_repair_packet.json"
        ).read_text(encoding="utf-8")
    )
    assert repair_packet["repair_goal_ids"] == ["q2"]
    assert repair_packet["goal_graph_digest"] == (
        services.goal_graph_store.current(services.run_id).digest
    )
    assert len(repair_packet["repair_goal_objects"]) == 1
    assert "problem_brief" not in repair_packet

    write_problem_contract()
    reanalysis = middleware.wrap_tool_call(
        _request(
            "analyze_problem",
            {"run_id": services.run_id},
            call_id="call_unchanged_reanalysis",
        ),
        lambda _request: ToolMessage(
            content=json.dumps({"problem_contract_path": str(contract_path)}),
            tool_call_id="call_unchanged_reanalysis",
        ),
    )

    payload = json.loads(reanalysis.content)
    assert reanalysis.status == "error"
    assert payload["code"] == "research_acceptance_rejected"
    assert "goal_graph_repair_incomplete" in payload["research_acceptance"][
        "finding_codes"
    ]
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) is None


def test_problem_analysis_cycle_returns_repairable_tool_error(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract_path = services.run_dir / "contracts" / "problem_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(
            {
                "subproblems": [
                    {
                        "id": "q1",
                        "question_text": "Audit observations.",
                        "dependencies": ["q2"],
                        "expected_outputs": ["results/q1_result.csv"],
                    },
                    {
                        "id": "q2",
                        "question_text": "Allocate resources.",
                        "dependencies": ["q1"],
                        "expected_outputs": ["results/q2_result.csv"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    result = middleware.wrap_tool_call(
        _request(
            "analyze_problem",
            {"run_id": services.run_id},
            call_id="call_cyclic_problem_analysis",
        ),
        lambda _request: ToolMessage(
            content=json.dumps({"problem_contract_path": str(contract_path)}),
            tool_call_id="call_cyclic_problem_analysis",
        ),
    )

    payload = json.loads(result.content)
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    )

    assert result.status == "error"
    assert payload["code"] == "invalid_problem_decomposition"
    assert payload["repairable"] is True
    assert "goal graph cycle" in payload["message"]
    assert payload["required_action"] == (
        "Repair the numbered decomposition and call analyze_problem again."
    )
    assert attempt is not None and attempt.state is AttemptState.FAILED
    assert services.goal_graph_store.current(services.run_id) is None
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.PROBLEM_ANALYSIS,
        "",
    ) is None


def test_model_plan_completion_is_accepted_only_after_verification(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, middleware)
    model_path, experiment_path = _write_model_plan_contracts(services, valid=True)

    result = middleware.wrap_tool_call(
        _request(
            "plan_model",
            {"run_id": services.run_id, "problem_brief": {"plan_items": ["q1"]}},
            call_id="call_plan_model_accepted",
        ),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_paths": {"q1": str(model_path)},
                    "experiment_contract_paths": {"q1": str(experiment_path)},
                }
            ),
            tool_call_id="call_plan_model_accepted",
        ),
    )

    payload = json.loads(result.content)
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )
    verdict = services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )

    assert attempt is not None and attempt.state is AttemptState.ACCEPTED
    assert verdict is not None
    assert payload["research_acceptance"] == {
        "accepted": True,
        "attempt_id": attempt.attempt_id,
        "disposition": "accepted",
        "done": True,
        "finding_codes": [],
        "phase": "model_planning",
        "pivot_directive": "none",
        "required_changes": [],
        "scope_id": "",
        "verdict_id": verdict.verdict_id,
    }


def test_rejected_model_plan_returns_machine_readable_verdict(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    _observe_problem_analysis(services, middleware)
    model_path, experiment_path = _write_model_plan_contracts(services, valid=False)

    result = middleware.wrap_tool_call(
        _request(
            "plan_model",
            {"run_id": services.run_id, "problem_brief": {"plan_items": ["q1"]}},
            call_id="call_plan_model_rejected",
        ),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_paths": {"q1": str(model_path)},
                    "experiment_contract_paths": {"q1": str(experiment_path)},
                }
            ),
            tool_call_id="call_plan_model_rejected",
        ),
    )

    payload = json.loads(result.content)
    attempt = services.research_acceptance_ledger.latest_attempt(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    )

    assert result.status == "error"
    assert payload["ok"] is False
    assert payload["code"] == "research_acceptance_rejected"
    assert payload["research_acceptance"]["done"] is True
    assert payload["research_acceptance"]["accepted"] is False
    assert payload["research_acceptance"]["verdict_id"].startswith("verdict_")
    assert "placeholder_model_contract" in payload["research_acceptance"][
        "finding_codes"
    ]
    assert attempt is not None and attempt.state is AttemptState.REJECTED
    assert services.research_acceptance_ledger.current_acceptance(
        services.run_id,
        ResearchPhase.MODEL_PLANNING,
        "",
    ) is None
    research_events = _events(
        services,
        "research.attempt_done",
        "research.accepted",
        "research.rejected",
    )
    assert [event.event_type for event in research_events[-2:]] == [
        "research.attempt_done",
        "research.rejected",
    ]


def test_tool_observation_projects_domain_contract_kinds_and_evidence_metadata(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    model_path = services.run_dir / "contracts/models/estimate-demand.json"
    experiment_path = (
        services.run_dir / "contracts/experiments/estimate-demand.json"
    )
    model_path.parent.mkdir(parents=True)
    experiment_path.parent.mkdir(parents=True)
    model_path.write_text(
        json.dumps(
            {
                "subproblem_id": "estimate-demand",
                "objective_functions": ["minimize forecast error"],
                "constraints": ["capacity must remain nonnegative"],
            }
        ),
        encoding="utf-8",
    )
    experiment_path.write_text(
        json.dumps(
            {
                "subproblem_id": "estimate-demand",
                "entrypoint": "solve.py",
                "experiment_to_conclusion_links": [
                    "claim_estimate-demand_result supports forecast accuracy"
                ],
            }
        ),
        encoding="utf-8",
    )

    middleware.wrap_tool_call(
        _request("plan_model", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_path": str(model_path),
                    "experiment_contract_path": str(experiment_path),
                }
            ),
            tool_call_id="call_1",
        ),
    )

    model = services.artifact_graph.current(
        services.run_id,
        Path("contracts/models/estimate-demand.json"),
    )
    experiment = services.artifact_graph.current(
        services.run_id,
        Path("contracts/experiments/estimate-demand.json"),
    )
    assert model is not None and experiment is not None
    assert model.kind == "model_contract"
    assert experiment.kind == "experiment_contract"
    assert model.metadata["goal_id"] == "estimate-demand"
    assert experiment.metadata["goal_id"] == "estimate-demand"
    assert model.metadata["locator_specs"][0]["selector"] == {
        "pointer": "/subproblem_id"
    }
    assert experiment.metadata["locator_specs"][0]["selector"] == {
        "pointer": "/subproblem_id"
    }


def test_problem_contract_replacement_reprojects_goal_graph_in_same_observation(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract_path = services.run_dir / "contracts" / "problem_contract.json"

    def observe(tool_name, subproblems):
        def handler(_request):
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            contract_path.write_text(
                json.dumps({"subproblems": subproblems}),
                encoding="utf-8",
            )
            return ToolMessage(
                content=json.dumps({"problem_contract_path": str(contract_path)}),
                tool_call_id="call_1",
            )

        middleware.wrap_tool_call(
            _request(tool_name, {"run_id": services.run_id}),
            handler,
        )

    observe(
        "analyze_problem",
        [{"id": "audit", "question_text": "Audit the observations."}],
    )
    first = services.goal_graph_store.current(services.run_id)
    observe(
        "analyze_problem",
        [
            {"id": "audit", "question_text": "Audit the observations."},
            {
                "id": "forecast",
                "question_text": "Forecast demand.",
                "dependencies": ["audit"],
            },
        ],
    )

    current_contract = services.artifact_graph.current(
        services.run_id,
        Path("contracts/problem_contract.json"),
    )
    second = services.goal_graph_store.current(services.run_id)
    assert first is not None and second is not None and current_contract is not None
    file_digest = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    assert second.revision == first.revision + 1
    assert second.source_artifact_id == current_contract.artifact_id
    assert second.source_digest == current_contract.digest == file_digest
    assert second.topological_order() == ("audit", "forecast")


@pytest.mark.parametrize("tool_name", ["write_file", "edit_file"])
def test_filesystem_mutation_observation_reprojects_problem_contract(tmp_path, tool_name):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract_path = services.run_dir / "contracts" / "problem_contract.json"
    contract_path.parent.mkdir(parents=True)
    contract_path.write_text(
        json.dumps(
            {
                "subproblems": [
                    {"id": "audit", "question_text": "Audit observations."}
                ]
            }
        ),
        encoding="utf-8",
    )

    middleware.wrap_tool_call(
        _request(
            tool_name,
            {
                "file_path": "/workspace/contracts/problem_contract.json",
                "content": "replacement" if tool_name == "write_file" else None,
            },
        ),
        lambda _request: ToolMessage(
            content="filesystem mutation completed",
            tool_call_id="call_1",
        ),
    )

    current = services.artifact_graph.current(
        services.run_id,
        Path("contracts/problem_contract.json"),
    )
    graph = services.goal_graph_store.current(services.run_id)
    assert current is not None and graph is not None
    assert graph.source_artifact_id == current.artifact_id
    assert graph.source_digest == current.digest


def test_filesystem_mutation_returns_registered_replacement_artifact(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    relative_path = Path("contracts/models/q2.json")
    contract_path = services.run_dir / relative_path
    contract_path.parent.mkdir(parents=True)
    contract_path.write_text('{"primary_type":"optimization"}', encoding="utf-8")
    original = services.artifact_graph.register_file(
        services.run_id,
        relative_path,
        "model_contract",
        "event_original_model_contract",
        {"goal_id": "q2"},
    )

    def handler(_request):
        contract_path.write_text('{"primary_type":"statistics"}', encoding="utf-8")
        return ToolMessage(
            content="filesystem mutation completed",
            tool_call_id="call_revision_write",
        )

    result = middleware.wrap_tool_call(
        _request(
            "write_file",
            {
                "file_path": "/workspace/contracts/models/q2.json",
                "content": '{"primary_type":"statistics"}',
            },
            call_id="call_revision_write",
        ),
        handler,
    )

    payload = json.loads(result.content)
    replacement = services.artifact_graph.current(services.run_id, relative_path)
    assert replacement is not None
    assert replacement.artifact_id != original.artifact_id
    assert payload["registered_artifacts"] == [
        {
            "artifact_id": replacement.artifact_id,
            "digest": replacement.digest,
            "kind": "model_contract",
            "logical_path": "contracts/models/q2.json",
            "version": 2,
        }
    ]


def test_tool_observation_expands_solution_contract_and_links_native_evidence(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    goal_id = "estimate-demand"
    relative_root = Path("subproblems") / goal_id
    paths = {
        "analysis": relative_root / "analysis.md",
        "model_derivation": relative_root / "model_derivation.md",
        "algorithm": relative_root / "algorithm.md",
        "solver": relative_root / "solver.py",
        "result": relative_root / "result.csv",
        "result_interpretation": relative_root / "result_interpretation.md",
        "symbol_delta": relative_root / "symbol_delta.json",
        "claim_delta": relative_root / "claim_delta.json",
        "solution_contract": relative_root / "solution_contract.json",
    }
    model_path = Path("contracts/models") / f"{goal_id}.json"
    experiment_path = Path("contracts/experiments") / f"{goal_id}.json"
    files = {
        paths["analysis"]: "# Analysis\n\nAudit demand before forecasting.\n",
        paths["model_derivation"]: "# Derivation\n\ny = a + bt.\n",
        paths["algorithm"]: "# Algorithm\n\nFit and validate a rolling forecast.\n",
        paths["solver"]: "print('ok')\n",
        paths["result"]: (
            "subproblem_id,decision,objective_value,estimate,diagnostic\n"
            "estimate-demand,use-linear,0.12,103.5,stable\n"
        ),
        paths["result_interpretation"]: (
            "# Interpretation\n\nThe estimate is 103.5 units.\n"
        ),
        paths["symbol_delta"]: json.dumps(
            [
                {
                    "symbol": "x_demand",
                    "meaning": "forecast demand",
                    "unit": "unit",
                    "source_subproblem_id": goal_id,
                    "first_used_in": paths["model_derivation"].as_posix(),
                    "definition_artifact": paths["symbol_delta"].as_posix(),
                }
            ]
        ),
        paths["claim_delta"]: json.dumps(
            [
                {
                    "claim_id": "estimate-demand-result-supported",
                    "section": "result",
                    "text": "The demand estimate is evidence-bound.",
                    "evidence": [
                        {
                            "kind": "csv",
                            "path": paths["result"].as_posix(),
                            "locator": "row=1",
                        }
                    ],
                    "status": "supported",
                    "confidence": "verified",
                }
            ]
        ),
        paths["solution_contract"]: json.dumps(
            {
                "subproblem_id": goal_id,
                "question_text": "Estimate regional demand.",
                "problem_type": "prediction",
                "dependencies": [],
                "input_artifacts": ["contracts/problem_contract.json"],
                "model_derivation_path": paths["model_derivation"].as_posix(),
                "algorithm_path": paths["algorithm"].as_posix(),
                "solver_path": paths["solver"].as_posix(),
                "result_path": paths["result"].as_posix(),
                "result_interpretation_path": paths[
                    "result_interpretation"
                ].as_posix(),
                "symbol_delta_path": paths["symbol_delta"].as_posix(),
                "claim_delta_path": paths["claim_delta"].as_posix(),
                "status": "complete",
            }
        ),
        model_path: json.dumps({"subproblem_id": goal_id}),
        experiment_path: json.dumps(
            {
                "subproblem_id": goal_id,
                "entrypoint": "solve.py",
                "experiment_to_conclusion_links": [
                    "estimate-demand-result-supported supports conclusion"
                ],
            }
        ),
    }
    for relative_path, content in files.items():
        target = services.run_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    middleware.wrap_tool_call(
        _request("run_experiment", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "model_contract_path": str(services.run_dir / model_path),
                    "experiment_contract_path": str(
                        services.run_dir / experiment_path
                    ),
                    "solution_contract_path": str(
                        services.run_dir / paths["solution_contract"]
                    ),
                }
            ),
            tool_call_id="call_1",
        ),
    )

    current = {
        artifact.logical_path: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
    }
    assert set(paths.values()) <= set(current)
    assert current[paths["result"]].kind == "frozen_result"
    assert current[paths["claim_delta"]].kind == "claim"
    assert current[paths["symbol_delta"]].kind == "symbol_delta"
    assert current[paths["solution_contract"]].kind == "solution_bundle"
    assert current[paths["result"]].metadata["goal_id"] == goal_id
    assert current[paths["result"]].metadata["locator_specs"][0][
        "evidence_role"
    ] == "material_result"
    assert current[paths["claim_delta"]].metadata["claim_ids"] == [
        "estimate-demand-result-supported"
    ]
    assert current[paths["claim_delta"]].metadata["verified"] is True
    symbols = current[paths["symbol_delta"]].metadata["symbols"]
    assert symbols[0]["source_subproblem_id"] == goal_id
    assert symbols[0]["symbol_id"].startswith("symbol_estimate-demand_")
    assert current[paths["solution_contract"]].metadata[
        "experiment_conclusion_links"
    ] == {"estimate-demand-result-supported": "supports"}

    with services.database.connection() as connection:
        dependency_rows = connection.execute(
            """
            SELECT parent.logical_path AS parent_path,
                   child.logical_path AS child_path
            FROM artifact_dependencies AS dependencies
            JOIN artifacts AS parent
              ON parent.artifact_id = dependencies.parent_artifact_id
            JOIN artifacts AS child
              ON child.artifact_id = dependencies.child_artifact_id
            WHERE parent.run_id = ?
            """,
            (services.run_id,),
        ).fetchall()
    dependencies = {
        (row["parent_path"], row["child_path"]) for row in dependency_rows
    }
    assert {
        (model_path.as_posix(), experiment_path.as_posix()),
        (experiment_path.as_posix(), paths["result"].as_posix()),
        (paths["result"].as_posix(), paths["claim_delta"].as_posix()),
        (
            paths["claim_delta"].as_posix(),
            paths["solution_contract"].as_posix(),
        ),
    } <= dependencies


def test_tool_observation_replaces_changed_artifact_and_invalidates_descendants(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    result_path = services.run_dir / "results" / "goal-a.csv"
    claim_path = services.run_dir / "claims" / "goal-a.json"
    section_path = services.run_dir / "paper" / "goal-a.md"
    for path, content in (
        (result_path, "case,value\nbase,1\n"),
        (claim_path, '{"claim":"value is one"}'),
        (section_path, "# Goal A\n\nValue is one.\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    result = services.artifact_graph.register_file(
        services.run_id,
        Path("results/goal-a.csv"),
        "result",
        "event_initial_result",
        {"goal_id": "goal-a"},
    )
    claim = services.artifact_graph.register_file(
        services.run_id,
        Path("claims/goal-a.json"),
        "json",
        "event_initial_claim",
        {"goal_id": "goal-a"},
    )
    section = services.artifact_graph.register_file(
        services.run_id,
        Path("paper/goal-a.md"),
        "markdown",
        "event_initial_section",
        {"goal_id": "goal-a"},
    )
    services.artifact_graph.add_dependency(result.artifact_id, claim.artifact_id)
    services.artifact_graph.add_dependency(claim.artifact_id, section.artifact_id)

    def handler(_request):
        result_path.write_text("case,value\nbase,2\n", encoding="utf-8")
        return ToolMessage(
            content=json.dumps({"result_path": str(result_path)}),
            tool_call_id="call_1",
        )

    middleware.wrap_tool_call(
        _request("run_experiment", {"run_id": services.run_id}),
        handler,
    )

    replacement = services.artifact_graph.current(
        services.run_id,
        Path("results/goal-a.csv"),
    )
    assert replacement is not None
    assert replacement.version == 2
    assert replacement.metadata["goal_id"] == "goal-a"
    assert services.artifact_graph.current(
        services.run_id,
        Path("claims/goal-a.json"),
    ).state is ArtifactState.STALE
    assert services.artifact_graph.current(
        services.run_id,
        Path("paper/goal-a.md"),
    ).state is ArtifactState.STALE
    assert "artifact.replaced" in [
        event.event_type for event in services.event_ledger.list_after(services.run_id)
    ]


def test_tool_observation_reregisters_post_tool_artifact_invalidated_mid_transaction(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    parent_relative = Path("analysis/goal-a.md")
    child_relative = Path("claims/goal-a.json")
    parent_path = services.run_dir / parent_relative
    child_path = services.run_dir / child_relative
    parent_path.parent.mkdir(parents=True)
    child_path.parent.mkdir(parents=True)
    parent_path.write_text("version one", encoding="utf-8")
    child_path.write_text('{"version":1}', encoding="utf-8")
    parent = services.artifact_graph.register_file(
        services.run_id,
        parent_relative,
        "markdown",
        "event_initial_parent",
    )
    child = services.artifact_graph.register_file(
        services.run_id,
        child_relative,
        "json",
        "event_initial_child",
    )
    services.artifact_graph.add_dependency(parent.artifact_id, child.artifact_id)

    def handler(_request):
        child_path.write_text('{"version":2}', encoding="utf-8")
        services.artifact_graph.register_replacement(
            services.run_id,
            child_relative,
            "json",
            "event_inner_child",
            "inner tool replaced child",
            expected_artifact_id=child.artifact_id,
            expected_version=child.version,
        )
        parent_path.write_text("version two", encoding="utf-8")
        return ToolMessage(
            content=json.dumps(
                {
                    "artifact_paths": [
                        str(parent_path),
                        str(child_path),
                    ]
                }
            ),
            tool_call_id="call_1",
        )

    middleware.wrap_tool_call(
        _request("run_experiment", {"run_id": services.run_id}),
        handler,
    )

    current = {
        artifact.logical_path: artifact
        for artifact in services.artifact_graph.list_current(services.run_id)
    }
    assert current[parent_relative].state is ArtifactState.VALID
    assert current[child_relative].state is ArtifactState.VALID
    assert current[child_relative].version == 3


def test_tool_observation_stabilizes_child_that_sorts_before_changed_parent(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    experiment_relative = Path("contracts/experiments/q1.json")
    model_relative = Path("contracts/models/q1.json")
    experiment_path = services.run_dir / experiment_relative
    model_path = services.run_dir / model_relative
    experiment_path.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    experiment_path.write_text(
        '{"subproblem_id":"q1","validation_checks":["valid"]}',
        encoding="utf-8",
    )
    model_path.write_text(
        '{"subproblem_id":"q1","algorithm":"old"}',
        encoding="utf-8",
    )
    model = services.artifact_graph.register_file(
        services.run_id,
        model_relative,
        "model_contract",
        "event_initial_model",
        {"goal_id": "q1"},
    )
    experiment = services.artifact_graph.register_file(
        services.run_id,
        experiment_relative,
        "experiment_contract",
        "event_initial_experiment",
        {"goal_id": "q1"},
    )
    services.artifact_graph.add_dependency(model.artifact_id, experiment.artifact_id)

    def handler(_request):
        model_path.write_text(
            '{"subproblem_id":"q1","algorithm":"new"}',
            encoding="utf-8",
        )
        return ToolMessage(
            content=json.dumps(
                {
                    "model_contract_paths": {"q1": str(model_path)},
                    "experiment_contract_paths": {"q1": str(experiment_path)},
                }
            ),
            tool_call_id="call_stabilize_order",
        )

    middleware.wrap_tool_call(
        _request("run_experiment", {"run_id": services.run_id}),
        handler,
    )

    current_model = services.artifact_graph.current(services.run_id, model_relative)
    current_experiment = services.artifact_graph.current(
        services.run_id,
        experiment_relative,
    )
    assert current_model is not None and current_model.state is ArtifactState.VALID
    assert current_model.version == 2
    assert current_experiment is not None
    assert current_experiment.state is ArtifactState.VALID
    assert current_experiment.version == 2


def test_tool_observation_rejects_stale_concurrent_writer_without_last_write_wins(
    tmp_path,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    path = services.run_dir / "results" / "goal-a.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"version":1}', encoding="utf-8")
    original = services.artifact_graph.register_file(
        services.run_id,
        Path("results/goal-a.json"),
        "json",
        "event_initial",
        {"goal_id": "goal-a"},
    )
    accepted = None

    def handler(_request):
        nonlocal accepted
        path.write_text('{"version":2}', encoding="utf-8")
        accepted, _ = services.artifact_graph.register_replacement(
            services.run_id,
            original.logical_path,
            original.kind,
            "event_concurrent_winner",
            "another revision task committed first",
            expected_artifact_id=original.artifact_id,
            expected_version=original.version,
        )
        path.write_text('{"version":3}', encoding="utf-8")
        return ToolMessage(
            content=json.dumps({"result_path": str(path)}),
            tool_call_id="call_1",
        )

    with pytest.raises(ArtifactVersionConflict):
        middleware.wrap_tool_call(
            _request("run_experiment", {"run_id": services.run_id}),
            handler,
        )

    assert accepted is not None
    assert services.artifact_graph.current(
        services.run_id,
        original.logical_path,
    ) == accepted
    assert hashlib.sha256(path.read_bytes()).hexdigest() == accepted.digest
    assert [
        event.event_type
        for event in _events(services, "tool.completed", "tool.failed")
    ][-1] == "tool.failed"


def test_tool_observation_rejects_outside_private_and_symlinked_files(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    allowed = services.run_dir / "results" / "allowed.json"
    private = services.runtime_dir / "private.json"
    outside = tmp_path / "outside.json"
    link = services.run_dir / "results" / "outside-link.json"
    allowed.parent.mkdir(parents=True)
    allowed.write_text("{}", encoding="utf-8")
    private.write_text("{}", encoding="utf-8")
    outside.write_text("{}", encoding="utf-8")
    link.symlink_to(outside)

    middleware.wrap_tool_call(
        _request("analyze_problem", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "allowed": str(allowed),
                    "private": str(private),
                    "outside": str(outside),
                    "symlink": str(link),
                }
            ),
            tool_call_id="call_1",
        ),
    )

    artifacts = services.artifact_graph.list_current(services.run_id)
    assert [item.logical_path.as_posix() for item in artifacts] == [
        "results/allowed.json"
    ]
    completed = _events(services, "tool.completed")[-1]
    assert completed.payload["rejected_artifact_count"] == 3
    assert set(completed.payload["rejected_artifact_reasons"]) == {
        "outside_run",
        "private_runtime",
        "symlink",
    }
    serialized = json.dumps(completed.payload)
    assert str(outside) not in serialized
    assert ".runtime" not in serialized


def test_tool_observation_redacts_secrets_and_keeps_status_unchanged(tmp_path):
    services = _services(tmp_path)
    services.transition_status(RuntimeStatus.RUNNING, "test")
    middleware = NativeToolObservationMiddleware(services)

    middleware.wrap_tool_call(
        _request(
            "retrieve_evidence",
            {
                "run_id": services.run_id,
                "api_key": "sk-input-secret",
                "query": "Authorization: Bearer hidden-token",
            },
        ),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "api_key": "sk-output-secret",
                    "message": "Authorization: Bearer output-token",
                    "status": "completed",
                }
            ),
            tool_call_id="call_1",
        ),
    )

    assert services.event_ledger.project_status(services.run_id) == RuntimeStatus.RUNNING
    serialized = json.dumps(
        [event.payload for event in _events(services, "tool.started", "tool.completed")]
    )
    assert "sk-input-secret" not in serialized
    assert "hidden-token" not in serialized
    assert "sk-output-secret" not in serialized
    assert "output-token" not in serialized
    assert "[REDACTED]" in serialized


def test_tool_observation_records_failure_without_changing_status(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)

    with pytest.raises(RuntimeError, match="solver exited"):
        middleware.wrap_tool_call(
            _request("run_experiment", {"run_id": services.run_id}),
            lambda _request: (_ for _ in ()).throw(RuntimeError("solver exited")),
        )

    assert [
        event.event_type
        for event in _events(
            services,
            "tool.started",
            "tool.completed",
            "tool.failed",
        )
    ] == ["tool.started", "tool.failed"]
    assert services.event_ledger.project_status(services.run_id) == RuntimeStatus.PENDING


@pytest.mark.parametrize("tool_name", ["retrieve_evidence", "edit_file"])
def test_tool_observation_serializes_shared_artifact_writes(tmp_path, tool_name):
    services = _services(tmp_path)
    evidence_path = services.run_dir / "evidence_notes.md"
    evidence_path.write_text("# Initial evidence\n", encoding="utf-8")
    services.artifact_graph.register_file(
        services.run_id,
        Path("evidence_notes.md"),
        "markdown",
        "event_initial_evidence",
    )
    first_middleware = NativeToolObservationMiddleware(services)
    second_middleware = NativeToolObservationMiddleware(services)
    first_entered = Event()
    second_entered = Event()
    allow_first_to_finish = Event()

    def invoke(index, middleware):
        def handler(_request):
            if index == 1:
                first_entered.set()
                assert allow_first_to_finish.wait(timeout=2)
            else:
                second_entered.set()
            evidence_path.write_text(f"# Evidence {index}\n", encoding="utf-8")
            return ToolMessage(
                content=json.dumps({"evidence_notes_path": str(evidence_path)}),
                tool_call_id=f"call_retrieve_{index}",
            )

        arguments = {
            "run_id": services.run_id,
            "query": f"query {index}",
        }
        if tool_name == "edit_file":
            arguments = {
                "file_path": "/workspace/evidence_notes.md",
                "old_string": f"Evidence {index - 1}",
                "new_string": f"Evidence {index}",
            }
        return middleware.wrap_tool_call(
            _request(
                tool_name,
                arguments,
                call_id=f"call_retrieve_{index}",
            ),
            handler,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(invoke, 1, first_middleware)
        assert first_entered.wait(timeout=2)
        second = executor.submit(invoke, 2, second_middleware)
        second_overlapped_first = second_entered.wait(timeout=0.2)
        allow_first_to_finish.set()
        results = [first.result(timeout=2), second.result(timeout=2)]

    current = services.artifact_graph.current(
        services.run_id,
        Path("evidence_notes.md"),
    )
    assert second_overlapped_first is False
    assert [result.status for result in results] == ["success", "success"]
    assert current is not None and current.version == 3
    assert evidence_path.read_text(encoding="utf-8") == "# Evidence 2\n"


def test_tool_observation_does_not_register_paths_from_failed_result(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    result_path = services.run_dir / "results" / "failed.csv"
    result_path.parent.mkdir(parents=True)
    result_path.write_text("case,value\nbase,1\n", encoding="utf-8")

    result = middleware.wrap_tool_call(
        _request("run_experiment", {"run_id": services.run_id}),
        lambda _request: ToolMessage(
            content=json.dumps(
                {
                    "success": False,
                    "execution_status": "failed",
                    "result_paths": [str(result_path)],
                    "stderr": "solver exited with code 1",
                }
            ),
            tool_call_id="call_1",
        ),
    )

    assert json.loads(result.content)["success"] is False
    assert services.artifact_graph.list_current(services.run_id) == []
    events = _events(services, "tool.started", "tool.completed", "tool.failed")
    assert [event.event_type for event in events] == ["tool.started", "tool.failed"]
    assert events[-1].payload["phase"] == "result"
    assert events[-1].payload["message"] == "solver exited with code 1"


def test_tool_observation_rejects_header_only_frozen_result(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    goal_id = "estimate-demand"
    root = services.run_dir / "subproblems" / goal_id
    result_path = root / "result.csv"
    contract_path = root / "solution_contract.json"
    root.mkdir(parents=True)
    result_path.write_text("subproblem_id,estimate\n", encoding="utf-8")
    contract_path.write_text(
        json.dumps(
            {
                "subproblem_id": goal_id,
                "result_path": result_path.relative_to(services.run_dir).as_posix(),
                "status": "complete",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="at least one data row"):
        middleware.wrap_tool_call(
            _request("run_experiment", {"run_id": services.run_id}),
            lambda _request: ToolMessage(
                content=json.dumps(
                    {
                        "success": True,
                        "solution_contract_path": str(contract_path),
                    }
                ),
                tool_call_id="call_1",
            ),
        )

    assert services.artifact_graph.list_current(services.run_id) == []
    assert [
        event.event_type
        for event in _events(services, "tool.started", "tool.completed", "tool.failed")
    ] == ["tool.started", "tool.failed"]


def test_result_projection_uses_a_unique_csv_row_key(tmp_path):
    result_path = tmp_path / "q1_result.csv"
    result_path.write_text(
        "subproblem_id,record_id,region,week,estimate\n"
        "q1,r1,north,1,10\n"
        "q1,r2,north,2,11\n"
        "q1,r3,south,1,12\n",
        encoding="utf-8",
    )

    metadata = _csv_evidence_metadata(result_path, "q1", require_rows=True)
    selector = metadata["locator_specs"][0]["selector"]
    assert selector["row_key_column"] == "record_id"
    assert selector["row_key"] == "r1"


def test_tool_observation_supports_async_agent_execution(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    path = services.run_dir / "results" / "async.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    request = _request("run_experiment", {"run_id": services.run_id})

    async def run():
        async def handler(_request):
            return ToolMessage(
                content=json.dumps({"result_path": str(path)}),
                tool_call_id="call_1",
            )

        return await middleware.awrap_tool_call(request, handler)

    result = asyncio.run(run())

    assert "result_path" in result.content
    artifact = services.artifact_graph.current(
        services.run_id,
        Path("results/async.json"),
    )
    assert artifact is not None
    assert [
        event.event_type
        for event in _events(
            services,
            "tool.started",
            "tool.completed",
            "artifact.versioned",
        )
    ] == ["tool.started", "tool.completed", "artifact.versioned"]


def test_observation_transaction_rolls_back_completion_when_registration_fails(
    tmp_path,
    monkeypatch,
):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    path = services.run_dir / "results" / "q1.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        services.artifact_graph,
        "_register_file_in_transaction",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("registration failed")
        ),
    )

    with pytest.raises(RuntimeError, match="registration failed"):
        middleware.wrap_tool_call(
            _request("run_experiment", {"run_id": services.run_id}),
            lambda _request: ToolMessage(
                content=json.dumps({"result_path": str(path)}),
                tool_call_id="call_1",
            ),
        )

    assert services.artifact_graph.list_current(services.run_id) == []
    event_types = [
        event.event_type
        for event in _events(
            services,
            "tool.started",
            "tool.completed",
            "tool.failed",
            "artifact.versioned",
        )
    ]
    assert event_types == ["tool.started", "tool.failed"]


def test_tool_observation_passes_unmanaged_tools_without_scheduling_state(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    response = ToolMessage(content="ok", tool_call_id="call_1")

    assert middleware.wrap_tool_call(
        _request("task", {"description": "{}"}),
        lambda _request: response,
    ) is response
    assert not hasattr(middleware, "stage_index")
    assert not hasattr(middleware, "expected_next_tool")
    assert _events(services, "tool.started", "tool.completed") == []
