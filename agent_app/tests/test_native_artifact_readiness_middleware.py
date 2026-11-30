from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from agent_app.deepagent.native_middleware import NativeArtifactReadinessMiddleware
from agent_app.runtime import GoalEnvelope, RuntimeStatus, bootstrap_runtime


RUN_ID = "run_native_readiness"


def _services(tmp_path):
    return bootstrap_runtime(
        RUN_ID,
        tmp_path / RUN_ID,
        GoalEnvelope(
            run_id=RUN_ID,
            objective="Produce verified artifacts",
            acceptance_criteria=["Readiness gaps are repaired"],
        ),
    )


def _request(name: str, args: dict | None = None, call_id: str = "call_1"):
    return SimpleNamespace(
        tool_call={
            "name": name,
            "args": {"run_id": RUN_ID} if args is None else args,
            "id": call_id,
            "type": "tool_call",
        }
    )


def _events(services, event_type):
    return [
        event
        for event in services.event_ledger.list_after(RUN_ID)
        if event.event_type == event_type
    ]


def _register(services, relative_path: str):
    path = services.run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return services.artifact_graph.register_file(
        RUN_ID,
        Path(relative_path),
        "test",
        f"event_{relative_path.replace('/', '_')}",
    )


def test_readiness_middleware_rejects_ineligible_tool_without_calling_handler(tmp_path):
    services = _services(tmp_path)
    middleware = NativeArtifactReadinessMiddleware(services)
    handler_called = False

    def handler(_request):
        nonlocal handler_called
        handler_called = True
        raise AssertionError("ineligible tool must not execute")

    result = middleware.wrap_tool_call(_request("plan_model"), handler)
    payload = json.loads(result.content)

    assert handler_called is False
    assert result.status == "error"
    assert payload["ok"] is False
    assert payload["code"] == "precondition_missing"
    assert payload["repairable"] is True
    assert set(payload["precondition_report"]["missing_conditions"]) == {
        "problem_contract",
        "data_audit",
        "evidence_notes",
    }
    rejected = _events(services, "tool.precondition_rejected")
    assert len(rejected) == 1
    assert rejected[0].payload["tool"] == "plan_model"
    assert services.event_ledger.project_status(RUN_ID) == RuntimeStatus.PENDING


def test_readiness_middleware_forwards_eligible_request_unchanged(tmp_path):
    services = _services(tmp_path)
    for path in (
        "contracts/problem_contract.json",
        "data_audit.md",
        "evidence_notes.md",
    ):
        _register(services, path)
    middleware = NativeArtifactReadinessMiddleware(services)
    request = _request("plan_model")
    response = ToolMessage(content="ok", tool_call_id="call_1")
    seen = []

    result = middleware.wrap_tool_call(
        request,
        lambda forwarded: seen.append(forwarded) or response,
    )

    assert result is response
    assert seen == [request]
    assert _events(services, "tool.precondition_rejected") == []
    assert not hasattr(middleware, "next_tool")
    assert not hasattr(middleware, "stage_index")
    assert not hasattr(middleware, "expected_next_tool")


def test_readiness_middleware_allows_ingestion_without_prior_artifacts(tmp_path):
    services = _services(tmp_path)
    middleware = NativeArtifactReadinessMiddleware(services)
    response = ToolMessage(content="ingested", tool_call_id="call_ingest")

    result = middleware.wrap_tool_call(
        _request("ingest_inputs", call_id="call_ingest"),
        lambda _request: response,
    )

    assert result is response


def test_readiness_middleware_rejects_duplicate_ingestion(tmp_path):
    services = _services(tmp_path)
    _register(services, "contracts/problem_contract.json")
    middleware = NativeArtifactReadinessMiddleware(services)
    called = False

    def handler(_request):
        nonlocal called
        called = True
        return ToolMessage(content="wrong", tool_call_id="call_ingest_again")

    result = middleware.wrap_tool_call(
        _request("ingest_inputs", call_id="call_ingest_again"),
        handler,
    )
    payload = json.loads(result.content)

    assert called is False
    assert payload["code"] == "inputs_already_ingested"
    assert payload["repairable"] is False


def test_readiness_middleware_passes_unregistered_native_tools(tmp_path):
    services = _services(tmp_path)
    middleware = NativeArtifactReadinessMiddleware(services)
    response = ToolMessage(content="delegated", tool_call_id="call_task")

    result = middleware.wrap_tool_call(
        _request("task", {"description": "{}"}, "call_task"),
        lambda _request: response,
    )

    assert result is response
    assert _events(services, "tool.precondition_rejected") == []


def test_readiness_middleware_supports_async_rejection_and_forwarding(tmp_path):
    services = _services(tmp_path)
    middleware = NativeArtifactReadinessMiddleware(services)
    called = []

    async def run():
        async def rejecting_handler(_request):
            called.append("rejected")
            return ToolMessage(content="wrong", tool_call_id="call_rejected")

        rejected = await middleware.awrap_tool_call(
            _request("review_submission", call_id="call_rejected"),
            rejecting_handler,
        )

        async def allowed_handler(request):
            called.append(request)
            return ToolMessage(content="ok", tool_call_id="call_ingest")

        request = _request("ingest_inputs", call_id="call_ingest")
        allowed = await middleware.awrap_tool_call(request, allowed_handler)
        return rejected, allowed, request

    rejected, allowed, request = asyncio.run(run())

    assert json.loads(rejected.content)["code"] == "precondition_missing"
    assert allowed.content == "ok"
    assert called == [request]
