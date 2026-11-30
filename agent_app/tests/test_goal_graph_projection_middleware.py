from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from agent_app.deepagent.native_middleware import NativeToolObservationMiddleware
from agent_app.runtime import GoalEnvelope, bootstrap_runtime


RUN_ID = "run_goal_projection"


def _services(tmp_path, run_id: str = RUN_ID):
    return bootstrap_runtime(
        run_id,
        tmp_path / run_id,
        GoalEnvelope(
            run_id=run_id,
            objective="Solve every supplied subproblem",
            acceptance_criteria=["All goal nodes are verified"],
        ),
    )


def _request(call_id: str = "call_analyze"):
    return SimpleNamespace(
        tool_call={
            "name": "analyze_problem",
            "args": {"run_id": RUN_ID, "question": "problem"},
            "id": call_id,
            "type": "tool_call",
        }
    )


def _contract(*, with_second: bool = False, cyclic: bool = False):
    first_dependencies = ["evaluate-plan"] if cyclic else []
    subproblems = [
        {
            "subproblem_id": "build-plan",
            "question_text": "Build a feasible plan",
            "dependencies": first_dependencies,
            "required_tables": [],
            "required_data_files": [],
            "expected_outputs": ["results/plan.csv"],
        }
    ]
    if with_second or cyclic:
        subproblems.append(
            {
                "subproblem_id": "evaluate-plan",
                "question_text": "Evaluate the plan",
                "dependencies": ["build-plan"],
                "required_tables": [],
                "required_data_files": [],
                "expected_outputs": ["results/evaluation.csv"],
            }
        )
    return {"title": "Neutral planning problem", "subproblems": subproblems}


def _invoke(middleware, services, contract, call_id="call_analyze"):
    path = services.run_dir / "contracts" / "problem_contract.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contract), encoding="utf-8")
    result = ToolMessage(
        content=json.dumps({"problem_contract_path": str(path)}),
        tool_call_id=call_id,
    )
    return middleware.wrap_tool_call(_request(call_id), lambda _request: result)


def _events(services, event_type):
    return [
        event
        for event in services.event_ledger.list_after(services.run_id)
        if event.event_type == event_type
    ]


def test_bootstrap_exposes_goal_graph_store_on_the_runtime_database(tmp_path):
    services = _services(tmp_path)

    assert services.goal_graph_store.database.path == services.database.path
    assert services.goal_graph_store.current(RUN_ID) is None


def test_analyze_problem_observation_projects_goal_graph_transactionally(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)

    _invoke(middleware, services, _contract())

    graph = services.goal_graph_store.current(RUN_ID)
    assert graph is not None
    assert graph.revision == 1
    assert [node.goal_id for node in graph.nodes] == ["build-plan"]
    artifact = services.artifact_graph.current(
        RUN_ID,
        Path("contracts/problem_contract.json"),
    )
    assert artifact is not None
    assert graph.source_artifact_id == artifact.artifact_id
    assert graph.source_digest == artifact.digest
    assert len(_events(services, "goal_graph.versioned")) == 1


def test_unchanged_contract_replay_keeps_one_goal_graph_revision(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)
    contract = _contract()

    _invoke(middleware, services, contract, "call_first")
    _invoke(middleware, services, contract, "call_replay")

    assert services.goal_graph_store.versions(RUN_ID) == (1,)
    assert len(_events(services, "goal_graph.versioned")) == 1


def test_changed_problem_contract_creates_exactly_one_next_graph_revision(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)

    _invoke(middleware, services, _contract(), "call_first")
    _invoke(middleware, services, _contract(with_second=True), "call_second")

    graph = services.goal_graph_store.current(RUN_ID)
    assert graph is not None
    assert graph.revision == 2
    assert [node.goal_id for node in graph.nodes] == ["build-plan", "evaluate-plan"]
    assert services.goal_graph_store.versions(RUN_ID) == (1, 2)


def test_invalid_projected_graph_rolls_back_completion_artifact_and_graph(tmp_path):
    services = _services(tmp_path)
    middleware = NativeToolObservationMiddleware(services)

    result = _invoke(middleware, services, _contract(cyclic=True))
    payload = json.loads(result.content)

    assert result.status == "error"
    assert payload["code"] == "invalid_problem_decomposition"
    assert payload["repairable"] is True
    assert "cycle" in payload["message"]
    assert services.goal_graph_store.current(RUN_ID) is None
    assert services.artifact_graph.list_current(RUN_ID) == []
    assert _events(services, "tool.completed") == []
    assert _events(services, "artifact.versioned") == []
    assert _events(services, "goal_graph.versioned") == []
    assert len(_events(services, "tool.failed")) == 1
