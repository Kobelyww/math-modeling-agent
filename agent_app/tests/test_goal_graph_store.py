from __future__ import annotations

from pathlib import Path

import pytest

from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.goal_graph import (
    GoalGraph,
    GoalGraphStore,
    GoalGraphStoreConflict,
    GoalNode,
)


RUN_ID = "run_goal_store"
DIGEST = "a" * 64


def _graph(revision: int = 1, *, objective: str = "Forecast demand") -> GoalGraph:
    return GoalGraph(
        run_id=RUN_ID,
        revision=revision,
        source_artifact_id=f"artifact_problem_v{revision}",
        source_digest=chr(96 + revision) * 64,
        nodes=[
            GoalNode(
                goal_id="forecast-demand",
                title="Demand forecast",
                objective=objective,
                dependencies=[],
                required_data=[Path("inputs/history.csv")],
                acceptance_criteria=["Held-out error is reported"],
                expected_artifacts=[Path("results/demand.csv")],
            )
        ],
    )


def _store(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    return GoalGraphStore(database, events), database, events


def test_goal_graph_store_round_trips_and_survives_reopen(tmp_path):
    store, database, events = _store(tmp_path)
    graph = _graph()

    saved = store.save(graph)
    reopened = GoalGraphStore(RuntimeDatabase(database.path), EventLedger(RuntimeDatabase(database.path)))

    assert saved == graph
    assert reopened.current(RUN_ID) == graph
    assert reopened.get(RUN_ID, 1) == graph
    assert reopened.versions(RUN_ID) == (1,)
    versioned = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type == "goal_graph.versioned"
    ]
    assert len(versioned) == 1
    assert versioned[0].payload == {
        "revision": 1,
        "digest": graph.digest,
        "node_count": 1,
        "source_artifact_id": "artifact_problem_v1",
        "source_digest": "a" * 64,
    }


def test_goal_graph_store_exact_replay_is_idempotent(tmp_path):
    store, _, events = _store(tmp_path)
    graph = _graph()

    first = store.save(graph)
    second = store.save(graph)

    assert second == first
    assert store.versions(RUN_ID) == (1,)
    assert len(
        [
            event
            for event in events.list_after(RUN_ID)
            if event.event_type == "goal_graph.versioned"
        ]
    ) == 1


def test_goal_graph_store_rejects_conflicting_same_revision(tmp_path):
    store, _, _ = _store(tmp_path)
    store.save(_graph())

    with pytest.raises(GoalGraphStoreConflict, match="revision 1 already exists"):
        store.save(_graph(objective="Conflicting objective"))


def test_goal_graph_store_requires_first_revision_one_and_strict_increment(tmp_path):
    store, _, _ = _store(tmp_path)
    with pytest.raises(GoalGraphStoreConflict, match="first revision must be 1"):
        store.save(_graph(revision=2))

    store.save(_graph())
    with pytest.raises(GoalGraphStoreConflict, match="next revision must be 2"):
        store.save(_graph(revision=3))

    second = store.save(_graph(revision=2, objective="Forecast with new evidence"))
    assert second.revision == 2
    assert store.current(RUN_ID) == second
    assert store.versions(RUN_ID) == (1, 2)


def test_goal_graph_store_returns_none_for_unknown_run_or_revision(tmp_path):
    store, _, _ = _store(tmp_path)

    assert store.current("unknown-run") is None
    assert store.get(RUN_ID, 99) is None
    assert store.versions("unknown-run") == ()
