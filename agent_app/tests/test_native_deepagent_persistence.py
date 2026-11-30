from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from agent_app.deepagent.native_persistence import (
    NativePersistence,
    NativePersistenceError,
)


class CounterState(TypedDict):
    count: int


def _counter_graph(checkpointer):
    builder = StateGraph(CounterState)
    builder.add_node("increment", lambda state: {"count": state["count"] + 1})
    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)
    return builder.compile(checkpointer=checkpointer)


def test_native_persistence_survives_close_and_reopen(tmp_path):
    runtime_dir = tmp_path / "run" / ".runtime"

    with NativePersistence.open(runtime_dir) as persistence:
        config = persistence.thread_config("run_native")
        graph = _counter_graph(persistence.checkpointer)
        assert graph.invoke({"count": 1}, config)["count"] == 2
        persistence.store.put(
            ("approved_memory", "run_native"),
            "preference",
            {"language": "zh-CN"},
        )

    with NativePersistence.open(runtime_dir) as reopened:
        config = reopened.thread_config("run_native")
        checkpoint = reopened.checkpointer.get(config)
        memory = reopened.store.get(
            ("approved_memory", "run_native"),
            "preference",
        )

    assert checkpoint is not None
    assert checkpoint["channel_values"]["count"] == 2
    assert memory is not None
    assert memory.value == {"language": "zh-CN"}


def test_native_persistence_configures_sqlite_and_strict_serializer(tmp_path):
    runtime_dir = tmp_path / "run" / ".runtime"

    with NativePersistence.open(runtime_dir) as persistence:
        checkpointer_connection = persistence.checkpointer.conn
        store_connection = persistence.store.conn

        assert checkpointer_connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert store_connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert checkpointer_connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert store_connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert checkpointer_connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert store_connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert persistence.checkpointer.serde.pickle_fallback is False


def test_native_persistence_setup_is_idempotent_and_files_stay_private(tmp_path):
    run_dir = tmp_path / "run"
    runtime_dir = run_dir / ".runtime"

    with NativePersistence.open(runtime_dir):
        pass
    with NativePersistence.open(runtime_dir):
        pass

    files = [path for path in runtime_dir.rglob("*") if path.is_file()]
    assert {path.name for path in files} >= {
        "checkpoints.sqlite3",
        "store.sqlite3",
    }
    assert all(path.resolve().is_relative_to(runtime_dir.resolve()) for path in files)


def test_native_persistence_rejects_symlinked_runtime_directory(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    runtime_dir = run_dir / ".runtime"
    runtime_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(NativePersistenceError, match="symlink"):
        with NativePersistence.open(runtime_dir):
            pass


@pytest.mark.parametrize("run_id", ["", " ", "run/unsafe", "../run"])
def test_native_persistence_rejects_invalid_thread_ids(tmp_path, run_id):
    with NativePersistence.open(tmp_path / ".runtime") as persistence:
        with pytest.raises(ValueError, match="run_id"):
            persistence.thread_config(run_id)


def test_native_persistence_thread_config_is_stable(tmp_path):
    with NativePersistence.open(tmp_path / ".runtime") as persistence:
        first = persistence.thread_config("run_native")
        second = persistence.thread_config("run_native")

    assert first == second == {"configurable": {"thread_id": "run_native"}}
