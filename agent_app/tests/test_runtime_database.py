from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from agent_app.runtime.database import RuntimeDatabase, canonical_json


EXPECTED_TABLES = {
    "runtime_schema",
    "events",
    "artifacts",
    "artifact_dependencies",
    "budgets",
    "budget_reservations",
    "steering",
    "context_manifests",
    "tool_executions",
    "goal_graph_versions",
    "optimization_objectives",
    "candidate_ideas",
    "experiment_trials",
    "best_experiment_versions",
    "review_rubrics",
    "review_rounds",
    "review_packets",
    "review_cases",
    "review_attempts",
    "reviewer_verdicts",
    "review_panel_results",
    "arbitration_verdicts",
    "revision_tasks",
    "source_snapshots",
    "final_verifications",
    "research_phase_attempts",
    "research_acceptance_verdicts",
}


def _create_v1_database(path):
    database = RuntimeDatabase(path)
    with database.transaction() as connection:
        connection.execute(
            """
            CREATE TABLE runtime_schema (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        RuntimeDatabase._apply_schema_v1(connection)
        connection.execute(
            "INSERT INTO runtime_schema(version, applied_at) VALUES (1, ?)",
            ("2026-07-21T00:00:00+00:00",),
        )
    return database


def _create_v2_database(path):
    database = RuntimeDatabase(path)
    with database.transaction() as connection:
        connection.execute(
            """
            CREATE TABLE runtime_schema (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        RuntimeDatabase._apply_schema_v1(connection)
        RuntimeDatabase._apply_schema_v2(connection)
        connection.executemany(
            "INSERT INTO runtime_schema(version, applied_at) VALUES (?, ?)",
            [
                (1, "2026-07-21T00:00:00+00:00"),
                (2, "2026-07-21T00:01:00+00:00"),
            ],
        )
    return database


def _create_v3_database(path):
    database = RuntimeDatabase(path)
    with database.transaction() as connection:
        connection.execute(
            """
            CREATE TABLE runtime_schema (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        RuntimeDatabase._apply_schema_v1(connection)
        RuntimeDatabase._apply_schema_v2(connection)
        RuntimeDatabase._apply_schema_v3(connection)
        connection.executemany(
            "INSERT INTO runtime_schema(version, applied_at) VALUES (?, ?)",
            [
                (1, "2026-07-21T00:00:00+00:00"),
                (2, "2026-07-21T00:01:00+00:00"),
                (3, "2026-07-21T00:02:00+00:00"),
            ],
        )
    return database


def test_runtime_database_enables_wal_foreign_keys_and_busy_timeout(tmp_path):
    database = RuntimeDatabase(tmp_path / ".runtime" / "runtime.sqlite3")
    database.initialize()

    with database.connection() as connection:
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_keys").fetchone()[0]
        busy_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]

    assert journal_mode.lower() == "wal"
    assert foreign_keys == 1
    assert busy_timeout == 5000


def test_runtime_database_serializes_connection_lifecycles(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    first_entered = Event()
    release_first = Event()
    second_entered = Event()

    def hold_first_connection():
        with database.connection():
            first_entered.set()
            assert release_first.wait(timeout=2.0)

    def open_second_connection():
        assert first_entered.wait(timeout=2.0)
        with database.connection():
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(hold_first_connection)
        second = executor.submit(open_second_connection)
        try:
            assert first_entered.wait(timeout=2.0)
            assert not second_entered.wait(timeout=0.2)
        finally:
            release_first.set()
        assert second_entered.wait(timeout=2.0)
        first.result(timeout=2.0)
        second.result(timeout=2.0)


def test_runtime_database_migration_is_idempotent_across_instances(tmp_path):
    path = tmp_path / "runtime.sqlite3"

    RuntimeDatabase(path).initialize()
    RuntimeDatabase(path).initialize()

    database = RuntimeDatabase(path)
    with database.connection() as connection:
        versions = [row[0] for row in connection.execute("SELECT version FROM runtime_schema")]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }

    assert versions == [1, 2, 3, 4]
    assert tables == EXPECTED_TABLES


def test_runtime_database_upgrades_existing_v1_database(tmp_path):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v1_database(path)

    database.initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        goal_graph_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'goal_graph_versions'"
        ).fetchone()
    assert versions == [1, 2, 3, 4]
    assert goal_graph_table[0] == "goal_graph_versions"


def test_runtime_database_upgrades_existing_v2_database_to_v3(tmp_path):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v2_database(path)

    database.initialize()
    RuntimeDatabase(path).initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }

    assert versions == [1, 2, 3, 4]
    assert tables == EXPECTED_TABLES


def test_runtime_database_upgrades_existing_v3_database_to_v4(tmp_path):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v3_database(path)

    database.initialize()
    RuntimeDatabase(path).initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }

    assert versions == [1, 2, 3, 4]
    assert tables == EXPECTED_TABLES


def test_runtime_database_rolls_back_failed_transaction(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()

    with pytest.raises(RuntimeError, match="stop"):
        with database.transaction() as connection:
            connection.execute(
                "INSERT INTO runtime_schema(version, applied_at) VALUES (?, ?)",
                (99, "2026-07-21T00:00:00+00:00"),
            )
            raise RuntimeError("stop")

    with database.connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM runtime_schema WHERE version = 99"
        ).fetchone()[0] == 0


def test_runtime_database_rolls_back_failed_schema_migration(tmp_path, monkeypatch):
    path = tmp_path / "runtime.sqlite3"
    original = RuntimeDatabase._apply_schema_v1

    def fail_after_schema(connection):
        original(connection)
        raise RuntimeError("migration interrupted")

    monkeypatch.setattr(
        RuntimeDatabase,
        "_apply_schema_v1",
        staticmethod(fail_after_schema),
    )

    with pytest.raises(RuntimeError, match="migration interrupted"):
        RuntimeDatabase(path).initialize()

    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }

    assert tables == set()


def test_runtime_database_preserves_v1_when_v2_migration_fails(tmp_path, monkeypatch):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v1_database(path)
    original = RuntimeDatabase._apply_schema_v2

    def fail_after_schema(connection):
        original(connection)
        raise RuntimeError("v2 migration interrupted")

    monkeypatch.setattr(
        RuntimeDatabase,
        "_apply_schema_v2",
        staticmethod(fail_after_schema),
    )

    with pytest.raises(RuntimeError, match="v2 migration interrupted"):
        database.initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        v2_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'goal_graph_versions'"
        ).fetchone()
    assert versions == [1]
    assert v2_table is None


def test_runtime_database_preserves_v2_when_v3_migration_fails(tmp_path, monkeypatch):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v2_database(path)
    original = RuntimeDatabase._apply_schema_v3

    def fail_after_schema(connection):
        original(connection)
        raise RuntimeError("v3 migration interrupted")

    monkeypatch.setattr(
        RuntimeDatabase,
        "_apply_schema_v3",
        staticmethod(fail_after_schema),
    )

    with pytest.raises(RuntimeError, match="v3 migration interrupted"):
        database.initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        v3_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'review_rubrics'"
        ).fetchone()
    assert versions == [1, 2]
    assert v3_table is None


def test_runtime_database_preserves_v3_when_v4_migration_fails(tmp_path, monkeypatch):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v3_database(path)
    original = RuntimeDatabase._apply_schema_v4

    def fail_after_schema(connection):
        original(connection)
        raise RuntimeError("v4 migration interrupted")

    monkeypatch.setattr(
        RuntimeDatabase,
        "_apply_schema_v4",
        staticmethod(fail_after_schema),
    )

    with pytest.raises(RuntimeError, match="v4 migration interrupted"):
        database.initialize()

    with database.connection() as connection:
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM runtime_schema ORDER BY version"
            )
        ]
        attempt_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = 'research_phase_attempts'"
        ).fetchone()
        verdict_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = 'research_acceptance_verdicts'"
        ).fetchone()
    assert versions == [1, 2, 3]
    assert attempt_table is None
    assert verdict_table is None


def test_runtime_database_rejects_schema_newer_than_application(tmp_path):
    path = tmp_path / "runtime.sqlite3"
    database = _create_v1_database(path)
    with database.transaction() as connection:
        connection.execute(
            "INSERT INTO runtime_schema(version, applied_at) VALUES (5, ?)",
            ("2026-07-21T00:00:00+00:00",),
        )

    with pytest.raises(RuntimeError, match="newer than this application"):
        database.initialize()


def test_runtime_database_enforces_foreign_keys(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()

    with pytest.raises(sqlite3.IntegrityError):
        with database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO artifact_dependencies(parent_artifact_id, child_artifact_id)
                VALUES (?, ?)
                """,
                ("missing_parent", "missing_child"),
            )


def test_canonical_json_is_stable_and_utf8_safe():
    first = canonical_json({"b": 2, "a": "中文"})
    second = canonical_json({"a": "中文", "b": 2})

    assert first == second == '{"a":"中文","b":2}'
