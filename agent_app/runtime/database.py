from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterator


SCHEMA_VERSION = 4


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class RuntimeDatabase:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).resolve()
        self._connection_lock = RLock()

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self.path,
            timeout=5.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._connection_lock:
            connection = self.connect()
            try:
                yield connection
            finally:
                connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection_lock:
            connection = self.connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()

    def initialize(self) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_schema (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            versions = [
                int(row["version"])
                for row in connection.execute(
                    "SELECT version FROM runtime_schema ORDER BY version"
                )
            ]
            if any(version > SCHEMA_VERSION for version in versions):
                raise RuntimeError("runtime database schema is newer than this application")
            if versions and versions != list(range(1, max(versions) + 1)):
                raise RuntimeError("runtime database schema history is not contiguous")
            migrations = {
                1: self._apply_schema_v1,
                2: self._apply_schema_v2,
                3: self._apply_schema_v3,
                4: self._apply_schema_v4,
            }
            for version in range(1, SCHEMA_VERSION + 1):
                if version in versions:
                    continue
                migrations[version](connection)
                connection.execute(
                    "INSERT INTO runtime_schema(version, applied_at) VALUES (?, ?)",
                    (version, self._now()),
                )

    @staticmethod
    def _apply_schema_v1(connection: sqlite3.Connection) -> None:
        script = """
            CREATE TABLE events (
                sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_digest TEXT NOT NULL,
                correlation_id TEXT NOT NULL DEFAULT '',
                causation_id TEXT NOT NULL DEFAULT '',
                idempotency_key TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE(run_id, event_id)
            );
            CREATE UNIQUE INDEX events_run_idempotency
                ON events(run_id, idempotency_key)
                WHERE idempotency_key <> '';
            CREATE INDEX events_run_sequence ON events(run_id, sequence_id);
            CREATE INDEX events_run_type ON events(run_id, event_type, sequence_id);

            CREATE TABLE artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                logical_path TEXT NOT NULL,
                kind TEXT NOT NULL,
                version INTEGER NOT NULL CHECK(version > 0),
                digest TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('prepared', 'valid', 'stale')),
                produced_by_event_id TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                stale_reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, logical_path, version)
            );
            CREATE INDEX artifacts_run_path ON artifacts(run_id, logical_path, version);
            CREATE INDEX artifacts_run_state ON artifacts(run_id, state);

            CREATE TABLE artifact_dependencies (
                parent_artifact_id TEXT NOT NULL,
                child_artifact_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY(parent_artifact_id, child_artifact_id),
                FOREIGN KEY(parent_artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
                FOREIGN KEY(child_artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
                CHECK(parent_artifact_id <> child_artifact_id)
            );

            CREATE TABLE budgets (
                run_id TEXT NOT NULL,
                account TEXT NOT NULL,
                limit_amount INTEGER NOT NULL CHECK(limit_amount >= 0),
                reserved_amount INTEGER NOT NULL DEFAULT 0 CHECK(reserved_amount >= 0),
                consumed_amount INTEGER NOT NULL DEFAULT 0 CHECK(consumed_amount >= 0),
                unit TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, account),
                CHECK(reserved_amount + consumed_amount <= limit_amount)
            );

            CREATE TABLE budget_reservations (
                reservation_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                account TEXT NOT NULL,
                amount INTEGER NOT NULL CHECK(amount >= 0),
                consumed_amount INTEGER NOT NULL DEFAULT 0 CHECK(consumed_amount >= 0),
                state TEXT NOT NULL CHECK(state IN ('reserved', 'settled', 'released')),
                idempotency_key TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(run_id, account) REFERENCES budgets(run_id, account),
                CHECK(consumed_amount <= amount)
            );
            CREATE UNIQUE INDEX budget_reservations_run_idempotency
                ON budget_reservations(run_id, idempotency_key)
                WHERE idempotency_key <> '';

            CREATE TABLE steering (
                sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                command_id TEXT NOT NULL UNIQUE,
                run_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'consumed', 'rejected')),
                rejection_reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                handled_at TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX steering_run_status ON steering(run_id, status, sequence_id);

            CREATE TABLE context_manifests (
                sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                manifest_id TEXT NOT NULL UNIQUE,
                run_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX context_manifests_run_sequence
                ON context_manifests(run_id, sequence_id);

            CREATE TABLE tool_executions (
                execution_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                role TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                input_digest TEXT NOT NULL,
                expected_writes_json TEXT NOT NULL,
                expected_digests_json TEXT NOT NULL DEFAULT '{}',
                budget_reservation_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL CHECK(state IN ('prepared', 'committed', 'failed', 'needs_repair')),
                result_json TEXT NOT NULL DEFAULT '{}',
                error_json TEXT NOT NULL DEFAULT '{}',
                prepared_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key)
            );
            CREATE INDEX tool_executions_run_state
                ON tool_executions(run_id, state, updated_at);
            """
        for statement in script.split(";"):
            if statement.strip():
                connection.execute(statement)

    @staticmethod
    def _apply_schema_v2(connection: sqlite3.Connection) -> None:
        script = """
            CREATE TABLE goal_graph_versions (
                run_id TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK(revision > 0),
                digest TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                source_artifact_id TEXT NOT NULL,
                source_digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, revision),
                UNIQUE(run_id, digest)
            );
            CREATE INDEX goal_graph_versions_run_revision
                ON goal_graph_versions(run_id, revision DESC);

            CREATE TABLE optimization_objectives (
                objective_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                goal_id TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK(revision > 0),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('active', 'superseded')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, goal_id, revision),
                UNIQUE(run_id, digest)
            );
            CREATE INDEX optimization_objectives_current
                ON optimization_objectives(run_id, goal_id, state, revision DESC);

            CREATE TABLE candidate_ideas (
                idea_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                goal_id TEXT NOT NULL,
                objective_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('proposed', 'tested', 'rejected')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, digest),
                FOREIGN KEY(objective_id) REFERENCES optimization_objectives(objective_id)
            );
            CREATE INDEX candidate_ideas_goal_state
                ON candidate_ideas(run_id, goal_id, state, created_at);

            CREATE TABLE experiment_trials (
                trial_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                goal_id TEXT NOT NULL,
                objective_id TEXT NOT NULL,
                idea_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                input_digest TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN (
                    'prepared', 'running', 'completed', 'failed', 'rejected',
                    'promoted', 'tampered', 'needs_recovery'
                )),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                decision_json TEXT NOT NULL DEFAULT '{}',
                workspace_path TEXT NOT NULL,
                reservation_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key),
                FOREIGN KEY(objective_id) REFERENCES optimization_objectives(objective_id),
                FOREIGN KEY(idea_id) REFERENCES candidate_ideas(idea_id)
            );
            CREATE INDEX experiment_trials_goal_state
                ON experiment_trials(run_id, goal_id, state, created_at);

            CREATE TABLE best_experiment_versions (
                run_id TEXT NOT NULL,
                goal_id TEXT NOT NULL,
                objective_id TEXT NOT NULL,
                trial_id TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, goal_id),
                FOREIGN KEY(objective_id) REFERENCES optimization_objectives(objective_id),
                FOREIGN KEY(trial_id) REFERENCES experiment_trials(trial_id)
            );
            """
        for statement in script.split(";"):
            if statement.strip():
                connection.execute(statement)

    @staticmethod
    def _apply_schema_v3(connection: sqlite3.Connection) -> None:
        script = """
            CREATE TABLE review_rubrics (
                rubric_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_number INTEGER NOT NULL CHECK(round_number BETWEEN 1 AND 3),
                version INTEGER NOT NULL CHECK(version > 0),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, round_number),
                UNIQUE(run_id, digest)
            );
            CREATE INDEX review_rubrics_run_round
                ON review_rubrics(run_id, round_number);

            CREATE TABLE review_rounds (
                round_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_number INTEGER NOT NULL CHECK(round_number BETWEEN 1 AND 3),
                rubric_id TEXT NOT NULL,
                rubric_digest TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN (
                    'preparing', 'reviewing', 'awaiting_arbitration',
                    'revision_required', 'passed', 'partial', 'superseded'
                )),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, round_number),
                UNIQUE(run_id, digest),
                FOREIGN KEY(rubric_id) REFERENCES review_rubrics(rubric_id)
            );
            CREATE INDEX review_rounds_run_state
                ON review_rounds(run_id, state, round_number);

            CREATE TABLE review_packets (
                packet_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                review_case_id TEXT NOT NULL,
                reviewer_role TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, review_case_id),
                UNIQUE(run_id, digest),
                FOREIGN KEY(round_id) REFERENCES review_rounds(round_id)
            );
            CREATE INDEX review_packets_round_role
                ON review_packets(run_id, round_id, reviewer_role);

            CREATE TABLE review_cases (
                review_case_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                packet_id TEXT NOT NULL,
                reviewer_role TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN (
                    'prepared', 'assigned', 'submitted', 'superseded', 'failed'
                )),
                assigned_task_id TEXT NOT NULL DEFAULT '',
                attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, packet_id),
                FOREIGN KEY(round_id) REFERENCES review_rounds(round_id),
                FOREIGN KEY(packet_id) REFERENCES review_packets(packet_id)
            );
            CREATE INDEX review_cases_run_state
                ON review_cases(run_id, state, updated_at);

            CREATE TABLE review_attempts (
                attempt_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                review_case_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL CHECK(attempt_number > 0),
                idempotency_key TEXT NOT NULL,
                error_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key),
                UNIQUE(review_case_id, attempt_number),
                FOREIGN KEY(review_case_id) REFERENCES review_cases(review_case_id)
            );
            CREATE INDEX review_attempts_case
                ON review_attempts(review_case_id, attempt_number);

            CREATE TABLE reviewer_verdicts (
                verdict_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                review_case_id TEXT NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key),
                UNIQUE(run_id, digest),
                FOREIGN KEY(review_case_id) REFERENCES review_cases(review_case_id)
            );
            CREATE INDEX reviewer_verdicts_round
                ON reviewer_verdicts(run_id, round_id);

            CREATE TABLE review_panel_results (
                panel_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL UNIQUE,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, digest),
                FOREIGN KEY(round_id) REFERENCES review_rounds(round_id)
            );

            CREATE TABLE arbitration_verdicts (
                arbitration_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                panel_id TEXT NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key),
                UNIQUE(run_id, digest),
                FOREIGN KEY(panel_id) REFERENCES review_panel_results(panel_id)
            );

            CREATE TABLE revision_tasks (
                revision_task_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN (
                    'pending', 'claimed', 'completed', 'failed', 'superseded'
                )),
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, idempotency_key),
                FOREIGN KEY(round_id) REFERENCES review_rounds(round_id)
            );
            CREATE INDEX revision_tasks_run_state
                ON revision_tasks(run_id, state, updated_at);

            CREATE TABLE source_snapshots (
                source_snapshot_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                content_digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, source_id, content_digest),
                UNIQUE(run_id, digest)
            );
            CREATE INDEX source_snapshots_run_source
                ON source_snapshots(run_id, source_id, created_at);

            CREATE TABLE final_verifications (
                final_verification_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                package_allowed INTEGER NOT NULL CHECK(package_allowed IN (0, 1)),
                created_at TEXT NOT NULL,
                UNIQUE(run_id, final_verification_id),
                UNIQUE(run_id, digest),
                FOREIGN KEY(round_id) REFERENCES review_rounds(round_id)
            );
            CREATE INDEX final_verifications_run_created
                ON final_verifications(run_id, created_at);
            """
        for statement in script.split(";"):
            if statement.strip():
                connection.execute(statement)

    @staticmethod
    def _apply_schema_v4(connection: sqlite3.Connection) -> None:
        script = """
            CREATE TABLE research_phase_attempts (
                attempt_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                phase TEXT NOT NULL CHECK(phase IN (
                    'problem_analysis', 'model_planning', 'goal_solution',
                    'paper_composition', 'final_review', 'package'
                )),
                scope_id TEXT NOT NULL DEFAULT '',
                attempt_number INTEGER NOT NULL CHECK(attempt_number > 0),
                state TEXT NOT NULL CHECK(state IN (
                    'pending', 'running', 'done', 'accepted', 'rejected',
                    'failed', 'skipped'
                )),
                input_digest TEXT NOT NULL,
                output_digest TEXT NOT NULL DEFAULT '',
                direction_fingerprint TEXT NOT NULL DEFAULT '',
                verdict_id TEXT NOT NULL DEFAULT '',
                started_by_event_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, phase, scope_id, attempt_number),
                UNIQUE(run_id, started_by_event_id),
                UNIQUE(run_id, digest)
            );
            CREATE INDEX research_phase_attempts_scope_state
                ON research_phase_attempts(
                    run_id, phase, scope_id, state, attempt_number DESC
                );

            CREATE TABLE research_acceptance_verdicts (
                verdict_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                attempt_id TEXT NOT NULL UNIQUE,
                phase TEXT NOT NULL,
                scope_id TEXT NOT NULL DEFAULT '',
                disposition TEXT NOT NULL CHECK(disposition IN ('accepted', 'rejected')),
                source TEXT NOT NULL CHECK(source IN (
                    'deterministic', 'independent_review'
                )),
                verifier_id TEXT NOT NULL,
                verifier_version TEXT NOT NULL,
                policy_digest TEXT NOT NULL,
                packet_digest TEXT NOT NULL,
                input_digest TEXT NOT NULL,
                output_digest TEXT NOT NULL,
                rejection_fingerprint TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL,
                digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, digest),
                FOREIGN KEY(attempt_id) REFERENCES research_phase_attempts(attempt_id)
            );
            CREATE INDEX research_acceptance_verdicts_scope
                ON research_acceptance_verdicts(
                    run_id, phase, scope_id, disposition, created_at
                );
            CREATE INDEX research_acceptance_verdicts_rejection
                ON research_acceptance_verdicts(
                    run_id, phase, scope_id, rejection_fingerprint, created_at
                );
            """
        for statement in script.split(";"):
            if statement.strip():
                connection.execute(statement)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
