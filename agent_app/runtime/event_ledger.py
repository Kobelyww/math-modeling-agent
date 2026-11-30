from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from agent_app.infra.redaction import redact_payload
from agent_app.runtime.contracts import NewRunEvent, RunEvent, RuntimeStatus
from agent_app.runtime.database import RuntimeDatabase, canonical_json


class IdempotencyConflict(RuntimeError):
    pass


class EventLedger:
    def __init__(self, database: RuntimeDatabase) -> None:
        self.database = database

    def append(self, event: NewRunEvent) -> RunEvent:
        with self.database.transaction() as connection:
            return self._append_in_transaction(connection, event)

    def _append_in_transaction(
        self,
        connection: sqlite3.Connection,
        event: NewRunEvent,
    ) -> RunEvent:
        payload = redact_payload(event.payload)
        payload_json = canonical_json(payload)
        payload_digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        created_at = self._now()
        try:
            cursor = connection.execute(
                """
                INSERT INTO events(
                    event_id, run_id, event_type, actor_id, payload_json,
                    payload_digest, correlation_id, causation_id,
                    idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.event_type,
                    event.actor_id,
                    payload_json,
                    payload_digest,
                    event.correlation_id,
                    event.causation_id,
                    event.idempotency_key,
                    created_at,
                ),
            )
        except sqlite3.IntegrityError as exc:
            existing = self._find_replay(connection, event)
            if existing is None:
                raise
            if existing.event_type != event.event_type:
                raise IdempotencyConflict(
                    f"idempotency conflict for {event.idempotency_key or event.event_id}: event type differs"
                ) from exc
            existing_payload_json = canonical_json(existing.payload)
            existing_digest = hashlib.sha256(existing_payload_json.encode("utf-8")).hexdigest()
            if existing_digest != payload_digest:
                raise IdempotencyConflict(
                    f"idempotency conflict for {event.idempotency_key or event.event_id}: payload differs"
                ) from exc
            return existing

        row = connection.execute(
            "SELECT * FROM events WHERE sequence_id = ?",
            (int(cursor.lastrowid),),
        ).fetchone()
        if row is None:  # pragma: no cover - SQLite returned the inserted row id
            raise RuntimeError("inserted event could not be reloaded")
        return self._from_row(row)

    def get(self, run_id: str, event_id: str) -> RunEvent | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE run_id = ? AND event_id = ?",
                (run_id, event_id),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def list_after(
        self,
        run_id: str,
        sequence_id: int = 0,
        limit: int = 500,
    ) -> list[RunEvent]:
        if sequence_id < 0:
            raise ValueError("sequence_id must be nonnegative")
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM events
                WHERE run_id = ? AND sequence_id > ?
                ORDER BY sequence_id
                LIMIT ?
                """,
                (run_id, sequence_id, limit),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def latest_sequence(self, run_id: str) -> int:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(sequence_id), 0) AS sequence_id FROM events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row["sequence_id"])

    def project_status(
        self,
        run_id: str,
        default: RuntimeStatus = RuntimeStatus.PENDING,
    ) -> RuntimeStatus:
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'run.status_changed'
                ORDER BY sequence_id DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return default
        payload = json.loads(row["payload_json"])
        try:
            return RuntimeStatus(payload["status"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("run.status_changed event contains an invalid status") from exc

    def _find_replay(
        self,
        connection: sqlite3.Connection,
        event: NewRunEvent,
    ) -> RunEvent | None:
        if event.idempotency_key:
            row = connection.execute(
                "SELECT * FROM events WHERE run_id = ? AND idempotency_key = ?",
                (event.run_id, event.idempotency_key),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM events WHERE run_id = ? AND event_id = ?",
                (event.run_id, event.event_id),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    @staticmethod
    def _from_row(row: sqlite3.Row) -> RunEvent:
        return RunEvent(
            sequence_id=int(row["sequence_id"]),
            event_id=row["event_id"],
            run_id=row["run_id"],
            event_type=row["event_type"],
            actor_id=row["actor_id"],
            payload=json.loads(row["payload_json"]),
            correlation_id=row["correlation_id"],
            causation_id=row["causation_id"],
            idempotency_key=row["idempotency_key"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
