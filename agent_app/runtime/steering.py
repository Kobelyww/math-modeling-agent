from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from agent_app.infra.redaction import redact_payload
from agent_app.runtime.contracts import SteeringCommand, SteeringKind
from agent_app.runtime.database import RuntimeDatabase, canonical_json


class SteeringConflict(RuntimeError):
    pass


class SteeringInbox:
    def __init__(self, database: RuntimeDatabase) -> None:
        self.database = database

    def enqueue(self, command: SteeringCommand) -> SteeringCommand:
        if command.status != "pending":
            raise ValueError("new steering commands must be pending")
        payload = redact_payload(command.payload)
        payload_json = canonical_json(payload)
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM steering WHERE command_id = ?",
                (command.command_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["run_id"] != command.run_id
                    or existing["kind"] != command.kind.value
                    or existing["payload_json"] != payload_json
                ):
                    raise SteeringConflict(
                        f"steering command {command.command_id} conflicts with an existing request"
                    )
                return self._from_row(existing)
            created_at = command.created_at or self._now()
            connection.execute(
                """
                INSERT INTO steering(
                    command_id, run_id, kind, payload_json, status,
                    rejection_reason, created_at, handled_at
                ) VALUES (?, ?, ?, ?, 'pending', '', ?, '')
                """,
                (
                    command.command_id,
                    command.run_id,
                    command.kind.value,
                    payload_json,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM steering WHERE command_id = ?",
                (command.command_id,),
            ).fetchone()
            return self._from_row(row)

    def pending(self, run_id: str, limit: int = 100) -> list[SteeringCommand]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM steering
                WHERE run_id = ? AND status = 'pending'
                ORDER BY sequence_id
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def consume(self, command_id: str) -> SteeringCommand:
        return self._handle(command_id, "consumed", "")

    def mark_rejected(self, command_id: str, reason: str) -> SteeringCommand:
        if not reason.strip():
            raise ValueError("rejection reason must be nonblank")
        return self._handle(command_id, "rejected", reason)

    def _handle(
        self,
        command_id: str,
        target_status: str,
        rejection_reason: str,
    ) -> SteeringCommand:
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM steering WHERE command_id = ?",
                (command_id,),
            ).fetchone()
            if row is None:
                raise SteeringConflict(f"steering command {command_id} does not exist")
            if row["status"] == target_status:
                if (
                    target_status == "rejected"
                    and row["rejection_reason"] != rejection_reason
                ):
                    raise SteeringConflict(
                        f"steering command {command_id} was rejected differently"
                    )
                return self._from_row(row)
            if row["status"] != "pending":
                raise SteeringConflict(
                    f"steering command {command_id} is already {row['status']}"
                )
            connection.execute(
                """
                UPDATE steering
                SET status = ?, rejection_reason = ?, handled_at = ?
                WHERE command_id = ? AND status = 'pending'
                """,
                (target_status, rejection_reason, self._now(), command_id),
            )
            updated = connection.execute(
                "SELECT * FROM steering WHERE command_id = ?",
                (command_id,),
            ).fetchone()
            return self._from_row(updated)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> SteeringCommand:
        return SteeringCommand(
            command_id=row["command_id"],
            run_id=row["run_id"],
            kind=SteeringKind(row["kind"]),
            payload=json.loads(row["payload_json"]),
            status=row["status"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
