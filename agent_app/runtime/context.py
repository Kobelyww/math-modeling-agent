from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.contracts import BudgetSnapshot, ContextManifest
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.steering import SteeringInbox


class ContextManifestBuilder:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
        artifact_graph: ArtifactGraph,
        budget_ledger: BudgetLedger,
        steering_inbox: SteeringInbox,
        *,
        max_items: int = 100,
        max_characters: int = 16_000,
    ) -> None:
        if max_items < 1:
            raise ValueError("max_items must be positive")
        if max_characters < 256:
            raise ValueError("max_characters must be at least 256")
        self.database = database
        self.event_ledger = event_ledger
        self.artifact_graph = artifact_graph
        self.budget_ledger = budget_ledger
        self.steering_inbox = steering_inbox
        self.max_items = max_items
        self.max_characters = max_characters

    def build(self, run_id: str) -> ContextManifest:
        with self.database.transaction() as connection:
            payload = self._snapshot_payload(connection, run_id)
            self._enforce_character_cap(payload)
            manifest = self._manifest_from_payload(payload)
            payload_json = canonical_json(payload)
            digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
            connection.execute(
                """
                INSERT INTO context_manifests(
                    manifest_id, run_id, payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"manifest_{uuid4().hex}",
                    run_id,
                    payload_json,
                    digest,
                    payload["created_at"],
                ),
            )
        return manifest

    def latest(self, run_id: str) -> ContextManifest | None:
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM context_manifests
                WHERE run_id = ?
                ORDER BY sequence_id DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        return self._manifest_from_payload(payload)

    @staticmethod
    def _manifest_from_payload(payload: dict[str, Any]) -> ContextManifest:
        return ContextManifest(
            run_id=payload["run_id"],
            goal_digest=payload["goal_digest"],
            artifact_digests=payload["artifact_digests"],
            unresolved_condition_codes=payload["unresolved_condition_codes"],
            failed_approaches=payload["failed_approaches"],
            budgets=[BudgetSnapshot(**item) for item in payload["budgets"]],
            pending_steering_ids=payload["pending_steering_ids"],
            active_task_ids=payload["active_task_ids"],
            created_at=payload["created_at"],
        )

    def _snapshot_payload(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> dict[str, Any]:
        goal_digest = self._goal_digest(connection, run_id)
        artifact_digests = self._artifact_digests(connection, run_id)
        unresolved_codes = self._unresolved_codes(connection, run_id)
        failed_approaches = self._failed_approaches(connection, run_id)
        budgets = [
            {
                "account": row["account"],
                "limit": int(row["limit_amount"]),
                "reserved": int(row["reserved_amount"]),
                "consumed": int(row["consumed_amount"]),
                "unit": row["unit"],
            }
            for row in connection.execute(
                "SELECT * FROM budgets WHERE run_id = ? ORDER BY account LIMIT ?",
                (run_id, self.max_items),
            ).fetchall()
        ]
        pending_steering_ids = [
            row["command_id"]
            for row in connection.execute(
                """
                SELECT command_id FROM steering
                WHERE run_id = ? AND status = 'pending'
                ORDER BY sequence_id
                LIMIT ?
                """,
                (run_id, self.max_items),
            ).fetchall()
        ]
        return {
            "run_id": run_id,
            "goal_digest": goal_digest,
            "artifact_digests": artifact_digests,
            "unresolved_condition_codes": unresolved_codes,
            "failed_approaches": failed_approaches,
            "budgets": budgets,
            "pending_steering_ids": pending_steering_ids,
            "active_task_ids": self._active_task_ids(connection, run_id),
            "created_at": self._now(),
        }

    def _goal_digest(self, connection: sqlite3.Connection, run_id: str) -> str:
        row = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type IN ('goal.revised', 'run.created')
            ORDER BY sequence_id DESC
            LIMIT 1
            """,
            (run_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"run {run_id} has no durable goal event")
        payload = json.loads(row["payload_json"])
        explicit_digest = payload.get("goal_digest")
        if isinstance(explicit_digest, str) and len(explicit_digest) == 64:
            return explicit_digest
        if "goal" not in payload:
            raise ValueError("goal event must contain goal or goal_digest")
        return hashlib.sha256(
            canonical_json(payload["goal"]).encode("utf-8")
        ).hexdigest()

    def _artifact_digests(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> dict[str, str]:
        rows = connection.execute(
            """
            SELECT artifacts.artifact_id, artifacts.digest
            FROM artifacts
            JOIN (
                SELECT logical_path, MAX(version) AS version
                FROM artifacts
                WHERE run_id = ?
                GROUP BY logical_path
            ) AS current_versions
              ON current_versions.logical_path = artifacts.logical_path
             AND current_versions.version = artifacts.version
            WHERE artifacts.run_id = ? AND artifacts.state = 'valid'
            ORDER BY artifacts.logical_path
            LIMIT ?
            """,
            (run_id, run_id, self.max_items),
        ).fetchall()
        return {row["artifact_id"]: row["digest"] for row in rows}

    def _unresolved_codes(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> list[str]:
        row = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type = 'completion.evaluated'
            ORDER BY sequence_id DESC
            LIMIT 1
            """,
            (run_id,),
        ).fetchone()
        if row is None:
            return []
        payload = json.loads(row["payload_json"])
        explicit = payload.get("unresolved_condition_codes")
        if isinstance(explicit, list):
            return [str(code) for code in explicit[: self.max_items]]
        conditions = payload.get("conditions", [])
        return [
            str(condition["code"])
            for condition in conditions
            if isinstance(condition, dict)
            and condition.get("blocking") is True
            and condition.get("passed") is not True
            and condition.get("code")
        ][: self.max_items]

    def _failed_approaches(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT payload_json FROM events
            WHERE run_id = ? AND event_type = 'approach.failed'
            ORDER BY sequence_id DESC
            LIMIT ?
            """,
            (run_id, self.max_items),
        ).fetchall()
        summaries: list[str] = []
        for row in reversed(rows):
            payload = json.loads(row["payload_json"])
            summary = payload.get("summary")
            if isinstance(summary, str) and summary.strip():
                summaries.append(summary)
        return summaries

    def _active_task_ids(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT event_type, payload_json FROM events
            WHERE run_id = ? AND event_type IN (
                'task.started', 'task.completed', 'task.failed', 'task.cancelled'
            )
            ORDER BY sequence_id
            """,
            (run_id,),
        ).fetchall()
        active: dict[str, None] = {}
        for row in rows:
            payload = json.loads(row["payload_json"])
            task_id = payload.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                continue
            if row["event_type"] == "task.started":
                active[task_id] = None
            else:
                active.pop(task_id, None)
        return list(active)[-self.max_items :]

    def _enforce_character_cap(self, payload: dict[str, Any]) -> None:
        removable = (
            "failed_approaches",
            "active_task_ids",
            "artifact_digests",
            "budgets",
            "pending_steering_ids",
            "unresolved_condition_codes",
        )
        while len(canonical_json(payload)) > self.max_characters:
            removed = False
            for key in removable:
                collection = payload[key]
                if isinstance(collection, dict) and collection:
                    collection.pop(next(reversed(collection)))
                    removed = True
                    break
                if isinstance(collection, list) and collection:
                    collection.pop(0)
                    removed = True
                    break
            if not removed:
                raise ValueError("max_characters is too small for the manifest envelope")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
