from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent_app.infra.redaction import redact_payload
from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger


class ToolExecutionConflict(RuntimeError):
    pass


class ToolOutputVerificationError(RuntimeError):
    def __init__(self, code: str, message: str, relative_path: str) -> None:
        super().__init__(message)
        self.code = code
        self.relative_path = relative_path


@dataclass(frozen=True)
class ExpectedArtifactWrite:
    relative_path: Path
    kind: str
    digest: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", Path(self.relative_path))
        if not self.kind.strip():
            raise ValueError("artifact kind must be nonblank")
        if len(self.digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.digest
        ):
            raise ValueError("digest must be a lowercase SHA-256 digest")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")


@dataclass(frozen=True)
class ToolExecutionRecord:
    execution_id: str
    run_id: str
    tool_name: str
    role: str
    idempotency_key: str
    input_digest: str
    expected_writes: tuple[ExpectedArtifactWrite, ...]
    budget_reservation_id: str
    state: str
    result: dict[str, Any]
    error: dict[str, Any]
    prepared_at: str
    updated_at: str


@dataclass(frozen=True)
class ReconciliationOutcome:
    code: str
    message: str
    record: ToolExecutionRecord


class ToolExecutionStore:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
        artifact_graph: ArtifactGraph,
        budget_ledger: BudgetLedger,
        run_dir: Path | str,
    ) -> None:
        self.database = database
        self.event_ledger = event_ledger
        self.artifact_graph = artifact_graph
        self.budget_ledger = budget_ledger
        self.run_dir = Path(run_dir).resolve()

    def prepare(
        self,
        *,
        execution_id: str,
        run_id: str,
        tool_name: str,
        role: str,
        idempotency_key: str,
        input_digest: str,
        expected_writes: tuple[ExpectedArtifactWrite, ...],
        budget_reservation_id: str,
        budget_account: str,
        budget_amount: int,
    ) -> ToolExecutionRecord:
        self._validate_prepare_fields(
            execution_id,
            run_id,
            tool_name,
            role,
            idempotency_key,
            input_digest,
            budget_reservation_id,
            budget_account,
            budget_amount,
        )
        writes = tuple(expected_writes)
        self._validate_expected_writes(writes)
        writes_json = canonical_json(
            [
                {
                    "relative_path": write.relative_path.as_posix(),
                    "kind": write.kind,
                    "metadata": redact_payload(write.metadata),
                }
                for write in writes
            ]
        )
        digests_json = canonical_json(
            {write.relative_path.as_posix(): write.digest for write in writes}
        )
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM tool_executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            if existing is None:
                existing = connection.execute(
                    """
                    SELECT * FROM tool_executions
                    WHERE run_id = ? AND idempotency_key = ?
                    """,
                    (run_id, idempotency_key),
                ).fetchone()
            if existing is not None:
                self._validate_prepare_replay(
                    existing,
                    run_id=run_id,
                    tool_name=tool_name,
                    role=role,
                    idempotency_key=idempotency_key,
                    input_digest=input_digest,
                    writes_json=writes_json,
                    digests_json=digests_json,
                    budget_reservation_id=budget_reservation_id,
                )
                return self._from_row(existing)

            self.budget_ledger._reserve_in_transaction(
                connection,
                run_id,
                budget_account,
                budget_amount,
                budget_reservation_id,
                idempotency_key=f"tool-execution:{idempotency_key}",
            )
            now = self._now()
            connection.execute(
                """
                INSERT INTO tool_executions(
                    execution_id, run_id, tool_name, role, idempotency_key,
                    input_digest, expected_writes_json, expected_digests_json,
                    budget_reservation_id, state, result_json, error_json,
                    prepared_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', '{}', '{}', ?, ?)
                """,
                (
                    execution_id,
                    run_id,
                    tool_name,
                    role,
                    idempotency_key,
                    input_digest,
                    writes_json,
                    digests_json,
                    budget_reservation_id,
                    now,
                    now,
                ),
            )
            row = self._require_execution(connection, execution_id)
            return self._from_row(row)

    def commit(
        self,
        execution_id: str,
        *,
        result: dict[str, Any],
        consumed_budget: int,
        failure_injector: Callable[[], None] | None = None,
    ) -> ToolExecutionRecord:
        if not isinstance(result, dict):
            raise ValueError("result must be an object")
        self._require_nonnegative_integer("consumed_budget", consumed_budget)
        with self.database.transaction() as connection:
            row = self._require_execution(connection, execution_id)
            if row["state"] == "committed":
                return self._from_row(row)
            if row["state"] != "prepared":
                raise ToolExecutionConflict(
                    f"execution {execution_id} cannot commit from {row['state']}"
                )
            record = self._from_row(row)
            self._verify_expected_files(record)
            if failure_injector is not None:
                failure_injector()
            return self._commit_in_transaction(
                connection,
                record,
                result=redact_payload(result),
                consumed_budget=consumed_budget,
            )

    def fail(
        self,
        execution_id: str,
        *,
        error: dict[str, Any],
        consumed_budget: int = 0,
    ) -> ToolExecutionRecord:
        if not isinstance(error, dict):
            raise ValueError("error must be an object")
        self._require_nonnegative_integer("consumed_budget", consumed_budget)
        redacted_error = redact_payload(error)
        with self.database.transaction() as connection:
            row = self._require_execution(connection, execution_id)
            if row["state"] == "failed":
                if json.loads(row["error_json"]) != redacted_error:
                    raise ToolExecutionConflict(
                        f"execution {execution_id} was failed differently"
                    )
                return self._from_row(row)
            if row["state"] != "prepared":
                raise ToolExecutionConflict(
                    f"execution {execution_id} cannot fail from {row['state']}"
                )
            record = self._from_row(row)
            self.event_ledger._append_in_transaction(
                connection,
                NewRunEvent(
                    event_id=f"tool_execution:{execution_id}:failed",
                    run_id=record.run_id,
                    event_type="tool.failed",
                    actor_id=record.role,
                    payload={
                        "execution_id": execution_id,
                        "tool_name": record.tool_name,
                        "error": redacted_error,
                    },
                    idempotency_key=f"tool-execution:{execution_id}:failed",
                ),
            )
            self.budget_ledger._settle_in_transaction(
                connection,
                record.budget_reservation_id,
                consumed_budget,
            )
            connection.execute(
                """
                UPDATE tool_executions
                SET state = 'failed', error_json = ?, updated_at = ?
                WHERE execution_id = ? AND state = 'prepared'
                """,
                (canonical_json(redacted_error), self._now(), execution_id),
            )
            return self._from_row(self._require_execution(connection, execution_id))

    def get(self, execution_id: str) -> ToolExecutionRecord | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM tool_executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def reconcile(self, execution_id: str) -> ReconciliationOutcome:
        with self.database.transaction() as connection:
            row = self._require_execution(connection, execution_id)
            record = self._from_row(row)
            if record.state == "committed":
                return ReconciliationOutcome(
                    code="committed",
                    message="execution was already committed",
                    record=record,
                )
            if record.state != "prepared":
                code = record.error.get("code", record.state)
                return ReconciliationOutcome(
                    code=str(code),
                    message=f"execution is {record.state}",
                    record=record,
                )
            try:
                self._verify_expected_files(record)
            except ToolOutputVerificationError as exc:
                error = {
                    "code": exc.code,
                    "message": str(exc),
                    "relative_path": exc.relative_path,
                }
                connection.execute(
                    """
                    UPDATE tool_executions
                    SET state = 'needs_repair', error_json = ?, updated_at = ?
                    WHERE execution_id = ? AND state = 'prepared'
                    """,
                    (canonical_json(error), self._now(), execution_id),
                )
                updated = self._from_row(
                    self._require_execution(connection, execution_id)
                )
                return ReconciliationOutcome(
                    code=exc.code,
                    message=str(exc),
                    record=updated,
                )

            reservation = self.budget_ledger._require_reservation(
                connection,
                record.budget_reservation_id,
            )
            committed = self._commit_in_transaction(
                connection,
                record,
                result={"reconciled": True},
                consumed_budget=int(reservation["amount"]),
            )
            return ReconciliationOutcome(
                code="committed",
                message="verified outputs were committed without rerunning the tool",
                record=committed,
            )

    def _commit_in_transaction(
        self,
        connection: sqlite3.Connection,
        record: ToolExecutionRecord,
        *,
        result: dict[str, Any],
        consumed_budget: int,
    ) -> ToolExecutionRecord:
        completion_event_id = f"tool_execution:{record.execution_id}:committed"
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=completion_event_id,
                run_id=record.run_id,
                event_type="tool.completed",
                actor_id=record.role,
                payload={
                    "execution_id": record.execution_id,
                    "tool_name": record.tool_name,
                    "result": result,
                    "artifact_paths": [
                        write.relative_path.as_posix()
                        for write in record.expected_writes
                    ],
                },
                idempotency_key=f"tool-execution:{record.execution_id}:committed",
            ),
        )
        for write in record.expected_writes:
            artifact = self.artifact_graph._register_file_in_transaction(
                connection,
                record.run_id,
                write.relative_path,
                write.kind,
                completion_event_id,
                write.metadata,
            )
            if artifact.digest != write.digest:
                raise ToolOutputVerificationError(
                    "digest_mismatch",
                    f"expected output digest changed during commit: {write.relative_path}",
                    write.relative_path.as_posix(),
                )
        self.budget_ledger._settle_in_transaction(
            connection,
            record.budget_reservation_id,
            consumed_budget,
        )
        connection.execute(
            """
            UPDATE tool_executions
            SET state = 'committed', result_json = ?, error_json = '{}', updated_at = ?
            WHERE execution_id = ? AND state = 'prepared'
            """,
            (canonical_json(result), self._now(), record.execution_id),
        )
        return self._from_row(
            self._require_execution(connection, record.execution_id)
        )

    def _verify_expected_files(self, record: ToolExecutionRecord) -> None:
        for write in record.expected_writes:
            relative_path = write.relative_path.as_posix()
            try:
                _, file_path = self.artifact_graph._resolve_file(write.relative_path)
            except FileNotFoundError as exc:
                raise ToolOutputVerificationError(
                    "missing_output",
                    f"expected output is missing: {relative_path}",
                    relative_path,
                ) from exc
            except ValueError as exc:
                raise ToolOutputVerificationError(
                    "unsafe_output",
                    str(exc),
                    relative_path,
                ) from exc
            actual_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_digest != write.digest:
                raise ToolOutputVerificationError(
                    "digest_mismatch",
                    f"expected output digest does not match: {relative_path}",
                    relative_path,
                )

    def _validate_expected_writes(
        self,
        writes: tuple[ExpectedArtifactWrite, ...],
    ) -> None:
        seen: set[str] = set()
        for write in writes:
            relative_path = write.relative_path
            if (
                relative_path.is_absolute()
                or not relative_path.parts
                or relative_path == Path(".")
                or ".." in relative_path.parts
            ):
                raise ValueError("expected write path must stay beneath the run root")
            normalized = Path(*relative_path.parts).as_posix()
            if normalized == ".runtime" or normalized.startswith(".runtime/"):
                raise ValueError("expected write path must stay outside runtime state")
            if normalized in seen:
                raise ValueError(f"duplicate expected write path: {normalized}")
            seen.add(normalized)

    @staticmethod
    def _validate_prepare_fields(
        execution_id: str,
        run_id: str,
        tool_name: str,
        role: str,
        idempotency_key: str,
        input_digest: str,
        budget_reservation_id: str,
        budget_account: str,
        budget_amount: int,
    ) -> None:
        for name, value in (
            ("execution_id", execution_id),
            ("run_id", run_id),
            ("tool_name", tool_name),
            ("role", role),
            ("idempotency_key", idempotency_key),
            ("budget_reservation_id", budget_reservation_id),
            ("budget_account", budget_account),
        ):
            if not value.strip():
                raise ValueError(f"{name} must be nonblank")
        if len(input_digest) != 64 or any(
            character not in "0123456789abcdef" for character in input_digest
        ):
            raise ValueError("input_digest must be a lowercase SHA-256 digest")
        ToolExecutionStore._require_nonnegative_integer(
            "budget_amount",
            budget_amount,
        )

    @staticmethod
    def _validate_prepare_replay(
        row: sqlite3.Row,
        *,
        run_id: str,
        tool_name: str,
        role: str,
        idempotency_key: str,
        input_digest: str,
        writes_json: str,
        digests_json: str,
        budget_reservation_id: str,
    ) -> None:
        if row["input_digest"] != input_digest:
            raise ToolExecutionConflict(
                f"execution {row['execution_id']} input digest conflicts with replay"
            )
        if (
            row["run_id"] != run_id
            or row["tool_name"] != tool_name
            or row["role"] != role
            or row["idempotency_key"] != idempotency_key
            or row["expected_writes_json"] != writes_json
            or row["expected_digests_json"] != digests_json
            or row["budget_reservation_id"] != budget_reservation_id
        ):
            raise ToolExecutionConflict(
                f"execution {row['execution_id']} conflicts with replay"
            )

    @staticmethod
    def _require_execution(
        connection: sqlite3.Connection,
        execution_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM tool_executions WHERE execution_id = ?",
            (execution_id,),
        ).fetchone()
        if row is None:
            raise ToolExecutionConflict(f"execution {execution_id} does not exist")
        return row

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ToolExecutionRecord:
        writes_payload = json.loads(row["expected_writes_json"])
        digests = json.loads(row["expected_digests_json"])
        writes = tuple(
            ExpectedArtifactWrite(
                relative_path=Path(item["relative_path"]),
                kind=item["kind"],
                digest=digests[item["relative_path"]],
                metadata=item.get("metadata", {}),
            )
            for item in writes_payload
        )
        return ToolExecutionRecord(
            execution_id=row["execution_id"],
            run_id=row["run_id"],
            tool_name=row["tool_name"],
            role=row["role"],
            idempotency_key=row["idempotency_key"],
            input_digest=row["input_digest"],
            expected_writes=writes,
            budget_reservation_id=row["budget_reservation_id"],
            state=row["state"],
            result=json.loads(row["result_json"]),
            error=json.loads(row["error_json"]),
            prepared_at=row["prepared_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _require_nonnegative_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
