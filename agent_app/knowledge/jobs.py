from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import sqlite3
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from agent_app.knowledge.pilot_contracts import (
    JobStatus,
    KnowledgeJobRecord,
    KnowledgeJobType,
)


_SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_PAYLOAD_BYTES = 1_000_000
_MAX_ERROR_MESSAGE_CHARS = 1_000
_MAX_SANITIZE_INPUT_CHARS = 32_000
_MAX_ATTEMPTS = 100
_MAX_LEASE_SECONDS = 86_400
MAX_JOB_OUTPUT_BYTES = 64 * 1024 * 1024
_MAX_OUTPUT_GC_GRACE_SECONDS = 30 * 24 * 60 * 60
_MAX_OUTPUT_GC_FILES = 10_000
_OUTPUT_ARTIFACT_NAME = re.compile(r"^[0-9a-f]{64}\.artifact$")
_OUTPUT_TEMP_NAME = re.compile(r"^\.[0-9a-f]{64}\.[0-9a-f]{32}\.tmp$")
_CREDENTIAL_NAME = (
    r"(?:[a-z0-9]+_)*(?:api[_-]?key|authorization|access[_-]?token|"
    r"refresh[_-]?token|token|secret|password|passwd|cookie|set[_-]?cookie|session)"
)
_AUTHORIZATION_NAME = r"(?:[a-z0-9]+_)*authorization"
_URL_CREDENTIALS = re.compile(
    r"(?i)\b(https?://)([^/@\s:]+):([^/@\s]+)@"
)
_JSON_SECRET_LABEL = re.compile(
    rf"([\"']{_CREDENTIAL_NAME}[\"']\s*:\s*[\"'])"
    rf"(?:bearer\s+)?[^\"']*([\"'])",
    re.IGNORECASE,
)
_QUOTED_SECRET_LABEL = re.compile(
    rf"(\b{_CREDENTIAL_NAME}\b\s*[:=]\s*)"
    rf"([\"'])(?:bearer\s+)?[^\"']*\2",
    re.IGNORECASE,
)
_AUTHORIZATION_VALUE = re.compile(
    rf"(\b{_AUTHORIZATION_NAME}\b\s*[:=]\s*)[^\r\n]*?"
    rf"(?=(?:\s+{_CREDENTIAL_NAME}\b\s*[:=])|\r|\n|$)",
    re.IGNORECASE,
)
_SECRET_LABEL = re.compile(
    rf"(\b{_CREDENTIAL_NAME}\b\s*[:=]\s*)"
    rf"(?:bearer\s+|basic\s+)?[^\s,;]+",
    re.IGNORECASE,
)
_SENSITIVE_ERROR_CODE = re.compile(
    rf"{_CREDENTIAL_NAME}[:=]|(?:^|[._:-])sk[-_][a-z0-9]",
    re.IGNORECASE,
)


class KnowledgeJobError(RuntimeError):
    pass


@dataclass(frozen=True)
class KnowledgeJobSpec:
    job_type: KnowledgeJobType
    stable_key: str
    input_sha256: str
    payload: dict[str, object]
    handler_version: str
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.job_type, KnowledgeJobType):
            raise ValueError("job_type must be a KnowledgeJobType member")
        _require_identifier(self.stable_key, "stable_key")
        _require_sha256(self.input_sha256, "input_sha256")
        _require_identifier(self.handler_version, "handler_version")
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or not 1 <= self.max_attempts <= _MAX_ATTEMPTS
        ):
            raise ValueError(
                f"max_attempts must be an integer between 1 and {_MAX_ATTEMPTS}"
            )
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a JSON object")
        encoded = _canonical_json_bytes(self.payload, field_name="payload")
        if len(encoded) > _MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds the bounded byte limit")
        object.__setattr__(self, "payload", json.loads(encoded))


@dataclass(frozen=True)
class _VerifiedOutput:
    path: Path
    relative_path: str
    descriptor: int
    device: int
    inode: int
    size: int
    mtime_ns: int
    digest: str


class KnowledgeJobStore:
    def __init__(self, knowledge_root: Path | str) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        self.jobs_dir = self.knowledge_root / "jobs"
        self.database_path = self.jobs_dir / "jobs.sqlite3"
        self._jobs_dir_identity: tuple[int, int] | None = None
        self._database_identity: tuple[int, int] | None = None
        self._prepare_storage()
        self._initialize_database()

    def enqueue(self, spec: KnowledgeJobSpec) -> KnowledgeJobRecord:
        if not isinstance(spec, KnowledgeJobSpec):
            raise KnowledgeJobError("spec must be a KnowledgeJobSpec")
        payload_json = _canonical_json_bytes(
            spec.payload,
            field_name="payload",
        ).decode("utf-8")
        job_id = self._job_id(spec)
        with self._transaction(immediate=True) as connection:
            existing = connection.execute(
                """
                SELECT * FROM jobs
                WHERE job_type = ? AND stable_key = ? AND input_sha256 = ?
                  AND handler_version = ?
                """,
                (
                    spec.job_type.value,
                    spec.stable_key,
                    spec.input_sha256,
                    spec.handler_version,
                ),
            ).fetchone()
            if existing is not None:
                record = self._row_to_record(existing)
                if (
                    existing["payload_json"] != payload_json
                    or record.max_attempts != spec.max_attempts
                    or record.job_id != job_id
                ):
                    raise KnowledgeJobError(
                        "job idempotency key already exists with different payload or policy"
                    )
                return record
            created_at = self._time_text(None)
            try:
                connection.execute(
                    """
                    INSERT INTO jobs (
                        job_id, job_type, stable_key, input_sha256, payload_json,
                        handler_version, status, attempts, max_attempts,
                        created_at, updated_at, next_retry_at, lease_owner,
                        lease_token, lease_expires_at, output_path, output_sha256,
                        last_error_code, last_error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, '', '', '', '', '', '', '', '')
                    """,
                    (
                        job_id,
                        spec.job_type.value,
                        spec.stable_key,
                        spec.input_sha256,
                        payload_json,
                        spec.handler_version,
                        JobStatus.PENDING.value,
                        spec.max_attempts,
                        created_at,
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise KnowledgeJobError(f"unable to enqueue job: {exc}") from exc
            self._insert_event(
                connection,
                job_id=job_id,
                event_type="enqueued",
                previous_status=None,
                status=JobStatus.PENDING,
                actor="system:enqueue",
                reason="job enqueued",
                recorded_at=created_at,
                details={"handler_version": spec.handler_version},
            )
            return self._read_job_in(connection, job_id)

    def claim(
        self,
        *,
        worker_id: str,
        job_types: set[KnowledgeJobType],
        lease_seconds: int,
        now: datetime | None = None,
    ) -> KnowledgeJobRecord | None:
        _require_identifier(worker_id, "worker_id")
        type_values = self._job_type_values(job_types)
        self._require_lease_seconds(lease_seconds)
        placeholders = ",".join("?" for _ in type_values)
        with self._transaction(immediate=True) as connection:
            current = self._coerce_time(now)
            current_text = self._format_time(current)
            lease_expires_at = self._format_time(
                current + timedelta(seconds=lease_seconds)
            )
            row = connection.execute(
                f"""
                SELECT * FROM jobs
                WHERE job_type IN ({placeholders})
                  AND attempts < max_attempts
                  AND (
                    status = ?
                    OR (status = ? AND next_retry_at <= ?)
                  )
                ORDER BY created_at, job_id
                LIMIT 1
                """,
                (
                    *type_values,
                    JobStatus.PENDING.value,
                    JobStatus.RETRYABLE_FAILED.value,
                    current_text,
                ),
            ).fetchone()
            if row is None:
                return None
            previous = JobStatus(row["status"])
            attempts = row["attempts"] + 1
            lease_token = f"lease_{uuid4().hex}"
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, attempts = ?, updated_at = ?, next_retry_at = '',
                    lease_owner = ?, lease_token = ?, lease_expires_at = ?, output_path = '',
                    output_sha256 = '', last_error_code = '', last_error_message = ''
                WHERE job_id = ?
                """,
                (
                    JobStatus.RUNNING.value,
                    attempts,
                    current_text,
                    worker_id,
                    lease_token,
                    lease_expires_at,
                    row["job_id"],
                ),
            )
            self._insert_event(
                connection,
                job_id=row["job_id"],
                event_type="claimed",
                previous_status=previous,
                status=JobStatus.RUNNING,
                actor=worker_id,
                reason="worker lease granted",
                recorded_at=current_text,
                details={
                    "attempt": attempts,
                    "lease_expires_at": lease_expires_at,
                },
            )
            return self._read_job_in(connection, row["job_id"])

    def heartbeat(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        lease_seconds: int,
        now: datetime | None = None,
    ) -> KnowledgeJobRecord:
        _require_identifier(job_id, "job_id")
        _require_identifier(worker_id, "worker_id")
        self._require_lease_seconds(lease_seconds)
        with self._transaction(immediate=True) as connection:
            current = self._coerce_time(now)
            current_text = self._format_time(current)
            lease_expires_at = self._format_time(
                current + timedelta(seconds=lease_seconds)
            )
            record = self._read_job_in(connection, job_id)
            self._require_running(record)
            if record.lease_owner != worker_id:
                raise KnowledgeJobError("heartbeat requires the current lease owner")
            self._require_current_lease_token(record, lease_token)
            self._require_active_lease(record, current)
            connection.execute(
                """
                UPDATE jobs SET updated_at = ?, lease_expires_at = ? WHERE job_id = ?
                """,
                (current_text, lease_expires_at, job_id),
            )
            self._insert_event(
                connection,
                job_id=job_id,
                event_type="heartbeat",
                previous_status=JobStatus.RUNNING,
                status=JobStatus.RUNNING,
                actor=worker_id,
                reason="worker lease extended",
                recorded_at=current_text,
                details={"lease_expires_at": lease_expires_at},
            )
            return self._read_job_in(connection, job_id)

    def complete(
        self,
        job_id: str,
        *,
        lease_token: str,
        output_path: Path | str,
        output_sha256: str,
        now: datetime | None = None,
    ) -> KnowledgeJobRecord:
        _require_identifier(job_id, "job_id")
        _require_sha256(output_sha256, "output_sha256")
        current = self._coerce_time(now)
        preflight = self.get(job_id)
        self._require_running(preflight)
        self._require_current_lease_token(preflight, lease_token)
        self._require_active_lease(preflight, current)
        with self._open_verified_output(output_path, output_sha256) as verified:
            self._validate_output_binding(verified)
            with self._output_publication_lock():
                published_output = self._publish_verified_output(verified)
                with self._transaction(immediate=True) as connection:
                    record = self._read_job_in(connection, job_id)
                    self._require_running(record)
                    self._require_current_lease_token(record, lease_token)
                    committed_at = self._completion_time(now)
                    self._require_active_lease(record, committed_at)
                    committed_at_text = self._format_time(committed_at)
                    connection.execute(
                        """
                        UPDATE jobs
                        SET status = ?, updated_at = ?, next_retry_at = '',
                            lease_owner = '', lease_token = '', lease_expires_at = '', output_path = ?,
                            output_sha256 = ?, last_error_code = '', last_error_message = ''
                        WHERE job_id = ?
                        """,
                        (
                            JobStatus.COMPLETED.value,
                            committed_at_text,
                            published_output,
                            verified.digest,
                            job_id,
                        ),
                    )
                    self._insert_event(
                        connection,
                        job_id=job_id,
                        event_type="completed",
                        previous_status=JobStatus.RUNNING,
                        status=JobStatus.COMPLETED,
                        actor=record.lease_owner,
                        reason="job output verified and completed",
                        recorded_at=committed_at_text,
                        details={
                            "output_path": published_output,
                            "output_sha256": verified.digest,
                        },
                    )
                    return self._read_job_in(connection, job_id)

    def fail(
        self,
        job_id: str,
        *,
        lease_token: str,
        error_code: str,
        message: str,
        retryable: bool,
        now: datetime | None = None,
    ) -> KnowledgeJobRecord:
        _require_identifier(job_id, "job_id")
        _require_identifier(error_code, "error_code")
        if len(error_code) > 128:
            raise KnowledgeJobError("error_code exceeds 128 characters")
        if type(message) is not str or not message.strip():
            raise KnowledgeJobError("message must be a nonblank string")
        if type(retryable) is not bool:
            raise KnowledgeJobError("retryable must be a boolean")
        sanitized_code = self._sanitize_error_code(error_code)
        sanitized = self._sanitize_message(message)
        with self._transaction(immediate=True) as connection:
            current = self._coerce_time(now)
            current_text = self._format_time(current)
            record = self._read_job_in(connection, job_id)
            self._require_running(record)
            self._require_current_lease_token(record, lease_token)
            self._require_active_lease(record, current)
            can_retry = retryable and record.attempts < record.max_attempts
            status = (
                JobStatus.RETRYABLE_FAILED if can_retry else JobStatus.BLOCKED
            )
            next_retry_at = ""
            if can_retry:
                next_retry_at = self._format_time(
                    current + timedelta(seconds=self._retry_delay(record.attempts))
                )
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?, next_retry_at = ?,
                    lease_owner = '', lease_token = '', lease_expires_at = '', output_path = '',
                    output_sha256 = '', last_error_code = ?, last_error_message = ?
                WHERE job_id = ?
                """,
                (
                    status.value,
                    current_text,
                    next_retry_at,
                    sanitized_code,
                    sanitized,
                    job_id,
                ),
            )
            self._insert_event(
                connection,
                job_id=job_id,
                event_type="failed",
                previous_status=JobStatus.RUNNING,
                status=status,
                actor=record.lease_owner,
                reason=sanitized,
                recorded_at=current_text,
                details={
                    "error_code": sanitized_code,
                    "retryable": can_retry,
                    "next_retry_at": next_retry_at,
                },
            )
            return self._read_job_in(connection, job_id)

    def recover_expired_leases(
        self,
        *,
        now: datetime | None = None,
    ) -> list[str]:
        recovered: list[str] = []
        with self._transaction(immediate=True) as connection:
            current = self._coerce_time(now)
            current_text = self._format_time(current)
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status = ? AND lease_expires_at <= ?
                ORDER BY created_at, job_id
                """,
                (JobStatus.RUNNING.value, current_text),
            ).fetchall()
            for row in rows:
                record = self._row_to_record(row)
                can_retry = record.attempts < record.max_attempts
                status = (
                    JobStatus.RETRYABLE_FAILED if can_retry else JobStatus.BLOCKED
                )
                next_retry_at = ""
                if can_retry:
                    next_retry_at = self._format_time(
                        current
                        + timedelta(seconds=self._retry_delay(record.attempts))
                    )
                message = "worker lease expired before completion"
                connection.execute(
                    """
                    UPDATE jobs
                    SET status = ?, updated_at = ?, next_retry_at = ?,
                        lease_owner = '', lease_token = '', lease_expires_at = '', output_path = '',
                        output_sha256 = '', last_error_code = ?, last_error_message = ?
                    WHERE job_id = ?
                    """,
                    (
                        status.value,
                        current_text,
                        next_retry_at,
                        "lease_expired",
                        message,
                        record.job_id,
                    ),
                )
                self._insert_event(
                    connection,
                    job_id=record.job_id,
                    event_type="lease_recovered",
                    previous_status=JobStatus.RUNNING,
                    status=status,
                    actor="system:recovery",
                    reason=message,
                    recorded_at=current_text,
                    details={
                        "previous_lease_owner": record.lease_owner,
                        "next_retry_at": next_retry_at,
                    },
                )
                recovered.append(record.job_id)
        return recovered

    def cancel(
        self,
        job_id: str,
        *,
        actor: str,
        reason: str,
        lease_token: str = "",
        administrative_authority: bool = False,
        now: datetime | None = None,
    ) -> KnowledgeJobRecord:
        _require_identifier(job_id, "job_id")
        _require_identifier(actor, "actor")
        _require_trimmed_text(reason, "reason")
        if type(administrative_authority) is not bool:
            raise KnowledgeJobError("administrative_authority must be a boolean")
        with self._transaction(immediate=True) as connection:
            current = self._coerce_time(now)
            current_text = self._format_time(current)
            record = self._read_job_in(connection, job_id)
            if record.status not in {
                JobStatus.PENDING,
                JobStatus.RETRYABLE_FAILED,
                JobStatus.RUNNING,
            }:
                raise KnowledgeJobError(
                    f"cannot cancel job in status {record.status.value}"
                )
            cancellation_path = "requested"
            if record.status == JobStatus.RUNNING:
                if administrative_authority:
                    cancellation_path = "administrative_authority"
                else:
                    if actor != record.lease_owner:
                        raise KnowledgeJobError(
                            "running cancellation requires the current lease token or administrative authority"
                        )
                    self._require_current_lease_token(record, lease_token)
                    self._require_active_lease(record, current)
                    cancellation_path = "lease_owner"
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?, next_retry_at = '',
                    lease_owner = '', lease_token = '', lease_expires_at = '', output_path = '',
                    output_sha256 = '', last_error_code = '', last_error_message = ''
                WHERE job_id = ?
                """,
                (JobStatus.CANCELLED.value, current_text, job_id),
            )
            self._insert_event(
                connection,
                job_id=job_id,
                event_type="cancelled",
                previous_status=record.status,
                status=JobStatus.CANCELLED,
                actor=actor,
                reason=reason,
                recorded_at=current_text,
                details={"cancellation_path": cancellation_path},
            )
            return self._read_job_in(connection, job_id)

    def get(self, job_id: str) -> KnowledgeJobRecord:
        _require_identifier(job_id, "job_id")
        with self._connection() as connection:
            return self._read_job_in(connection, job_id)

    def collect_orphan_outputs(
        self,
        *,
        grace_seconds: int = 24 * 60 * 60,
        max_files: int = 1_000,
        now: datetime | None = None,
    ) -> list[str]:
        if (
            isinstance(grace_seconds, bool)
            or not isinstance(grace_seconds, int)
            or not 0 <= grace_seconds <= _MAX_OUTPUT_GC_GRACE_SECONDS
        ):
            raise KnowledgeJobError(
                "grace_seconds must be a bounded nonnegative integer"
            )
        if (
            isinstance(max_files, bool)
            or not isinstance(max_files, int)
            or not 1 <= max_files <= _MAX_OUTPUT_GC_FILES
        ):
            raise KnowledgeJobError(
                f"max_files must be between 1 and {_MAX_OUTPUT_GC_FILES}"
            )
        cutoff = self._coerce_time(now).timestamp() - grace_seconds
        removed: list[str] = []
        with self._output_publication_lock():
            with self._connection() as connection:
                referenced = {
                    row["output_path"]
                    for row in connection.execute(
                        "SELECT output_path FROM jobs WHERE status = ?",
                        (JobStatus.COMPLETED.value,),
                    )
                }
            with self._outputs_descriptor() as outputs_descriptor:
                scanned = 0
                with os.scandir(outputs_descriptor) as entries:
                    for entry in entries:
                        if scanned >= max_files:
                            break
                        scanned += 1
                        name = entry.name
                        is_temporary = _OUTPUT_TEMP_NAME.fullmatch(name) is not None
                        is_artifact = _OUTPUT_ARTIFACT_NAME.fullmatch(name) is not None
                        if not is_temporary and not is_artifact:
                            continue
                        relative_path = f"jobs/outputs/{name}"
                        if is_artifact and relative_path in referenced:
                            continue
                        try:
                            path_metadata = entry.stat(follow_symlinks=False)
                            descriptor = os.open(
                                name,
                                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                                dir_fd=outputs_descriptor,
                            )
                        except (FileNotFoundError, OSError):
                            continue
                        try:
                            descriptor_metadata = os.fstat(descriptor)
                            identity = (
                                descriptor_metadata.st_dev,
                                descriptor_metadata.st_ino,
                            )
                            if (
                                not stat.S_ISREG(path_metadata.st_mode)
                                or not stat.S_ISREG(descriptor_metadata.st_mode)
                                or path_metadata.st_nlink != 1
                                or descriptor_metadata.st_nlink != 1
                                or (path_metadata.st_dev, path_metadata.st_ino)
                                != identity
                                or descriptor_metadata.st_mtime > cutoff
                            ):
                                continue
                            os.unlink(name, dir_fd=outputs_descriptor)
                            removed.append(relative_path)
                        finally:
                            os.close(descriptor)
                if removed:
                    os.fsync(outputs_descriptor)
        return removed

    def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        job_type: KnowledgeJobType | None = None,
    ) -> list[KnowledgeJobRecord]:
        if status is not None and not isinstance(status, JobStatus):
            raise KnowledgeJobError("status must be a JobStatus member")
        if job_type is not None and not isinstance(job_type, KnowledgeJobType):
            raise KnowledgeJobError("job_type must be a KnowledgeJobType member")
        clauses: list[str] = []
        parameters: list[str] = []
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status.value)
        if job_type is not None:
            clauses.append("job_type = ?")
            parameters.append(job_type.value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM jobs{where} ORDER BY created_at, job_id",
                parameters,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_events(self, job_id: str) -> list[dict[str, object]]:
        _require_identifier(job_id, "job_id")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT event_id, job_id, event_type, previous_status, status,
                       actor, reason, recorded_at, details_json
                FROM job_events WHERE job_id = ? ORDER BY event_sequence
                """,
                (job_id,),
            ).fetchall()
        events: list[dict[str, object]] = []
        for row in rows:
            try:
                details = json.loads(row["details_json"])
            except (TypeError, json.JSONDecodeError) as exc:
                raise KnowledgeJobError(
                    f"job event {row['event_id']} has invalid details JSON"
                ) from exc
            events.append(
                {
                    "event_id": row["event_id"],
                    "job_id": row["job_id"],
                    "event_type": row["event_type"],
                    "previous_status": row["previous_status"],
                    "status": row["status"],
                    "actor": row["actor"],
                    "reason": row["reason"],
                    "recorded_at": row["recorded_at"],
                    "details": details,
                }
            )
        return events

    def _prepare_storage(self) -> None:
        self.knowledge_root.mkdir(parents=True, exist_ok=True)
        if self.jobs_dir.is_symlink():
            raise KnowledgeJobError("jobs directory must not be a symlink")
        self.jobs_dir.mkdir(mode=0o700, exist_ok=True)
        jobs_metadata = os.lstat(self.jobs_dir)
        if not stat.S_ISDIR(jobs_metadata.st_mode):
            raise KnowledgeJobError("jobs directory is unsafe")
        self._jobs_dir_identity = (jobs_metadata.st_dev, jobs_metadata.st_ino)
        self._revalidate_jobs_directory()
        try:
            database_metadata = os.lstat(self.database_path)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(database_metadata.st_mode):
            raise KnowledgeJobError("jobs database must not be a symlink")
        if not stat.S_ISREG(database_metadata.st_mode):
            raise KnowledgeJobError("jobs database is unsafe")
        if database_metadata.st_nlink != 1:
            raise KnowledgeJobError("jobs database must not be a hard link")

    def _initialize_database(self) -> None:
        with self._connection(initialize=True) as connection:
            schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            if schema_version not in {0, _SCHEMA_VERSION}:
                raise KnowledgeJobError(
                    f"unsupported jobs database schema version: {schema_version}"
                )
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    stable_key TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    handler_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL CHECK (attempts >= 0),
                    max_attempts INTEGER NOT NULL CHECK (max_attempts > 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    next_retry_at TEXT NOT NULL DEFAULT '',
                    lease_owner TEXT NOT NULL DEFAULT '',
                    lease_token TEXT NOT NULL DEFAULT '',
                    lease_expires_at TEXT NOT NULL DEFAULT '',
                    output_path TEXT NOT NULL DEFAULT '',
                    output_sha256 TEXT NOT NULL DEFAULT '',
                    last_error_code TEXT NOT NULL DEFAULT '',
                    last_error_message TEXT NOT NULL DEFAULT '',
                    CHECK (
                        (status = 'running' AND lease_owner <> '' AND lease_token <> '' AND lease_expires_at <> '')
                        OR
                        (status <> 'running' AND lease_owner = '' AND lease_token = '' AND lease_expires_at = '')
                    )
                );

                CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_idempotency
                ON jobs (job_type, stable_key, input_sha256, handler_version);

                CREATE TABLE IF NOT EXISTS job_events (
                    event_sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    job_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    previous_status TEXT,
                    status TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS ix_job_events_job
                ON job_events (job_id, event_sequence);

                PRAGMA user_version = 1;
                """
            )
            self._validate_schema(connection)

    @contextmanager
    def _connection(self, *, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        del initialize
        self._revalidate_jobs_directory()
        nofollow = getattr(os, "O_NOFOLLOW", None)
        if nofollow is None:
            raise KnowledgeJobError("O_NOFOLLOW is required for the jobs database")
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow
        jobs_descriptor: int | None = None
        guard_descriptor: int | None = None
        connection: sqlite3.Connection | None = None
        try:
            jobs_descriptor = os.open(self.jobs_dir, directory_flags)
            self._require_jobs_descriptor_identity(jobs_descriptor)
            guard_descriptor = os.open(
                "jobs.sqlite3",
                os.O_RDWR | os.O_CREAT | nofollow,
                0o600,
                dir_fd=jobs_descriptor,
            )
            os.fchmod(guard_descriptor, 0o600)
            os.fsync(jobs_descriptor)
            guard_metadata = os.fstat(guard_descriptor)
            if not stat.S_ISREG(guard_metadata.st_mode):
                raise KnowledgeJobError("jobs database is unsafe")
            if guard_metadata.st_nlink != 1:
                raise KnowledgeJobError("jobs database must not be a hard link")
            expected_identity = (guard_metadata.st_dev, guard_metadata.st_ino)
            if self._database_identity is None:
                self._database_identity = expected_identity
            elif self._database_identity != expected_identity:
                raise KnowledgeJobError("jobs database identity was replaced")
            self._revalidate_database_identity(guard_descriptor, expected_identity)
            connection = sqlite3.connect(
                self.database_path,
                timeout=5.0,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")
            self._revalidate_database_identity(guard_descriptor, expected_identity)
            try:
                yield connection
            finally:
                self._revalidate_database_identity(
                    guard_descriptor,
                    expected_identity,
                )
        except sqlite3.Error as exc:
            raise KnowledgeJobError(f"jobs database operation failed: {exc}") from exc
        except OSError as exc:
            raise KnowledgeJobError(f"unable to open jobs database safely: {exc}") from exc
        finally:
            if connection is not None:
                connection.close()
            if guard_descriptor is not None:
                os.close(guard_descriptor)
            if jobs_descriptor is not None:
                os.close(jobs_descriptor)

    def _revalidate_jobs_directory(self) -> None:
        expected = self._jobs_dir_identity
        if expected is None:
            raise KnowledgeJobError("jobs directory identity is unavailable")
        try:
            metadata = os.lstat(self.jobs_dir)
        except OSError as exc:
            raise KnowledgeJobError("jobs directory identity was replaced") from exc
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or (metadata.st_dev, metadata.st_ino) != expected
        ):
            raise KnowledgeJobError("jobs directory identity was replaced")

    def _require_jobs_descriptor_identity(self, descriptor: int) -> None:
        self._revalidate_jobs_directory()
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or (metadata.st_dev, metadata.st_ino) != self._jobs_dir_identity
        ):
            raise KnowledgeJobError("jobs directory identity was replaced")

    def _revalidate_database_identity(
        self,
        descriptor: int,
        expected_identity: tuple[int, int],
    ) -> None:
        self._revalidate_jobs_directory()
        try:
            descriptor_metadata = os.fstat(descriptor)
            path_metadata = os.lstat(self.database_path)
        except OSError as exc:
            raise KnowledgeJobError("jobs database identity was replaced") from exc
        if (
            not stat.S_ISREG(descriptor_metadata.st_mode)
            or not stat.S_ISREG(path_metadata.st_mode)
            or stat.S_ISLNK(path_metadata.st_mode)
            or descriptor_metadata.st_nlink != 1
            or path_metadata.st_nlink != 1
            or (descriptor_metadata.st_dev, descriptor_metadata.st_ino)
            != expected_identity
            or (path_metadata.st_dev, path_metadata.st_ino) != expected_identity
            or self._database_identity != expected_identity
        ):
            raise KnowledgeJobError("jobs database identity was replaced")

    @contextmanager
    def _transaction(self, *, immediate: bool) -> Iterator[sqlite3.Connection]:
        with self._connection() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
                yield connection
                connection.execute("COMMIT")
            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def _read_job_in(
        self,
        connection: sqlite3.Connection,
        job_id: str,
    ) -> KnowledgeJobRecord:
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if row is None:
            raise KnowledgeJobError(f"unknown job_id: {job_id}")
        return self._row_to_record(row)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> KnowledgeJobRecord:
        try:
            attempts = row["attempts"]
            max_attempts = row["max_attempts"]
            if (
                type(attempts) is not int
                or type(max_attempts) is not int
                or not 0 <= attempts <= _MAX_ATTEMPTS
                or not 1 <= max_attempts <= _MAX_ATTEMPTS
                or attempts > max_attempts
            ):
                raise ValueError("attempt counts exceed the bounded policy")
            payload = json.loads(row["payload_json"])
            if not isinstance(payload, dict):
                raise TypeError("payload must be a JSON object")
            return KnowledgeJobRecord(
                job_id=row["job_id"],
                job_type=KnowledgeJobType(row["job_type"]),
                stable_key=row["stable_key"],
                input_sha256=row["input_sha256"],
                payload=payload,
                handler_version=row["handler_version"],
                status=JobStatus(row["status"]),
                attempts=attempts,
                max_attempts=max_attempts,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                next_retry_at=row["next_retry_at"],
                lease_owner=row["lease_owner"],
                lease_token=row["lease_token"],
                lease_expires_at=row["lease_expires_at"],
                output_path=row["output_path"],
                output_sha256=row["output_sha256"],
                last_error_code=row["last_error_code"],
                last_error_message=row["last_error_message"],
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            identifier = row["job_id"] if "job_id" in row.keys() else "unknown"
            raise KnowledgeJobError(f"job record {identifier} is corrupt: {exc}") from exc

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        *,
        job_id: str,
        event_type: str,
        previous_status: JobStatus | None,
        status: JobStatus,
        actor: str,
        reason: str,
        recorded_at: str,
        details: dict[str, object],
    ) -> None:
        details_json = _canonical_json_bytes(
            details,
            field_name="job event details",
        ).decode("utf-8")
        connection.execute(
            """
            INSERT INTO job_events (
                event_id, job_id, event_type, previous_status, status,
                actor, reason, recorded_at, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"event_{uuid4().hex}",
                job_id,
                event_type,
                previous_status.value if previous_status is not None else None,
                status.value,
                actor,
                reason,
                recorded_at,
                details_json,
            ),
        )

    @staticmethod
    def _job_id(spec: KnowledgeJobSpec) -> str:
        identity = {
            "job_type": spec.job_type.value,
            "stable_key": spec.stable_key,
            "input_sha256": spec.input_sha256,
            "handler_version": spec.handler_version,
        }
        digest = hashlib.sha256(
            _canonical_json_bytes(identity, field_name="job identity")
        ).hexdigest()
        return f"job_{digest}"

    @staticmethod
    def _job_type_values(job_types: set[KnowledgeJobType]) -> tuple[str, ...]:
        if not isinstance(job_types, set) or not job_types:
            raise KnowledgeJobError("job_types must be a non-empty set")
        if any(not isinstance(value, KnowledgeJobType) for value in job_types):
            raise KnowledgeJobError("job_types must contain KnowledgeJobType members")
        return tuple(sorted(value.value for value in job_types))

    @staticmethod
    def _require_lease_seconds(value: int) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= _MAX_LEASE_SECONDS
        ):
            raise KnowledgeJobError(
                f"lease_seconds must be between 1 and {_MAX_LEASE_SECONDS}"
            )

    @staticmethod
    def _require_running(record: KnowledgeJobRecord) -> None:
        if record.status != JobStatus.RUNNING:
            raise KnowledgeJobError(
                f"job must be running, found {record.status.value}"
            )

    @staticmethod
    def _require_active_lease(record: KnowledgeJobRecord, now: datetime) -> None:
        expires_at = datetime.fromisoformat(record.lease_expires_at)
        if expires_at <= now:
            raise KnowledgeJobError("job lease has expired")

    @staticmethod
    def _require_current_lease_token(
        record: KnowledgeJobRecord,
        lease_token: str,
    ) -> None:
        if (
            type(lease_token) is not str
            or not lease_token
            or not hmac.compare_digest(record.lease_token, lease_token)
        ):
            raise KnowledgeJobError("operation requires the current lease token")

    @staticmethod
    def _retry_delay(attempts: int) -> int:
        if type(attempts) is not int or not 1 <= attempts <= _MAX_ATTEMPTS:
            raise KnowledgeJobError("attempt count exceeds the bounded retry policy")
        return min(30 * (2 ** max(0, attempts - 1)), 15 * 60)

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection) -> None:
        quick_check = [row[0] for row in connection.execute("PRAGMA quick_check")]
        if quick_check != ["ok"]:
            raise KnowledgeJobError(
                "jobs database quick_check failed: " + ", ".join(quick_check)
            )

        expected_jobs_columns = [
            "job_id",
            "job_type",
            "stable_key",
            "input_sha256",
            "payload_json",
            "handler_version",
            "status",
            "attempts",
            "max_attempts",
            "created_at",
            "updated_at",
            "next_retry_at",
            "lease_owner",
            "lease_token",
            "lease_expires_at",
            "output_path",
            "output_sha256",
            "last_error_code",
            "last_error_message",
        ]
        expected_event_columns = [
            "event_sequence",
            "event_id",
            "job_id",
            "event_type",
            "previous_status",
            "status",
            "actor",
            "reason",
            "recorded_at",
            "details_json",
        ]
        jobs_columns = [
            row["name"] for row in connection.execute("PRAGMA table_info('jobs')")
        ]
        event_columns = [
            row["name"]
            for row in connection.execute("PRAGMA table_info('job_events')")
        ]
        if jobs_columns != expected_jobs_columns or event_columns != expected_event_columns:
            raise KnowledgeJobError("jobs database schema fingerprint does not match")

        index_rows = connection.execute("PRAGMA index_list('jobs')").fetchall()
        idempotency_index = next(
            (
                row
                for row in index_rows
                if row["name"] == "uq_jobs_idempotency" and row["unique"] == 1
            ),
            None,
        )
        if idempotency_index is None:
            raise KnowledgeJobError("jobs database schema fingerprint lacks unique index")
        index_columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA index_info('uq_jobs_idempotency')"
            )
        ]
        if index_columns != [
            "job_type",
            "stable_key",
            "input_sha256",
            "handler_version",
        ]:
            raise KnowledgeJobError("jobs database schema fingerprint has wrong index")

        foreign_keys = connection.execute(
            "PRAGMA foreign_key_list('job_events')"
        ).fetchall()
        if not any(
            row["table"] == "jobs"
            and row["from"] == "job_id"
            and row["to"] == "job_id"
            and row["on_delete"].casefold() == "restrict"
            for row in foreign_keys
        ):
            raise KnowledgeJobError("jobs database schema fingerprint lacks foreign key")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise KnowledgeJobError("jobs database foreign-key check failed")

        jobs_sql_row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
        ).fetchone()
        jobs_sql = " ".join((jobs_sql_row["sql"] or "").casefold().split())
        required_constraints = (
            "check (attempts >= 0)",
            "check (max_attempts > 0)",
            "status = 'running' and lease_owner <> '' and lease_token <> ''",
            "status <> 'running' and lease_owner = '' and lease_token = ''",
        )
        if any(fragment not in jobs_sql for fragment in required_constraints):
            raise KnowledgeJobError(
                "jobs database schema fingerprint lacks required constraints"
            )

    @staticmethod
    def _sanitize_message(message: str) -> str:
        sanitized = _URL_CREDENTIALS.sub(
            r"\1[REDACTED]@",
            message[:_MAX_SANITIZE_INPUT_CHARS],
        )
        sanitized = _JSON_SECRET_LABEL.sub(r"\1[REDACTED]\2", sanitized)
        sanitized = _QUOTED_SECRET_LABEL.sub(r"\1[REDACTED]", sanitized)
        sanitized = _AUTHORIZATION_VALUE.sub(r"\1[REDACTED]", sanitized)
        sanitized = _SECRET_LABEL.sub(r"\1[REDACTED]", sanitized)
        sanitized = " ".join(sanitized.split())
        if not sanitized:
            sanitized = "[REDACTED]"
        return sanitized[:_MAX_ERROR_MESSAGE_CHARS]

    @staticmethod
    def _sanitize_error_code(error_code: str) -> str:
        if _SENSITIVE_ERROR_CODE.search(error_code):
            return "redacted_error"
        return error_code

    @contextmanager
    def _open_verified_output(
        self,
        output_path: Path | str,
        expected_digest: str,
    ) -> Iterator[_VerifiedOutput]:
        if not isinstance(output_path, (Path, str)):
            raise KnowledgeJobError("output path must be a path or string")
        candidate = Path(output_path)
        if not candidate.is_absolute():
            candidate = self.knowledge_root / candidate
        if candidate.is_symlink():
            raise KnowledgeJobError("output path must be an existing regular file")
        try:
            resolved = candidate.resolve(strict=True)
            relative = resolved.relative_to(self.knowledge_root)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            raise KnowledgeJobError(
                "output path must exist inside knowledge_root"
            ) from exc
        if relative.parts and relative.parts[0] == "jobs":
            raise KnowledgeJobError("output path must not be inside the jobs directory")
        current = self.knowledge_root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise KnowledgeJobError("output path must be an existing regular file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(resolved, flags)
        except OSError as exc:
            raise KnowledgeJobError("output path must be an existing regular file") from exc
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise KnowledgeJobError("output path must be an existing regular file")
            if metadata.st_size > MAX_JOB_OUTPUT_BYTES:
                raise KnowledgeJobError("output exceeds the maximum byte size")
            digest = hashlib.sha256()
            bytes_read = 0
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > MAX_JOB_OUTPUT_BYTES:
                    raise KnowledgeJobError("output exceeds the maximum byte size")
                digest.update(chunk)
            after = os.fstat(descriptor)
            if (
                metadata.st_dev != after.st_dev
                or metadata.st_ino != after.st_ino
                or metadata.st_size != after.st_size
                or metadata.st_mtime_ns != after.st_mtime_ns
            ):
                raise KnowledgeJobError("output file changed during digest verification")
            actual_digest = digest.hexdigest()
            if actual_digest != expected_digest:
                raise KnowledgeJobError("output digest does not match output file")
            verified = _VerifiedOutput(
                path=resolved,
                relative_path=relative.as_posix(),
                descriptor=descriptor,
                device=after.st_dev,
                inode=after.st_ino,
                size=after.st_size,
                mtime_ns=after.st_mtime_ns,
                digest=actual_digest,
            )
            yield verified
        finally:
            os.close(descriptor)

    @staticmethod
    def _validate_output_binding(verified: _VerifiedOutput) -> None:
        try:
            path_metadata = os.stat(verified.path, follow_symlinks=False)
            descriptor_metadata = os.fstat(verified.descriptor)
        except OSError as exc:
            raise KnowledgeJobError(
                "verified output path was replaced before completion"
            ) from exc
        expected_identity = (
            verified.device,
            verified.inode,
            verified.size,
            verified.mtime_ns,
        )
        if (
            not stat.S_ISREG(path_metadata.st_mode)
            or (
                path_metadata.st_dev,
                path_metadata.st_ino,
                path_metadata.st_size,
                path_metadata.st_mtime_ns,
            )
            != expected_identity
            or (
                descriptor_metadata.st_dev,
                descriptor_metadata.st_ino,
                descriptor_metadata.st_size,
                descriptor_metadata.st_mtime_ns,
            )
            != expected_identity
        ):
            raise KnowledgeJobError(
                "verified output path was replaced before completion"
            )

    def _publish_verified_output(self, verified: _VerifiedOutput) -> str:
        if verified.size > MAX_JOB_OUTPUT_BYTES:
            raise KnowledgeJobError("output exceeds the maximum byte size")
        final_name = f"{verified.digest}.artifact"
        relative_path = f"jobs/outputs/{final_name}"
        with self._outputs_descriptor() as outputs_descriptor:
            existing_digest = self._digest_file_at(outputs_descriptor, final_name)
            if existing_digest is not None:
                if existing_digest != verified.digest:
                    raise KnowledgeJobError(
                        "content-addressed output has conflicting bytes"
                    )
                os.fsync(outputs_descriptor)
                return relative_path

            temporary_name = f".{verified.digest}.{uuid4().hex}.tmp"
            temporary_created = False
            try:
                descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o400,
                    dir_fd=outputs_descriptor,
                )
                temporary_created = True
                copied_digest = hashlib.sha256()
                copied_bytes = 0
                try:
                    os.lseek(verified.descriptor, 0, os.SEEK_SET)
                    while True:
                        chunk = os.read(verified.descriptor, 1024 * 1024)
                        if not chunk:
                            break
                        copied_bytes += len(chunk)
                        if copied_bytes > MAX_JOB_OUTPUT_BYTES:
                            raise KnowledgeJobError("output exceeds the maximum byte size")
                        copied_digest.update(chunk)
                        self._write_all(descriptor, chunk)
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                if copied_digest.hexdigest() != verified.digest:
                    raise KnowledgeJobError(
                        "verified output changed while creating immutable snapshot"
                    )
                try:
                    os.link(
                        temporary_name,
                        final_name,
                        src_dir_fd=outputs_descriptor,
                        dst_dir_fd=outputs_descriptor,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    existing_digest = self._digest_file_at(
                        outputs_descriptor,
                        final_name,
                    )
                    if existing_digest != verified.digest:
                        raise KnowledgeJobError(
                            "content-addressed output appeared with conflicting bytes"
                        )
                os.fsync(outputs_descriptor)
            except OSError as exc:
                raise KnowledgeJobError(
                    f"unable to publish immutable job output: {exc}"
                ) from exc
            finally:
                if temporary_created:
                    try:
                        os.unlink(temporary_name, dir_fd=outputs_descriptor)
                    except FileNotFoundError:
                        pass
                    os.fsync(outputs_descriptor)
        return relative_path

    @contextmanager
    def _output_publication_lock(self) -> Iterator[None]:
        self._revalidate_jobs_directory()
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        jobs_descriptor: int | None = None
        lock_descriptor: int | None = None
        lock_acquired = False
        try:
            try:
                jobs_descriptor = os.open(self.jobs_dir, directory_flags)
                self._require_jobs_descriptor_identity(jobs_descriptor)
                lock_descriptor = os.open(
                    ".outputs.lock",
                    os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=jobs_descriptor,
                )
                lock_metadata = os.fstat(lock_descriptor)
                if (
                    not stat.S_ISREG(lock_metadata.st_mode)
                    or lock_metadata.st_nlink != 1
                ):
                    raise KnowledgeJobError("output publication lock is unsafe")
                os.fsync(jobs_descriptor)
                fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
                lock_acquired = True
            except OSError as exc:
                raise KnowledgeJobError(
                    f"unable to open output publication lock: {exc}"
                ) from exc
            yield
        finally:
            try:
                if lock_descriptor is not None:
                    try:
                        if lock_acquired:
                            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
                    finally:
                        os.close(lock_descriptor)
            finally:
                if jobs_descriptor is not None:
                    os.close(jobs_descriptor)

    @contextmanager
    def _outputs_descriptor(self) -> Iterator[int]:
        self._revalidate_jobs_directory()
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        jobs_descriptor: int | None = None
        outputs_descriptor: int | None = None
        outputs_created = False
        try:
            try:
                jobs_descriptor = os.open(self.jobs_dir, flags)
                self._require_jobs_descriptor_identity(jobs_descriptor)
            except OSError as exc:
                raise KnowledgeJobError(f"jobs directory is unsafe: {exc}") from exc
            try:
                os.mkdir("outputs", mode=0o700, dir_fd=jobs_descriptor)
                outputs_created = True
            except FileExistsError:
                pass
            try:
                outputs_descriptor = os.open(
                    "outputs",
                    flags,
                    dir_fd=jobs_descriptor,
                )
            except OSError as exc:
                raise KnowledgeJobError(
                    f"job outputs directory is unsafe: {exc}"
                ) from exc
            if outputs_created:
                os.fsync(jobs_descriptor)
            yield outputs_descriptor
        finally:
            if outputs_descriptor is not None:
                os.close(outputs_descriptor)
            if jobs_descriptor is not None:
                os.close(jobs_descriptor)

    @staticmethod
    def _digest_file_at(directory_descriptor: int, name: str) -> str | None:
        try:
            descriptor = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=directory_descriptor,
            )
        except FileNotFoundError:
            return None
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise KnowledgeJobError(
                    "content-addressed output is not a regular file"
                )
            if metadata.st_size > MAX_JOB_OUTPUT_BYTES:
                raise KnowledgeJobError("output exceeds the maximum byte size")
            digest = hashlib.sha256()
            bytes_read = 0
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    return digest.hexdigest()
                bytes_read += len(chunk)
                if bytes_read > MAX_JOB_OUTPUT_BYTES:
                    raise KnowledgeJobError("output exceeds the maximum byte size")
                digest.update(chunk)
        finally:
            os.close(descriptor)

    @staticmethod
    def _write_all(descriptor: int, content: bytes) -> None:
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise KnowledgeJobError("failed to write complete job output snapshot")
            offset += written

    @classmethod
    def _coerce_time(cls, value: datetime | None) -> datetime:
        if value is None:
            return datetime.now(timezone.utc)
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise KnowledgeJobError("now must be a timezone-aware datetime")
        return value.astimezone(timezone.utc)

    @classmethod
    def _completion_time(cls, requested: datetime | None) -> datetime:
        actual = datetime.now(timezone.utc)
        if requested is None:
            return actual
        return max(cls._coerce_time(requested), actual)

    @classmethod
    def _format_time(cls, value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat()

    @classmethod
    def _time_text(cls, value: datetime | None) -> str:
        return cls._format_time(cls._coerce_time(value))


def _canonical_json_bytes(value: object, *, field_name: str) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError(f"{field_name} must contain strict JSON: {exc}") from exc


def _require_trimmed_text(value: str, field_name: str) -> None:
    if type(value) is not str or not value or value != value.strip():
        raise KnowledgeJobError(f"{field_name} must be a nonblank trimmed string")


def _require_identifier(value: str, field_name: str) -> None:
    _require_trimmed_text(value, field_name)
    if not _IDENTIFIER.fullmatch(value):
        raise KnowledgeJobError(f"{field_name} must be a stable identifier")


def _require_sha256(value: str, field_name: str) -> None:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise KnowledgeJobError(f"{field_name} must be a lowercase SHA-256 digest")


__all__ = [
    "MAX_JOB_OUTPUT_BYTES",
    "KnowledgeJobError",
    "KnowledgeJobSpec",
    "KnowledgeJobStore",
]
