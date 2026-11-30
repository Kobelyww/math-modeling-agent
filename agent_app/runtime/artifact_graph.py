from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_app.runtime.contracts import (
    ArtifactState,
    ArtifactVersion,
    NewRunEvent,
)
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger


class ArtifactGraph:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
        run_dir: Path | str,
    ) -> None:
        self.database = database
        self.event_ledger = event_ledger
        self.run_dir = Path(run_dir).resolve()

    def register_file(
        self,
        run_id: str,
        relative_path: Path,
        kind: str,
        produced_by_event_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactVersion:
        with self.database.transaction() as connection:
            return self._register_file_in_transaction(
                connection,
                run_id,
                relative_path,
                kind,
                produced_by_event_id,
                metadata,
            )

    def _register_file_in_transaction(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        relative_path: Path,
        kind: str,
        produced_by_event_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactVersion:
        logical_path, file_path = self._resolve_file(relative_path)
        file_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        self._store_content_snapshot(file_path, file_digest)
        metadata = {} if metadata is None else metadata
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")

        current_row = connection.execute(
            """
            SELECT * FROM artifacts
            WHERE run_id = ? AND logical_path = ?
            ORDER BY version DESC
            LIMIT 1
            """,
            (run_id, logical_path.as_posix()),
        ).fetchone()
        if (
            current_row is not None
            and current_row["digest"] == file_digest
            and current_row["state"] == ArtifactState.VALID.value
        ):
            return self._from_row(current_row)

        version = 1 if current_row is None else int(current_row["version"]) + 1
        artifact_id = f"artifact_{uuid4().hex}"
        now = self._now()
        connection.execute(
            """
            INSERT INTO artifacts(
                artifact_id, run_id, logical_path, kind, version, digest,
                state, produced_by_event_id, metadata_json, stale_reason,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
            """,
            (
                artifact_id,
                run_id,
                logical_path.as_posix(),
                kind,
                version,
                file_digest,
                ArtifactState.VALID.value,
                produced_by_event_id,
                canonical_json(metadata),
                now,
                now,
            ),
        )
        artifact = ArtifactVersion(
            artifact_id=artifact_id,
            run_id=run_id,
            logical_path=logical_path,
            kind=kind,
            version=version,
            digest=file_digest,
            state=ArtifactState.VALID,
            produced_by_event_id=produced_by_event_id,
            metadata=metadata,
        )
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="artifact.versioned",
                actor_id="artifact_graph",
                payload={
                    "artifact_id": artifact_id,
                    "logical_path": logical_path.as_posix(),
                    "kind": kind,
                    "version": version,
                    "digest": file_digest,
                    "produced_by_event_id": produced_by_event_id,
                },
                causation_id=produced_by_event_id,
            ),
        )
        return artifact

    def register_replacement(
        self,
        run_id: str,
        relative_path: Path,
        kind: str,
        produced_by_event_id: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
        *,
        expected_artifact_id: str | None = None,
        expected_version: int | None = None,
        expected_digest: str | None = None,
    ) -> tuple[ArtifactVersion, list[ArtifactVersion]]:
        with self.database.transaction() as connection:
            return self._register_replacement_in_transaction(
                connection,
                run_id,
                relative_path,
                kind,
                produced_by_event_id,
                reason,
                metadata,
                expected_artifact_id=expected_artifact_id,
                expected_version=expected_version,
                expected_digest=expected_digest,
            )

    def _register_replacement_in_transaction(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        relative_path: Path,
        kind: str,
        produced_by_event_id: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
        *,
        expected_artifact_id: str | None = None,
        expected_version: int | None = None,
        expected_digest: str | None = None,
    ) -> tuple[ArtifactVersion, list[ArtifactVersion]]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("replacement reason must be nonblank")
        if (expected_artifact_id is None) != (expected_version is None):
            raise ValueError(
                "expected_artifact_id and expected_version must be supplied together"
            )
        logical_path, file_path = self._resolve_file(relative_path)
        current_row = connection.execute(
            """
            SELECT * FROM artifacts
            WHERE run_id = ? AND logical_path = ?
            ORDER BY version DESC
            LIMIT 1
            """,
            (run_id, logical_path.as_posix()),
        ).fetchone()
        if current_row is None:
            raise ValueError("replacement requires a current artifact")
        current = self._from_row(current_row)
        identity_conflict = (
            expected_artifact_id is not None
            and (
                current.artifact_id != expected_artifact_id
                or current.version != expected_version
                or (
                    expected_digest is not None
                    and current.digest != expected_digest
                )
            )
        )
        if identity_conflict:
            self._restore_content_snapshot(current.digest, file_path)
            raise ArtifactVersionConflict(
                "current artifact no longer matches the expected revision target",
                current=current,
            )
        if current.kind != kind:
            self._restore_content_snapshot(current.digest, file_path)
            raise ValueError("replacement kind must match the current artifact kind")

        candidate_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if (
            candidate_digest == current.digest
            and current.state is ArtifactState.VALID
        ):
            self._store_content_snapshot(file_path, candidate_digest)
            return current, []

        merged_metadata = dict(current.metadata)
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be an object")
            merged_metadata.update(metadata)
        replacement = self._register_file_in_transaction(
            connection,
            run_id,
            logical_path,
            kind,
            produced_by_event_id,
            merged_metadata,
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO artifact_dependencies(
                parent_artifact_id, child_artifact_id, created_at
            )
            SELECT parent_artifact_id, ?, ?
            FROM artifact_dependencies
            WHERE child_artifact_id = ?
            """,
            (replacement.artifact_id, self._now(), current.artifact_id),
        )
        invalidated = self._invalidate_descendants_in_transaction(
            connection,
            current.artifact_id,
            reason.strip(),
        )
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="artifact.replaced",
                actor_id="artifact_graph",
                payload={
                    "old_artifact_id": current.artifact_id,
                    "old_version": current.version,
                    "replacement_artifact_id": replacement.artifact_id,
                    "replacement_version": replacement.version,
                    "logical_path": logical_path.as_posix(),
                    "invalidated_artifact_ids": [
                        artifact.artifact_id for artifact in invalidated
                    ],
                    "reason": reason.strip(),
                },
                causation_id=produced_by_event_id,
            ),
        )
        return replacement, invalidated

    def current(self, run_id: str, relative_path: Path) -> ArtifactVersion | None:
        logical_path = self._validate_relative_path(relative_path)
        with self.database.connection() as connection:
            return self._current_in_transaction(connection, run_id, logical_path)

    def _current_in_transaction(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        relative_path: Path,
    ) -> ArtifactVersion | None:
        logical_path = self._validate_relative_path(relative_path)
        row = connection.execute(
            """
            SELECT * FROM artifacts
            WHERE run_id = ? AND logical_path = ?
            ORDER BY version DESC
            LIMIT 1
            """,
            (run_id, logical_path.as_posix()),
        ).fetchone()
        return self._from_row(row) if row is not None else None

    def add_dependency(self, parent_artifact_id: str, child_artifact_id: str) -> None:
        with self.database.transaction() as connection:
            self._add_dependency_in_transaction(
                connection,
                parent_artifact_id,
                child_artifact_id,
            )

    def _add_dependency_in_transaction(
        self,
        connection: sqlite3.Connection,
        parent_artifact_id: str,
        child_artifact_id: str,
    ) -> None:
        rows = connection.execute(
            "SELECT artifact_id, run_id FROM artifacts WHERE artifact_id IN (?, ?)",
            (parent_artifact_id, child_artifact_id),
        ).fetchall()
        by_id = {row["artifact_id"]: row for row in rows}
        if parent_artifact_id not in by_id or child_artifact_id not in by_id:
            raise ValueError("both dependency artifacts must exist")
        if by_id[parent_artifact_id]["run_id"] != by_id[child_artifact_id]["run_id"]:
            raise ValueError("dependency artifacts must belong to the same run")
        connection.execute(
            """
            INSERT OR IGNORE INTO artifact_dependencies(
                parent_artifact_id, child_artifact_id, created_at
            ) VALUES (?, ?, ?)
            """,
            (parent_artifact_id, child_artifact_id, self._now()),
        )

    def invalidate_descendants(
        self,
        artifact_id: str,
        reason: str,
    ) -> list[ArtifactVersion]:
        with self.database.transaction() as connection:
            return self._invalidate_descendants_in_transaction(
                connection,
                artifact_id,
                reason,
            )

    def _invalidate_descendants_in_transaction(
        self,
        connection: sqlite3.Connection,
        artifact_id: str,
        reason: str,
    ) -> list[ArtifactVersion]:
        if not reason.strip():
            raise ValueError("invalidation reason must be nonblank")
        source = connection.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        if source is None:
            raise ValueError("source artifact does not exist")

        rows = connection.execute(
            """
            WITH RECURSIVE descendants(artifact_id) AS (
                SELECT child_artifact_id
                FROM artifact_dependencies
                WHERE parent_artifact_id = ?
                UNION
                SELECT dependencies.child_artifact_id
                FROM artifact_dependencies AS dependencies
                JOIN descendants
                  ON dependencies.parent_artifact_id = descendants.artifact_id
            )
            SELECT artifacts.*
            FROM artifacts
            JOIN descendants USING(artifact_id)
            WHERE artifacts.state <> 'stale'
            ORDER BY artifacts.logical_path, artifacts.version
            """,
            (artifact_id,),
        ).fetchall()
        if not rows:
            return []

        invalidated_ids = [row["artifact_id"] for row in rows]
        placeholders = ",".join("?" for _ in invalidated_ids)
        connection.execute(
            f"""
            UPDATE artifacts
            SET state = ?, stale_reason = ?, updated_at = ?
            WHERE artifact_id IN ({placeholders})
            """,
            (
                ArtifactState.STALE.value,
                reason,
                self._now(),
                *invalidated_ids,
            ),
        )
        invalidated = [
            self._from_row_with_state(row, ArtifactState.STALE) for row in rows
        ]
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=source["run_id"],
                event_type="artifact.invalidated",
                actor_id="artifact_graph",
                payload={
                    "source_artifact_id": artifact_id,
                    "artifact_ids": invalidated_ids,
                    "reason": reason,
                },
                causation_id=source["produced_by_event_id"],
            ),
        )
        return invalidated

    def list_current(
        self,
        run_id: str,
        include_stale: bool = False,
    ) -> list[ArtifactVersion]:
        state_filter = "" if include_stale else "AND artifacts.state <> 'stale'"
        with self.database.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT artifacts.*
                FROM artifacts
                JOIN (
                    SELECT logical_path, MAX(version) AS version
                    FROM artifacts
                    WHERE run_id = ?
                    GROUP BY logical_path
                ) AS current_versions
                  ON current_versions.logical_path = artifacts.logical_path
                 AND current_versions.version = artifacts.version
                WHERE artifacts.run_id = ? {state_filter}
                ORDER BY artifacts.logical_path
                """,
                (run_id, run_id),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def _resolve_file(self, relative_path: Path) -> tuple[Path, Path]:
        logical_path = self._validate_relative_path(relative_path)
        candidate = self.run_dir.joinpath(logical_path)
        cursor = self.run_dir
        for part in logical_path.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError("artifact path must not contain a symlink")
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"artifact file does not exist: {logical_path}") from exc
        try:
            resolved.relative_to(self.run_dir)
        except ValueError as exc:
            raise ValueError("artifact path must stay beneath the run root") from exc
        if not resolved.is_file():
            raise ValueError("artifact path must reference a regular file")
        return logical_path, resolved

    def _store_content_snapshot(self, file_path: Path, digest: str) -> None:
        snapshot = self._snapshot_path(digest)
        if snapshot.exists():
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest:
                raise RuntimeError("artifact content snapshot digest mismatch")
            return
        content = file_path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError("artifact bytes changed while creating a snapshot")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        temporary = snapshot.with_name(f".{snapshot.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(content)
        temporary.replace(snapshot)

    def _restore_content_snapshot(self, digest: str, file_path: Path) -> None:
        snapshot = self._snapshot_path(digest)
        try:
            content = snapshot.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactVersionConflict(
                "version conflict could not restore the accepted artifact bytes"
            ) from exc
        if hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError("artifact content snapshot digest mismatch")
        temporary = file_path.with_name(f".{file_path.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(content)
        temporary.replace(file_path)

    def _snapshot_path(self, digest: str) -> Path:
        return self.run_dir / ".runtime" / "artifact_blobs" / digest

    @staticmethod
    def _validate_relative_path(relative_path: Path) -> Path:
        path = Path(relative_path)
        if path.is_absolute() or not path.parts or path == Path(".") or ".." in path.parts:
            raise ValueError("artifact path must stay beneath the run root")
        return Path(*path.parts)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ArtifactVersion:
        return ArtifactVersion(
            artifact_id=row["artifact_id"],
            run_id=row["run_id"],
            logical_path=Path(row["logical_path"]),
            kind=row["kind"],
            version=int(row["version"]),
            digest=row["digest"],
            state=ArtifactState(row["state"]),
            produced_by_event_id=row["produced_by_event_id"],
            metadata=json.loads(row["metadata_json"]),
        )

    @classmethod
    def _from_row_with_state(
        cls,
        row: sqlite3.Row,
        state: ArtifactState,
    ) -> ArtifactVersion:
        artifact = cls._from_row(row)
        return ArtifactVersion(
            artifact_id=artifact.artifact_id,
            run_id=artifact.run_id,
            logical_path=artifact.logical_path,
            kind=artifact.kind,
            version=artifact.version,
            digest=artifact.digest,
            state=state,
            produced_by_event_id=artifact.produced_by_event_id,
            metadata=artifact.metadata,
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ArtifactVersionConflict(RuntimeError):
    code = "version_conflict"

    def __init__(
        self,
        message: str,
        *,
        current: ArtifactVersion | None = None,
    ) -> None:
        super().__init__(f"{self.code}: {message}")
        self.current = current


__all__ = ["ArtifactGraph", "ArtifactVersionConflict"]
