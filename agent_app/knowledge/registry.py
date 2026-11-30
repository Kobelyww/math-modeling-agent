from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Iterator
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.contracts import (
    AccessScope,
    Corpus,
    ExtractionStatus,
    RightsStatus,
    SourceMetadata,
)


class SourceRegistryError(RuntimeError):
    pass


ALLOWED_EXTRACTION_TRANSITIONS = {
    ExtractionStatus.PENDING: {
        ExtractionStatus.VERIFIED,
        ExtractionStatus.VISUAL_REVIEW_REQUIRED,
        ExtractionStatus.FAILED,
    },
    ExtractionStatus.VISUAL_REVIEW_REQUIRED: {
        ExtractionStatus.PENDING,
        ExtractionStatus.VERIFIED,
        ExtractionStatus.FAILED,
    },
    ExtractionStatus.FAILED: {
        ExtractionStatus.PENDING,
        ExtractionStatus.VERIFIED,
        ExtractionStatus.VISUAL_REVIEW_REQUIRED,
    },
    ExtractionStatus.VERIFIED: set(),
}


@dataclass(frozen=True)
class RegistrationResult:
    source: SourceMetadata
    canonical_source_id: str
    duplicate_content: bool


_PROCESS_LOCKS: dict[Path, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


def _process_lock_for(path: Path) -> threading.RLock:
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[path] = lock
        return lock


class SourceRegistry:
    def __init__(self, knowledge_root: Path | str) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        self.registry_dir = self.knowledge_root / "registry"
        self.events_path = self.registry_dir / "sources.jsonl"
        self.tombstones_path = self.registry_dir / "tombstones.jsonl"

    def register(self, source: SourceMetadata) -> RegistrationResult:
        with self._locked_events_file() as events_descriptor:
            events = self._read_events_locked(events_descriptor)
            latest = self._latest_sources(events)
            existing = latest.get(source.source_id)
            if existing is not None:
                if existing.sha256 != source.sha256:
                    raise SourceRegistryError(
                        f"source_id {source.source_id} is already registered with different content"
                    )
                if to_json_dict(existing) != to_json_dict(source):
                    raise SourceRegistryError(
                        f"source_id {source.source_id} is already registered with different metadata"
                    )
                canonical_id = self._canonical_source_id(events, source.sha256)
                return RegistrationResult(
                    source=existing,
                    canonical_source_id=canonical_id,
                    duplicate_content=canonical_id != source.source_id,
                )

            canonical_id = self._canonical_source_id(
                events,
                source.sha256,
                default=source.source_id,
            )
            self._append_event_locked(
                events_descriptor,
                action="registered",
                source=source,
                canonical_source_id=canonical_id,
            )
            return RegistrationResult(
                source=source,
                canonical_source_id=canonical_id,
                duplicate_content=canonical_id != source.source_id,
            )

    def get(self, source_id: str) -> SourceMetadata:
        source = self._latest_sources(self._read_events()).get(source_id)
        if source is None:
            raise SourceRegistryError(f"unknown source_id: {source_id}")
        return source

    def refresh_metadata(
        self,
        source: SourceMetadata,
        reason: str,
    ) -> RegistrationResult:
        if not reason.strip():
            raise ValueError("metadata refresh requires a reason")
        with self._locked_events_file() as events_descriptor:
            events = self._read_events_locked(events_descriptor)
            current = self._source_from_events(events, source.source_id)
            if (
                current.rights_status != RightsStatus.APPROVED_METADATA_ONLY
                or source.rights_status != RightsStatus.APPROVED_METADATA_ONLY
                or current.access_scope != AccessScope.GLOBAL_READ_ONLY
                or source.access_scope != AccessScope.GLOBAL_READ_ONLY
            ):
                raise SourceRegistryError(
                    "metadata refresh is limited to global metadata-only sources"
                )
            immutable_fields = (
                "corpus",
                "contest",
                "year",
                "problem_code",
                "language",
                "source_type",
                "mime_type",
                "rights_status",
                "access_scope",
                "redistribution_allowed",
                "owner_id",
                "project_id",
            )
            changed_identity = [
                field_name
                for field_name in immutable_fields
                if getattr(current, field_name) != getattr(source, field_name)
            ]
            if changed_identity:
                raise SourceRegistryError(
                    "metadata refresh cannot change source identity or access policy: "
                    + ", ".join(changed_identity)
                )
            if to_json_dict(current) == to_json_dict(source):
                canonical_id = self._canonical_source_id(events, current.sha256)
                return RegistrationResult(
                    source=current,
                    canonical_source_id=canonical_id,
                    duplicate_content=canonical_id != current.source_id,
                )

            canonical_id = self._canonical_source_id(
                events,
                source.sha256,
                default=source.source_id,
            )
            self._append_event_locked(
                events_descriptor,
                action="metadata_refreshed",
                source=source,
                canonical_source_id=canonical_id,
                reason=reason,
            )
            return RegistrationResult(
                source=source,
                canonical_source_id=canonical_id,
                duplicate_content=canonical_id != source.source_id,
            )

    def record_extraction_status(
        self,
        source_id: str,
        status: ExtractionStatus,
        *,
        reason: str,
    ) -> SourceMetadata:
        if (
            not isinstance(source_id, str)
            or not source_id
            or source_id != source_id.strip()
        ):
            raise ValueError("source_id must be a non-empty trimmed string")
        if not isinstance(status, ExtractionStatus):
            raise ValueError("status must be an ExtractionStatus")
        self._validate_processing_reason(reason)
        with self._locked_events_file() as events_descriptor:
            events = self._read_events_locked(events_descriptor)
            current = self._source_from_events(events, source_id)
            updated = replace(current, extraction_status=status)
            return self._record_processing_update_locked(
                events_descriptor,
                events,
                updated,
                reason=reason,
            )

    def record_processing_update(
        self,
        source: SourceMetadata,
        *,
        reason: str,
    ) -> SourceMetadata:
        if not isinstance(source, SourceMetadata):
            raise ValueError(
                "source must be SourceMetadata for an extraction status update"
            )
        self._validate_processing_reason(reason)
        with self._locked_events_file() as events_descriptor:
            events = self._read_events_locked(events_descriptor)
            return self._record_processing_update_locked(
                events_descriptor,
                events,
                source,
                reason=reason,
                unknown_source_message=(
                    "extraction status updates cannot change source_id or create a source"
                ),
            )

    def find_by_sha256(self, digest: str) -> list[SourceMetadata]:
        return [
            source
            for source in self._latest_sources(self._read_events()).values()
            if source.sha256 == digest
        ]

    def list_sources(self, *, candidate_id: str = "") -> list[SourceMetadata]:
        if not isinstance(candidate_id, str) or candidate_id != candidate_id.strip():
            raise ValueError("candidate_id must be a trimmed string")
        sources = self._latest_sources(self._read_events()).values()
        return sorted(
            (
                source
                for source in sources
                if not candidate_id or source.candidate_id == candidate_id
            ),
            key=lambda source: source.source_id,
        )

    def list_indexable(
        self,
        *,
        corpus: Corpus | None = None,
        owner_id: str = "",
        project_id: str = "",
    ) -> list[SourceMetadata]:
        if bool(owner_id) != bool(project_id):
            raise ValueError("owner_id and project_id must be provided together")

        sources: list[SourceMetadata] = []
        for source in self._latest_sources(self._read_events()).values():
            if corpus is not None and source.corpus != corpus:
                continue
            if source.access_scope == AccessScope.OWNER_PROJECT:
                if (
                    owner_id
                    and source.owner_id == owner_id
                    and source.project_id == project_id
                    and source.rights_status
                    in {
                        RightsStatus.APPROVED_FULL_TEXT,
                        RightsStatus.PRIVATE_USER_SUPPLIED,
                    }
                ):
                    sources.append(source)
                continue
            if source.rights_status == RightsStatus.APPROVED_FULL_TEXT:
                sources.append(source)
        return sources

    def quarantine(self, source_id: str, reason: str) -> SourceMetadata:
        return self._transition(
            source_id,
            RightsStatus.QUARANTINED,
            action="quarantined",
            reason=reason,
        )

    def remove(self, source_id: str, reason: str) -> SourceMetadata:
        source = self._transition(
            source_id,
            RightsStatus.REMOVED,
            action="removed",
            reason=reason,
        )
        self._append_json_line(
            self.tombstones_path,
            {
                "event_id": uuid4().hex,
                "source_id": source_id,
                "sha256": source.sha256,
                "reason": reason,
                "recorded_at": self._now(),
            },
        )
        return source

    def _transition(
        self,
        source_id: str,
        rights_status: RightsStatus,
        *,
        action: str,
        reason: str,
    ) -> SourceMetadata:
        if not reason.strip():
            raise ValueError("source transition requires a reason")
        with self._locked_events_file() as events_descriptor:
            events = self._read_events_locked(events_descriptor)
            current = self._source_from_events(events, source_id)
            if current.rights_status == rights_status:
                return current
            updated = replace(current, rights_status=rights_status)
            canonical_id = self._canonical_source_id(events, current.sha256)
            self._append_event_locked(
                events_descriptor,
                action=action,
                source=updated,
                canonical_source_id=canonical_id,
                reason=reason,
            )
            return updated

    @staticmethod
    def _validate_processing_reason(reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("extraction status update requires a non-empty reason")

    @staticmethod
    def _validate_processing_only_change(
        current: SourceMetadata,
        source: SourceMetadata,
    ) -> None:
        changed_fields = [
            field.name
            for field in fields(SourceMetadata)
            if field.name != "extraction_status"
            and getattr(current, field.name) != getattr(source, field.name)
        ]
        if changed_fields:
            raise SourceRegistryError(
                "processing updates may change extraction status only; changed fields: "
                + ", ".join(changed_fields)
            )
        if current.rights_status in {
            RightsStatus.QUARANTINED,
            RightsStatus.RESTRICTED,
            RightsStatus.REMOVED,
        }:
            raise SourceRegistryError(
                "extraction status cannot change after source rights are restricted"
            )
        if not isinstance(source.extraction_status, ExtractionStatus):
            raise ValueError("extraction status must be an ExtractionStatus")
        if current.extraction_status == source.extraction_status:
            return
        allowed = ALLOWED_EXTRACTION_TRANSITIONS.get(current.extraction_status, set())
        if source.extraction_status not in allowed:
            raise SourceRegistryError(
                "illegal extraction status transition: "
                f"{current.extraction_status.value} -> {source.extraction_status.value}"
            )

    def _append_event(
        self,
        *,
        action: str,
        source: SourceMetadata,
        canonical_source_id: str,
        reason: str = "",
    ) -> None:
        with self._locked_events_file() as events_descriptor:
            self._append_event_locked(
                events_descriptor,
                action=action,
                source=source,
                canonical_source_id=canonical_source_id,
                reason=reason,
            )

    def _append_event_locked(
        self,
        events_descriptor: int,
        *,
        action: str,
        source: SourceMetadata,
        canonical_source_id: str,
        reason: str = "",
    ) -> None:
        self._append_json_line_locked(
            events_descriptor,
            {
                "event_id": uuid4().hex,
                "action": action,
                "recorded_at": self._now(),
                "canonical_source_id": canonical_source_id,
                "reason": reason,
                "source": to_json_dict(source),
            },
        )

    @contextmanager
    def _locked_events_file(self) -> Iterator[int]:
        with self._locked_file(self.events_path) as events_descriptor:
            yield events_descriptor

    @contextmanager
    def _locked_file(self, path: Path) -> Iterator[int]:
        path.parent.mkdir(parents=True, exist_ok=True)
        process_lock = _process_lock_for(path)
        with process_lock:
            file_descriptor = os.open(
                path,
                os.O_RDWR | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            locked = False
            try:
                if fcntl is not None:
                    fcntl.flock(file_descriptor, fcntl.LOCK_EX)
                    locked = True
                yield file_descriptor
            finally:
                if locked:
                    fcntl.flock(file_descriptor, fcntl.LOCK_UN)
                os.close(file_descriptor)

    def _read_events(self) -> list[dict[str, object]]:
        if not self.events_path.exists():
            return []
        process_lock = _process_lock_for(self.events_path)
        with process_lock:
            if not self.events_path.exists():
                return []
            file_descriptor = os.open(
                self.events_path,
                os.O_RDWR | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            locked = False
            try:
                if fcntl is not None:
                    fcntl.flock(file_descriptor, fcntl.LOCK_SH)
                    locked = True
                return self._read_events_locked(file_descriptor)
            finally:
                if locked:
                    fcntl.flock(file_descriptor, fcntl.LOCK_UN)
                os.close(file_descriptor)

    def _read_events_locked(self, events_descriptor: int) -> list[dict[str, object]]:
        os.lseek(events_descriptor, 0, os.SEEK_SET)
        events: list[dict[str, object]] = []
        with os.fdopen(os.dup(events_descriptor), "r", encoding="utf-8") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                if not raw_line.strip():
                    continue
                try:
                    event = json.loads(raw_line)
                    source_payload = event["source"]
                    if not isinstance(event, dict) or not isinstance(source_payload, dict):
                        raise TypeError("registry event must contain a source object")
                    source = from_json_dict(SourceMetadata, source_payload)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise SourceRegistryError(
                        f"invalid source registry record at line {line_number}: {exc}"
                    ) from exc
                event["_source_object"] = source
                events.append(event)
        return events

    def _source_from_events(
        self,
        events: list[dict[str, object]],
        source_id: str,
        *,
        unknown_source_message: str | None = None,
    ) -> SourceMetadata:
        source = self._latest_sources(events).get(source_id)
        if source is None:
            raise SourceRegistryError(
                unknown_source_message or f"unknown source_id: {source_id}"
            )
        return source

    def _record_processing_update_locked(
        self,
        events_descriptor: int,
        events: list[dict[str, object]],
        source: SourceMetadata,
        *,
        reason: str,
        unknown_source_message: str | None = None,
    ) -> SourceMetadata:
        current = self._source_from_events(
            events,
            source.source_id,
            unknown_source_message=unknown_source_message,
        )
        self._validate_processing_only_change(current, source)
        canonical_id = self._canonical_source_id(events, current.sha256)
        if current.extraction_status == source.extraction_status:
            return current
        self._append_event_locked(
            events_descriptor,
            action="extraction_status_changed",
            source=source,
            canonical_source_id=canonical_id,
            reason=reason,
        )
        return source

    @staticmethod
    def _latest_sources(events: list[dict[str, object]]) -> dict[str, SourceMetadata]:
        latest: dict[str, SourceMetadata] = {}
        for event in events:
            source = event["_source_object"]
            if not isinstance(source, SourceMetadata):
                raise SourceRegistryError("registry event contains an invalid source object")
            latest[source.source_id] = source
        return latest

    @staticmethod
    def _canonical_source_id(
        events: list[dict[str, object]],
        digest: str,
        *,
        default: str = "",
    ) -> str:
        for event in events:
            source = event["_source_object"]
            if isinstance(source, SourceMetadata) and source.sha256 == digest:
                canonical_id = event.get("canonical_source_id")
                if isinstance(canonical_id, str) and canonical_id:
                    return canonical_id
                return source.source_id
        if default:
            return default
        raise SourceRegistryError(f"no canonical source found for digest: {digest}")

    def _append_json_line(self, path: Path, payload: dict[str, object]) -> None:
        with self._locked_file(path) as file_descriptor:
            self._append_json_line_locked(file_descriptor, payload)

    @staticmethod
    def _append_json_line_locked(
        file_descriptor: int,
        payload: dict[str, object],
    ) -> None:
        encoded = (
            json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        written = 0
        while written < len(encoded):
            count = os.write(file_descriptor, encoded[written:])
            if count <= 0:
                raise SourceRegistryError(
                    f"partial registry write: {written}/{len(encoded)} bytes"
                )
            written += count
        if written != len(encoded):
            raise SourceRegistryError(
                f"partial registry write: {written}/{len(encoded)} bytes"
            )
        os.fsync(file_descriptor)

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().replace(microsecond=0).isoformat()
