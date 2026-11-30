from __future__ import annotations

import hashlib
import io
import json
import math
import os
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID, uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.infra.paths import ensure_within
from agent_app.knowledge.pilot_contracts import (
    CandidateLifecycleEvent,
    OpenSourceCandidate,
    PilotSourceCategory,
    SourceLifecycleState,
)


# Keep rollback independent from failure-injected persistence helpers.
_ROLLBACK_CLOSE = os.close
_ROLLBACK_FSTAT = os.fstat
_ROLLBACK_FSYNC = os.fsync
_ROLLBACK_FTRUNCATE = os.ftruncate
_ROLLBACK_OPEN = os.open
_ROLLBACK_UNLINK = os.unlink
_SECURE_DIR_FD_SUPPORTED = (
    os.name == "posix"
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
)


class CandidateStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class CandidateRegistrationResult:
    candidate: OpenSourceCandidate
    canonical_candidate_id: str
    duplicate: bool
    suspected_duplicate_ids: list[str]

    def __post_init__(self) -> None:
        immutable_list_type = type(self.candidate.authors)
        object.__setattr__(
            self,
            "suspected_duplicate_ids",
            immutable_list_type(self.suspected_duplicate_ids),
        )


@dataclass(frozen=True)
class CandidateInspection:
    candidate: OpenSourceCandidate
    state: SourceLifecycleState


@dataclass(frozen=True)
class CandidateTransitionRequest:
    candidate_id: str
    state: SourceLifecycleState
    actor: str
    reason: str
    input_sha256: str


@dataclass(frozen=True)
class _CandidateRecord:
    candidate: OpenSourceCandidate
    canonical_candidate_id: str
    duplicate: bool
    suspected_duplicate_ids: list[str]
    actor: str


@dataclass(frozen=True)
class _DedupDecision:
    canonical_candidate_id: str
    duplicate: bool
    suspected_duplicate_ids: tuple[str, ...]


@dataclass(frozen=True)
class _JsonlSnapshot:
    path: Path
    size: int
    existed: bool


_BASE_TRANSITIONS = {
    SourceLifecycleState.DISCOVERED: {
        SourceLifecycleState.LICENSE_REVIEW_REQUIRED,
    },
    SourceLifecycleState.LICENSE_REVIEW_REQUIRED: {
        SourceLifecycleState.APPROVED_FULL_TEXT_CANDIDATE,
        SourceLifecycleState.METADATA_ONLY,
        SourceLifecycleState.REJECTED,
    },
    SourceLifecycleState.APPROVED_FULL_TEXT_CANDIDATE: {
        SourceLifecycleState.ACQUIRED_QUARANTINE,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.ACQUIRED_QUARANTINE: {
        SourceLifecycleState.EXTRACTION_PENDING,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.EXTRACTION_PENDING: {
        SourceLifecycleState.EXTRACTED,
        SourceLifecycleState.VISUAL_REVIEW_REQUIRED,
        SourceLifecycleState.EXTRACTION_FAILED,
    },
    SourceLifecycleState.VISUAL_REVIEW_REQUIRED: {
        SourceLifecycleState.EXTRACTION_PENDING,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.EXTRACTION_FAILED: {
        SourceLifecycleState.EXTRACTION_PENDING,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.EXTRACTED: {
        SourceLifecycleState.DISTILLATION_PENDING,
    },
    SourceLifecycleState.DISTILLATION_PENDING: {
        SourceLifecycleState.CARD_REVIEW_PENDING,
        SourceLifecycleState.APPROVED_FOR_INDEX,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.CARD_REVIEW_PENDING: {
        SourceLifecycleState.APPROVED_FOR_INDEX,
        SourceLifecycleState.QUARANTINED,
    },
    SourceLifecycleState.APPROVED_FOR_INDEX: set(),
    SourceLifecycleState.METADATA_ONLY: set(),
    SourceLifecycleState.REJECTED: set(),
    SourceLifecycleState.QUARANTINED: set(),
    SourceLifecycleState.REMOVED: set(),
}
_ALLOWED_TRANSITIONS = {
    source: frozenset(
        targets
        | (
            {SourceLifecycleState.REMOVED}
            if source != SourceLifecycleState.REMOVED
            else set()
        )
    )
    for source, targets in _BASE_TRANSITIONS.items()
}


class CandidateStore:
    _INITIAL_REASON = "Candidate registered; license review is required."

    def __init__(self, knowledge_root: Path | str) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        self.discovery_dir = self.knowledge_root / "discovery"
        self.candidates_path = self.discovery_dir / "candidates.jsonl"
        self.lifecycle_path = self.discovery_dir / "lifecycle.jsonl"
        self.raw_dir = self.discovery_dir / "raw"
        self._lock_path = self.discovery_dir / ".candidate-store.lock"

    def register(
        self,
        candidate: OpenSourceCandidate,
        raw_record: dict[str, object],
        *,
        actor: str,
    ) -> CandidateRegistrationResult:
        return self.register_many([(candidate, raw_record)], actor=actor)[0]

    def register_many(
        self,
        items: list[tuple[OpenSourceCandidate, dict[str, object]]],
        *,
        actor: str,
    ) -> list[CandidateRegistrationResult]:
        if not isinstance(items, list):
            raise CandidateStoreError("items must be a list of candidate/raw pairs")
        self._require_nonblank(actor, "actor")
        prepared: list[tuple[OpenSourceCandidate, bytes, str, Path]] = []
        for index, item in enumerate(items, start=1):
            if not isinstance(item, tuple) or len(item) != 2:
                raise CandidateStoreError(
                    f"items[{index}] must be a candidate/raw pair"
                )
            candidate, raw_record = item
            if not isinstance(candidate, OpenSourceCandidate):
                raise CandidateStoreError("candidate must be an OpenSourceCandidate")
            raw_bytes = self._canonical_raw_bytes(raw_record)
            raw_digest = hashlib.sha256(raw_bytes).hexdigest()
            if candidate.raw_metadata_sha256 != raw_digest:
                raise CandidateStoreError(
                    "candidate.raw_metadata_sha256 does not match canonical raw metadata"
                )
            prepared.append(
                (
                    candidate,
                    raw_bytes,
                    raw_digest,
                    self.raw_record_path(candidate),
                )
            )
        if not prepared:
            return []

        with self._discovery_lock(exclusive=True) as discovery_descriptor:
            candidate_snapshot = self._snapshot_jsonl(self.candidates_path)
            lifecycle_snapshot = self._snapshot_jsonl(self.lifecycle_path)
            raw_path_states = {
                raw_path: raw_path.exists()
                for _candidate, _raw_bytes, _raw_digest, raw_path in prepared
            }
            try:
                records = self._read_candidate_records_unlocked(discovery_descriptor)
                self._read_lifecycle_events_unlocked(
                    records,
                    discovery_descriptor,
                )
                records_by_id = {
                    record.candidate.candidate_id: record for record in records
                }
                results: list[CandidateRegistrationResult] = []
                for candidate, raw_bytes, raw_digest, _raw_path in prepared:
                    existing = records_by_id.get(candidate.candidate_id)
                    if existing is not None:
                        existing_payload = to_json_dict(existing.candidate)
                        candidate_payload = to_json_dict(candidate)
                        existing_payload.pop("discovered_at")
                        candidate_payload.pop("discovered_at")
                        if existing_payload != candidate_payload:
                            raise CandidateStoreError(
                                f"candidate_id {candidate.candidate_id} is already "
                                "registered with different metadata"
                            )
                        self._write_raw_record(candidate, raw_bytes)
                        results.append(
                            CandidateRegistrationResult(
                                candidate=existing.candidate,
                                canonical_candidate_id=(
                                    existing.canonical_candidate_id
                                ),
                                duplicate=existing.duplicate,
                                suspected_duplicate_ids=(
                                    existing.suspected_duplicate_ids
                                ),
                            )
                        )
                        continue

                    decision = self._dedup_decision(candidate, records)
                    suspected_duplicate_ids = list(
                        decision.suspected_duplicate_ids
                    )
                    self._write_raw_record(candidate, raw_bytes)
                    event = {
                        "event_id": uuid4().hex,
                        "action": "registered",
                        "recorded_at": self._now(),
                        "actor": actor,
                        "candidate": to_json_dict(candidate),
                        "canonical_candidate_id": decision.canonical_candidate_id,
                        "duplicate": decision.duplicate,
                        "suspected_duplicate_ids": suspected_duplicate_ids,
                        "raw_metadata_sha256": raw_digest,
                    }
                    self._append_json_line(self.candidates_path, event)
                    lifecycle_event = CandidateLifecycleEvent(
                        event_id=uuid4().hex,
                        candidate_id=candidate.candidate_id,
                        previous_state=SourceLifecycleState.DISCOVERED,
                        state=SourceLifecycleState.LICENSE_REVIEW_REQUIRED,
                        actor=actor,
                        reason=self._INITIAL_REASON,
                        recorded_at=self._now(),
                        input_sha256=raw_digest,
                    )
                    self._append_json_line(
                        self.lifecycle_path,
                        to_json_dict(lifecycle_event),
                    )
                    record = _CandidateRecord(
                        candidate=candidate,
                        canonical_candidate_id=decision.canonical_candidate_id,
                        duplicate=decision.duplicate,
                        suspected_duplicate_ids=suspected_duplicate_ids,
                        actor=actor,
                    )
                    records.append(record)
                    records_by_id[candidate.candidate_id] = record
                    results.append(
                        CandidateRegistrationResult(
                            candidate=candidate,
                            canonical_candidate_id=decision.canonical_candidate_id,
                            duplicate=decision.duplicate,
                            suspected_duplicate_ids=suspected_duplicate_ids,
                        )
                    )
                return results
            except Exception as exc:
                rollback_errors = self._rollback_registration_batch(
                    (candidate_snapshot, lifecycle_snapshot),
                    raw_path_states,
                )
                raise self._operation_error(
                    "candidate registration",
                    exc,
                    rollback_errors,
                ) from exc

    def _rollback_registration_batch(
        self,
        snapshots: tuple[_JsonlSnapshot, ...],
        raw_path_states: dict[Path, bool],
    ) -> list[str]:
        rollback_errors = self._rollback_store_changes(snapshots)
        for raw_path, raw_existed in raw_path_states.items():
            rollback_errors.extend(
                self._rollback_store_changes(
                    (),
                    raw_path=raw_path,
                    raw_existed=raw_existed,
                )
            )
        return rollback_errors

    def get(self, candidate_id: str) -> OpenSourceCandidate:
        with self._discovery_lock(exclusive=False) as discovery_descriptor:
            records, _events = self._read_store_unlocked(discovery_descriptor)
            candidates = {
                record.candidate.candidate_id: record.candidate for record in records
            }
            candidate = candidates.get(candidate_id)
            if candidate is None:
                raise CandidateStoreError(f"unknown candidate_id: {candidate_id}")
            return candidate

    def inspect_many(self, candidate_ids: list[str]) -> list[CandidateInspection]:
        if not isinstance(candidate_ids, list):
            raise CandidateStoreError("candidate_ids must be a list")
        for index, candidate_id in enumerate(candidate_ids, start=1):
            self._require_nonblank(candidate_id, f"candidate_ids[{index}]")
        if not candidate_ids:
            return []

        with self._discovery_lock(exclusive=False) as discovery_descriptor:
            records, events = self._read_store_unlocked(discovery_descriptor)
            candidates = {
                record.candidate.candidate_id: record.candidate for record in records
            }
            states = {event.candidate_id: event.state for event in events}
            inspections: list[CandidateInspection] = []
            for candidate_id in candidate_ids:
                candidate = candidates.get(candidate_id)
                if candidate is None:
                    raise CandidateStoreError(f"unknown candidate_id: {candidate_id}")
                state = states.get(candidate_id)
                if state is None:
                    raise CandidateStoreError(
                        f"candidate_id {candidate_id} has no lifecycle events"
                    )
                inspections.append(
                    CandidateInspection(candidate=candidate, state=state)
                )
            return inspections

    def list_candidates(
        self,
        *,
        state: SourceLifecycleState | None = None,
        category: PilotSourceCategory | None = None,
        language: str = "",
    ) -> list[OpenSourceCandidate]:
        if state is not None and not isinstance(state, SourceLifecycleState):
            raise CandidateStoreError("state must be a SourceLifecycleState member")
        if category is not None and not isinstance(category, PilotSourceCategory):
            raise CandidateStoreError("category must be a PilotSourceCategory member")
        if not isinstance(language, str):
            raise CandidateStoreError("language must be a string")

        with self._discovery_lock(exclusive=False) as discovery_descriptor:
            records, events = self._read_store_unlocked(discovery_descriptor)
            candidates = {
                record.candidate.candidate_id: record.candidate for record in records
            }
            lifecycle_states = {event.candidate_id: event.state for event in events}
            result = []
            for candidate_id in sorted(candidates):
                candidate = candidates[candidate_id]
                if state is not None and lifecycle_states[candidate_id] != state:
                    continue
                if category is not None and candidate.category != category:
                    continue
                if language and candidate.language.casefold() != language.casefold():
                    continue
                result.append(candidate)
            return result

    def current_state(self, candidate_id: str) -> SourceLifecycleState:
        with self._discovery_lock(exclusive=False) as discovery_descriptor:
            records, events = self._read_store_unlocked(discovery_descriptor)
            candidate_ids = {record.candidate.candidate_id for record in records}
            if candidate_id not in candidate_ids:
                raise CandidateStoreError(f"unknown candidate_id: {candidate_id}")
            candidate_events = [
                event for event in events if event.candidate_id == candidate_id
            ]
            if not candidate_events:
                raise CandidateStoreError(
                    f"candidate_id {candidate_id} has no lifecycle events"
                )
            return candidate_events[-1].state

    def transition(
        self,
        candidate_id: str,
        state: SourceLifecycleState,
        *,
        actor: str,
        reason: str,
        input_sha256: str,
    ) -> CandidateLifecycleEvent:
        return self.transition_many(
            [
                CandidateTransitionRequest(
                    candidate_id=candidate_id,
                    state=state,
                    actor=actor,
                    reason=reason,
                    input_sha256=input_sha256,
                )
            ]
        )[0]

    def transition_many(
        self,
        items: list[CandidateTransitionRequest],
    ) -> list[CandidateLifecycleEvent]:
        if not isinstance(items, list):
            raise CandidateStoreError("items must be a list of transition requests")
        seen_candidate_ids: set[str] = set()
        for index, item in enumerate(items, start=1):
            if not isinstance(item, CandidateTransitionRequest):
                raise CandidateStoreError(
                    f"items[{index}] must be a CandidateTransitionRequest"
                )
            self._require_nonblank(item.candidate_id, f"items[{index}].candidate_id")
            if item.candidate_id in seen_candidate_ids:
                raise CandidateStoreError(
                    f"duplicate candidate_id in transition batch: {item.candidate_id}"
                )
            seen_candidate_ids.add(item.candidate_id)
            if not isinstance(item.state, SourceLifecycleState):
                raise CandidateStoreError(
                    f"items[{index}].state must be a SourceLifecycleState member"
                )
            self._require_nonblank(item.actor, f"items[{index}].actor")
            self._require_nonblank(item.reason, f"items[{index}].reason")
            self._require_sha256(
                item.input_sha256,
                f"items[{index}].input_sha256",
            )
        if not items:
            return []

        with self._discovery_lock(exclusive=True) as discovery_descriptor:
            lifecycle_snapshot = self._snapshot_jsonl(self.lifecycle_path)
            try:
                records, all_events = self._read_store_unlocked(discovery_descriptor)
                candidate_ids = {record.candidate.candidate_id for record in records}
                latest_events = {
                    event.candidate_id: event for event in all_events
                }
                results: list[CandidateLifecycleEvent] = []
                for item in items:
                    if item.candidate_id not in candidate_ids:
                        raise CandidateStoreError(
                            f"unknown candidate_id: {item.candidate_id}"
                        )
                    current = latest_events.get(item.candidate_id)
                    if current is None:
                        raise CandidateStoreError(
                            f"candidate_id {item.candidate_id} has no lifecycle events"
                        )
                    if item.state == current.state:
                        if (
                            current.actor == item.actor
                            and current.reason == item.reason
                            and current.input_sha256 == item.input_sha256
                        ):
                            results.append(current)
                            continue
                        raise CandidateStoreError(
                            f"same-state transition for {item.candidate_id} has "
                            "different audit data"
                        )
                    if item.state not in _ALLOWED_TRANSITIONS[current.state]:
                        raise CandidateStoreError(
                            f"illegal lifecycle transition for {item.candidate_id}: "
                            f"{current.state.value} -> {item.state.value}"
                        )
                    event = CandidateLifecycleEvent(
                        event_id=uuid4().hex,
                        candidate_id=item.candidate_id,
                        previous_state=current.state,
                        state=item.state,
                        actor=item.actor,
                        reason=item.reason,
                        recorded_at=self._now(),
                        input_sha256=item.input_sha256,
                    )
                    self._append_json_line(
                        self.lifecycle_path,
                        to_json_dict(event),
                    )
                    latest_events[item.candidate_id] = event
                    results.append(event)
                return results
            except Exception as exc:
                rollback_errors = self._rollback_store_changes(
                    (lifecycle_snapshot,),
                )
                raise self._operation_error(
                    "candidate transition",
                    exc,
                    rollback_errors,
                ) from exc

    def lifecycle_events(self, candidate_id: str) -> list[CandidateLifecycleEvent]:
        with self._discovery_lock(exclusive=False) as discovery_descriptor:
            records, events = self._read_store_unlocked(discovery_descriptor)
            candidate_ids = {record.candidate.candidate_id for record in records}
            if candidate_id not in candidate_ids:
                raise CandidateStoreError(f"unknown candidate_id: {candidate_id}")
            return [event for event in events if event.candidate_id == candidate_id]

    def raw_record_path(self, candidate: OpenSourceCandidate) -> Path:
        if not isinstance(candidate, OpenSourceCandidate):
            raise CandidateStoreError("candidate must be an OpenSourceCandidate")
        return self._safe_path(
            self.raw_dir / candidate.provider / f"{candidate.raw_metadata_sha256}.json"
        )

    def _read_store_unlocked(
        self,
        discovery_descriptor: int | None,
    ) -> tuple[list[_CandidateRecord], list[CandidateLifecycleEvent]]:
        records = self._read_candidate_records_unlocked(discovery_descriptor)
        events = self._read_lifecycle_events_unlocked(
            records,
            discovery_descriptor,
        )
        return records, events

    def _read_candidate_records_unlocked(
        self,
        discovery_descriptor: int | None,
    ) -> list[_CandidateRecord]:
        path = self.candidates_path
        encoded_lines = self._read_jsonl_lines_unlocked(
            path,
            discovery_descriptor,
        )
        if encoded_lines is None:
            return []
        records: list[_CandidateRecord] = []
        event_ids: set[str] = set()
        candidate_ids: set[str] = set()
        for line_number, encoded_line in enumerate(encoded_lines, start=1):
            if not encoded_line.strip():
                continue
            try:
                raw_line = encoded_line.decode("utf-8")
                payload = json.loads(raw_line)
                if not isinstance(payload, dict):
                    raise TypeError("candidate event must be an object")
                candidate_payload = payload["candidate"]
                if not isinstance(candidate_payload, dict):
                    raise TypeError("candidate must be an object")
                candidate = from_json_dict(OpenSourceCandidate, candidate_payload)
                event_id = payload["event_id"]
                if not isinstance(event_id, str):
                    raise TypeError("event_id must be a UUID string")
                UUID(event_id)
                if event_id in event_ids:
                    raise ValueError(f"duplicate event_id: {event_id}")
                if candidate.candidate_id in candidate_ids:
                    raise ValueError(
                        f"duplicate candidate_id: {candidate.candidate_id}"
                    )
                if payload["action"] != "registered":
                    raise ValueError("action must be registered")
                actor = payload["actor"]
                if not isinstance(actor, str) or not actor.strip():
                    raise ValueError("actor must not be blank")
                recorded_at = payload["recorded_at"]
                if not isinstance(recorded_at, str):
                    raise TypeError("recorded_at must be an ISO-8601 string")
                parsed_recorded_at = datetime.fromisoformat(recorded_at)
                if (
                    parsed_recorded_at.tzinfo is None
                    or parsed_recorded_at.utcoffset() is None
                ):
                    raise ValueError("recorded_at must be timezone-aware")
                canonical_candidate_id = payload["canonical_candidate_id"]
                duplicate = payload["duplicate"]
                suspected_duplicate_ids = payload["suspected_duplicate_ids"]
                raw_metadata_sha256 = payload["raw_metadata_sha256"]
                if (
                    not isinstance(canonical_candidate_id, str)
                    or not canonical_candidate_id.strip()
                ):
                    raise TypeError("canonical_candidate_id must be a string")
                if not isinstance(duplicate, bool):
                    raise TypeError("duplicate must be a boolean")
                if not isinstance(suspected_duplicate_ids, list) or any(
                    not isinstance(item, str) or not item.strip()
                    for item in suspected_duplicate_ids
                ):
                    raise TypeError("suspected_duplicate_ids must be a string list")
                if suspected_duplicate_ids != sorted(set(suspected_duplicate_ids)):
                    raise ValueError(
                        "suspected_duplicate_ids must be sorted and unique"
                    )
                if raw_metadata_sha256 != candidate.raw_metadata_sha256:
                    raise ValueError(
                        "raw_metadata_sha256 does not match candidate payload"
                    )
                expected_decision = self._dedup_decision(candidate, records)
                if canonical_candidate_id != expected_decision.canonical_candidate_id:
                    raise ValueError(
                        "canonical_candidate_id does not match recomputed "
                        "dedup decision"
                    )
                if duplicate != expected_decision.duplicate:
                    raise ValueError(
                        "duplicate does not match recomputed dedup decision"
                    )
                if suspected_duplicate_ids != list(
                    expected_decision.suspected_duplicate_ids
                ):
                    raise ValueError(
                        "suspected_duplicate_ids do not match recomputed "
                        "dedup decision"
                    )
            except UnicodeDecodeError as exc:
                raise CandidateStoreError(
                    f"{path}: line {line_number}: invalid candidate record: "
                    f"invalid UTF-8: {exc}"
                ) from exc
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise CandidateStoreError(
                    f"{path}: line {line_number}: invalid candidate record: {exc}"
                ) from exc
            record = _CandidateRecord(
                candidate=candidate,
                canonical_candidate_id=canonical_candidate_id,
                duplicate=duplicate,
                suspected_duplicate_ids=suspected_duplicate_ids,
                actor=actor,
            )
            event_ids.add(event_id)
            candidate_ids.add(candidate.candidate_id)
            records.append(record)
        return records

    def _read_lifecycle_events_unlocked(
        self,
        records: list[_CandidateRecord],
        discovery_descriptor: int | None,
    ) -> list[CandidateLifecycleEvent]:
        path = self.lifecycle_path
        candidate_records = {
            record.candidate.candidate_id: record for record in records
        }
        candidate_ids = set(candidate_records)
        encoded_lines = self._read_jsonl_lines_unlocked(
            path,
            discovery_descriptor,
        )
        if encoded_lines is None:
            if candidate_ids:
                raise CandidateStoreError(
                    f"{path}: missing lifecycle events for registered candidates"
                )
            return []
        events: list[CandidateLifecycleEvent] = []
        current_states: dict[str, SourceLifecycleState] = {}
        event_ids: set[str] = set()
        for line_number, encoded_line in enumerate(encoded_lines, start=1):
            if not encoded_line.strip():
                continue
            try:
                raw_line = encoded_line.decode("utf-8")
                payload = json.loads(raw_line)
                if not isinstance(payload, dict):
                    raise TypeError("lifecycle event must be an object")
                event = from_json_dict(CandidateLifecycleEvent, payload)
                UUID(event.event_id)
                if event.event_id in event_ids:
                    raise ValueError(f"duplicate event_id: {event.event_id}")
                if event.candidate_id not in candidate_ids:
                    raise ValueError(
                        f"candidate_id does not match a registered candidate: "
                        f"{event.candidate_id}"
                    )

                previous = current_states.get(event.candidate_id)
                if previous is None:
                    if (
                        event.previous_state != SourceLifecycleState.DISCOVERED
                        or event.state != SourceLifecycleState.LICENSE_REVIEW_REQUIRED
                    ):
                        raise ValueError(
                            "first lifecycle event must transition DISCOVERED "
                            "to LICENSE_REVIEW_REQUIRED"
                        )
                    registration = candidate_records[event.candidate_id]
                    if event.actor != registration.actor:
                        raise ValueError(
                            "first lifecycle event actor must match registration actor"
                        )
                    if event.reason != self._INITIAL_REASON:
                        raise ValueError(
                            "first lifecycle event reason must match the "
                            "deterministic registration reason"
                        )
                    if event.input_sha256 != registration.candidate.raw_metadata_sha256:
                        raise ValueError(
                            "first lifecycle event input_sha256 must match "
                            "raw_metadata_sha256"
                        )
                else:
                    if previous == SourceLifecycleState.REMOVED:
                        raise ValueError("lifecycle events after REMOVED are forbidden")
                    if event.previous_state != previous:
                        actual = (
                            event.previous_state.value
                            if event.previous_state is not None
                            else "null"
                        )
                        raise ValueError(
                            f"previous_state {actual} does not match accumulated "
                            f"state {previous.value}"
                        )
                    if event.state not in _ALLOWED_TRANSITIONS[previous]:
                        raise ValueError(
                            f"illegal lifecycle edge: {previous.value} -> "
                            f"{event.state.value}"
                        )
                event_ids.add(event.event_id)
                current_states[event.candidate_id] = event.state
            except UnicodeDecodeError as exc:
                raise CandidateStoreError(
                    f"{path}: line {line_number}: invalid lifecycle record: "
                    f"invalid UTF-8: {exc}"
                ) from exc
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise CandidateStoreError(
                    f"{path}: line {line_number}: invalid lifecycle record: {exc}"
                ) from exc
            events.append(event)
        missing_candidate_ids = sorted(candidate_ids - current_states.keys())
        if missing_candidate_ids:
            raise CandidateStoreError(
                f"{path}: missing lifecycle events for candidate_id: "
                + ", ".join(missing_candidate_ids)
            )
        return events

    def _read_jsonl_lines_unlocked(
        self,
        path: Path,
        discovery_descriptor: int | None,
    ) -> list[bytes] | None:
        logical_path = Path(path)
        safe_path = self._safe_path(logical_path)
        if self._secure_dir_fd_enabled():
            if discovery_descriptor is None:
                raise CandidateStoreError(
                    f"{logical_path}: pinned discovery descriptor is required"
                )
            try:
                descriptor = os.open(
                    logical_path.name,
                    os.O_RDONLY | os.O_NOFOLLOW,
                    dir_fd=discovery_descriptor,
                )
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise CandidateStoreError(
                    f"{logical_path}: unable to open JSONL: {exc}"
                ) from exc
            try:
                encoded = self._read_all(descriptor)
            finally:
                os.close(descriptor)
            return list(io.BytesIO(encoded))

        try:
            with safe_path.open("rb") as stream:
                return list(stream)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise CandidateStoreError(
                f"{logical_path}: unable to open JSONL: {exc}"
            ) from exc

    def _canonical_raw_bytes(self, raw_record: dict[str, object]) -> bytes:
        if not isinstance(raw_record, dict):
            raise CandidateStoreError("raw_record must be a JSON object")
        self._require_json_value(raw_record, "raw_record", set())
        try:
            return json.dumps(
                raw_record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise CandidateStoreError(f"raw_record is not strict JSON: {exc}") from exc

    def _require_json_value(
        self,
        value: object,
        field_name: str,
        active_containers: set[int],
    ) -> None:
        if isinstance(value, Enum):
            raise CandidateStoreError(
                f"{field_name} must contain only strict JSON values"
            )
        if value is None or isinstance(value, (str, bool, int)):
            return
        if isinstance(value, float):
            if math.isfinite(value):
                return
            raise CandidateStoreError(
                f"{field_name} must not contain non-finite floats"
            )
        if isinstance(value, (list, dict)):
            marker = id(value)
            if marker in active_containers:
                raise CandidateStoreError(
                    f"{field_name} must not contain cyclic containers"
                )
            active_containers.add(marker)
            try:
                items = value.items() if isinstance(value, dict) else enumerate(value)
                for key, item in items:
                    if isinstance(value, dict) and not isinstance(key, str):
                        raise CandidateStoreError(
                            f"{field_name} must use string object keys"
                        )
                    self._require_json_value(item, field_name, active_containers)
            finally:
                active_containers.remove(marker)
            return
        raise CandidateStoreError(f"{field_name} must contain only strict JSON values")

    @staticmethod
    def _secure_dir_fd_enabled() -> bool:
        return _SECURE_DIR_FD_SUPPORTED

    def _directory_parts(self, directory: Path) -> tuple[str, ...]:
        directory = Path(directory)
        self._safe_path(directory)
        try:
            relative = directory.relative_to(self.knowledge_root)
        except ValueError as exc:
            raise CandidateStoreError(
                f"directory escapes knowledge_root {self.knowledge_root}: {directory}"
            ) from exc
        parts = relative.parts
        if any(part in {"", ".", ".."} for part in parts):
            raise CandidateStoreError(f"unsafe directory component in {directory}")
        return parts

    @contextmanager
    def _directory_descriptor(
        self,
        directory: Path,
        *,
        create: bool,
        rollback: bool = False,
    ):
        if not self._secure_dir_fd_enabled():
            if create:
                self._ensure_directory(directory)
            else:
                self._safe_path(directory)
            yield None
            return

        parts = self._directory_parts(directory)
        if create:
            self.knowledge_root.mkdir(parents=True, exist_ok=True)
        open_function = _ROLLBACK_OPEN if rollback else os.open
        close_function = _ROLLBACK_CLOSE if rollback else os.close
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current_descriptor = open_function(self.knowledge_root, flags)
            descriptors.append(current_descriptor)
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=current_descriptor)
                    except FileExistsError:
                        pass
                current_descriptor = open_function(
                    part,
                    flags,
                    dir_fd=current_descriptor,
                )
                descriptors.append(current_descriptor)
        except OSError as exc:
            for descriptor in reversed(descriptors):
                try:
                    close_function(descriptor)
                except OSError:
                    pass
            raise CandidateStoreError(
                f"cannot securely open directory {directory}: {exc}"
            ) from exc

        try:
            yield descriptors[-1]
        finally:
            for descriptor in reversed(descriptors):
                close_function(descriptor)

    @staticmethod
    def _open_or_create_file_at(
        parent_descriptor: int,
        name: str,
        flags: int,
        *,
        mode: int = 0o600,
    ) -> tuple[int, bool]:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise CandidateStoreError(f"unsafe file name: {name}")
        nofollow_flags = flags | os.O_NOFOLLOW
        try:
            return (
                os.open(name, nofollow_flags, mode, dir_fd=parent_descriptor),
                False,
            )
        except FileNotFoundError:
            try:
                return (
                    os.open(
                        name,
                        nofollow_flags | os.O_CREAT | os.O_EXCL,
                        mode,
                        dir_fd=parent_descriptor,
                    ),
                    True,
                )
            except FileExistsError:
                return (
                    os.open(name, nofollow_flags, mode, dir_fd=parent_descriptor),
                    False,
                )

    @staticmethod
    def _read_all(descriptor: int) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    def _snapshot_jsonl(self, path: Path) -> _JsonlSnapshot:
        safe_path = self._safe_path(path)
        if self._secure_dir_fd_enabled():
            with self._directory_descriptor(
                safe_path.parent,
                create=False,
            ) as parent_descriptor:
                try:
                    descriptor = os.open(
                        safe_path.name,
                        os.O_RDONLY | os.O_NOFOLLOW,
                        dir_fd=parent_descriptor,
                    )
                except FileNotFoundError:
                    return _JsonlSnapshot(
                        path=safe_path,
                        size=0,
                        existed=False,
                    )
                try:
                    size = os.fstat(descriptor).st_size
                finally:
                    os.close(descriptor)
                return _JsonlSnapshot(path=safe_path, size=size, existed=True)
        try:
            size = safe_path.stat().st_size
        except FileNotFoundError:
            return _JsonlSnapshot(path=safe_path, size=0, existed=False)
        return _JsonlSnapshot(path=safe_path, size=size, existed=True)

    def _rollback_store_changes(
        self,
        snapshots: tuple[_JsonlSnapshot, ...],
        *,
        raw_path: Path | None = None,
        raw_existed: bool = True,
    ) -> list[str]:
        if self._secure_dir_fd_enabled():
            return self._rollback_store_changes_secure(
                snapshots,
                raw_path=raw_path,
                raw_existed=raw_existed,
            )

        rollback_errors: list[str] = []
        directories_to_sync: set[Path] = set()
        for snapshot in snapshots:
            try:
                path = self._safe_path(snapshot.path)
                try:
                    current_size = path.stat().st_size
                except FileNotFoundError:
                    if snapshot.existed:
                        raise OSError(f"{path} disappeared during rollback")
                    continue
                if not snapshot.existed:
                    _ROLLBACK_UNLINK(path)
                    directories_to_sync.add(path.parent)
                    continue
                if current_size == snapshot.size:
                    continue
                descriptor = _ROLLBACK_OPEN(
                    path,
                    os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
                )
                try:
                    _ROLLBACK_FTRUNCATE(descriptor, snapshot.size)
                    _ROLLBACK_FSYNC(descriptor)
                finally:
                    _ROLLBACK_CLOSE(descriptor)
                directories_to_sync.add(path.parent)
            except Exception as rollback_exc:
                rollback_errors.append(f"restore {snapshot.path}: {rollback_exc}")

        if raw_path is not None and not raw_existed:
            try:
                safe_raw_path = self._safe_path(raw_path)
                try:
                    safe_raw_path.stat()
                except FileNotFoundError:
                    pass
                else:
                    _ROLLBACK_UNLINK(safe_raw_path)
                    directories_to_sync.add(safe_raw_path.parent)
            except Exception as rollback_exc:
                rollback_errors.append(f"remove {raw_path}: {rollback_exc}")

        for directory in sorted(directories_to_sync, key=os.fspath):
            try:
                self._rollback_fsync_directory(directory)
            except Exception as rollback_exc:
                rollback_errors.append(f"fsync {directory}: {rollback_exc}")
        return rollback_errors

    def _rollback_store_changes_secure(
        self,
        snapshots: tuple[_JsonlSnapshot, ...],
        *,
        raw_path: Path | None,
        raw_existed: bool,
    ) -> list[str]:
        rollback_errors: list[str] = []
        for snapshot in snapshots:
            try:
                with self._directory_descriptor(
                    snapshot.path.parent,
                    create=False,
                    rollback=True,
                ) as parent_descriptor:
                    if not snapshot.existed:
                        try:
                            _ROLLBACK_UNLINK(
                                snapshot.path.name,
                                dir_fd=parent_descriptor,
                            )
                        except FileNotFoundError:
                            pass
                        else:
                            _ROLLBACK_FSYNC(parent_descriptor)
                        continue

                    try:
                        descriptor = _ROLLBACK_OPEN(
                            snapshot.path.name,
                            os.O_WRONLY | os.O_NOFOLLOW,
                            dir_fd=parent_descriptor,
                        )
                    except FileNotFoundError as exc:
                        raise OSError(
                            f"{snapshot.path} disappeared during rollback"
                        ) from exc
                    changed = False
                    try:
                        if _ROLLBACK_FSTAT(descriptor).st_size != snapshot.size:
                            _ROLLBACK_FTRUNCATE(descriptor, snapshot.size)
                            _ROLLBACK_FSYNC(descriptor)
                            changed = True
                    finally:
                        _ROLLBACK_CLOSE(descriptor)
                    if changed:
                        _ROLLBACK_FSYNC(parent_descriptor)
            except Exception as rollback_exc:
                rollback_errors.append(f"restore {snapshot.path}: {rollback_exc}")

        if raw_path is not None and not raw_existed:
            try:
                with self._directory_descriptor(
                    raw_path.parent,
                    create=False,
                    rollback=True,
                ) as parent_descriptor:
                    try:
                        _ROLLBACK_UNLINK(raw_path.name, dir_fd=parent_descriptor)
                    except FileNotFoundError:
                        pass
                    else:
                        _ROLLBACK_FSYNC(parent_descriptor)
            except CandidateStoreError as rollback_exc:
                if not isinstance(rollback_exc.__cause__, FileNotFoundError):
                    rollback_errors.append(f"remove {raw_path}: {rollback_exc}")
            except Exception as rollback_exc:
                rollback_errors.append(f"remove {raw_path}: {rollback_exc}")
        return rollback_errors

    @staticmethod
    def _operation_error(
        operation: str,
        original_error: Exception,
        rollback_errors: list[str],
    ) -> CandidateStoreError:
        rollback_suffix = (
            "; rollback issues: " + "; ".join(rollback_errors)
            if rollback_errors
            else ""
        )
        return CandidateStoreError(
            f"{operation} failed: {original_error}{rollback_suffix}"
        )

    def _write_raw_record(
        self,
        candidate: OpenSourceCandidate,
        raw_bytes: bytes,
    ) -> None:
        path = self.raw_record_path(candidate)
        temporary_path = self._safe_path(
            path.parent / f".{path.name}.{uuid4().hex}.tmp"
        )
        if self._secure_dir_fd_enabled():
            self._write_raw_record_secure(path, temporary_path, raw_bytes)
            return

        self._ensure_directory(path.parent)
        if path.exists():
            if path.read_bytes() != raw_bytes:
                raise CandidateStoreError(
                    f"raw metadata digest collision or tampering at {path}"
                )
            return

        try:
            descriptor = os.open(
                temporary_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            try:
                self._write_all(descriptor, raw_bytes)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            os.replace(temporary_path, path)
            self._fsync_directory(path.parent)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _write_raw_record_secure(
        self,
        path: Path,
        temporary_path: Path,
        raw_bytes: bytes,
    ) -> None:
        with self._directory_descriptor(
            path.parent,
            create=True,
        ) as parent_descriptor:
            try:
                descriptor = os.open(
                    path.name,
                    os.O_RDONLY | os.O_NOFOLLOW,
                    dir_fd=parent_descriptor,
                )
            except FileNotFoundError:
                pass
            else:
                try:
                    existing_bytes = self._read_all(descriptor)
                finally:
                    os.close(descriptor)
                if existing_bytes != raw_bytes:
                    raise CandidateStoreError(
                        f"raw metadata digest collision or tampering at {path}"
                    )
                return

            temporary_created = False
            try:
                descriptor = os.open(
                    temporary_path.name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=parent_descriptor,
                )
                temporary_created = True
                try:
                    self._write_all(descriptor, raw_bytes)
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                os.replace(
                    temporary_path.name,
                    path.name,
                    src_dir_fd=parent_descriptor,
                    dst_dir_fd=parent_descriptor,
                )
                self._fsync_directory(path.parent)
            finally:
                if temporary_created:
                    try:
                        os.unlink(
                            temporary_path.name,
                            dir_fd=parent_descriptor,
                        )
                    except FileNotFoundError:
                        pass

    def _append_json_line(self, path: Path, payload: dict[str, object]) -> None:
        path = self._safe_path(path)
        encoded = (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        if self._secure_dir_fd_enabled():
            with self._directory_descriptor(
                path.parent,
                create=True,
            ) as parent_descriptor:
                descriptor, created = self._open_or_create_file_at(
                    parent_descriptor,
                    path.name,
                    os.O_RDWR | os.O_APPEND,
                )
                self._append_jsonl_bytes(descriptor, path, encoded)
                if created:
                    self._fsync_directory(path.parent)
            return

        self._ensure_directory(path.parent)
        existed = path.exists()
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        self._append_jsonl_bytes(descriptor, path, encoded)
        if not existed:
            self._fsync_directory(path.parent)

    def _append_jsonl_bytes(
        self,
        descriptor: int,
        path: Path,
        encoded: bytes,
    ) -> None:
        try:
            if fcntl is not None:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
            self._require_terminated_jsonl(descriptor, path)
            self._write_all(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            if fcntl is not None:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    @contextmanager
    def _discovery_lock(self, *, exclusive: bool):
        if self._secure_dir_fd_enabled():
            with self._directory_descriptor(
                self.discovery_dir,
                create=True,
            ) as directory_descriptor:
                try:
                    descriptor, _created = self._open_or_create_file_at(
                        directory_descriptor,
                        self._lock_path.name,
                        os.O_RDWR,
                    )
                except OSError as exc:
                    raise CandidateStoreError(
                        f"cannot securely open discovery lock {self._lock_path}: {exc}"
                    ) from exc
                try:
                    if fcntl is not None:
                        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                        fcntl.flock(descriptor, operation)
                    yield directory_descriptor
                finally:
                    if fcntl is not None:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                    os.close(descriptor)
            return

        directory = self._safe_path(self.discovery_dir)
        self._ensure_directory(directory)
        lock_path = self._safe_path(self._lock_path)
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                fcntl.flock(descriptor, operation)
            yield None
        finally:
            if fcntl is not None:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _safe_path(self, path: Path) -> Path:
        try:
            return ensure_within(path, self.knowledge_root)
        except ValueError as exc:
            raise CandidateStoreError(
                f"path escapes knowledge_root {self.knowledge_root}: {path}"
            ) from exc

    def _ensure_directory(self, path: Path) -> Path:
        safe_path = self._safe_path(path)
        safe_path.mkdir(parents=True, exist_ok=True)
        return self._safe_path(path)

    @staticmethod
    def _write_all(descriptor: int, payload: bytes) -> None:
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise CandidateStoreError("failed to persist candidate store record")
            offset += written

    @staticmethod
    def _require_terminated_jsonl(descriptor: int, path: Path) -> None:
        size = os.fstat(descriptor).st_size
        if size == 0:
            return
        if hasattr(os, "pread"):
            final_byte = os.pread(descriptor, 1, size - 1)
        else:  # pragma: no cover - POSIX uses pread
            position = os.lseek(descriptor, 0, os.SEEK_CUR)
            os.lseek(descriptor, size - 1, os.SEEK_SET)
            final_byte = os.read(descriptor, 1)
            os.lseek(descriptor, position, os.SEEK_SET)
        if final_byte != b"\n":
            raise CandidateStoreError(f"{path}: unterminated JSONL; refusing to append")

    def _fsync_directory(self, path: Path) -> None:
        if self._secure_dir_fd_enabled():
            with self._directory_descriptor(path, create=False) as descriptor:
                os.fsync(descriptor)
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _rollback_fsync_directory(self, path: Path) -> None:
        if self._secure_dir_fd_enabled():
            with self._directory_descriptor(
                path,
                create=False,
                rollback=True,
            ) as descriptor:
                _ROLLBACK_FSYNC(descriptor)
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = _ROLLBACK_OPEN(path, flags)
        try:
            _ROLLBACK_FSYNC(descriptor)
        finally:
            _ROLLBACK_CLOSE(descriptor)

    @staticmethod
    def _require_nonblank(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise CandidateStoreError(f"{field_name} must not be blank")

    @staticmethod
    def _require_sha256(value: str, field_name: str) -> None:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise CandidateStoreError(
                f"{field_name} must be a lowercase SHA-256 digest"
            )

    @staticmethod
    def _normalize_doi(value: str) -> str:
        normalized = value.strip().casefold()
        prefixes = (
            "doi:",
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "http://dx.doi.org/",
            "doi.org/",
            "dx.doi.org/",
        )
        while normalized:
            for prefix in prefixes:
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :].strip()
                    break
            else:
                return normalized
        return ""

    @staticmethod
    def _normalize_canonical_url(value: str) -> str:
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        normalized_host = hostname.rstrip(".").encode("idna").decode("ascii").casefold()
        if ":" in normalized_host:
            normalized_host = f"[{normalized_host}]"
        port = parsed.port
        netloc = normalized_host
        if port is not None and port != 443:
            netloc = f"{netloc}:{port}"

        query_pairs = []
        for key, item in parse_qsl(parsed.query, keep_blank_values=True):
            normalized_key = key.casefold()
            if normalized_key.startswith("utm_") or normalized_key in {
                "fbclid",
                "gclid",
            }:
                continue
            query_pairs.append((key, item))
        normalized_query = urlencode(sorted(query_pairs))
        return urlunsplit(
            (
                parsed.scheme.casefold(),
                netloc,
                parsed.path,
                normalized_query,
                "",
            )
        )

    @classmethod
    def _dedup_decision(
        cls,
        candidate: OpenSourceCandidate,
        preceding_records: list[_CandidateRecord],
    ) -> _DedupDecision:
        canonical_candidate_id = candidate.candidate_id
        normalized_doi = cls._normalize_doi(candidate.doi)
        if normalized_doi:
            for record in preceding_records:
                if cls._normalize_doi(record.candidate.doi) == normalized_doi:
                    canonical_candidate_id = record.canonical_candidate_id
                    break
        if canonical_candidate_id == candidate.candidate_id:
            for record in preceding_records:
                if (
                    record.candidate.provider == candidate.provider
                    and record.candidate.provider_record_id
                    == candidate.provider_record_id
                ):
                    canonical_candidate_id = record.canonical_candidate_id
                    break
        if canonical_candidate_id == candidate.candidate_id:
            normalized_url = cls._normalize_canonical_url(candidate.canonical_url)
            for record in preceding_records:
                if (
                    cls._normalize_canonical_url(record.candidate.canonical_url)
                    == normalized_url
                ):
                    canonical_candidate_id = record.canonical_candidate_id
                    break
        if canonical_candidate_id == candidate.candidate_id:
            for record in preceding_records:
                if (
                    record.candidate.raw_metadata_sha256
                    == candidate.raw_metadata_sha256
                ):
                    canonical_candidate_id = record.canonical_candidate_id
                    break
        suspected_duplicate_ids = tuple(
            sorted(
                {
                    record.candidate.candidate_id
                    for record in preceding_records
                    if record.candidate.candidate_id != canonical_candidate_id
                    and cls._is_suspected_duplicate(candidate, record.candidate)
                }
            )
        )
        return _DedupDecision(
            canonical_candidate_id=canonical_candidate_id,
            duplicate=canonical_candidate_id != candidate.candidate_id,
            suspected_duplicate_ids=suspected_duplicate_ids,
        )

    @classmethod
    def _is_suspected_duplicate(
        cls,
        candidate: OpenSourceCandidate,
        existing: OpenSourceCandidate,
    ) -> bool:
        if candidate.year != existing.year:
            return False
        if cls._normalize_text(candidate.title) != cls._normalize_text(existing.title):
            return False
        if not candidate.authors or not existing.authors:
            return False
        candidate_first_author = frozenset(
            cls._normalize_text(candidate.authors[0]).split()
        )
        existing_first_author = frozenset(
            cls._normalize_text(existing.authors[0]).split()
        )
        return bool(candidate_first_author) and (
            candidate_first_author == existing_first_author
        )

    @staticmethod
    def _normalize_text(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value).casefold()
        words = "".join(
            character if character.isalnum() else " " for character in normalized
        )
        return " ".join(words.split())

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().replace(microsecond=0).isoformat()
