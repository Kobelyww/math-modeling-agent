from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import uuid4

from agent_app.infra.redaction import redact_payload
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.evidence_contracts import EvidencePacket, SourceSnapshot
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    FactCheckReport,
    FinalVerification,
    ReviewCase,
    ReviewCaseState,
    ReviewPanelResult,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricDefinition,
)
from agent_app.runtime.revision_contracts import RevisionTask, RevisionTaskState


_ACTIVE_CASE_STATES = (ReviewCaseState.PREPARED.value, ReviewCaseState.ASSIGNED.value)
_PENDING_REVISION_STATES = (
    RevisionTaskState.PENDING.value,
    RevisionTaskState.CLAIMED.value,
)
_MAX_FACT_REPORT_BYTES = 120_000
_MAX_FACT_REPORT_ITEMS = 256
_REVISION_TRANSITIONS: dict[RevisionTaskState, frozenset[RevisionTaskState]] = {
    RevisionTaskState.PENDING: frozenset(
        {
            RevisionTaskState.CLAIMED,
            RevisionTaskState.FAILED,
            RevisionTaskState.SUPERSEDED,
        }
    ),
    RevisionTaskState.CLAIMED: frozenset(
        {
            RevisionTaskState.COMPLETED,
            RevisionTaskState.FAILED,
            RevisionTaskState.SUPERSEDED,
        }
    ),
    RevisionTaskState.COMPLETED: frozenset(),
    RevisionTaskState.FAILED: frozenset(),
    RevisionTaskState.SUPERSEDED: frozenset(),
}
_ROUND_TRANSITIONS: dict[ReviewRoundState, frozenset[ReviewRoundState]] = {
    ReviewRoundState.PREPARING: frozenset(
        {
            ReviewRoundState.REVIEWING,
            ReviewRoundState.PARTIAL,
            ReviewRoundState.SUPERSEDED,
        }
    ),
    ReviewRoundState.REVIEWING: frozenset(
        {
            ReviewRoundState.AWAITING_ARBITRATION,
            ReviewRoundState.REVISION_REQUIRED,
            ReviewRoundState.PASSED,
            ReviewRoundState.PARTIAL,
            ReviewRoundState.SUPERSEDED,
        }
    ),
    ReviewRoundState.AWAITING_ARBITRATION: frozenset(
        {
            ReviewRoundState.REVISION_REQUIRED,
            ReviewRoundState.PASSED,
            ReviewRoundState.PARTIAL,
            ReviewRoundState.SUPERSEDED,
        }
    ),
    ReviewRoundState.REVISION_REQUIRED: frozenset({ReviewRoundState.SUPERSEDED}),
    ReviewRoundState.PASSED: frozenset({ReviewRoundState.SUPERSEDED}),
    ReviewRoundState.PARTIAL: frozenset(),
    ReviewRoundState.SUPERSEDED: frozenset(),
}


class ReviewLedgerConflict(RuntimeError):
    pass


class InvalidReviewTransition(ReviewLedgerConflict):
    pass


@dataclass(frozen=True)
class ReviewRecoveryCounts:
    rubrics: int
    rounds: int
    packets: int
    cases: int
    active_cases: int
    verdicts: int
    revision_tasks: int
    pending_revision_tasks: int
    source_snapshots: int
    final_verifications: int

    def __post_init__(self) -> None:
        for name in (
            "rubrics",
            "rounds",
            "packets",
            "cases",
            "active_cases",
            "verdicts",
            "revision_tasks",
            "pending_revision_tasks",
            "source_snapshots",
            "final_verifications",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


class ReviewLedger:
    def __init__(self, database: RuntimeDatabase, event_ledger: EventLedger) -> None:
        if event_ledger.database.path != database.path:
            raise ValueError("review ledger and event ledger must share a database")
        self.database = database
        self.event_ledger = event_ledger

    def save_rubric(self, rubric: RubricDefinition) -> RubricDefinition:
        if not isinstance(rubric, RubricDefinition):
            raise TypeError("rubric must be a RubricDefinition")
        encoded = canonical_json(rubric.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM review_rubrics WHERE rubric_id = ?",
                (rubric.rubric_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, rubric.digest):
                    return self._rubric_from_row(existing)
                raise ReviewLedgerConflict(
                    f"rubric_id {rubric.rubric_id} already exists with different content"
                )
            slot = connection.execute(
                """
                SELECT rubric_id FROM review_rubrics
                WHERE run_id = ? AND round_number = ?
                """,
                (rubric.run_id, rubric.round_number),
            ).fetchone()
            if slot is not None:
                raise ReviewLedgerConflict(
                    f"review round {rubric.round_number} already has a frozen rubric"
                )
            connection.execute(
                """
                INSERT INTO review_rubrics(
                    rubric_id, run_id, round_number, version,
                    payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rubric.rubric_id,
                    rubric.run_id,
                    rubric.round_number,
                    rubric.version,
                    encoded,
                    rubric.digest,
                    rubric.created_at,
                ),
            )
            self._append_event(
                connection,
                run_id=rubric.run_id,
                event_type="review.rubric_saved",
                idempotency_key=f"review:rubric:{rubric.rubric_id}",
                payload={
                    "rubric_id": rubric.rubric_id,
                    "round_number": rubric.round_number,
                    "digest": rubric.digest,
                },
            )
        return rubric

    def start_round(self, round_record: ReviewRound) -> ReviewRound:
        if not isinstance(round_record, ReviewRound):
            raise TypeError("round_record must be a ReviewRound")
        encoded = canonical_json(round_record.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM review_rounds WHERE round_id = ?",
                (round_record.round_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, round_record.digest):
                    return self._round_from_row(existing)
                raise ReviewLedgerConflict(
                    f"round_id {round_record.round_id} already exists with different content"
                )
            rubric_row = connection.execute(
                "SELECT * FROM review_rubrics WHERE rubric_id = ?",
                (round_record.rubric_id,),
            ).fetchone()
            if rubric_row is None:
                raise ReviewLedgerConflict("review round references an unknown rubric")
            rubric = self._rubric_from_row(rubric_row)
            if (
                rubric.run_id != round_record.run_id
                or rubric.round_number != round_record.round_number
                or rubric.digest != round_record.rubric_digest
            ):
                raise ReviewLedgerConflict(
                    "review round and rubric must belong to the same run, round, and digest"
                )
            latest = connection.execute(
                """
                SELECT round_id, round_number FROM review_rounds
                WHERE run_id = ? ORDER BY round_number DESC LIMIT 1
                """,
                (round_record.run_id,),
            ).fetchone()
            expected_round = 1 if latest is None else int(latest["round_number"]) + 1
            if round_record.round_number != expected_round:
                raise ReviewLedgerConflict(
                    f"review round must be the next monotonic round {expected_round}"
                )
            if latest is not None and round_record.prior_round_id != latest["round_id"]:
                raise ReviewLedgerConflict("review round must reference the current prior round")
            connection.execute(
                """
                INSERT INTO review_rounds(
                    round_id, run_id, round_number, rubric_id, rubric_digest,
                    state, payload_json, digest, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_record.round_id,
                    round_record.run_id,
                    round_record.round_number,
                    round_record.rubric_id,
                    round_record.rubric_digest,
                    round_record.state.value,
                    encoded,
                    round_record.digest,
                    round_record.created_at,
                    round_record.updated_at,
                ),
            )
            self._append_event(
                connection,
                run_id=round_record.run_id,
                event_type="review.round_started",
                idempotency_key=f"review:round:{round_record.round_id}",
                payload={
                    "round_id": round_record.round_id,
                    "round_number": round_record.round_number,
                    "rubric_id": round_record.rubric_id,
                    "state": round_record.state.value,
                },
            )
        return round_record

    def transition_round(
        self,
        round_id: str,
        state: ReviewRoundState,
        *,
        blocking_signature: str | None = None,
    ) -> ReviewRound:
        round_id = self._require_nonblank("round_id", round_id)
        state = ReviewRoundState(state)
        with self.database.transaction() as connection:
            current = self._round_from_row(self._require_round(connection, round_id))
            signature = (
                current.blocking_signature
                if blocking_signature is None
                else blocking_signature
            )
            if current.state is state and signature == current.blocking_signature:
                return current
            if state not in _ROUND_TRANSITIONS[current.state]:
                raise InvalidReviewTransition(
                    f"cannot transition review round from {current.state.value} "
                    f"to {state.value}"
                )
            updated = replace(
                current,
                state=state,
                blocking_signature=signature,
                updated_at=self._now(),
            )
            connection.execute(
                """
                UPDATE review_rounds
                SET state = ?, payload_json = ?, digest = ?, updated_at = ?
                WHERE round_id = ?
                """,
                (
                    updated.state.value,
                    canonical_json(updated.to_json_dict()),
                    updated.digest,
                    updated.updated_at,
                    updated.round_id,
                ),
            )
            self._append_event(
                connection,
                run_id=updated.run_id,
                event_type="review.round_transitioned",
                idempotency_key=(
                    f"review:round:{updated.round_id}:state:{updated.state.value}"
                ),
                payload={
                    "round_id": updated.round_id,
                    "round_number": updated.round_number,
                    "previous_state": current.state.value,
                    "state": updated.state.value,
                    "blocking_signature": updated.blocking_signature,
                    "digest": updated.digest,
                },
            )
        return updated

    def save_packet(self, packet: EvidencePacket) -> EvidencePacket:
        if not isinstance(packet, EvidencePacket):
            raise TypeError("packet must be an EvidencePacket")
        encoded = canonical_json(packet.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM review_packets WHERE packet_id = ?",
                (packet.packet_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, packet.digest):
                    return self._packet_from_row(existing)
                raise ReviewLedgerConflict(
                    f"packet_id {packet.packet_id} already exists with different content"
                )
            round_row = self._require_round(connection, packet.round_id)
            round_record = self._round_from_row(round_row)
            if round_record.run_id != packet.run_id:
                raise ReviewLedgerConflict("review packet and round must use the same run")
            if round_record.rubric_digest != packet.rubric_digest:
                raise ReviewLedgerConflict("review packet rubric digest is stale")
            if packet.case_id not in round_record.case_ids:
                raise ReviewLedgerConflict("review packet case is not declared by its round")
            rubric_row = connection.execute(
                "SELECT * FROM review_rubrics WHERE rubric_id = ?",
                (round_record.rubric_id,),
            ).fetchone()
            if rubric_row is None:  # pragma: no cover - protected by the round foreign key
                raise ReviewLedgerConflict("review packet references an unknown rubric")
            rubric = self._rubric_from_row(rubric_row)
            criterion_ids = {criterion.criterion_id for criterion in rubric.criteria}
            if not set(packet.criterion_ids) <= criterion_ids:
                raise ReviewLedgerConflict("review packet contains a criterion outside its rubric")
            connection.execute(
                """
                INSERT INTO review_packets(
                    packet_id, run_id, round_id, review_case_id, reviewer_role,
                    payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    packet.packet_id,
                    packet.run_id,
                    packet.round_id,
                    packet.case_id,
                    packet.reviewer_role,
                    encoded,
                    packet.digest,
                    packet.created_at,
                ),
            )
            self._append_event(
                connection,
                run_id=packet.run_id,
                event_type="review.packet_saved",
                idempotency_key=f"review:packet:{packet.packet_id}",
                payload={
                    "packet_id": packet.packet_id,
                    "case_id": packet.case_id,
                    "round_id": packet.round_id,
                    "reviewer_role": packet.reviewer_role,
                    "digest": packet.digest,
                },
            )
        return packet

    def create_case(self, case: ReviewCase) -> ReviewCase:
        if not isinstance(case, ReviewCase):
            raise TypeError("case must be a ReviewCase")
        if case.state is not ReviewCaseState.PREPARED:
            raise InvalidReviewTransition("a new review case must be prepared")
        encoded = canonical_json(case.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM review_cases WHERE review_case_id = ?",
                (case.case_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, case.digest):
                    return self._case_from_row(existing)
                raise ReviewLedgerConflict(
                    f"case_id {case.case_id} already exists with different content"
                )
            round_row = self._require_round(connection, case.round_id)
            packet_row = connection.execute(
                "SELECT * FROM review_packets WHERE packet_id = ?",
                (case.packet_id,),
            ).fetchone()
            if packet_row is None:
                raise ReviewLedgerConflict("review case references an unknown packet")
            round_record = self._round_from_row(round_row)
            packet = self._packet_from_row(packet_row)
            if not (
                case.run_id == round_record.run_id == packet.run_id
                and case.round_id == packet.round_id
            ):
                raise ReviewLedgerConflict("review case references must use the same run and round")
            if (
                packet.case_id != case.case_id
                or packet.reviewer_role != case.reviewer_role
                or packet.digest != case.packet_digest
                or packet.criterion_ids != case.criterion_ids
            ):
                raise ReviewLedgerConflict("review case does not match its immutable packet")
            if case.case_id not in round_record.case_ids:
                raise ReviewLedgerConflict("review case is not declared by its round")
            connection.execute(
                """
                INSERT INTO review_cases(
                    review_case_id, run_id, round_id, packet_id, reviewer_role,
                    state, assigned_task_id, attempt_count, payload_json, digest,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.case_id,
                    case.run_id,
                    case.round_id,
                    case.packet_id,
                    case.reviewer_role,
                    case.state.value,
                    case.assigned_task_id,
                    case.attempt_count,
                    encoded,
                    case.digest,
                    case.created_at,
                    case.updated_at,
                ),
            )
            self._append_event(
                connection,
                run_id=case.run_id,
                event_type="review.case_created",
                idempotency_key=f"review:case:{case.case_id}:created",
                payload={
                    "case_id": case.case_id,
                    "round_id": case.round_id,
                    "packet_id": case.packet_id,
                    "reviewer_role": case.reviewer_role,
                    "state": case.state.value,
                },
            )
        return case

    def assign_case(self, case_id: str, task_id: str, reviewer_role: str) -> ReviewCase:
        case_id = self._require_nonblank("case_id", case_id)
        task_id = self._require_nonblank("task_id", task_id)
        reviewer_role = self._require_nonblank("reviewer_role", reviewer_role)
        with self.database.transaction() as connection:
            row = self._require_case(connection, case_id)
            current = self._case_from_row(row)
            if current.reviewer_role != reviewer_role:
                raise ReviewLedgerConflict("assigned reviewer role does not match the review case")
            if current.state is not ReviewCaseState.PREPARED:
                if current.assigned_task_id == task_id:
                    return current
                if current.assigned_task_id:
                    raise ReviewLedgerConflict(
                        f"review case {case_id} is already assigned to another task"
                    )
                raise InvalidReviewTransition(
                    f"cannot assign review case in state {current.state.value}"
                )
            assigned = replace(
                current,
                state=ReviewCaseState.ASSIGNED,
                assigned_task_id=task_id,
                updated_at=self._now(),
            )
            self._update_case(connection, assigned)
            self._append_event(
                connection,
                run_id=assigned.run_id,
                event_type="review.case_assigned",
                idempotency_key=f"review:case:{case_id}:assigned",
                payload={
                    "case_id": case_id,
                    "task_id": task_id,
                    "reviewer_role": reviewer_role,
                    "state": assigned.state.value,
                },
            )
            return assigned

    def supersede_case(self, case_id: str, reason: str) -> ReviewCase:
        case_id = self._require_nonblank("case_id", case_id)
        reason = self._require_nonblank("reason", reason)
        with self.database.transaction() as connection:
            current = self._case_from_row(self._require_case(connection, case_id))
            if current.state is ReviewCaseState.SUPERSEDED:
                return current
            if current.state not in {
                ReviewCaseState.PREPARED,
                ReviewCaseState.ASSIGNED,
                ReviewCaseState.SUBMITTED,
            }:
                raise InvalidReviewTransition(
                    f"cannot supersede review case in state {current.state.value}"
                )
            updated = replace(
                current,
                state=ReviewCaseState.SUPERSEDED,
                updated_at=self._now(),
            )
            self._update_case(connection, updated)
            self._append_event(
                connection,
                run_id=updated.run_id,
                event_type="review.case_superseded",
                idempotency_key=f"review:case:{updated.case_id}:superseded",
                payload={
                    "case_id": updated.case_id,
                    "round_id": updated.round_id,
                    "packet_digest": updated.packet_digest,
                    "reason": reason[:1000],
                    "digest": updated.digest,
                },
            )
        return updated

    def record_attempt_failure(
        self,
        case_id: str,
        attempt_id: str,
        idempotency_key: str,
        error: Any,
    ) -> ReviewCase:
        case_id = self._require_nonblank("case_id", case_id)
        attempt_id = self._require_nonblank("attempt_id", attempt_id)
        idempotency_key = self._require_nonblank("idempotency_key", idempotency_key)
        redacted_error = redact_payload(error)
        try:
            error_json = canonical_json(redacted_error)
        except (TypeError, ValueError) as exc:
            raise ValueError("error must be JSON serializable") from exc
        with self.database.transaction() as connection:
            row = self._require_case(connection, case_id)
            current = self._case_from_row(row)
            replay = connection.execute(
                """
                SELECT * FROM review_attempts
                WHERE (run_id = ? AND idempotency_key = ?) OR attempt_id = ?
                """,
                (current.run_id, idempotency_key, attempt_id),
            ).fetchone()
            if replay is not None:
                if (
                    replay["attempt_id"] == attempt_id
                    and replay["review_case_id"] == case_id
                    and replay["idempotency_key"] == idempotency_key
                    and replay["error_json"] == error_json
                ):
                    return self._case_from_row(self._require_case(connection, case_id))
                raise ReviewLedgerConflict(
                    "review attempt already exists with different content"
                )
            if current.state is not ReviewCaseState.ASSIGNED:
                raise InvalidReviewTransition(
                    f"cannot record an attempt for case state {current.state.value}"
                )
            attempt_number = current.attempt_count + 1
            max_attempts = self._max_case_attempts(connection, current)
            now = self._now()
            connection.execute(
                """
                INSERT INTO review_attempts(
                    attempt_id, run_id, review_case_id, attempt_number,
                    idempotency_key, error_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    current.run_id,
                    case_id,
                    attempt_number,
                    idempotency_key,
                    error_json,
                    now,
                ),
            )
            state = (
                ReviewCaseState.FAILED
                if attempt_number >= max_attempts
                else ReviewCaseState.ASSIGNED
            )
            updated = replace(
                current,
                state=state,
                attempt_count=attempt_number,
                updated_at=now,
            )
            self._update_case(connection, updated)
            self._append_event(
                connection,
                run_id=current.run_id,
                event_type="review.attempt_failed",
                idempotency_key=idempotency_key,
                payload={
                    "attempt_id": attempt_id,
                    "case_id": case_id,
                    "attempt_number": attempt_number,
                    "error": redacted_error,
                    "case_state": state.value,
                },
            )
            if state is ReviewCaseState.FAILED:
                self._append_event(
                    connection,
                    run_id=current.run_id,
                    event_type="review.case_failed",
                    idempotency_key=f"{idempotency_key}:case_failed",
                    payload={
                        "case_id": case_id,
                        "attempt_count": attempt_number,
                        "reason": "provider_or_schema_attempts_exhausted",
                    },
                )
            return updated

    def save_fact_report(
        self,
        report: FactCheckReport,
        idempotency_key: str,
    ) -> FactCheckReport:
        if not isinstance(report, FactCheckReport):
            raise TypeError("report must be a FactCheckReport")
        idempotency_key = self._require_nonblank(
            "idempotency_key",
            idempotency_key,
        )
        if len(report.items) > _MAX_FACT_REPORT_ITEMS:
            raise ValueError("fact report contains too many items")
        report_payload = report.to_json_dict()
        if redact_payload(report_payload) != report_payload:
            raise ValueError("fact report contains restricted secret material")
        report_json = canonical_json(report_payload)
        if len(report_json.encode("utf-8")) > _MAX_FACT_REPORT_BYTES:
            raise ValueError("fact report exceeds the durable event size limit")
        event_payload = {"report": report_payload, "digest": report.digest}

        with self.database.transaction() as connection:
            existing_rows = connection.execute(
                """
                SELECT * FROM events
                WHERE run_id = ? AND event_type = 'review.fact_report_saved'
                ORDER BY sequence_id
                """,
                (report.run_id,),
            ).fetchall()
            for row in existing_rows:
                payload = json.loads(row["payload_json"])
                stored_payload = payload.get("report", {})
                same_identity = (
                    row["idempotency_key"] == idempotency_key
                    or stored_payload.get("report_id") == report.report_id
                    or stored_payload.get("case_id") == report.case_id
                )
                if not same_identity:
                    continue
                if (
                    row["idempotency_key"] == idempotency_key
                    and stored_payload == report_payload
                    and payload.get("digest") == report.digest
                ):
                    return FactCheckReport.from_json_dict(stored_payload)
                raise ReviewLedgerConflict("fact report is immutable")

            case = self._case_from_row(
                self._require_case(connection, report.case_id)
            )
            if case.state is not ReviewCaseState.ASSIGNED:
                raise InvalidReviewTransition(
                    f"cannot submit a fact report for case state {case.state.value}"
                )
            if case.reviewer_role != "fact_checker":
                raise ReviewLedgerConflict(
                    "fact report must use an assigned fact_checker case"
                )
            packet_row = connection.execute(
                "SELECT * FROM review_packets WHERE packet_id = ?",
                (case.packet_id,),
            ).fetchone()
            if packet_row is None:  # pragma: no cover - protected by foreign key
                raise ReviewLedgerConflict("review case packet is missing")
            packet = self._packet_from_row(packet_row)
            round_record = self._round_from_row(
                self._require_round(connection, case.round_id)
            )
            if not (
                report.run_id == case.run_id == packet.run_id
                and report.round_id == case.round_id == packet.round_id
                and report.packet_digest == case.packet_digest == packet.digest
                and report.rubric_digest == round_record.rubric_digest
            ):
                raise ReviewLedgerConflict(
                    "fact report does not match its assigned case, packet, or rubric"
                )
            if {item.claim_id for item in report.items} != set(packet.claim_ids):
                raise ReviewLedgerConflict(
                    "fact report must cover exactly the assigned packet claims"
                )
            locator_ids = {locator.locator_id for locator in packet.locators}
            if any(
                not set(item.locator_ids) <= locator_ids for item in report.items
            ):
                raise ReviewLedgerConflict(
                    "fact report references evidence outside its assigned packet"
                )

            submitted_case = replace(
                case,
                state=ReviewCaseState.SUBMITTED,
                attempt_count=case.attempt_count + 1,
                updated_at=self._now(),
            )
            self._update_case(connection, submitted_case)
            self._append_event(
                connection,
                run_id=report.run_id,
                event_type="review.fact_report_saved",
                idempotency_key=idempotency_key,
                payload=event_payload,
            )
        return report

    def fact_report_for_round(self, round_id: str) -> FactCheckReport | None:
        round_id = self._require_nonblank("round_id", round_id)
        with self.database.connection() as connection:
            round_record = self._round_from_row(
                self._require_round(connection, round_id)
            )
            rows = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'review.fact_report_saved'
                ORDER BY sequence_id DESC
                """,
                (round_record.run_id,),
            ).fetchall()
        for row in rows:
            payload = json.loads(row["payload_json"])
            report_payload = payload.get("report")
            if not isinstance(report_payload, dict):
                continue
            if report_payload.get("round_id") != round_id:
                continue
            report = FactCheckReport.from_json_dict(report_payload)
            if payload.get("digest") != report.digest:
                raise ReviewLedgerConflict("stored fact report digest is invalid")
            return report
        return None

    def submit_verdict(
        self,
        verdict: ReviewerVerdict,
        idempotency_key: str,
    ) -> ReviewerVerdict:
        if not isinstance(verdict, ReviewerVerdict):
            raise TypeError("verdict must be a ReviewerVerdict")
        idempotency_key = self._require_nonblank("idempotency_key", idempotency_key)
        encoded = canonical_json(verdict.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT * FROM reviewer_verdicts
                WHERE verdict_id = ? OR review_case_id = ?
                   OR (run_id = ? AND idempotency_key = ?)
                """,
                (verdict.verdict_id, verdict.case_id, verdict.run_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                if (
                    existing["verdict_id"] == verdict.verdict_id
                    and existing["review_case_id"] == verdict.case_id
                    and existing["idempotency_key"] == idempotency_key
                    and self._record_matches(existing, encoded, verdict.digest)
                ):
                    return self._verdict_from_row(existing)
                raise ReviewLedgerConflict("submitted reviewer verdict is immutable")
            case_row = self._require_case(connection, verdict.case_id)
            case = self._case_from_row(case_row)
            if case.state is not ReviewCaseState.ASSIGNED:
                raise InvalidReviewTransition(
                    f"cannot submit a verdict for case state {case.state.value}"
                )
            packet_row = connection.execute(
                "SELECT * FROM review_packets WHERE packet_id = ?",
                (case.packet_id,),
            ).fetchone()
            if packet_row is None:  # pragma: no cover - protected by foreign key
                raise ReviewLedgerConflict("review case packet is missing")
            packet = self._packet_from_row(packet_row)
            round_record = self._round_from_row(
                self._require_round(connection, case.round_id)
            )
            if not (
                verdict.run_id == case.run_id == packet.run_id
                and verdict.round_id == case.round_id == packet.round_id
                and verdict.reviewer_role == case.reviewer_role == packet.reviewer_role
                and verdict.packet_digest == case.packet_digest == packet.digest
                and verdict.rubric_digest == round_record.rubric_digest
            ):
                raise ReviewLedgerConflict(
                    "review verdict does not match its assigned case, packet, or rubric"
                )
            if verdict.attempt != case.attempt_count + 1:
                raise ReviewLedgerConflict("review verdict attempt is not current")
            if {finding.criterion_id for finding in verdict.findings} != set(
                case.criterion_ids
            ):
                raise ReviewLedgerConflict(
                    "review verdict must cover exactly the assigned case criteria"
                )
            connection.execute(
                """
                INSERT INTO reviewer_verdicts(
                    verdict_id, run_id, round_id, review_case_id, idempotency_key,
                    payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verdict.verdict_id,
                    verdict.run_id,
                    verdict.round_id,
                    verdict.case_id,
                    idempotency_key,
                    encoded,
                    verdict.digest,
                    verdict.created_at,
                ),
            )
            submitted_case = replace(
                case,
                state=ReviewCaseState.SUBMITTED,
                attempt_count=verdict.attempt,
                updated_at=self._now(),
            )
            self._update_case(connection, submitted_case)
            self._append_event(
                connection,
                run_id=verdict.run_id,
                event_type="review.verdict_submitted",
                idempotency_key=idempotency_key,
                payload={
                    "verdict_id": verdict.verdict_id,
                    "case_id": verdict.case_id,
                    "round_id": verdict.round_id,
                    "reviewer_role": verdict.reviewer_role,
                    "overall_status": verdict.overall_status.value,
                    "digest": verdict.digest,
                },
            )
        return verdict

    def save_panel_result(self, result: ReviewPanelResult) -> ReviewPanelResult:
        if not isinstance(result, ReviewPanelResult):
            raise TypeError("result must be a ReviewPanelResult")
        encoded = canonical_json(result.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT * FROM review_panel_results
                WHERE panel_id = ? OR round_id = ?
                """,
                (result.panel_id, result.round_id),
            ).fetchone()
            if existing is not None:
                if (
                    existing["panel_id"] == result.panel_id
                    and self._record_matches(existing, encoded, result.digest)
                ):
                    return self._panel_from_row(existing)
                raise ReviewLedgerConflict("review panel result is immutable")
            round_record = self._round_from_row(
                self._require_round(connection, result.round_id)
            )
            if (
                result.run_id != round_record.run_id
                or result.rubric_digest != round_record.rubric_digest
            ):
                raise ReviewLedgerConflict("review panel and round must use current identities")
            verdict_rows = self._verdict_rows(connection, result.verdict_ids)
            if len(verdict_rows) != len(result.verdict_ids) or any(
                row["run_id"] != result.run_id or row["round_id"] != result.round_id
                for row in verdict_rows
            ):
                raise ReviewLedgerConflict(
                    "review panel must reference persisted verdicts from the same round"
                )
            check_ids = {item.check_id for item in round_record.deterministic_results}
            if not set(result.deterministic_check_ids) <= check_ids:
                raise ReviewLedgerConflict(
                    "review panel references an unknown deterministic check"
                )
            if any(
                not set(disagreement.verdict_ids) <= set(result.verdict_ids)
                for disagreement in result.disagreements
            ):
                raise ReviewLedgerConflict(
                    "review disagreement references a verdict outside the panel"
                )
            connection.execute(
                """
                INSERT INTO review_panel_results(
                    panel_id, run_id, round_id, payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    result.panel_id,
                    result.run_id,
                    result.round_id,
                    encoded,
                    result.digest,
                    result.created_at,
                ),
            )
            self._append_event(
                connection,
                run_id=result.run_id,
                event_type="review.panel_saved",
                idempotency_key=f"review:panel:{result.panel_id}",
                payload={
                    "panel_id": result.panel_id,
                    "round_id": result.round_id,
                    "disposition": result.disposition,
                    "digest": result.digest,
                },
            )
        return result

    def save_arbitration(
        self,
        verdict: ArbitrationVerdict,
        idempotency_key: str,
    ) -> ArbitrationVerdict:
        if not isinstance(verdict, ArbitrationVerdict):
            raise TypeError("verdict must be an ArbitrationVerdict")
        idempotency_key = self._require_nonblank("idempotency_key", idempotency_key)
        encoded = canonical_json(verdict.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT * FROM arbitration_verdicts
                WHERE arbitration_id = ? OR panel_id = ?
                   OR (run_id = ? AND idempotency_key = ?)
                """,
                (
                    verdict.arbitration_id,
                    verdict.panel_id,
                    verdict.run_id,
                    idempotency_key,
                ),
            ).fetchone()
            if existing is not None:
                if (
                    existing["arbitration_id"] == verdict.arbitration_id
                    and existing["panel_id"] == verdict.panel_id
                    and existing["idempotency_key"] == idempotency_key
                    and self._record_matches(existing, encoded, verdict.digest)
                ):
                    return self._arbitration_from_row(existing)
                raise ReviewLedgerConflict("arbitration verdict is immutable")
            panel_row = connection.execute(
                "SELECT * FROM review_panel_results WHERE panel_id = ?",
                (verdict.panel_id,),
            ).fetchone()
            if panel_row is None:
                raise ReviewLedgerConflict("arbitration references an unknown panel")
            panel = self._panel_from_row(panel_row)
            if (
                verdict.run_id != panel.run_id
                or verdict.round_id != panel.round_id
                or verdict.rubric_digest != panel.rubric_digest
            ):
                raise ReviewLedgerConflict("arbitration and panel identities do not match")
            panel_disagreements = {
                item.disagreement_id: item for item in panel.disagreements
            }
            if not set(verdict.disagreement_ids) <= set(panel_disagreements):
                raise ReviewLedgerConflict(
                    "arbitration references a disagreement outside the panel"
                )
            if not set(verdict.original_verdict_ids) <= set(panel.verdict_ids):
                raise ReviewLedgerConflict(
                    "arbitration references a verdict outside the panel"
                )
            verdict_rows = self._verdict_rows(connection, verdict.original_verdict_ids)
            packet_digests = [
                self._verdict_from_row(row).packet_digest for row in verdict_rows
            ]
            if packet_digests != verdict.packet_digests:
                raise ReviewLedgerConflict(
                    "arbitration packet digests do not match original verdicts"
                )
            connection.execute(
                """
                INSERT INTO arbitration_verdicts(
                    arbitration_id, run_id, round_id, panel_id, idempotency_key,
                    payload_json, digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verdict.arbitration_id,
                    verdict.run_id,
                    verdict.round_id,
                    verdict.panel_id,
                    idempotency_key,
                    encoded,
                    verdict.digest,
                    verdict.created_at,
                ),
            )
            self._append_event(
                connection,
                run_id=verdict.run_id,
                event_type="review.arbitration_saved",
                idempotency_key=idempotency_key,
                payload={
                    "arbitration_id": verdict.arbitration_id,
                    "panel_id": verdict.panel_id,
                    "round_id": verdict.round_id,
                    "disagreement_ids": list(verdict.disagreement_ids),
                    "digest": verdict.digest,
                },
            )
        return verdict

    def save_revision_tasks(
        self,
        tasks: Sequence[RevisionTask],
    ) -> Sequence[RevisionTask]:
        values = tuple(tasks)
        if not all(isinstance(task, RevisionTask) for task in values):
            raise TypeError("tasks must contain only RevisionTask values")
        if not values:
            return ()
        task_ids = [task.task_id for task in values]
        idempotency_keys = [task.idempotency_key for task in values]
        if len(set(task_ids)) != len(task_ids) or len(set(idempotency_keys)) != len(
            idempotency_keys
        ):
            raise ReviewLedgerConflict(
                "revision task IDs and idempotency keys must be unique"
            )
        with self.database.transaction() as connection:
            prerequisite_ids = {
                prerequisite_id
                for task in values
                for prerequisite_id in task.prerequisite_task_ids
            }
            referenced_ids = set(task_ids) | prerequisite_ids
            persisted_tasks: dict[str, RevisionTask] = {}
            if referenced_ids:
                placeholders = ",".join("?" for _ in referenced_ids)
                rows = connection.execute(
                    f"SELECT * FROM revision_tasks WHERE revision_task_id IN ({placeholders})",
                    tuple(sorted(referenced_ids)),
                ).fetchall()
                for row in rows:
                    persisted_tasks[str(row["revision_task_id"])] = (
                        self._revision_task_from_row(row)
                    )
            batch_tasks = {task.task_id: task for task in values}
            known_task_ids = set(batch_tasks) | set(persisted_tasks)
            for task in values:
                missing = set(task.prerequisite_task_ids) - known_task_ids
                if missing:
                    raise ReviewLedgerConflict(
                        "revision task prerequisites must already exist or share the batch"
                    )
                for prerequisite_id in task.prerequisite_task_ids:
                    prerequisite = batch_tasks.get(prerequisite_id) or persisted_tasks[
                        prerequisite_id
                    ]
                    if (
                        prerequisite.run_id != task.run_id
                        or prerequisite.round_id != task.round_id
                    ):
                        raise ReviewLedgerConflict(
                            "revision task prerequisites must use the same run and round"
                        )
            saved: list[RevisionTask] = []
            for task in values:
                encoded = canonical_json(task.to_json_dict())
                existing = connection.execute(
                    """
                    SELECT * FROM revision_tasks
                    WHERE revision_task_id = ?
                       OR (run_id = ? AND idempotency_key = ?)
                    """,
                    (task.task_id, task.run_id, task.idempotency_key),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["revision_task_id"] == task.task_id
                        and existing["idempotency_key"] == task.idempotency_key
                        and self._record_matches(existing, encoded, task.digest)
                    ):
                        saved.append(self._revision_task_from_row(existing))
                        continue
                    raise ReviewLedgerConflict(
                        "revision task already exists with different content"
                    )
                if task.state is not RevisionTaskState.PENDING:
                    raise InvalidReviewTransition(
                        "new revision tasks must start in pending state"
                    )
                round_record = self._round_from_row(
                    self._require_round(connection, task.round_id)
                )
                if task.run_id != round_record.run_id:
                    raise ReviewLedgerConflict(
                        "revision task and review round must use the same run"
                    )
                now = self._now()
                connection.execute(
                    """
                    INSERT INTO revision_tasks(
                        revision_task_id, run_id, round_id, idempotency_key,
                        state, payload_json, digest, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.task_id,
                        task.run_id,
                        task.round_id,
                        task.idempotency_key,
                        task.state.value,
                        encoded,
                        task.digest,
                        now,
                        now,
                    ),
                )
                self._append_event(
                    connection,
                    run_id=task.run_id,
                    event_type="revision.task_saved",
                    idempotency_key=f"review-ledger:{task.idempotency_key}:saved",
                    payload={
                        "revision_task_id": task.task_id,
                        "round_id": task.round_id,
                        "route": task.route.value,
                        "state": task.state.value,
                        "digest": task.digest,
                    },
                )
                saved.append(task)
            return tuple(saved)

    def update_revision_task(self, task: RevisionTask) -> RevisionTask:
        if not isinstance(task, RevisionTask):
            raise TypeError("task must be a RevisionTask")
        encoded = canonical_json(task.to_json_dict())
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM revision_tasks WHERE revision_task_id = ?",
                (task.task_id,),
            ).fetchone()
            if row is None:
                raise ReviewLedgerConflict("unknown revision task")
            current = self._revision_task_from_row(row)
            if self._record_matches(row, encoded, task.digest):
                return current
            current_payload = current.to_json_dict()
            requested_payload = task.to_json_dict()
            current_payload.pop("state")
            requested_payload.pop("state")
            if current_payload != requested_payload:
                raise ReviewLedgerConflict(
                    "revision task scope and acceptance contract are immutable"
                )
            if task.state not in _REVISION_TRANSITIONS[current.state]:
                raise InvalidReviewTransition(
                    f"cannot transition revision task from {current.state.value} to {task.state.value}"
                )
            now = self._now()
            connection.execute(
                """
                UPDATE revision_tasks
                SET state = ?, payload_json = ?, digest = ?, updated_at = ?
                WHERE revision_task_id = ?
                """,
                (task.state.value, encoded, task.digest, now, task.task_id),
            )
            self._append_event(
                connection,
                run_id=task.run_id,
                event_type="revision.task_updated",
                idempotency_key=(
                    f"review-ledger:{task.idempotency_key}:state:{task.state.value}"
                ),
                payload={
                    "revision_task_id": task.task_id,
                    "previous_state": current.state.value,
                    "state": task.state.value,
                    "digest": task.digest,
                },
            )
        return task

    def save_source_snapshot(self, snapshot: SourceSnapshot) -> SourceSnapshot:
        if not isinstance(snapshot, SourceSnapshot):
            raise TypeError("snapshot must be a SourceSnapshot")
        encoded = canonical_json(snapshot.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM source_snapshots WHERE source_snapshot_id = ?",
                (snapshot.snapshot_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, snapshot.digest):
                    return self._source_snapshot_from_row(existing)
                raise ReviewLedgerConflict(
                    "source snapshot already exists with different content"
                )
            slot = connection.execute(
                """
                SELECT * FROM source_snapshots
                WHERE run_id = ? AND source_id = ? AND content_digest = ?
                """,
                (snapshot.run_id, snapshot.source_id, snapshot.content_digest),
            ).fetchone()
            if slot is not None:
                raise ReviewLedgerConflict(
                    "source content already has a different snapshot identity"
                )
            connection.execute(
                """
                INSERT INTO source_snapshots(
                    source_snapshot_id, run_id, source_id, payload_json,
                    digest, content_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.snapshot_id,
                    snapshot.run_id,
                    snapshot.source_id,
                    encoded,
                    snapshot.digest,
                    snapshot.content_digest,
                    snapshot.retrieved_at,
                ),
            )
            self._append_event(
                connection,
                run_id=snapshot.run_id,
                event_type="review.source_snapshot_saved",
                idempotency_key=f"review:source-snapshot:{snapshot.snapshot_id}",
                payload={
                    "snapshot_id": snapshot.snapshot_id,
                    "source_id": snapshot.source_id,
                    "content_digest": snapshot.content_digest,
                    "digest": snapshot.digest,
                },
            )
        return snapshot

    def save_final_verification(
        self,
        record: FinalVerification,
    ) -> FinalVerification:
        if not isinstance(record, FinalVerification):
            raise TypeError("record must be a FinalVerification")
        encoded = canonical_json(record.to_json_dict())
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT * FROM final_verifications
                WHERE final_verification_id = ?
                """,
                (record.verification_id,),
            ).fetchone()
            if existing is not None:
                if self._record_matches(existing, encoded, record.digest):
                    return self._final_verification_from_row(existing)
                raise ReviewLedgerConflict("final verification is immutable")
            round_record = self._round_from_row(
                self._require_round(connection, record.round_id)
            )
            if (
                record.run_id != round_record.run_id
                or record.rubric_digest != round_record.rubric_digest
            ):
                raise ReviewLedgerConflict(
                    "final verification and review round identities do not match"
                )
            panel_row = connection.execute(
                "SELECT * FROM review_panel_results WHERE round_id = ?",
                (record.round_id,),
            ).fetchone()
            if panel_row is None or panel_row["digest"] != record.panel_digest:
                raise ReviewLedgerConflict(
                    "final verification must reference the current panel digest"
                )
            verdict_rows = self._verdict_rows(connection, record.required_verdict_ids)
            if len(verdict_rows) != len(record.required_verdict_ids) or any(
                row["run_id"] != record.run_id or row["round_id"] != record.round_id
                for row in verdict_rows
            ):
                raise ReviewLedgerConflict(
                    "final verification requires persisted same-round verdicts"
                )
            connection.execute(
                """
                INSERT INTO final_verifications(
                    final_verification_id, run_id, round_id, payload_json,
                    digest, package_allowed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.verification_id,
                    record.run_id,
                    record.round_id,
                    encoded,
                    record.digest,
                    int(record.package_allowed),
                    record.created_at,
                ),
            )
            self._append_event(
                connection,
                run_id=record.run_id,
                event_type="verification.final_saved",
                idempotency_key=f"verification:final:{record.verification_id}",
                payload={
                    "verification_id": record.verification_id,
                    "round_id": record.round_id,
                    "package_allowed": record.package_allowed,
                    "digest": record.digest,
                },
            )
        return record

    def current_round(self, run_id: str) -> ReviewRound | None:
        run_id = self._require_nonblank("run_id", run_id)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM review_rounds
                WHERE run_id = ? ORDER BY round_number DESC LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return self._round_from_row(row) if row is not None else None

    def recovery_counts(self, run_id: str) -> ReviewRecoveryCounts:
        run_id = self._require_nonblank("run_id", run_id)
        with self.database.connection() as connection:
            return ReviewRecoveryCounts(
                rubrics=self._count(connection, "review_rubrics", run_id),
                rounds=self._count(connection, "review_rounds", run_id),
                packets=self._count(connection, "review_packets", run_id),
                cases=self._count(connection, "review_cases", run_id),
                active_cases=self._count_states(
                    connection,
                    "review_cases",
                    run_id,
                    _ACTIVE_CASE_STATES,
                ),
                verdicts=self._count(connection, "reviewer_verdicts", run_id),
                revision_tasks=self._count(connection, "revision_tasks", run_id),
                pending_revision_tasks=self._count_states(
                    connection,
                    "revision_tasks",
                    run_id,
                    _PENDING_REVISION_STATES,
                ),
                source_snapshots=self._count(connection, "source_snapshots", run_id),
                final_verifications=self._count(
                    connection,
                    "final_verifications",
                    run_id,
                ),
            )

    def _update_case(self, connection: sqlite3.Connection, case: ReviewCase) -> None:
        connection.execute(
            """
            UPDATE review_cases
            SET state = ?, assigned_task_id = ?, attempt_count = ?,
                payload_json = ?, digest = ?, updated_at = ?
            WHERE review_case_id = ?
            """,
            (
                case.state.value,
                case.assigned_task_id,
                case.attempt_count,
                canonical_json(case.to_json_dict()),
                case.digest,
                case.updated_at,
                case.case_id,
            ),
        )

    def _max_case_attempts(
        self,
        connection: sqlite3.Connection,
        case: ReviewCase,
    ) -> int:
        round_record = self._round_from_row(
            self._require_round(connection, case.round_id)
        )
        rubric_row = connection.execute(
            "SELECT * FROM review_rubrics WHERE rubric_id = ?",
            (round_record.rubric_id,),
        ).fetchone()
        if rubric_row is None:  # pragma: no cover - protected by foreign key
            raise ReviewLedgerConflict("review case rubric is missing")
        rubric = self._rubric_from_row(rubric_row)
        return rubric.policy.max_schema_repairs + 1

    @staticmethod
    def _record_matches(row: sqlite3.Row, payload_json: str, digest: str) -> bool:
        return row["payload_json"] == payload_json and row["digest"] == digest

    @staticmethod
    def _require_nonblank(name: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonblank")
        return value.strip()

    @staticmethod
    def _require_round(
        connection: sqlite3.Connection,
        round_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM review_rounds WHERE round_id = ?",
            (round_id,),
        ).fetchone()
        if row is None:
            raise ReviewLedgerConflict("unknown review round")
        return row

    @staticmethod
    def _require_case(
        connection: sqlite3.Connection,
        case_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM review_cases WHERE review_case_id = ?",
            (case_id,),
        ).fetchone()
        if row is None:
            raise ReviewLedgerConflict("unknown review case")
        return row

    @staticmethod
    def _verdict_rows(
        connection: sqlite3.Connection,
        verdict_ids: Sequence[str],
    ) -> list[sqlite3.Row]:
        if not verdict_ids:
            return []
        rows_by_id: dict[str, sqlite3.Row] = {}
        placeholders = ",".join("?" for _ in verdict_ids)
        for row in connection.execute(
            f"SELECT * FROM reviewer_verdicts WHERE verdict_id IN ({placeholders})",
            tuple(verdict_ids),
        ).fetchall():
            rows_by_id[str(row["verdict_id"])] = row
        return [rows_by_id[verdict_id] for verdict_id in verdict_ids if verdict_id in rows_by_id]

    @staticmethod
    def _count(connection: sqlite3.Connection, table: str, run_id: str) -> int:
        allowed = {
            "review_rubrics",
            "review_rounds",
            "review_packets",
            "review_cases",
            "reviewer_verdicts",
            "revision_tasks",
            "source_snapshots",
            "final_verifications",
        }
        if table not in allowed:
            raise ValueError("unsupported review recovery table")
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]
        )

    @staticmethod
    def _count_states(
        connection: sqlite3.Connection,
        table: str,
        run_id: str,
        states: Sequence[str],
    ) -> int:
        if table not in {"review_cases", "revision_tasks"}:
            raise ValueError("unsupported state recovery table")
        placeholders = ",".join("?" for _ in states)
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ? AND state IN ({placeholders})",
                (run_id, *states),
            ).fetchone()[0]
        )

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        run_id: str,
        event_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> None:
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type=event_type,
                actor_id="review_ledger",
                payload=payload,
                idempotency_key=idempotency_key,
            ),
        )

    @staticmethod
    def _rubric_from_row(row: sqlite3.Row) -> RubricDefinition:
        return RubricDefinition.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _round_from_row(row: sqlite3.Row) -> ReviewRound:
        return ReviewRound.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _packet_from_row(row: sqlite3.Row) -> EvidencePacket:
        return EvidencePacket.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _case_from_row(row: sqlite3.Row) -> ReviewCase:
        return ReviewCase.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _verdict_from_row(row: sqlite3.Row) -> ReviewerVerdict:
        return ReviewerVerdict.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _panel_from_row(row: sqlite3.Row) -> ReviewPanelResult:
        return ReviewPanelResult.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _arbitration_from_row(row: sqlite3.Row) -> ArbitrationVerdict:
        return ArbitrationVerdict.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _revision_task_from_row(row: sqlite3.Row) -> RevisionTask:
        return RevisionTask.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _source_snapshot_from_row(row: sqlite3.Row) -> SourceSnapshot:
        return SourceSnapshot.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _final_verification_from_row(row: sqlite3.Row) -> FinalVerification:
        return FinalVerification.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


__all__ = [
    "InvalidReviewTransition",
    "ReviewLedger",
    "ReviewLedgerConflict",
    "ReviewRecoveryCounts",
]
