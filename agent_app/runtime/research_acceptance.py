from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Sequence
from uuid import uuid4

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceDisposition,
    AcceptanceFinding,
    AcceptanceSource,
    AcceptanceVerdict,
    AttemptState,
    PivotDirective,
    ResearchPhase,
    ResearchPhaseAttempt,
)


class ResearchAcceptanceConflict(RuntimeError):
    pass


class InvalidResearchAcceptanceTransition(ResearchAcceptanceConflict):
    pass


MAX_REJECTED_ATTEMPTS_PER_SCOPE = 8


class ResearchScopeTerminationReason(str, Enum):
    REJECTION_STALL = "rejection_stall"
    ATTEMPT_BUDGET_EXHAUSTED = "attempt_budget_exhausted"


@dataclass(frozen=True)
class ResearchScopeTermination:
    reason: ResearchScopeTerminationReason
    verdict_id: str
    rejected_attempts: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reason",
            ResearchScopeTerminationReason(self.reason),
        )
        if not isinstance(self.verdict_id, str) or not self.verdict_id.startswith(
            "verdict_"
        ):
            raise ValueError("verdict_id must identify a persisted acceptance verdict")
        if (
            isinstance(self.rejected_attempts, bool)
            or not isinstance(self.rejected_attempts, int)
            or self.rejected_attempts < 1
        ):
            raise ValueError("rejected_attempts must be a positive integer")


@dataclass(frozen=True)
class ResearchAcceptanceRecoveryCounts:
    pending: int
    running: int
    done: int
    accepted: int
    rejected: int
    failed: int
    skipped: int
    verdicts: int

    def __post_init__(self) -> None:
        for name in (
            "pending",
            "running",
            "done",
            "accepted",
            "rejected",
            "failed",
            "skipped",
            "verdicts",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


class ResearchAcceptanceLedger:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
        artifact_graph: ArtifactGraph,
    ) -> None:
        if event_ledger.database.path != database.path:
            raise ValueError("acceptance ledger and event ledger must share a database")
        if artifact_graph.database.path != database.path:
            raise ValueError("acceptance ledger and artifact graph must share a database")
        if artifact_graph.event_ledger.database.path != database.path:
            raise ValueError("artifact graph and event ledger must share a database")
        self.database = database
        self.event_ledger = event_ledger
        self.artifact_graph = artifact_graph

    def start_attempt(
        self,
        *,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
        input_artifacts: Sequence[AcceptanceArtifactRef | dict[str, Any]],
        direction_fingerprint: str,
        started_by_event_id: str,
        verifier_policy_digest: str = "",
    ) -> ResearchPhaseAttempt:
        phase = ResearchPhase(phase)
        refs = self._normalize_refs(input_artifacts)
        self._require_current_refs(run_id, refs)
        input_digest = self._packet_digest(refs)
        now = self._now()
        with self.database.transaction() as connection:
            existing_row = connection.execute(
                """
                SELECT * FROM research_phase_attempts
                WHERE run_id = ? AND started_by_event_id = ?
                """,
                (run_id, started_by_event_id),
            ).fetchone()
            if existing_row is not None:
                existing = self._attempt_from_row(existing_row)
                if (
                    existing.phase is not phase
                    or existing.scope_id != scope_id
                    or existing.input_artifacts != refs
                    or existing.input_digest != input_digest
                    or existing.direction_fingerprint != direction_fingerprint
                ):
                    raise ResearchAcceptanceConflict(
                        "started event already belongs to a different research attempt"
                    )
                return existing

            self._require_admissible_direction(
                connection,
                run_id=run_id,
                phase=phase,
                scope_id=scope_id,
                direction_fingerprint=direction_fingerprint,
                verifier_policy_digest=verifier_policy_digest,
            )

            row = connection.execute(
                """
                SELECT COALESCE(MAX(attempt_number), 0) AS attempt_number
                FROM research_phase_attempts
                WHERE run_id = ? AND phase = ? AND scope_id = ?
                """,
                (run_id, phase.value, scope_id),
            ).fetchone()
            attempt_number = int(row["attempt_number"]) + 1
            attempt_id = "attempt_" + self._sha256(
                {
                    "run_id": run_id,
                    "phase": phase.value,
                    "scope_id": scope_id,
                    "attempt_number": attempt_number,
                    "started_by_event_id": started_by_event_id,
                    "input_digest": input_digest,
                    "direction_fingerprint": direction_fingerprint,
                }
            )
            attempt = ResearchPhaseAttempt(
                attempt_id=attempt_id,
                run_id=run_id,
                phase=phase,
                scope_id=scope_id,
                attempt_number=attempt_number,
                state=AttemptState.RUNNING,
                input_artifacts=refs,
                input_digest=input_digest,
                output_artifacts=[],
                output_digest="",
                direction_fingerprint=direction_fingerprint,
                failure_message="",
                verdict_id="",
                started_by_event_id=started_by_event_id,
                completed_by_event_id="",
                created_at=now,
                updated_at=now,
            )
            self._insert_attempt(connection, attempt)
            self._append_event(
                connection,
                attempt.run_id,
                "research.attempt_started",
                {
                    "attempt_id": attempt.attempt_id,
                    "phase": attempt.phase.value,
                    "scope_id": attempt.scope_id,
                    "attempt_number": attempt.attempt_number,
                    "input_digest": attempt.input_digest,
                    "direction_fingerprint": attempt.direction_fingerprint,
                },
                causation_id=started_by_event_id,
                idempotency_key=f"research-attempt-start:{attempt.attempt_id}",
            )
            return attempt

    def _require_admissible_direction(
        self,
        connection: sqlite3.Connection,
        *,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
        direction_fingerprint: str,
        verifier_policy_digest: str = "",
    ) -> None:
        if verifier_policy_digest:
            latest = connection.execute(
                """
                SELECT verdicts.policy_digest, verdicts.disposition
                FROM research_acceptance_verdicts AS verdicts
                JOIN research_phase_attempts AS attempts
                  ON attempts.attempt_id = verdicts.attempt_id
                WHERE attempts.run_id = ? AND attempts.phase = ? AND attempts.scope_id = ?
                ORDER BY attempts.attempt_number DESC LIMIT 1
                """,
                (run_id, phase.value, scope_id),
            ).fetchone()
            if (
                latest is not None
                and latest["policy_digest"] != verifier_policy_digest
            ):
                return
        if (
            self._rejected_attempt_count(
                connection,
                run_id=run_id,
                phase=phase,
                scope_id=scope_id,
                policy_digest=verifier_policy_digest,
            )
            >= MAX_REJECTED_ATTEMPTS_PER_SCOPE
        ):
            raise ResearchAcceptanceConflict(
                "research scope exhausted its rejected-attempt budget; further "
                "attempts are blocked"
            )
        row = connection.execute(
            """
            SELECT attempts.direction_fingerprint AS prior_direction_fingerprint,
                   verdicts.payload_json AS verdict_payload
            FROM research_acceptance_verdicts AS verdicts
            JOIN research_phase_attempts AS attempts
              ON attempts.attempt_id = verdicts.attempt_id
            WHERE attempts.run_id = ?
              AND attempts.phase = ?
              AND attempts.scope_id = ?
            ORDER BY attempts.attempt_number DESC
            LIMIT 1
            """,
            (run_id, phase.value, scope_id),
        ).fetchone()
        if row is None:
            return
        verdict = AcceptanceVerdict.from_json_dict(
            json.loads(row["verdict_payload"])
        )
        if verdict.disposition is not AcceptanceDisposition.REJECTED:
            return
        if verdict.pivot_directive is PivotDirective.PARTIAL:
            raise ResearchAcceptanceConflict(
                "research scope reached partial termination; further attempts are blocked"
            )
        if (
            verdict.pivot_directive is PivotDirective.STRUCTURAL
            and row["prior_direction_fingerprint"] == direction_fingerprint
        ):
            raise ResearchAcceptanceConflict(
                "research scope requires a structural pivot before the same direction "
                "can run again"
            )

    def mark_done(
        self,
        attempt_id: str,
        *,
        output_artifacts: Sequence[AcceptanceArtifactRef | dict[str, Any]],
        completed_by_event_id: str,
    ) -> ResearchPhaseAttempt:
        refs = self._normalize_refs(output_artifacts)
        if not refs:
            raise ValueError("output_artifacts must not be empty")
        output_digest = self._packet_digest(refs)
        with self.database.transaction() as connection:
            current = self._require_attempt(connection, attempt_id)
            self._require_current_refs(current.run_id, refs)
            if current.state in {
                AttemptState.DONE,
                AttemptState.ACCEPTED,
                AttemptState.REJECTED,
            }:
                if (
                    current.output_artifacts == refs
                    and current.output_digest == output_digest
                    and current.completed_by_event_id == completed_by_event_id
                ):
                    return current
                raise ResearchAcceptanceConflict(
                    "completion replay differs from the recorded output packet"
                )
            if current.state is not AttemptState.RUNNING:
                raise InvalidResearchAcceptanceTransition(
                    f"cannot mark {current.state.value} attempt done"
                )
            completed = replace(
                current,
                state=AttemptState.DONE,
                output_artifacts=refs,
                output_digest=output_digest,
                completed_by_event_id=completed_by_event_id,
                updated_at=self._now(),
            )
            self._update_attempt(connection, completed)
            self._append_event(
                connection,
                completed.run_id,
                "research.attempt_done",
                {
                    "attempt_id": completed.attempt_id,
                    "phase": completed.phase.value,
                    "scope_id": completed.scope_id,
                    "attempt_number": completed.attempt_number,
                    "input_digest": completed.input_digest,
                    "output_digest": completed.output_digest,
                    "output_artifact_ids": [
                        item.artifact_id for item in completed.output_artifacts
                    ],
                },
                causation_id=completed_by_event_id,
                idempotency_key=f"research-attempt-done:{completed.attempt_id}",
            )
            return completed

    def mark_failed(
        self,
        attempt_id: str,
        *,
        failure_message: str,
        completed_by_event_id: str,
    ) -> ResearchPhaseAttempt:
        with self.database.transaction() as connection:
            current = self._require_attempt(connection, attempt_id)
            if current.state is AttemptState.FAILED:
                if (
                    current.failure_message == failure_message.strip()
                    and current.completed_by_event_id == completed_by_event_id
                ):
                    return current
                raise ResearchAcceptanceConflict(
                    "failure replay differs from the recorded failure"
                )
            if current.state is not AttemptState.RUNNING:
                raise InvalidResearchAcceptanceTransition(
                    f"cannot mark {current.state.value} attempt failed"
                )
            failed = replace(
                current,
                state=AttemptState.FAILED,
                failure_message=failure_message,
                completed_by_event_id=completed_by_event_id,
                updated_at=self._now(),
            )
            self._update_attempt(connection, failed)
            self._append_event(
                connection,
                failed.run_id,
                "research.attempt_failed",
                {
                    "attempt_id": failed.attempt_id,
                    "phase": failed.phase.value,
                    "scope_id": failed.scope_id,
                    "attempt_number": failed.attempt_number,
                    "message": failed.failure_message,
                },
                causation_id=completed_by_event_id,
                idempotency_key=f"research-attempt-failed:{failed.attempt_id}",
            )
            return failed

    def accept(
        self,
        attempt_id: str,
        *,
        source: AcceptanceSource,
        verifier_id: str,
        verifier_version: str,
        policy_digest: str,
        packet_digest: str,
        findings: Sequence[AcceptanceFinding | dict[str, Any]],
    ) -> AcceptanceVerdict:
        return self._record_verdict(
            attempt_id,
            disposition=AcceptanceDisposition.ACCEPTED,
            source=source,
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            policy_digest=policy_digest,
            packet_digest=packet_digest,
            findings=findings,
            required_changes=[],
            rejection_fingerprint="",
        )

    def reject(
        self,
        attempt_id: str,
        *,
        source: AcceptanceSource,
        verifier_id: str,
        verifier_version: str,
        policy_digest: str,
        packet_digest: str,
        findings: Sequence[AcceptanceFinding | dict[str, Any]],
        required_changes: Sequence[str],
        rejection_fingerprint: str,
    ) -> AcceptanceVerdict:
        return self._record_verdict(
            attempt_id,
            disposition=AcceptanceDisposition.REJECTED,
            source=source,
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            policy_digest=policy_digest,
            packet_digest=packet_digest,
            findings=findings,
            required_changes=required_changes,
            rejection_fingerprint=rejection_fingerprint,
        )

    def _record_verdict(
        self,
        attempt_id: str,
        *,
        disposition: AcceptanceDisposition,
        source: AcceptanceSource,
        verifier_id: str,
        verifier_version: str,
        policy_digest: str,
        packet_digest: str,
        findings: Sequence[AcceptanceFinding | dict[str, Any]],
        required_changes: Sequence[str],
        rejection_fingerprint: str,
    ) -> AcceptanceVerdict:
        source = AcceptanceSource(source)
        normalized_findings = [
            item
            if isinstance(item, AcceptanceFinding)
            else AcceptanceFinding.from_json_dict(item)
            for item in findings
        ]
        normalized_changes = [str(item).strip() for item in required_changes]
        with self.database.transaction() as connection:
            attempt = self._require_attempt(connection, attempt_id)
            existing_row = connection.execute(
                "SELECT * FROM research_acceptance_verdicts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if existing_row is not None:
                existing = self._verdict_from_row(existing_row)
                if self._verdict_matches_request(
                    existing,
                    disposition=disposition,
                    source=source,
                    verifier_id=verifier_id,
                    verifier_version=verifier_version,
                    policy_digest=policy_digest,
                    packet_digest=packet_digest,
                    findings=normalized_findings,
                    required_changes=normalized_changes,
                    rejection_fingerprint=rejection_fingerprint,
                ):
                    return existing
                raise ResearchAcceptanceConflict(
                    "research attempt already has a verdict with different content"
                )
            if attempt.state is not AttemptState.DONE:
                raise InvalidResearchAcceptanceTransition(
                    "only a done attempt can receive an acceptance verdict"
                )

            if disposition is AcceptanceDisposition.REJECTED:
                consecutive = self._consecutive_rejections(
                    connection,
                    attempt,
                    rejection_fingerprint,
                )
                pivot = (
                    PivotDirective.PARTIAL
                    if consecutive >= 4
                    else PivotDirective.STRUCTURAL
                    if consecutive >= 2
                    else PivotDirective.NONE
                )
            else:
                consecutive = 0
                pivot = PivotDirective.NONE
            seed = {
                "run_id": attempt.run_id,
                "attempt_id": attempt.attempt_id,
                "phase": attempt.phase.value,
                "scope_id": attempt.scope_id,
                "disposition": disposition.value,
                "source": source.value,
                "verifier_id": verifier_id,
                "verifier_version": verifier_version,
                "policy_digest": policy_digest,
                "packet_digest": packet_digest,
                "input_digest": attempt.input_digest,
                "output_digest": attempt.output_digest,
                "findings": [item.to_json_dict() for item in normalized_findings],
                "required_changes": normalized_changes,
                "rejection_fingerprint": rejection_fingerprint,
                "pivot_directive": pivot.value,
                "consecutive_rejections": consecutive,
            }
            verdict = AcceptanceVerdict(
                verdict_id="verdict_" + self._sha256(seed),
                run_id=attempt.run_id,
                attempt_id=attempt.attempt_id,
                phase=attempt.phase,
                scope_id=attempt.scope_id,
                disposition=disposition,
                source=source,
                verifier_id=verifier_id,
                verifier_version=verifier_version,
                policy_digest=policy_digest,
                packet_digest=packet_digest,
                input_digest=attempt.input_digest,
                output_digest=attempt.output_digest,
                findings=normalized_findings,
                required_changes=normalized_changes,
                rejection_fingerprint=rejection_fingerprint,
                pivot_directive=pivot,
                consecutive_rejections=consecutive,
                created_at=self._now(),
            )
            self._insert_verdict(connection, verdict)
            updated = replace(
                attempt,
                state=(
                    AttemptState.ACCEPTED
                    if disposition is AcceptanceDisposition.ACCEPTED
                    else AttemptState.REJECTED
                ),
                verdict_id=verdict.verdict_id,
                updated_at=verdict.created_at,
            )
            self._update_attempt(connection, updated)
            event_type = (
                "research.accepted"
                if disposition is AcceptanceDisposition.ACCEPTED
                else "research.rejected"
            )
            self._append_event(
                connection,
                verdict.run_id,
                event_type,
                {
                    "attempt_id": verdict.attempt_id,
                    "verdict_id": verdict.verdict_id,
                    "phase": verdict.phase.value,
                    "scope_id": verdict.scope_id,
                    "source": verdict.source.value,
                    "verifier_id": verdict.verifier_id,
                    "verifier_version": verdict.verifier_version,
                    "policy_digest": verdict.policy_digest,
                    "packet_digest": verdict.packet_digest,
                    "input_digest": verdict.input_digest,
                    "output_digest": verdict.output_digest,
                    "finding_codes": [item.code for item in verdict.findings],
                    "rejection_fingerprint": verdict.rejection_fingerprint,
                    "consecutive_rejections": verdict.consecutive_rejections,
                    "pivot_directive": verdict.pivot_directive.value,
                },
                causation_id=attempt.completed_by_event_id,
                idempotency_key=f"research-verdict:{verdict.verdict_id}",
            )
            return verdict

    def get_attempt(self, attempt_id: str) -> ResearchPhaseAttempt | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM research_phase_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
        return self._attempt_from_row(row) if row is not None else None

    def latest_attempt(
        self,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
    ) -> ResearchPhaseAttempt | None:
        phase = ResearchPhase(phase)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM research_phase_attempts
                WHERE run_id = ? AND phase = ? AND scope_id = ?
                ORDER BY attempt_number DESC
                LIMIT 1
                """,
                (run_id, phase.value, scope_id),
            ).fetchone()
        return self._attempt_from_row(row) if row is not None else None

    def get_verdict(self, verdict_id: str) -> AcceptanceVerdict | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM research_acceptance_verdicts WHERE verdict_id = ?",
                (verdict_id,),
            ).fetchone()
        return self._verdict_from_row(row) if row is not None else None

    def current_acceptance(
        self,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
    ) -> AcceptanceVerdict | None:
        attempt = self.latest_attempt(run_id, phase, scope_id)
        if attempt is None or attempt.state is not AttemptState.ACCEPTED:
            return None
        verdict = self.get_verdict(attempt.verdict_id)
        if (
            verdict is None
            or verdict.disposition is not AcceptanceDisposition.ACCEPTED
            or verdict.input_digest != attempt.input_digest
            or verdict.output_digest != attempt.output_digest
            or not self._refs_are_current(run_id, attempt.input_artifacts)
            or not self._refs_are_current(run_id, attempt.output_artifacts)
        ):
            return None
        return verdict

    def scope_termination(
        self,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
    ) -> ResearchScopeTermination | None:
        phase = ResearchPhase(phase)
        latest = self.latest_attempt(run_id, phase, scope_id)
        if latest is None or not latest.verdict_id:
            return None
        verdict = self.get_verdict(latest.verdict_id)
        if verdict is None or verdict.disposition is not AcceptanceDisposition.REJECTED:
            return None
        with self.database.connection() as connection:
            rejected_attempts = self._rejected_attempt_count(
                connection,
                run_id=run_id,
                phase=phase,
                scope_id=scope_id,
                policy_digest=verdict.policy_digest,
            )
        if verdict.pivot_directive is PivotDirective.PARTIAL:
            reason = ResearchScopeTerminationReason.REJECTION_STALL
        elif rejected_attempts >= MAX_REJECTED_ATTEMPTS_PER_SCOPE:
            reason = ResearchScopeTerminationReason.ATTEMPT_BUDGET_EXHAUSTED
        else:
            return None
        return ResearchScopeTermination(
            reason=reason,
            verdict_id=verdict.verdict_id,
            rejected_attempts=rejected_attempts,
        )

    def resume_candidates(self, run_id: str) -> tuple[ResearchPhaseAttempt, ...]:
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT attempts.*
                FROM research_phase_attempts AS attempts
                JOIN (
                    SELECT phase, scope_id, MAX(attempt_number) AS attempt_number
                    FROM research_phase_attempts
                    WHERE run_id = ?
                    GROUP BY phase, scope_id
                ) AS latest
                  ON latest.phase = attempts.phase
                 AND latest.scope_id = attempts.scope_id
                 AND latest.attempt_number = attempts.attempt_number
                WHERE attempts.run_id = ?
                ORDER BY attempts.phase, attempts.scope_id
                """,
                (run_id, run_id),
            ).fetchall()
        candidates = []
        for row in rows:
            attempt = self._attempt_from_row(row)
            if attempt.state is AttemptState.SKIPPED:
                continue
            if (
                attempt.state is AttemptState.ACCEPTED
                and self.current_acceptance(
                    run_id,
                    attempt.phase,
                    attempt.scope_id,
                )
                is not None
            ):
                continue
            candidates.append(attempt)
        return tuple(candidates)

    def recovery_counts(self, run_id: str) -> ResearchAcceptanceRecoveryCounts:
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT state, COUNT(*) AS count
                FROM research_phase_attempts
                WHERE run_id = ?
                GROUP BY state
                """,
                (run_id,),
            ).fetchall()
            verdicts = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM research_acceptance_verdicts
                    WHERE run_id = ?
                    """,
                    (run_id,),
                ).fetchone()["count"]
            )
        counts = {row["state"]: int(row["count"]) for row in rows}
        return ResearchAcceptanceRecoveryCounts(
            pending=counts.get(AttemptState.PENDING.value, 0),
            running=counts.get(AttemptState.RUNNING.value, 0),
            done=counts.get(AttemptState.DONE.value, 0),
            accepted=counts.get(AttemptState.ACCEPTED.value, 0),
            rejected=counts.get(AttemptState.REJECTED.value, 0),
            failed=counts.get(AttemptState.FAILED.value, 0),
            skipped=counts.get(AttemptState.SKIPPED.value, 0),
            verdicts=verdicts,
        )

    def _consecutive_rejections(
        self,
        connection: sqlite3.Connection,
        attempt: ResearchPhaseAttempt,
        fingerprint: str,
    ) -> int:
        rows = connection.execute(
            """
            SELECT verdicts.disposition, verdicts.rejection_fingerprint
            FROM research_phase_attempts AS attempts
            LEFT JOIN research_acceptance_verdicts AS verdicts
              ON verdicts.attempt_id = attempts.attempt_id
            WHERE attempts.run_id = ?
              AND attempts.phase = ?
              AND attempts.scope_id = ?
              AND attempts.attempt_number < ?
            ORDER BY attempts.attempt_number DESC
            """,
            (
                attempt.run_id,
                attempt.phase.value,
                attempt.scope_id,
                attempt.attempt_number,
            ),
        ).fetchall()
        consecutive = 1
        for row in rows:
            if (
                row["disposition"] != AcceptanceDisposition.REJECTED.value
                or row["rejection_fingerprint"] != fingerprint
            ):
                break
            consecutive += 1
        return consecutive

    @staticmethod
    def _rejected_attempt_count(
        connection: sqlite3.Connection,
        *,
        run_id: str,
        phase: ResearchPhase,
        scope_id: str,
        policy_digest: str = "",
    ) -> int:
        rows = connection.execute(
            """
            SELECT verdicts.payload_json
            FROM research_phase_attempts AS attempts
            JOIN research_acceptance_verdicts AS verdicts
              ON verdicts.attempt_id = attempts.attempt_id
            WHERE attempts.run_id = ?
              AND attempts.phase = ?
              AND attempts.scope_id = ?
              AND verdicts.disposition = ?
            """,
            (
                run_id,
                phase.value,
                scope_id,
                AcceptanceDisposition.REJECTED.value,
            ),
        ).fetchall()
        count = 0
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                count += 1
                continue
            if policy_digest and payload.get("policy_digest") != policy_digest:
                continue
            findings = payload.get("findings", [])
            infrastructure_failure = any(
                isinstance(finding, dict)
                and (
                    finding.get("code") == "goal_solution_infrastructure_failed"
                    or str(finding.get("message", "")).startswith(
                        "Docker sandbox unavailable;"
                    )
                )
                for finding in findings
            )
            if not infrastructure_failure:
                count += 1
        return count

    @staticmethod
    def _verdict_matches_request(
        verdict: AcceptanceVerdict,
        *,
        disposition: AcceptanceDisposition,
        source: AcceptanceSource,
        verifier_id: str,
        verifier_version: str,
        policy_digest: str,
        packet_digest: str,
        findings: list[AcceptanceFinding],
        required_changes: list[str],
        rejection_fingerprint: str,
    ) -> bool:
        return (
            verdict.disposition is disposition
            and verdict.source is source
            and verdict.verifier_id == verifier_id
            and verdict.verifier_version == verifier_version
            and verdict.policy_digest == policy_digest
            and verdict.packet_digest == packet_digest
            and verdict.findings == findings
            and verdict.required_changes == required_changes
            and verdict.rejection_fingerprint == rejection_fingerprint
        )

    def _require_current_refs(
        self,
        run_id: str,
        refs: Sequence[AcceptanceArtifactRef],
    ) -> None:
        if not self._refs_are_current(run_id, refs):
            raise ValueError("acceptance artifact references must be current")

    def _refs_are_current(
        self,
        run_id: str,
        refs: Sequence[AcceptanceArtifactRef],
    ) -> bool:
        for ref in refs:
            current = self.artifact_graph.current(run_id, ref.logical_path)
            if current is None:
                return False
            if (
                current.artifact_id != ref.artifact_id
                or current.version != ref.version
                or current.digest != ref.digest
            ):
                return False
        return True

    @staticmethod
    def _normalize_refs(
        values: Sequence[AcceptanceArtifactRef | dict[str, Any]],
    ) -> list[AcceptanceArtifactRef]:
        refs = [
            item
            if isinstance(item, AcceptanceArtifactRef)
            else AcceptanceArtifactRef.from_json_dict(item)
            for item in values
        ]
        refs.sort(key=lambda item: (item.logical_path.as_posix(), item.version))
        artifact_ids = [item.artifact_id for item in refs]
        if len(set(artifact_ids)) != len(artifact_ids):
            raise ValueError("acceptance artifact references must have unique IDs")
        return refs

    @staticmethod
    def _packet_digest(refs: Sequence[AcceptanceArtifactRef]) -> str:
        return hashlib.sha256(
            canonical_json([item.to_json_dict() for item in refs]).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _sha256(value: dict[str, Any]) -> str:
        return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()

    @staticmethod
    def _insert_attempt(
        connection: sqlite3.Connection,
        attempt: ResearchPhaseAttempt,
    ) -> None:
        connection.execute(
            """
            INSERT INTO research_phase_attempts(
                attempt_id, run_id, phase, scope_id, attempt_number, state,
                input_digest, output_digest, direction_fingerprint, verdict_id,
                started_by_event_id, payload_json, digest, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt.attempt_id,
                attempt.run_id,
                attempt.phase.value,
                attempt.scope_id,
                attempt.attempt_number,
                attempt.state.value,
                attempt.input_digest,
                attempt.output_digest,
                attempt.direction_fingerprint,
                attempt.verdict_id,
                attempt.started_by_event_id,
                canonical_json(attempt.to_json_dict()),
                attempt.digest,
                attempt.created_at,
                attempt.updated_at,
            ),
        )

    @staticmethod
    def _update_attempt(
        connection: sqlite3.Connection,
        attempt: ResearchPhaseAttempt,
    ) -> None:
        cursor = connection.execute(
            """
            UPDATE research_phase_attempts
            SET state = ?, output_digest = ?, direction_fingerprint = ?,
                verdict_id = ?, payload_json = ?, digest = ?, updated_at = ?
            WHERE attempt_id = ?
            """,
            (
                attempt.state.value,
                attempt.output_digest,
                attempt.direction_fingerprint,
                attempt.verdict_id,
                canonical_json(attempt.to_json_dict()),
                attempt.digest,
                attempt.updated_at,
                attempt.attempt_id,
            ),
        )
        if cursor.rowcount != 1:
            raise ResearchAcceptanceConflict("research attempt disappeared during update")

    @staticmethod
    def _insert_verdict(
        connection: sqlite3.Connection,
        verdict: AcceptanceVerdict,
    ) -> None:
        connection.execute(
            """
            INSERT INTO research_acceptance_verdicts(
                verdict_id, run_id, attempt_id, phase, scope_id, disposition,
                source, verifier_id, verifier_version, policy_digest,
                packet_digest, input_digest, output_digest,
                rejection_fingerprint, payload_json, digest, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                verdict.verdict_id,
                verdict.run_id,
                verdict.attempt_id,
                verdict.phase.value,
                verdict.scope_id,
                verdict.disposition.value,
                verdict.source.value,
                verdict.verifier_id,
                verdict.verifier_version,
                verdict.policy_digest,
                verdict.packet_digest,
                verdict.input_digest,
                verdict.output_digest,
                verdict.rejection_fingerprint,
                canonical_json(verdict.to_json_dict()),
                verdict.digest,
                verdict.created_at,
            ),
        )

    @staticmethod
    def _require_attempt(
        connection: sqlite3.Connection,
        attempt_id: str,
    ) -> ResearchPhaseAttempt:
        row = connection.execute(
            "SELECT * FROM research_phase_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise ValueError("research attempt does not exist")
        return ResearchAcceptanceLedger._attempt_from_row(row)

    @staticmethod
    def _attempt_from_row(row: sqlite3.Row) -> ResearchPhaseAttempt:
        return ResearchPhaseAttempt.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _verdict_from_row(row: sqlite3.Row) -> AcceptanceVerdict:
        return AcceptanceVerdict.from_json_dict(json.loads(row["payload_json"]))

    def _append_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        causation_id: str,
        idempotency_key: str,
    ) -> None:
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type=event_type,
                actor_id="research_acceptance_ledger",
                payload=payload,
                causation_id=causation_id,
                idempotency_key=idempotency_key,
            ),
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
