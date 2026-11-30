from __future__ import annotations

import hashlib
import json
from typing import Iterable, Protocol
from uuid import uuid4

from agent_app.runtime.contracts import (
    CompletionCondition,
    CompletionVerdict,
    NewRunEvent,
    RuntimeStatus,
)
from agent_app.runtime.database import canonical_json
from agent_app.runtime.event_ledger import EventLedger


class CompletionCheck(Protocol):
    def evaluate(self, run_id: str) -> CompletionCondition: ...


class CompletionSupervisor:
    def __init__(self, event_ledger: EventLedger) -> None:
        self.event_ledger = event_ledger

    def evaluate(
        self,
        run_id: str,
        checks: Iterable[CompletionCheck],
    ) -> CompletionVerdict:
        conditions = [check.evaluate(run_id) for check in checks]
        if not conditions:
            conditions = [
                CompletionCondition(
                    code="completion_checks_present",
                    passed=False,
                    blocking=True,
                    message="completion requires at least one deterministic check",
                )
            ]
        blocking_failures = [
            condition
            for condition in conditions
            if condition.blocking and not condition.passed
        ]
        passed = not blocking_failures
        failure_signature = (
            "" if passed else self._failure_signature(blocking_failures)
        )
        verdict = CompletionVerdict(
            passed=passed,
            conditions=conditions,
            failure_signature=failure_signature,
        )
        self.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="completion.evaluated",
                actor_id="completion_supervisor",
                payload={
                    "passed": verdict.passed,
                    "failure_signature": verdict.failure_signature,
                    "conditions": [
                        {
                            "code": condition.code,
                            "passed": condition.passed,
                            "blocking": condition.blocking,
                            "message": condition.message,
                            "artifact_ids": list(condition.artifact_ids),
                            "resolution": condition.resolution,
                        }
                        for condition in verdict.conditions
                    ],
                },
            )
        )
        return verdict

    @staticmethod
    def _failure_signature(
        blocking_failures: list[CompletionCondition],
    ) -> str:
        payload = sorted(
            (
                {
                    "code": condition.code,
                    "message": condition.message,
                    "artifact_ids": sorted(condition.artifact_ids),
                    "resolution": condition.resolution,
                }
                for condition in blocking_failures
            ),
            key=canonical_json,
        )
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class ContinuationTracker:
    def __init__(self, event_ledger: EventLedger) -> None:
        self.event_ledger = event_ledger

    def record(
        self,
        run_id: str,
        verdict: CompletionVerdict,
        progress_digest: str,
    ) -> RuntimeStatus | None:
        self._validate_digest(progress_digest)
        with self.event_ledger.database.transaction() as connection:
            previous = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'completion.progress_recorded'
                ORDER BY sequence_id DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
            repeat_count = 0
            if not verdict.passed:
                repeat_count = 1
                if previous is not None:
                    payload = json.loads(previous["payload_json"])
                    if (
                        payload.get("failure_signature")
                        == verdict.failure_signature
                        and payload.get("progress_digest") == progress_digest
                    ):
                        repeat_count = int(payload.get("repeat_count", 0)) + 1
            status = self._status_for(verdict) if repeat_count >= 3 else None
            self.event_ledger._append_in_transaction(
                connection,
                NewRunEvent(
                    event_id=f"event_{uuid4().hex}",
                    run_id=run_id,
                    event_type="completion.progress_recorded",
                    actor_id="continuation_tracker",
                    payload={
                        "passed": verdict.passed,
                        "failure_signature": verdict.failure_signature,
                        "progress_digest": progress_digest,
                        "repeat_count": repeat_count,
                        "recommended_status": status.value if status else "",
                    },
                ),
            )
        return status

    @staticmethod
    def _status_for(verdict: CompletionVerdict) -> RuntimeStatus:
        resolutions = {
            condition.resolution
            for condition in verdict.conditions
            if condition.blocking and not condition.passed
        }
        if "user" in resolutions:
            return RuntimeStatus.WAITING_USER
        if "agent" in resolutions:
            return RuntimeStatus.REVISION_REQUIRED
        return RuntimeStatus.PARTIAL

    @staticmethod
    def _validate_digest(value: str) -> None:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("progress_digest must be a lowercase SHA-256 digest")
