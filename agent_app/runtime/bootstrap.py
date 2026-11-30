from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.completion import CompletionSupervisor, ContinuationTracker
from agent_app.runtime.context import ContextManifestBuilder
from agent_app.runtime.contracts import (
    ArtifactVersion,
    BudgetSnapshot,
    GoalEnvelope,
    NewRunEvent,
    RunEvent,
    RuntimeStatus,
    SteeringCommand,
)
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.experiment_ledger import (
    ExperimentLedger,
    ExperimentRecoveryCounts,
)
from agent_app.runtime.goal_graph import GoalGraphStore
from agent_app.runtime.review_ledger import ReviewLedger, ReviewRecoveryCounts
from agent_app.runtime.research_acceptance import (
    ResearchAcceptanceLedger,
    ResearchAcceptanceRecoveryCounts,
)
from agent_app.runtime.steering import SteeringInbox
from agent_app.runtime.tool_execution import ToolExecutionStore


class RuntimeBootstrapConflict(RuntimeError):
    pass


class InvalidStatusTransition(RuntimeError):
    pass


@dataclass(frozen=True)
class RecoverySnapshot:
    run_id: str
    status: RuntimeStatus
    artifacts: tuple[ArtifactVersion, ...]
    budgets: tuple[BudgetSnapshot, ...]
    pending_steering: tuple[SteeringCommand, ...]
    experiment_counts: ExperimentRecoveryCounts
    review_counts: ReviewRecoveryCounts
    research_acceptance_counts: ResearchAcceptanceRecoveryCounts
    unresolved_condition_codes: tuple[str, ...]
    latest_sequence_id: int


@dataclass(frozen=True)
class RuntimeServices:
    run_id: str
    run_dir: Path
    runtime_dir: Path
    goal: GoalEnvelope
    database: RuntimeDatabase
    event_ledger: EventLedger
    artifact_graph: ArtifactGraph
    goal_graph_store: GoalGraphStore
    experiment_ledger: ExperimentLedger
    review_ledger: ReviewLedger
    research_acceptance_ledger: ResearchAcceptanceLedger
    budget_ledger: BudgetLedger
    steering_inbox: SteeringInbox
    context_manifest_builder: ContextManifestBuilder
    tool_execution_store: ToolExecutionStore
    completion_supervisor: CompletionSupervisor
    continuation_tracker: ContinuationTracker
    shared_artifact_tool_lock: Any
    shared_async_artifact_tool_lock: Any

    def transition_status(
        self,
        status: RuntimeStatus,
        actor_id: str,
        causation_id: str = "",
    ) -> RunEvent:
        status = RuntimeStatus(status)
        if causation_id:
            idempotency_key = f"status-transition:{causation_id}"
            with self.database.connection() as connection:
                row = connection.execute(
                    """
                    SELECT * FROM events
                    WHERE run_id = ? AND idempotency_key = ?
                    """,
                    (self.run_id, idempotency_key),
                ).fetchone()
            if row is not None:
                existing = self.event_ledger._from_row(row)
                if existing.payload.get("status") != status.value:
                    raise InvalidStatusTransition(
                        f"causation {causation_id} already selected {existing.payload.get('status')}"
                    )
                return existing
        else:
            idempotency_key = ""

        current = self.event_ledger.project_status(self.run_id)
        if current in {
            RuntimeStatus.COMPLETED,
            RuntimeStatus.CANCELLED,
            RuntimeStatus.FAILED,
        } and status != current:
            raise InvalidStatusTransition(
                f"cannot transition terminal status {current.value} to {status.value}"
            )
        return self.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.run_id,
                event_type="run.status_changed",
                actor_id=actor_id,
                payload={
                    "status": status.value,
                    "previous_status": current.value,
                },
                causation_id=causation_id,
                idempotency_key=idempotency_key,
            )
        )

    def resume_failed(
        self,
        actor_id: str,
        *,
        reason: str,
        causation_id: str = "",
    ) -> RunEvent:
        normalized_reason = reason.strip() if isinstance(reason, str) else ""
        if not normalized_reason:
            raise InvalidStatusTransition("failed runtime resume requires a reason")
        idempotency_key = f"status-resume:{causation_id}" if causation_id else ""
        if idempotency_key:
            with self.database.connection() as connection:
                row = connection.execute(
                    """
                    SELECT * FROM events
                    WHERE run_id = ? AND idempotency_key = ?
                    """,
                    (self.run_id, idempotency_key),
                ).fetchone()
            if row is not None:
                existing = self.event_ledger._from_row(row)
                if existing.payload.get("resume_reason") != normalized_reason:
                    raise InvalidStatusTransition(
                        f"causation {causation_id} already resumed for another reason"
                    )
                return existing

        current = self.event_ledger.project_status(self.run_id)
        if current is not RuntimeStatus.FAILED:
            raise InvalidStatusTransition(
                f"only failed runtime can resume, current status is {current.value}"
            )
        return self.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.run_id,
                event_type="run.status_changed",
                actor_id=actor_id,
                payload={
                    "status": RuntimeStatus.RUNNING.value,
                    "previous_status": current.value,
                    "resume_reason": normalized_reason,
                },
                causation_id=causation_id,
                idempotency_key=idempotency_key,
            )
        )

    def recovery_snapshot(self) -> RecoverySnapshot:
        with self.database.connection() as connection:
            completion_row = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'completion.evaluated'
                ORDER BY sequence_id DESC
                LIMIT 1
                """,
                (self.run_id,),
            ).fetchone()
        unresolved: tuple[str, ...] = ()
        if completion_row is not None:
            payload = json.loads(completion_row["payload_json"])
            unresolved = tuple(
                str(condition["code"])
                for condition in payload.get("conditions", [])
                if isinstance(condition, dict)
                and condition.get("blocking") is True
                and condition.get("passed") is not True
                and condition.get("code")
            )
        return RecoverySnapshot(
            run_id=self.run_id,
            status=self.event_ledger.project_status(self.run_id),
            artifacts=tuple(
                self.artifact_graph.list_current(
                    self.run_id,
                    include_stale=True,
                )
            ),
            budgets=tuple(self.budget_ledger.snapshots(self.run_id)),
            pending_steering=tuple(self.steering_inbox.pending(self.run_id)),
            experiment_counts=self.experiment_ledger.recovery_counts(self.run_id),
            review_counts=self.review_ledger.recovery_counts(self.run_id),
            research_acceptance_counts=(
                self.research_acceptance_ledger.recovery_counts(self.run_id)
            ),
            unresolved_condition_codes=unresolved,
            latest_sequence_id=self.event_ledger.latest_sequence(self.run_id),
        )


def bootstrap_runtime(
    run_id: str,
    run_dir: Path | str,
    goal: GoalEnvelope,
) -> RuntimeServices:
    if goal.run_id != run_id:
        raise RuntimeBootstrapConflict("goal run_id does not match the runtime run_id")
    resolved_run_dir = Path(run_dir).resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = resolved_run_dir / ".runtime"
    if runtime_dir.is_symlink():
        raise RuntimeBootstrapConflict("runtime directory must not be a symlink")
    if runtime_dir.exists() and not runtime_dir.is_dir():
        raise RuntimeBootstrapConflict("runtime path must be a directory")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    try:
        runtime_dir.resolve().relative_to(resolved_run_dir)
    except ValueError as exc:
        raise RuntimeBootstrapConflict(
            "runtime directory must stay beneath the run directory"
        ) from exc

    database = RuntimeDatabase(runtime_dir / "runtime.sqlite3")
    database.initialize()
    event_ledger = EventLedger(database)
    artifact_graph = ArtifactGraph(database, event_ledger, resolved_run_dir)
    goal_graph_store = GoalGraphStore(database, event_ledger)
    experiment_ledger = ExperimentLedger(database, event_ledger, goal_graph_store)
    review_ledger = ReviewLedger(database, event_ledger)
    research_acceptance_ledger = ResearchAcceptanceLedger(
        database,
        event_ledger,
        artifact_graph,
    )
    budget_ledger = BudgetLedger(database)
    steering_inbox = SteeringInbox(database)
    context_manifest_builder = ContextManifestBuilder(
        database,
        event_ledger,
        artifact_graph,
        budget_ledger,
        steering_inbox,
    )
    completion_supervisor = CompletionSupervisor(event_ledger)
    continuation_tracker = ContinuationTracker(event_ledger)
    tool_execution_store = ToolExecutionStore(
        database,
        event_ledger,
        artifact_graph,
        budget_ledger,
        resolved_run_dir,
    )
    services = RuntimeServices(
        run_id=run_id,
        run_dir=resolved_run_dir,
        runtime_dir=runtime_dir,
        goal=goal,
        database=database,
        event_ledger=event_ledger,
        artifact_graph=artifact_graph,
        goal_graph_store=goal_graph_store,
        experiment_ledger=experiment_ledger,
        review_ledger=review_ledger,
        research_acceptance_ledger=research_acceptance_ledger,
        budget_ledger=budget_ledger,
        steering_inbox=steering_inbox,
        context_manifest_builder=context_manifest_builder,
        tool_execution_store=tool_execution_store,
        completion_supervisor=completion_supervisor,
        continuation_tracker=continuation_tracker,
        shared_artifact_tool_lock=RLock(),
        shared_async_artifact_tool_lock=asyncio.Lock(),
    )
    _initialize_run(services)
    return services


def _initialize_run(services: RuntimeServices) -> None:
    goal_payload = {
        "run_id": services.goal.run_id,
        "objective": services.goal.objective,
        "constraints": list(services.goal.constraints),
        "acceptance_criteria": list(services.goal.acceptance_criteria),
        "mode": services.goal.mode,
        "revision": services.goal.revision,
    }
    goal_digest = hashlib.sha256(
        canonical_json(goal_payload).encode("utf-8")
    ).hexdigest()
    with services.database.transaction() as connection:
        created_row = connection.execute(
            """
            SELECT * FROM events
            WHERE run_id = ? AND event_type = 'run.created'
            ORDER BY sequence_id
            LIMIT 1
            """,
            (services.run_id,),
        ).fetchone()
        if created_row is not None:
            payload = json.loads(created_row["payload_json"])
            if payload.get("goal_digest") != goal_digest:
                raise RuntimeBootstrapConflict(
                    "runtime already exists with a conflicting initial goal"
                )
            return

        created_event_id = f"run:{services.run_id}:created"
        services.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=created_event_id,
                run_id=services.run_id,
                event_type="run.created",
                actor_id="runtime_bootstrap",
                payload={"goal": goal_payload, "goal_digest": goal_digest},
                idempotency_key=f"bootstrap:{services.run_id}:created",
            ),
        )
        services.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"run:{services.run_id}:status:pending",
                run_id=services.run_id,
                event_type="run.status_changed",
                actor_id="runtime_bootstrap",
                payload={
                    "status": RuntimeStatus.PENDING.value,
                    "previous_status": RuntimeStatus.PENDING.value,
                },
                causation_id=created_event_id,
                idempotency_key=f"bootstrap:{services.run_id}:status",
            ),
        )
