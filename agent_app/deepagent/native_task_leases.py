from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Iterator
from uuid import uuid4

from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import NewRunEvent


class TaskLeaseState(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    REVOKED = "revoked"


@dataclass(frozen=True)
class TaskLease:
    task_id: str
    subagent_type: str
    state: TaskLeaseState
    started_event_id: str
    terminal_event_id: str = ""
    reason_code: str = ""


class TaskLeaseRevokedError(RuntimeError):
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(f"task lease is not active: {task_id}")


_CURRENT_TASK_ID: ContextVar[str] = ContextVar(
    "native_current_task_id",
    default="",
)


@contextmanager
def bound_task_context(task_id: str) -> Iterator[None]:
    token = _CURRENT_TASK_ID.set(task_id)
    try:
        yield
    finally:
        _CURRENT_TASK_ID.reset(token)


def current_task_id() -> str:
    return _CURRENT_TASK_ID.get()


class TaskLeaseService:
    def __init__(self, services: RuntimeServices) -> None:
        self.services = services

    def project(self, task_id: str) -> TaskLease | None:
        started = None
        terminal = None
        revoked = None
        sequence_id = 0
        while True:
            page = self.services.event_ledger.list_after(
                self.services.run_id,
                sequence_id,
                limit=1000,
            )
            if not page:
                break
            for event in page:
                if event.payload.get("task_id") != task_id:
                    continue
                if event.event_type == "subagent.started" and started is None:
                    started = event
                elif event.event_type == "subagent.lease_revoked":
                    revoked = event
                elif event.event_type in {"subagent.completed", "subagent.failed"}:
                    terminal = event
            sequence_id = page[-1].sequence_id
            if len(page) < 1000:
                break
        if started is None:
            return None
        if revoked is not None:
            return TaskLease(
                task_id=task_id,
                subagent_type=str(started.payload.get("subagent_type", "")),
                state=TaskLeaseState.REVOKED,
                started_event_id=started.event_id,
                terminal_event_id=revoked.event_id,
                reason_code=str(revoked.payload.get("reason_code", "")),
            )
        if terminal is not None:
            state = (
                TaskLeaseState.COMPLETED
                if terminal.event_type == "subagent.completed"
                else TaskLeaseState.FAILED
            )
            return TaskLease(
                task_id=task_id,
                subagent_type=str(started.payload.get("subagent_type", "")),
                state=state,
                started_event_id=started.event_id,
                terminal_event_id=terminal.event_id,
            )
        return TaskLease(
            task_id=task_id,
            subagent_type=str(started.payload.get("subagent_type", "")),
            state=TaskLeaseState.ACTIVE,
            started_event_id=started.event_id,
        )

    def require_active(
        self,
        task_id: str,
        expected_subagent_type: str | None = None,
    ) -> TaskLease:
        lease = self.project(task_id)
        if lease is None or lease.state is not TaskLeaseState.ACTIVE:
            raise TaskLeaseRevokedError(task_id)
        if (
            expected_subagent_type is not None
            and lease.subagent_type != expected_subagent_type
        ):
            raise ValueError("task lease subagent type does not match")
        return lease

    def active(self) -> tuple[TaskLease, ...]:
        task_ids: list[str] = []
        seen: set[str] = set()
        sequence_id = 0
        while True:
            page = self.services.event_ledger.list_after(
                self.services.run_id,
                sequence_id,
                limit=1000,
            )
            if not page:
                break
            for event in page:
                task_id = event.payload.get("task_id")
                if (
                    event.event_type == "subagent.started"
                    and isinstance(task_id, str)
                    and task_id not in seen
                ):
                    seen.add(task_id)
                    task_ids.append(task_id)
            sequence_id = page[-1].sequence_id
            if len(page) < 1000:
                break
        return tuple(
            lease
            for task_id in task_ids
            if (lease := self.project(task_id)) is not None
            and lease.state is TaskLeaseState.ACTIVE
        )

    def revoke(
        self,
        task_id: str,
        *,
        reason_code: str,
        causation_id: str,
    ) -> TaskLease:
        lease = self.project(task_id)
        if lease is None:
            raise ValueError(f"task lease does not exist: {task_id}")
        if lease.state is TaskLeaseState.REVOKED:
            return lease
        if lease.state is not TaskLeaseState.ACTIVE:
            raise TaskLeaseRevokedError(task_id)
        self.services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self.services.run_id,
                event_type="subagent.lease_revoked",
                actor_id="task_lease_service",
                payload={
                    "task_id": task_id,
                    "subagent_type": lease.subagent_type,
                    "reason_code": reason_code,
                    "started_event_id": lease.started_event_id,
                },
                causation_id=causation_id,
                idempotency_key=(
                    f"task-lease-revoked:{task_id}:{lease.started_event_id}"
                ),
            )
        )
        projected = self.project(task_id)
        assert projected is not None
        return projected

    def revoke_abandoned(self, *, causation_id: str) -> tuple[TaskLease, ...]:
        task_ids: list[str] = []
        seen: set[str] = set()
        sequence_id = 0
        while True:
            page = self.services.event_ledger.list_after(
                self.services.run_id,
                sequence_id,
                limit=1000,
            )
            if not page:
                break
            for event in page:
                task_id = event.payload.get("task_id")
                if (
                    event.event_type == "subagent.started"
                    and isinstance(task_id, str)
                    and task_id not in seen
                ):
                    seen.add(task_id)
                    task_ids.append(task_id)
            sequence_id = page[-1].sequence_id
            if len(page) < 1000:
                break
        revoked = []
        for task_id in task_ids:
            lease = self.project(task_id)
            if lease is not None and lease.state is TaskLeaseState.ACTIVE:
                revoked.append(
                    self.revoke(
                        task_id,
                        reason_code="runtime_resume_abandoned_task",
                        causation_id=causation_id,
                    )
                )
        return tuple(revoked)
