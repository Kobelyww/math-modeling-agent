from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_STEERING_STATUSES = {"pending", "consumed", "rejected"}
_COMPLETION_RESOLUTIONS = {"agent", "user", "external", "budget"}


def _require_nonblank(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank")


def _require_digest(name: str, value: str) -> None:
    if not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


class ArtifactState(str, Enum):
    PREPARED = "prepared"
    VALID = "valid"
    STALE = "stale"


class RuntimeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_USER = "waiting_user"
    WAITING_EXTERNAL = "waiting_external"
    REVISION_REQUIRED = "revision_required"
    PARTIAL = "partial"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class SteeringKind(str, Enum):
    PAUSE = "pause"
    RESUME = "resume"
    CANCEL = "cancel"
    CORRECT = "correct"
    ANSWER = "answer"


@dataclass(frozen=True)
class GoalEnvelope:
    run_id: str
    objective: str
    constraints: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    mode: str = "autopilot"
    revision: int = 1

    def __post_init__(self) -> None:
        _require_nonblank("run_id", self.run_id)
        _require_nonblank("objective", self.objective)
        if self.mode not in {"autopilot", "manual"}:
            raise ValueError("mode must be autopilot or manual")
        if self.revision < 1:
            raise ValueError("revision must be positive")


@dataclass(frozen=True)
class NewRunEvent:
    event_id: str
    run_id: str
    event_type: str
    actor_id: str
    payload: dict[str, Any]
    correlation_id: str = ""
    causation_id: str = ""
    idempotency_key: str = ""

    def __post_init__(self) -> None:
        _require_nonblank("event_id", self.event_id)
        _require_nonblank("run_id", self.run_id)
        _require_nonblank("event_type", self.event_type)
        _require_nonblank("actor_id", self.actor_id)
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be an object")


@dataclass(frozen=True)
class RunEvent:
    sequence_id: int
    event_id: str
    run_id: str
    event_type: str
    actor_id: str
    payload: dict[str, Any]
    correlation_id: str = ""
    causation_id: str = ""
    idempotency_key: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.sequence_id < 1:
            raise ValueError("sequence_id must be positive")
        _require_nonblank("event_id", self.event_id)
        _require_nonblank("run_id", self.run_id)
        _require_nonblank("event_type", self.event_type)
        _require_nonblank("actor_id", self.actor_id)
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be an object")


@dataclass(frozen=True)
class ArtifactVersion:
    artifact_id: str
    run_id: str
    logical_path: Path
    kind: str
    version: int
    digest: str
    state: ArtifactState
    produced_by_event_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonblank("artifact_id", self.artifact_id)
        _require_nonblank("run_id", self.run_id)
        _require_nonblank("kind", self.kind)
        _require_nonblank("produced_by_event_id", self.produced_by_event_id)
        if self.logical_path.is_absolute() or ".." in self.logical_path.parts:
            raise ValueError("logical_path must be relative and stay within the run")
        if self.version < 1:
            raise ValueError("version must be positive")
        _require_digest("digest", self.digest)
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")


@dataclass(frozen=True)
class BudgetSnapshot:
    account: str
    limit: int
    reserved: int
    consumed: int
    unit: str

    def __post_init__(self) -> None:
        _require_nonblank("account", self.account)
        _require_nonblank("unit", self.unit)
        if min(self.limit, self.reserved, self.consumed) < 0:
            raise ValueError("budget values must be nonnegative")
        if self.reserved + self.consumed > self.limit:
            raise ValueError("reserved and consumed budget cannot exceed the limit")


@dataclass(frozen=True)
class SteeringCommand:
    command_id: str
    run_id: str
    kind: SteeringKind
    payload: dict[str, Any]
    status: str = "pending"
    created_at: str = ""

    def __post_init__(self) -> None:
        _require_nonblank("command_id", self.command_id)
        _require_nonblank("run_id", self.run_id)
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be an object")
        if self.status not in _STEERING_STATUSES:
            raise ValueError("status must be pending, consumed, or rejected")


@dataclass(frozen=True)
class ContextManifest:
    run_id: str
    goal_digest: str
    artifact_digests: dict[str, str]
    unresolved_condition_codes: list[str]
    failed_approaches: list[str]
    budgets: list[BudgetSnapshot]
    pending_steering_ids: list[str]
    active_task_ids: list[str]
    created_at: str = ""

    def __post_init__(self) -> None:
        _require_nonblank("run_id", self.run_id)
        _require_digest("goal_digest", self.goal_digest)
        for artifact_id, digest in self.artifact_digests.items():
            _require_nonblank("artifact_id", artifact_id)
            _require_digest("artifact digest", digest)


@dataclass(frozen=True)
class CompletionCondition:
    code: str
    passed: bool
    blocking: bool
    message: str
    artifact_ids: tuple[str, ...] = ()
    resolution: str = "agent"

    def __post_init__(self) -> None:
        _require_nonblank("code", self.code)
        if self.resolution not in _COMPLETION_RESOLUTIONS:
            raise ValueError("resolution must be agent, user, external, or budget")
        object.__setattr__(self, "artifact_ids", tuple(self.artifact_ids))


@dataclass(frozen=True)
class CompletionVerdict:
    passed: bool
    conditions: list[CompletionCondition]
    failure_signature: str

    def __post_init__(self) -> None:
        conditions = [
            item if isinstance(item, CompletionCondition) else CompletionCondition(**item)
            for item in self.conditions
        ]
        object.__setattr__(self, "conditions", conditions)
        if self.failure_signature:
            _require_digest("failure_signature", self.failure_signature)
        elif not self.passed:
            raise ValueError("failed verdict requires a failure_signature")


@dataclass(frozen=True)
class ContinuationDirective:
    unsatisfied_codes: tuple[str, ...]
    messages: tuple[str, ...]
    stale_artifact_ids: tuple[str, ...]
    available_capabilities: tuple[str, ...]
    remaining_budgets: list[BudgetSnapshot]

    @classmethod
    def from_verdict(
        cls,
        verdict: CompletionVerdict,
        remaining_budget: list[BudgetSnapshot],
        *,
        available_capabilities: tuple[str, ...] = (),
    ) -> ContinuationDirective:
        unsatisfied = [
            condition
            for condition in verdict.conditions
            if condition.blocking and not condition.passed
        ]
        stale_artifact_ids: list[str] = []
        for condition in unsatisfied:
            if (
                condition.code == "stale_artifacts"
                or condition.code.startswith("stale_")
                or condition.code.endswith("_stale")
            ):
                for artifact_id in condition.artifact_ids:
                    if artifact_id not in stale_artifact_ids:
                        stale_artifact_ids.append(artifact_id)
        return cls(
            unsatisfied_codes=tuple(condition.code for condition in unsatisfied),
            messages=tuple(condition.message for condition in unsatisfied),
            stale_artifact_ids=tuple(stale_artifact_ids),
            available_capabilities=tuple(available_capabilities),
            remaining_budgets=list(remaining_budget),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "unsatisfied_codes", tuple(self.unsatisfied_codes))
        object.__setattr__(self, "messages", tuple(self.messages))
        object.__setattr__(self, "stale_artifact_ids", tuple(self.stale_artifact_ids))
        object.__setattr__(self, "available_capabilities", tuple(self.available_capabilities))
        budgets = [
            item if isinstance(item, BudgetSnapshot) else BudgetSnapshot(**item)
            for item in self.remaining_budgets
        ]
        object.__setattr__(self, "remaining_budgets", budgets)
