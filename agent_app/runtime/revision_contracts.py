from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_WORKSPACE_SCOPE = re.compile(r"^/workspace(?:/[A-Za-z0-9_.:-]+)+/?$")
_CRITERION_STATUSES = frozenset(
    {"pass", "fail", "limited", "unverifiable", "not_applicable"}
)
_INVALIDATION_KINDS = frozenset(
    {
        "model",
        "experiment",
        "result",
        "claim",
        "section",
        "reference",
        "asset",
        "review",
        "verification",
        "package",
    }
)
_ROUND_DISPOSITIONS = frozenset({"pending", "in_progress", "completed", "partial"})


class RevisionContractError(ValueError):
    pass


class RevisionRoute(str, Enum):
    MODEL = "model"
    EXPERIMENT = "experiment"
    PAPER_VALUE = "paper_value"
    SECTION = "section"
    CLAIM = "claim"
    PRESENTATION = "presentation"


class RevisionTaskState(str, Enum):
    PENDING = "pending"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    FAILED = "failed"
    SUPERSEDED = "superseded"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _contract_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value.to_json_dict()).encode("utf-8")).hexdigest()


def _payload(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RevisionContractError(f"{label} must be an object")
    expected = {item.name for item in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise RevisionContractError(f"{label} is missing fields: {', '.join(missing)}")
    if unknown:
        raise RevisionContractError(
            f"{label} contains unknown fields: {', '.join(unknown)}"
        )
    return dict(value)


def _safe_id(name: str, value: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise RevisionContractError(f"{name} must be a safe nonblank identifier")
    return value


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RevisionContractError(f"{name} must be nonblank")
    return value.strip()


def _digest(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise RevisionContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RevisionContractError(f"{name} must be a positive integer")
    return value


def _enum(enum_type: type[Enum], name: str, value: Any):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise RevisionContractError(f"invalid {name}") from exc


def _unique_strings(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    if not isinstance(values, list):
        raise RevisionContractError(f"{name} must be a list")
    normalized = [_nonblank(name, value) for value in values]
    if nonempty and not normalized:
        raise RevisionContractError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise RevisionContractError(f"{name} must contain unique values")
    return normalized


def _workspace_scopes(name: str, values: list[str], *, nonempty: bool) -> list[str]:
    normalized = _unique_strings(name, values, nonempty=nonempty)
    for value in normalized:
        if (
            _WORKSPACE_SCOPE.fullmatch(value) is None
            or ".." in value.split("/")
            or "//" in value
            or "\\" in value
        ):
            raise RevisionContractError(
                f"{name} entries must be canonical /workspace/... workspace scopes"
            )
    return normalized


def _version_map(
    name: str,
    value: dict[str, int],
    *,
    exact_ids: list[str] | None = None,
) -> dict[str, int]:
    if not isinstance(value, dict):
        raise RevisionContractError(f"{name} must be an object")
    if exact_ids is not None and set(value) != set(exact_ids):
        raise RevisionContractError(f"{name} must exactly cover target_artifact_ids")
    normalized: dict[str, int] = {}
    for artifact_id, version in value.items():
        normalized[_safe_id(f"{name} artifact ID", artifact_id)] = _positive_integer(
            f"{name} version", version
        )
    return normalized


def _digest_map(
    name: str,
    value: dict[str, str],
    *,
    exact_ids: list[str],
) -> dict[str, str]:
    if not isinstance(value, dict):
        raise RevisionContractError(f"{name} must be an object")
    if set(value) != set(exact_ids):
        raise RevisionContractError(f"{name} must exactly cover target_artifact_ids")
    return {
        _safe_id(f"{name} artifact ID", artifact_id): _digest(
            f"{name} digest", digest
        )
        for artifact_id, digest in value.items()
    }


def _status_map(name: str, value: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict):
        raise RevisionContractError(f"{name} must be an object")
    normalized: dict[str, str] = {}
    for criterion_id, status in value.items():
        criterion_id = _safe_id(f"{name} criterion ID", criterion_id)
        if status not in _CRITERION_STATUSES:
            raise RevisionContractError(f"{name} contains an invalid criterion status")
        normalized[criterion_id] = status
    return normalized


@dataclass(frozen=True)
class RevisionTask:
    task_id: str
    run_id: str
    round_id: str
    goal_id: str
    finding_ids: list[str]
    route: RevisionRoute
    specialist_role: str
    target_artifact_ids: list[str]
    target_versions: dict[str, int]
    read_scopes: list[str]
    write_scopes: list[str]
    prerequisite_task_ids: list[str]
    acceptance_conditions: list[str]
    invalidation_kinds: list[str]
    blocking: bool
    budget_account: str
    budget_amount: int
    state: RevisionTaskState
    idempotency_key: str
    prerequisite_artifact_ids: list[str] = field(default_factory=list)
    target_digests: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _safe_id("task_id", self.task_id))
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        object.__setattr__(self, "round_id", _safe_id("round_id", self.round_id))
        object.__setattr__(self, "goal_id", _safe_id("goal_id", self.goal_id))
        object.__setattr__(
            self,
            "finding_ids",
            _unique_strings("finding_ids", self.finding_ids, nonempty=True),
        )
        object.__setattr__(
            self,
            "route",
            _enum(RevisionRoute, "revision route", self.route),
        )
        object.__setattr__(
            self,
            "specialist_role",
            _safe_id("specialist_role", self.specialist_role),
        )
        target_ids = _unique_strings(
            "target_artifact_ids", self.target_artifact_ids, nonempty=True
        )
        for target_id in target_ids:
            _safe_id("target_artifact_ids", target_id)
        object.__setattr__(self, "target_artifact_ids", target_ids)
        object.__setattr__(
            self,
            "target_versions",
            _version_map("target_versions", self.target_versions, exact_ids=target_ids),
        )
        object.__setattr__(
            self,
            "target_digests",
            _digest_map("target_digests", self.target_digests, exact_ids=target_ids),
        )
        object.__setattr__(
            self,
            "read_scopes",
            _workspace_scopes("read_scopes", self.read_scopes, nonempty=True),
        )
        object.__setattr__(
            self,
            "write_scopes",
            _workspace_scopes("write_scopes", self.write_scopes, nonempty=True),
        )
        object.__setattr__(
            self,
            "prerequisite_task_ids",
            _unique_strings("prerequisite_task_ids", self.prerequisite_task_ids),
        )
        if self.task_id in self.prerequisite_task_ids:
            raise RevisionContractError("a revision task cannot depend on itself")
        object.__setattr__(
            self,
            "prerequisite_artifact_ids",
            _unique_strings(
                "prerequisite_artifact_ids", self.prerequisite_artifact_ids
            ),
        )
        object.__setattr__(
            self,
            "acceptance_conditions",
            _unique_strings(
                "acceptance_conditions", self.acceptance_conditions, nonempty=True
            ),
        )
        invalidation_kinds = _unique_strings(
            "invalidation_kinds", self.invalidation_kinds, nonempty=True
        )
        if not set(invalidation_kinds) <= _INVALIDATION_KINDS:
            raise RevisionContractError("invalidation_kinds contains an unknown kind")
        object.__setattr__(self, "invalidation_kinds", invalidation_kinds)
        if not isinstance(self.blocking, bool):
            raise RevisionContractError("blocking must be a boolean")
        object.__setattr__(
            self,
            "budget_account",
            _safe_id("budget_account", self.budget_account),
        )
        object.__setattr__(
            self,
            "budget_amount",
            _positive_integer("budget_amount", self.budget_amount),
        )
        object.__setattr__(
            self,
            "state",
            _enum(RevisionTaskState, "revision task state", self.state),
        )
        object.__setattr__(
            self,
            "idempotency_key",
            _safe_id("idempotency_key", self.idempotency_key),
        )

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "goal_id": self.goal_id,
            "finding_ids": list(self.finding_ids),
            "route": self.route.value,
            "specialist_role": self.specialist_role,
            "target_artifact_ids": list(self.target_artifact_ids),
            "target_versions": dict(self.target_versions),
            "read_scopes": list(self.read_scopes),
            "write_scopes": list(self.write_scopes),
            "prerequisite_task_ids": list(self.prerequisite_task_ids),
            "acceptance_conditions": list(self.acceptance_conditions),
            "invalidation_kinds": list(self.invalidation_kinds),
            "blocking": self.blocking,
            "budget_account": self.budget_account,
            "budget_amount": self.budget_amount,
            "state": self.state.value,
            "idempotency_key": self.idempotency_key,
            "prerequisite_artifact_ids": list(self.prerequisite_artifact_ids),
            "target_digests": dict(self.target_digests),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> RevisionTask:
        return cls(**_payload(value, cls, "revision task"))


@dataclass(frozen=True)
class RevisionRound:
    revision_round_id: str
    run_id: str
    round_id: str
    round_number: int
    starting_versions: dict[str, int]
    rubric_digest: str
    review_case_ids: list[str]
    tasks: list[RevisionTask]
    blocking_before: dict[str, str]
    blocking_after: dict[str, str]
    score_trajectory: list[float]
    disposition: str
    blocking_signature: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "revision_round_id",
            _safe_id("revision_round_id", self.revision_round_id),
        )
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        object.__setattr__(self, "round_id", _safe_id("round_id", self.round_id))
        round_number = _positive_integer("round_number", self.round_number)
        if round_number > 3:
            raise RevisionContractError("round_number must be between 1 and 3")
        object.__setattr__(self, "round_number", round_number)
        object.__setattr__(
            self,
            "starting_versions",
            _version_map("starting_versions", self.starting_versions),
        )
        object.__setattr__(
            self,
            "rubric_digest",
            _digest("rubric_digest", self.rubric_digest),
        )
        object.__setattr__(
            self,
            "review_case_ids",
            _unique_strings("review_case_ids", self.review_case_ids, nonempty=True),
        )
        if not isinstance(self.tasks, list) or not all(
            isinstance(task, RevisionTask) for task in self.tasks
        ):
            raise RevisionContractError("tasks must be a list of revision tasks")
        if not self.tasks:
            raise RevisionContractError("tasks must not be empty")
        task_ids = [task.task_id for task in self.tasks]
        if len(set(task_ids)) != len(task_ids):
            raise RevisionContractError("revision task IDs must be unique")
        for task in self.tasks:
            if task.run_id != self.run_id or task.round_id != self.round_id:
                raise RevisionContractError("all tasks must belong to the same revision round")
            missing = set(task.prerequisite_task_ids) - set(task_ids)
            if missing:
                raise RevisionContractError(
                    "every prerequisite task must belong to the same revision round"
                )
        object.__setattr__(self, "tasks", list(self.tasks))
        object.__setattr__(
            self,
            "blocking_before",
            _status_map("blocking_before", self.blocking_before),
        )
        object.__setattr__(
            self,
            "blocking_after",
            _status_map("blocking_after", self.blocking_after),
        )
        if not isinstance(self.score_trajectory, list):
            raise RevisionContractError("score_trajectory must be a list")
        scores: list[float] = []
        for score in self.score_trajectory:
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise RevisionContractError(
                    "score_trajectory values must be finite and between 0 and 1"
                )
            scores.append(float(score))
        object.__setattr__(self, "score_trajectory", scores)
        disposition = _nonblank("disposition", self.disposition)
        if disposition not in _ROUND_DISPOSITIONS:
            raise RevisionContractError("disposition is invalid")
        if disposition == "completed" and self.blocking_after:
            raise RevisionContractError("completed disposition requires empty blocking_after")
        if disposition == "partial" and not self.blocking_after:
            raise RevisionContractError("partial disposition requires blocking_after")
        object.__setattr__(self, "disposition", disposition)
        self.validate_dag()
        computed = self._compute_blocking_signature()
        if self.blocking_signature and self.blocking_signature != computed:
            raise RevisionContractError(
                "blocking_signature does not match blocking criteria and target digests"
            )
        object.__setattr__(self, "blocking_signature", computed)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks)

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def _compute_blocking_signature(self) -> str:
        payload = {
            "blocking": [
                {"criterion_id": criterion_id, "status": status}
                for criterion_id, status in sorted(self.blocking_before.items())
            ],
            "targets": [
                {
                    "route": task.route.value,
                    "target_digests": dict(sorted(task.target_digests.items())),
                }
                for task in sorted(self.tasks, key=lambda item: item.task_id)
                if task.blocking
            ],
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def validate_dag(self) -> tuple[str, ...]:
        tasks = {task.task_id: task for task in self.tasks}
        state: dict[str, int] = {}
        stack: list[str] = []
        order: list[str] = []

        def visit(task_id: str) -> None:
            marker = state.get(task_id, 0)
            if marker == 2:
                return
            if marker == 1:
                start = stack.index(task_id)
                cycle = [*stack[start:], task_id]
                raise RevisionContractError(
                    f"revision task dependency cycle: {' -> '.join(cycle)}"
                )
            state[task_id] = 1
            stack.append(task_id)
            for prerequisite_id in sorted(tasks[task_id].prerequisite_task_ids):
                visit(prerequisite_id)
            stack.pop()
            state[task_id] = 2
            order.append(task_id)

        for task_id in sorted(tasks):
            visit(task_id)
        return tuple(order)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "revision_round_id": self.revision_round_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "round_number": self.round_number,
            "starting_versions": dict(self.starting_versions),
            "rubric_digest": self.rubric_digest,
            "review_case_ids": list(self.review_case_ids),
            "tasks": [task.to_json_dict() for task in self.tasks],
            "blocking_before": dict(self.blocking_before),
            "blocking_after": dict(self.blocking_after),
            "score_trajectory": list(self.score_trajectory),
            "disposition": self.disposition,
            "blocking_signature": self.blocking_signature,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> RevisionRound:
        payload = _payload(value, cls, "revision round")
        tasks = payload["tasks"]
        if not isinstance(tasks, list):
            raise RevisionContractError("tasks must be a list")
        payload["tasks"] = [RevisionTask.from_json_dict(task) for task in tasks]
        return cls(**payload)


__all__ = [
    "RevisionContractError",
    "RevisionRound",
    "RevisionRoute",
    "RevisionTask",
    "RevisionTaskState",
]
