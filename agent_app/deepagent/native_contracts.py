from __future__ import annotations

import json
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

from agent_app.domain.serialization import from_json_dict, to_json_dict


_HEX_DIGITS = frozenset("0123456789abcdef")
_SUBAGENT_STATUSES = frozenset({"completed", "partial", "failed"})
_REVIEWER_SUBAGENT_TYPES = frozenset(
    {
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    }
)


def _require_nonblank(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank")


def _require_digest(name: str, value: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HEX_DIGITS for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _require_unique_strings(
    name: str,
    values: list[str],
    *,
    allow_empty: bool = True,
) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    if not allow_empty and not values:
        raise ValueError(f"{name} must not be empty")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain nonblank strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique values")


class Capability(str, Enum):
    VISION_RECONSTRUCTION = "vision_reconstruction"
    ONLINE_RETRIEVAL = "online_retrieval"
    ORCHESTRATION = "orchestration"
    MATHEMATICAL_REASONING = "mathematical_reasoning"
    EXPERIMENT_EXECUTION = "experiment_execution"
    PAPER_WRITING = "paper_writing"
    REVIEW = "review"


@dataclass(frozen=True)
class TaskArtifactRef:
    artifact_id: str
    logical_path: Path
    version: int
    digest: str

    def __post_init__(self) -> None:
        _require_nonblank("artifact_id", self.artifact_id)
        path = Path(self.logical_path)
        object.__setattr__(self, "logical_path", path)
        if path.is_absolute() or path == Path(".") or ".." in path.parts:
            raise ValueError("logical_path must be relative and stay within the run")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version must be a positive integer")
        _require_digest("digest", self.digest)


@dataclass(frozen=True)
class TaskEnvelope:
    task_id: str
    parent_run_id: str
    subagent_type: str
    objective: str
    input_artifacts: list[TaskArtifactRef]
    input_version_digest: str
    expected_output_schema: str
    acceptance_checks: list[str]
    allowed_tools: list[str]
    read_scopes: list[str]
    write_scopes: list[str]
    budget_account: str
    budget_amount: int
    deadline_at: str
    goal_id: str = ""
    review_case_id: str = ""
    revision_task_id: str = ""
    section_assignment_id: str = ""
    rubric_digest: str = ""
    packet_digest: str = ""
    expected_output_type: str = ""

    def __post_init__(self) -> None:
        for name in (
            "task_id",
            "parent_run_id",
            "subagent_type",
            "objective",
            "expected_output_schema",
            "budget_account",
            "deadline_at",
        ):
            _require_nonblank(name, getattr(self, name))
        artifacts = [
            item if isinstance(item, TaskArtifactRef) else TaskArtifactRef(**item)
            for item in self.input_artifacts
        ]
        if len({item.artifact_id for item in artifacts}) != len(artifacts):
            raise ValueError("input_artifacts must contain unique artifact IDs")
        object.__setattr__(self, "input_artifacts", artifacts)
        _require_digest("input_version_digest", self.input_version_digest)
        _require_unique_strings("acceptance_checks", self.acceptance_checks, allow_empty=False)
        _require_unique_strings("allowed_tools", self.allowed_tools)
        _require_unique_strings("read_scopes", self.read_scopes)
        _require_unique_strings("write_scopes", self.write_scopes)
        for name in ("read_scopes", "write_scopes"):
            for scope in getattr(self, name):
                path = PurePosixPath(scope.replace("\\", "/"))
                if not scope.startswith("/") or ".." in path.parts or "~" in path.parts:
                    raise ValueError(f"{name} entries must be absolute virtual scopes")
        if (
            isinstance(self.budget_amount, bool)
            or not isinstance(self.budget_amount, int)
            or self.budget_amount < 0
        ):
            raise ValueError("budget_amount must be a nonnegative integer")
        try:
            deadline = datetime.fromisoformat(self.deadline_at)
        except ValueError as exc:
            raise ValueError("deadline_at must be an ISO-8601 timestamp") from exc
        if deadline.utcoffset() is None:
            raise ValueError("deadline_at must include a timezone")
        for name in (
            "goal_id",
            "review_case_id",
            "revision_task_id",
            "section_assignment_id",
            "expected_output_type",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            object.__setattr__(self, name, value.strip())
        for name in ("rubric_digest", "packet_digest"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            value = value.strip()
            if value:
                _require_digest(name, value)
            object.__setattr__(self, name, value)

        review_fields = (
            self.review_case_id,
            self.rubric_digest,
            self.packet_digest,
            self.expected_output_type,
        )
        if self.subagent_type in _REVIEWER_SUBAGENT_TYPES:
            if not all(review_fields):
                raise ValueError(
                    "review fields review_case_id, rubric_digest, packet_digest, "
                    "and expected_output_type are required together"
                )
        elif any(review_fields[:3]):
            raise ValueError("review fields are only valid for reviewer tasks")
        if self.subagent_type == "revision_integrator":
            if not self.revision_task_id:
                raise ValueError("revision_task_id is required for revision tasks")
        elif self.revision_task_id:
            raise ValueError("revision_task_id is only valid for revision tasks")
        if self.subagent_type == "section_writer":
            if not self.section_assignment_id:
                raise ValueError(
                    "section_assignment_id is required for section writer tasks"
                )
        elif self.section_assignment_id:
            raise ValueError(
                "section_assignment_id is only valid for section writer tasks"
            )
        if self.subagent_type in {
            "model_goal_strategist",
            "experiment_runner",
            "experiment_optimizer",
        }:
            if not self.goal_id:
                raise ValueError("goal_id is required for goal-bound tasks")
        elif self.goal_id:
            raise ValueError("goal_id is only valid for goal-bound tasks")


@dataclass(frozen=True)
class SubagentResult:
    task_id: str
    status: str
    summary: str
    artifact_ids: list[str]
    verification_evidence: list[str]
    unresolved_issues: list[str]
    confidence: float
    input_version_digest: str

    def __post_init__(self) -> None:
        _require_nonblank("task_id", self.task_id)
        _require_nonblank("summary", self.summary)
        if self.status not in _SUBAGENT_STATUSES:
            raise ValueError("status must be completed, partial, or failed")
        _require_unique_strings("artifact_ids", self.artifact_ids)
        _require_unique_strings("verification_evidence", self.verification_evidence)
        _require_unique_strings("unresolved_issues", self.unresolved_issues)
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0 <= float(self.confidence) <= 1
        ):
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "confidence", float(self.confidence))
        _require_digest("input_version_digest", self.input_version_digest)


@dataclass(frozen=True)
class CoordinatorResult:
    completion_claimed: bool
    summary: str
    referenced_artifact_ids: list[str]
    unresolved_issues: list[str]

    def __post_init__(self) -> None:
        if type(self.completion_claimed) is not bool:
            raise ValueError("completion_claimed must be a boolean")
        _require_nonblank("summary", self.summary)
        _require_unique_strings("referenced_artifact_ids", self.referenced_artifact_ids)
        _require_unique_strings("unresolved_issues", self.unresolved_issues)


class TaskEnvelopeValidationError(ValueError):
    pass


class TaskEnvelopeCodec:
    @staticmethod
    def dumps(envelope: TaskEnvelope) -> str:
        return json.dumps(
            to_json_dict(envelope),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def loads(
        cls,
        description: str,
        *,
        expected_subagent_type: str | None = None,
    ) -> TaskEnvelope:
        try:
            payload = json.loads(description)
        except (TypeError, json.JSONDecodeError) as exc:
            raise TaskEnvelopeValidationError(
                "task description must be a valid JSON object"
            ) from exc
        if not isinstance(payload, dict):
            raise TaskEnvelopeValidationError("task description must be a JSON object")
        cls._validate_exact_fields(TaskEnvelope, payload, "task envelope")
        artifacts = payload.get("input_artifacts")
        if not isinstance(artifacts, list):
            raise TaskEnvelopeValidationError("input_artifacts must be a list")
        for index, artifact in enumerate(artifacts):
            if not isinstance(artifact, dict):
                raise TaskEnvelopeValidationError(
                    f"input_artifacts[{index}] must be an object"
                )
            cls._validate_exact_fields(
                TaskArtifactRef,
                artifact,
                f"input_artifacts[{index}]",
            )
        try:
            envelope = from_json_dict(TaskEnvelope, payload)
        except (TypeError, ValueError, KeyError) as exc:
            raise TaskEnvelopeValidationError(str(exc)) from exc
        if (
            expected_subagent_type is not None
            and envelope.subagent_type != expected_subagent_type
        ):
            raise TaskEnvelopeValidationError(
                "task envelope subagent_type does not match the selected subagent"
            )
        return envelope

    @staticmethod
    def _validate_exact_fields(
        contract_type: type,
        payload: dict[str, Any],
        label: str,
    ) -> None:
        expected = {item.name for item in fields(contract_type)}
        actual = set(payload)
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        if missing:
            raise TaskEnvelopeValidationError(
                f"{label} is missing fields: {', '.join(missing)}"
            )
        if unknown:
            raise TaskEnvelopeValidationError(
                f"{label} contains unknown fields: {', '.join(unknown)}"
            )
