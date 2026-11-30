from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_VERDICT_ID = re.compile(r"^verdict_[0-9a-f]{64}$")
_ENUM = TypeVar("_ENUM", bound=Enum)


class ResearchAcceptanceContractError(ValueError):
    pass


class ResearchPhase(str, Enum):
    PROBLEM_ANALYSIS = "problem_analysis"
    MODEL_PLANNING = "model_planning"
    GOAL_SOLUTION = "goal_solution"
    PAPER_COMPOSITION = "paper_composition"
    FINAL_REVIEW = "final_review"
    PACKAGE = "package"


class AttemptState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"
    SKIPPED = "skipped"


class AcceptanceDisposition(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class AcceptanceSource(str, Enum):
    DETERMINISTIC = "deterministic"
    INDEPENDENT_REVIEW = "independent_review"


class PivotDirective(str, Enum):
    NONE = "none"
    STRUCTURAL = "structural"
    PARTIAL = "partial"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _contract_digest(value: Any) -> str:
    return hashlib.sha256(
        _canonical_json(value.to_json_dict()).encode("utf-8")
    ).hexdigest()


def _payload(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ResearchAcceptanceContractError(f"{label} must be an object")
    expected = {item.name for item in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ResearchAcceptanceContractError(
            f"{label} is missing fields: {', '.join(missing)}"
        )
    if unknown:
        raise ResearchAcceptanceContractError(
            f"{label} contains unknown fields: {', '.join(unknown)}"
        )
    return dict(value)


def _safe_id(name: str, value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ResearchAcceptanceContractError(
            f"{name} must be a safe nonblank identifier"
        )
    return value


def _verdict_id(value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _VERDICT_ID.fullmatch(value) is None:
        raise ResearchAcceptanceContractError(
            "verdict_id must be verdict_ followed by a lowercase SHA-256 digest"
        )
    return value


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ResearchAcceptanceContractError(f"{name} must be nonblank")
    return value.strip()


def _optional_text(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise ResearchAcceptanceContractError(f"{name} must be a string")
    return value.strip()


def _digest(name: str, value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ResearchAcceptanceContractError(
            f"{name} must be a lowercase SHA-256 digest"
        )
    return value


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ResearchAcceptanceContractError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ResearchAcceptanceContractError(
            f"{name} must be a nonnegative integer"
        )
    return value


def _timestamp(name: str, value: str) -> str:
    value = _nonblank(name, value)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ResearchAcceptanceContractError(
            f"{name} must be an ISO-8601 timestamp"
        ) from exc
    if parsed.utcoffset() is None:
        raise ResearchAcceptanceContractError(f"{name} must include a timezone")
    return value


def _enum(enum_type: type[_ENUM], name: str, value: Any) -> _ENUM:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise ResearchAcceptanceContractError(f"invalid {name}") from exc


def _unique_strings(
    name: str,
    values: list[str],
    *,
    nonempty: bool = False,
) -> list[str]:
    if not isinstance(values, list):
        raise ResearchAcceptanceContractError(f"{name} must be a list")
    normalized = [_nonblank(name, item) for item in values]
    if nonempty and not normalized:
        raise ResearchAcceptanceContractError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ResearchAcceptanceContractError(f"{name} must contain unique values")
    return normalized


def _relative_path(name: str, value: Path | str) -> Path:
    if not isinstance(value, (Path, str)):
        raise ResearchAcceptanceContractError(f"{name} must be a relative path")
    raw = value.as_posix() if isinstance(value, Path) else value
    pure = PurePosixPath(raw)
    if (
        not raw
        or raw in {".", ".."}
        or pure.is_absolute()
        or ".." in pure.parts
        or "" in pure.parts
    ):
        raise ResearchAcceptanceContractError(f"{name} must be a safe relative path")
    if pure.parts[0] == ".runtime":
        raise ResearchAcceptanceContractError(f"{name} must not target private runtime")
    return Path(*pure.parts)


@dataclass(frozen=True)
class AcceptanceArtifactRef:
    artifact_id: str
    logical_path: Path
    version: int
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "artifact_id",
            _safe_id("artifact_id", self.artifact_id),
        )
        object.__setattr__(
            self,
            "logical_path",
            _relative_path("logical_path", self.logical_path),
        )
        object.__setattr__(
            self,
            "version",
            _positive_integer("version", self.version),
        )
        object.__setattr__(self, "digest", _digest("digest", self.digest))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "logical_path": self.logical_path.as_posix(),
            "version": self.version,
            "digest": self.digest,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> AcceptanceArtifactRef:
        payload = _payload(value, cls, "acceptance artifact reference")
        payload["logical_path"] = _relative_path(
            "logical_path",
            payload["logical_path"],
        )
        return cls(**payload)


@dataclass(frozen=True)
class AcceptanceFinding:
    code: str
    message: str
    artifact_ids: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _safe_id("code", self.code))
        object.__setattr__(self, "message", _nonblank("message", self.message))
        artifact_ids = _unique_strings("artifact_ids", self.artifact_ids)
        for artifact_id in artifact_ids:
            _safe_id("artifact_id", artifact_id)
        object.__setattr__(self, "artifact_ids", artifact_ids)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "artifact_ids": list(self.artifact_ids),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> AcceptanceFinding:
        return cls(**_payload(value, cls, "acceptance finding"))


def _artifact_refs(
    name: str,
    values: list[AcceptanceArtifactRef | dict[str, Any]],
) -> list[AcceptanceArtifactRef]:
    if not isinstance(values, list):
        raise ResearchAcceptanceContractError(f"{name} must be a list")
    normalized = [
        item
        if isinstance(item, AcceptanceArtifactRef)
        else AcceptanceArtifactRef.from_json_dict(item)
        for item in values
    ]
    ids = [item.artifact_id for item in normalized]
    if len(set(ids)) != len(ids):
        raise ResearchAcceptanceContractError(
            f"{name} must contain unique artifact IDs"
        )
    return normalized


@dataclass(frozen=True)
class ResearchPhaseAttempt:
    attempt_id: str
    run_id: str
    phase: ResearchPhase
    scope_id: str
    attempt_number: int
    state: AttemptState
    input_artifacts: list[AcceptanceArtifactRef]
    input_digest: str
    output_artifacts: list[AcceptanceArtifactRef]
    output_digest: str
    direction_fingerprint: str
    failure_message: str
    verdict_id: str
    started_by_event_id: str
    completed_by_event_id: str
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "attempt_id", _safe_id("attempt_id", self.attempt_id))
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        object.__setattr__(self, "phase", _enum(ResearchPhase, "phase", self.phase))
        object.__setattr__(
            self,
            "scope_id",
            _safe_id("scope_id", self.scope_id, allow_blank=True),
        )
        object.__setattr__(
            self,
            "attempt_number",
            _positive_integer("attempt_number", self.attempt_number),
        )
        state = _enum(AttemptState, "state", self.state)
        object.__setattr__(self, "state", state)
        inputs = _artifact_refs("input_artifacts", self.input_artifacts)
        outputs = _artifact_refs("output_artifacts", self.output_artifacts)
        object.__setattr__(self, "input_artifacts", inputs)
        object.__setattr__(self, "output_artifacts", outputs)
        object.__setattr__(self, "input_digest", _digest("input_digest", self.input_digest))
        object.__setattr__(
            self,
            "output_digest",
            _digest("output_digest", self.output_digest, allow_blank=True),
        )
        object.__setattr__(
            self,
            "direction_fingerprint",
            _digest(
                "direction_fingerprint",
                self.direction_fingerprint,
                allow_blank=True,
            ),
        )
        object.__setattr__(
            self,
            "failure_message",
            _optional_text("failure_message", self.failure_message),
        )
        object.__setattr__(
            self,
            "verdict_id",
            _verdict_id(self.verdict_id, allow_blank=True),
        )
        object.__setattr__(
            self,
            "started_by_event_id",
            _safe_id(
                "started_by_event_id",
                self.started_by_event_id,
                allow_blank=state is AttemptState.PENDING,
            ),
        )
        object.__setattr__(
            self,
            "completed_by_event_id",
            _safe_id(
                "completed_by_event_id",
                self.completed_by_event_id,
                allow_blank=True,
            ),
        )
        created_at = _timestamp("created_at", self.created_at)
        updated_at = _timestamp("updated_at", self.updated_at)
        if datetime.fromisoformat(updated_at) < datetime.fromisoformat(created_at):
            raise ResearchAcceptanceContractError(
                "updated_at must not precede created_at"
            )
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "updated_at", updated_at)
        self._validate_state()

    def _validate_state(self) -> None:
        state = self.state
        if state in {AttemptState.PENDING, AttemptState.RUNNING}:
            if (
                self.output_artifacts
                or self.output_digest
                or self.completed_by_event_id
                or self.failure_message
                or self.verdict_id
            ):
                raise ResearchAcceptanceContractError(
                    f"{state.value} attempt cannot claim outputs, completion, failure, or verdict"
                )
            return
        if state is AttemptState.FAILED:
            if not self.completed_by_event_id:
                raise ResearchAcceptanceContractError(
                    "failed attempt requires completed_by_event_id"
                )
            if not self.failure_message:
                raise ResearchAcceptanceContractError(
                    "failed attempt requires failure_message"
                )
            if self.output_artifacts or self.output_digest or self.verdict_id:
                raise ResearchAcceptanceContractError(
                    "failed attempt cannot claim outputs or verdict"
                )
            return
        if state is AttemptState.SKIPPED:
            if not self.completed_by_event_id or not self.verdict_id:
                raise ResearchAcceptanceContractError(
                    "skipped attempt requires a deterministic verdict transition"
                )
            if self.output_artifacts or self.output_digest or self.failure_message:
                raise ResearchAcceptanceContractError(
                    "skipped attempt cannot claim outputs or failure"
                )
            return
        if not self.output_artifacts or not self.output_digest:
            raise ResearchAcceptanceContractError(
                f"{state.value} attempt requires versioned outputs and output_digest"
            )
        if not self.completed_by_event_id:
            raise ResearchAcceptanceContractError(
                f"{state.value} attempt requires completed_by_event_id"
            )
        if self.failure_message:
            raise ResearchAcceptanceContractError(
                f"{state.value} attempt cannot retain failure_message"
            )
        if state is AttemptState.DONE:
            if self.verdict_id:
                raise ResearchAcceptanceContractError(
                    "done attempt cannot claim an acceptance verdict"
                )
            return
        if state in {AttemptState.ACCEPTED, AttemptState.REJECTED}:
            if not self.verdict_id:
                raise ResearchAcceptanceContractError(
                    "accepted or rejected state requires a verdict transition"
                )
            return
        raise ResearchAcceptanceContractError("unsupported attempt state")

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "phase": self.phase.value,
            "scope_id": self.scope_id,
            "attempt_number": self.attempt_number,
            "state": self.state.value,
            "input_artifacts": [item.to_json_dict() for item in self.input_artifacts],
            "input_digest": self.input_digest,
            "output_artifacts": [item.to_json_dict() for item in self.output_artifacts],
            "output_digest": self.output_digest,
            "direction_fingerprint": self.direction_fingerprint,
            "failure_message": self.failure_message,
            "verdict_id": self.verdict_id,
            "started_by_event_id": self.started_by_event_id,
            "completed_by_event_id": self.completed_by_event_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ResearchPhaseAttempt:
        payload = _payload(value, cls, "research phase attempt")
        if not isinstance(payload["input_artifacts"], list):
            raise ResearchAcceptanceContractError("input_artifacts must be a list")
        if not isinstance(payload["output_artifacts"], list):
            raise ResearchAcceptanceContractError("output_artifacts must be a list")
        payload["input_artifacts"] = [
            AcceptanceArtifactRef.from_json_dict(item)
            for item in payload["input_artifacts"]
        ]
        payload["output_artifacts"] = [
            AcceptanceArtifactRef.from_json_dict(item)
            for item in payload["output_artifacts"]
        ]
        return cls(**payload)


@dataclass(frozen=True)
class AcceptanceVerdict:
    verdict_id: str
    run_id: str
    attempt_id: str
    phase: ResearchPhase
    scope_id: str
    disposition: AcceptanceDisposition
    source: AcceptanceSource
    verifier_id: str
    verifier_version: str
    policy_digest: str
    packet_digest: str
    input_digest: str
    output_digest: str
    findings: list[AcceptanceFinding]
    required_changes: list[str]
    rejection_fingerprint: str
    pivot_directive: PivotDirective
    consecutive_rejections: int
    created_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "verdict_id", _verdict_id(self.verdict_id))
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        object.__setattr__(self, "attempt_id", _safe_id("attempt_id", self.attempt_id))
        object.__setattr__(self, "phase", _enum(ResearchPhase, "phase", self.phase))
        object.__setattr__(
            self,
            "scope_id",
            _safe_id("scope_id", self.scope_id, allow_blank=True),
        )
        disposition = _enum(
            AcceptanceDisposition,
            "disposition",
            self.disposition,
        )
        object.__setattr__(self, "disposition", disposition)
        object.__setattr__(
            self,
            "source",
            _enum(AcceptanceSource, "source", self.source),
        )
        object.__setattr__(self, "verifier_id", _safe_id("verifier_id", self.verifier_id))
        object.__setattr__(
            self,
            "verifier_version",
            _safe_id("verifier_version", self.verifier_version),
        )
        for name in ("policy_digest", "packet_digest", "input_digest", "output_digest"):
            object.__setattr__(self, name, _digest(name, getattr(self, name)))
        if not isinstance(self.findings, list):
            raise ResearchAcceptanceContractError("findings must be a list")
        findings = [
            item
            if isinstance(item, AcceptanceFinding)
            else AcceptanceFinding.from_json_dict(item)
            for item in self.findings
        ]
        codes = [item.code for item in findings]
        if len(set(codes)) != len(codes):
            raise ResearchAcceptanceContractError(
                "findings must contain unique machine codes"
            )
        object.__setattr__(self, "findings", findings)
        object.__setattr__(
            self,
            "required_changes",
            _unique_strings("required_changes", self.required_changes),
        )
        object.__setattr__(
            self,
            "rejection_fingerprint",
            _digest(
                "rejection_fingerprint",
                self.rejection_fingerprint,
                allow_blank=True,
            ),
        )
        pivot = _enum(PivotDirective, "pivot_directive", self.pivot_directive)
        object.__setattr__(self, "pivot_directive", pivot)
        object.__setattr__(
            self,
            "consecutive_rejections",
            _nonnegative_integer(
                "consecutive_rejections",
                self.consecutive_rejections,
            ),
        )
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))
        self._validate_disposition()

    def _validate_disposition(self) -> None:
        if self.disposition is AcceptanceDisposition.ACCEPTED:
            if (
                self.required_changes
                or self.rejection_fingerprint
                or self.consecutive_rejections != 0
            ):
                raise ResearchAcceptanceContractError(
                    "accepted verdict must not contain rejection fields"
                )
            if self.pivot_directive is not PivotDirective.NONE:
                raise ResearchAcceptanceContractError(
                    "accepted verdict pivot_directive must be none"
                )
            return
        if not self.findings:
            raise ResearchAcceptanceContractError(
                "rejected verdict findings must not be empty"
            )
        if not self.required_changes:
            raise ResearchAcceptanceContractError(
                "rejected verdict required_changes must not be empty"
            )
        if not self.rejection_fingerprint:
            raise ResearchAcceptanceContractError(
                "rejected verdict requires rejection_fingerprint"
            )
        _positive_integer("consecutive_rejections", self.consecutive_rejections)
        if self.consecutive_rejections >= 4:
            if self.pivot_directive is not PivotDirective.PARTIAL:
                raise ResearchAcceptanceContractError(
                    "four consecutive rejections require partial pivot_directive"
                )
        elif self.consecutive_rejections >= 2:
            if self.pivot_directive is not PivotDirective.STRUCTURAL:
                raise ResearchAcceptanceContractError(
                    "two consecutive rejections require structural pivot_directive"
                )
        elif self.pivot_directive is not PivotDirective.NONE:
            raise ResearchAcceptanceContractError(
                "first rejection pivot_directive must be none"
            )

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "phase": self.phase.value,
            "scope_id": self.scope_id,
            "disposition": self.disposition.value,
            "source": self.source.value,
            "verifier_id": self.verifier_id,
            "verifier_version": self.verifier_version,
            "policy_digest": self.policy_digest,
            "packet_digest": self.packet_digest,
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "findings": [item.to_json_dict() for item in self.findings],
            "required_changes": list(self.required_changes),
            "rejection_fingerprint": self.rejection_fingerprint,
            "pivot_directive": self.pivot_directive.value,
            "consecutive_rejections": self.consecutive_rejections,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> AcceptanceVerdict:
        payload = _payload(value, cls, "acceptance verdict")
        if not isinstance(payload["findings"], list):
            raise ResearchAcceptanceContractError("findings must be a list")
        payload["findings"] = [
            AcceptanceFinding.from_json_dict(item) for item in payload["findings"]
        ]
        return cls(**payload)
