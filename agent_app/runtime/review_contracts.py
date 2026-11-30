from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any

from agent_app.runtime.evidence_contracts import DeterministicCheckResult


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SEVERITIES = frozenset({"info", "warning", "error", "critical"})
_PANEL_DISPOSITIONS = frozenset(
    {"passed", "revision_required", "arbitration_required", "partial"}
)


class ReviewContractError(ValueError):
    pass


class EvaluationMode(str, Enum):
    DETERMINISTIC = "deterministic"
    LLM = "llm"
    HYBRID = "hybrid"


class Materiality(str, Enum):
    MATERIAL = "material"
    BACKGROUND = "background"


class CriterionStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    LIMITED = "limited"
    UNVERIFIABLE = "unverifiable"
    NOT_APPLICABLE = "not_applicable"


class ReviewCaseState(str, Enum):
    PREPARED = "prepared"
    ASSIGNED = "assigned"
    SUBMITTED = "submitted"
    SUPERSEDED = "superseded"
    FAILED = "failed"


class ReviewRoundState(str, Enum):
    PREPARING = "preparing"
    REVIEWING = "reviewing"
    AWAITING_ARBITRATION = "awaiting_arbitration"
    REVISION_REQUIRED = "revision_required"
    PASSED = "passed"
    PARTIAL = "partial"
    SUPERSEDED = "superseded"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _contract_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value.to_json_dict()).encode("utf-8")).hexdigest()


def _payload(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReviewContractError(f"{label} must be an object")
    expected = {item.name for item in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ReviewContractError(f"{label} is missing fields: {', '.join(missing)}")
    if unknown:
        raise ReviewContractError(f"{label} contains unknown fields: {', '.join(unknown)}")
    return dict(value)


def _safe_id(name: str, value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ReviewContractError(f"{name} must be a safe nonblank identifier")
    return value


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReviewContractError(f"{name} must be nonblank")
    return value.strip()


def _digest(name: str, value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ReviewContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ReviewContractError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReviewContractError(f"{name} must be a nonnegative integer")
    return value


def _score(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReviewContractError(f"{name} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ReviewContractError(f"{name} must be between 0 and 1")
    return normalized


def _optional_score(name: str, value: float | None) -> float | None:
    return None if value is None else _score(name, value)


def _timestamp(name: str, value: str) -> str:
    value = _nonblank(name, value)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ReviewContractError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.utcoffset() is None:
        raise ReviewContractError(f"{name} must include a timezone")
    return value


def _unique_strings(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    if not isinstance(values, list):
        raise ReviewContractError(f"{name} must be a list")
    normalized = [_nonblank(name, value) for value in values]
    if nonempty and not normalized:
        raise ReviewContractError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ReviewContractError(f"{name} must contain unique values")
    return normalized


def _enum(enum_type: type[Enum], name: str, value: Any):
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ReviewContractError(f"invalid {name}") from exc


def _optional_tolerance(name: str, value: str) -> str:
    if value == "":
        return value
    if not isinstance(value, str):
        raise ReviewContractError(f"{name} must be a finite nonnegative decimal string")
    try:
        numeric = Decimal(value)
    except InvalidOperation as exc:
        raise ReviewContractError(
            f"{name} must be a finite nonnegative decimal string"
        ) from exc
    if not numeric.is_finite() or numeric < 0:
        raise ReviewContractError(f"{name} must be a finite nonnegative decimal string")
    return value


@dataclass(frozen=True)
class ReviewPolicy:
    max_rounds: int = 3
    max_schema_repairs: int = 2
    arbitration_score_spread: float = 0.25
    low_confidence_threshold: float = 0.60

    def __post_init__(self) -> None:
        rounds = _positive_integer("max_rounds", self.max_rounds)
        if rounds > 10:
            raise ReviewContractError("max_rounds must not exceed 10")
        object.__setattr__(self, "max_rounds", rounds)
        object.__setattr__(
            self,
            "max_schema_repairs",
            _nonnegative_integer("max_schema_repairs", self.max_schema_repairs),
        )
        object.__setattr__(
            self,
            "arbitration_score_spread",
            _score("arbitration_score_spread", self.arbitration_score_spread),
        )
        object.__setattr__(
            self,
            "low_confidence_threshold",
            _score("low_confidence_threshold", self.low_confidence_threshold),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "max_rounds": self.max_rounds,
            "max_schema_repairs": self.max_schema_repairs,
            "arbitration_score_spread": self.arbitration_score_spread,
            "low_confidence_threshold": self.low_confidence_threshold,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewPolicy:
        return cls(**_payload(value, cls, "review policy"))


@dataclass(frozen=True)
class RubricCriterion:
    criterion_id: str
    title: str
    requirement: str
    reviewer_role: str
    evaluation_mode: EvaluationMode
    weight: float
    blocking: bool
    hard_veto: bool
    materiality: Materiality
    required_evidence_kinds: list[str]
    pass_rule: str
    absolute_tolerance: str
    relative_tolerance: str
    revision_route: str
    affected_artifact_kinds: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "criterion_id", _safe_id("criterion_id", self.criterion_id))
        object.__setattr__(self, "title", _nonblank("title", self.title))
        object.__setattr__(self, "requirement", _nonblank("requirement", self.requirement))
        object.__setattr__(self, "reviewer_role", _safe_id("reviewer_role", self.reviewer_role))
        object.__setattr__(
            self,
            "evaluation_mode",
            _enum(EvaluationMode, "evaluation_mode", self.evaluation_mode),
        )
        object.__setattr__(self, "weight", _score("weight", self.weight))
        if type(self.blocking) is not bool or type(self.hard_veto) is not bool:
            raise ReviewContractError("blocking and hard_veto must be booleans")
        if self.hard_veto and not self.blocking:
            raise ReviewContractError("hard veto criteria must be blocking")
        object.__setattr__(
            self,
            "materiality",
            _enum(Materiality, "materiality", self.materiality),
        )
        object.__setattr__(
            self,
            "required_evidence_kinds",
            _unique_strings("required_evidence_kinds", self.required_evidence_kinds),
        )
        object.__setattr__(self, "pass_rule", _nonblank("pass_rule", self.pass_rule))
        object.__setattr__(
            self,
            "absolute_tolerance",
            _optional_tolerance("absolute_tolerance", self.absolute_tolerance),
        )
        object.__setattr__(
            self,
            "relative_tolerance",
            _optional_tolerance("relative_tolerance", self.relative_tolerance),
        )
        object.__setattr__(self, "revision_route", _safe_id("revision_route", self.revision_route))
        object.__setattr__(
            self,
            "affected_artifact_kinds",
            _unique_strings(
                "affected_artifact_kinds",
                self.affected_artifact_kinds,
                nonempty=True,
            ),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "title": self.title,
            "requirement": self.requirement,
            "reviewer_role": self.reviewer_role,
            "evaluation_mode": self.evaluation_mode.value,
            "weight": self.weight,
            "blocking": self.blocking,
            "hard_veto": self.hard_veto,
            "materiality": self.materiality.value,
            "required_evidence_kinds": list(self.required_evidence_kinds),
            "pass_rule": self.pass_rule,
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "revision_route": self.revision_route,
            "affected_artifact_kinds": list(self.affected_artifact_kinds),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> RubricCriterion:
        return cls(**_payload(value, cls, "rubric criterion"))


@dataclass(frozen=True)
class RubricDefinition:
    rubric_id: str
    run_id: str
    round_number: int
    version: int
    problem_contract_digest: str
    goal_graph_digest: str
    project_type: str
    problem_types: list[str]
    criteria: list[RubricCriterion]
    policy: ReviewPolicy
    sources: list[str]
    rationale: str
    created_by_event_id: str
    created_at: str

    def __post_init__(self) -> None:
        for name in ("rubric_id", "run_id", "project_type", "created_by_event_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "round_number", _positive_integer("round_number", self.round_number))
        object.__setattr__(self, "version", _positive_integer("version", self.version))
        object.__setattr__(
            self,
            "problem_contract_digest",
            _digest("problem_contract_digest", self.problem_contract_digest),
        )
        object.__setattr__(self, "goal_graph_digest", _digest("goal_graph_digest", self.goal_graph_digest))
        object.__setattr__(self, "problem_types", _unique_strings("problem_types", self.problem_types, nonempty=True))
        criteria = [
            item if isinstance(item, RubricCriterion) else RubricCriterion.from_json_dict(item)
            for item in self.criteria
        ]
        if not criteria:
            raise ReviewContractError("criteria must not be empty")
        if len({item.criterion_id for item in criteria}) != len(criteria):
            raise ReviewContractError("criterion IDs must be unique")
        object.__setattr__(self, "criteria", criteria)
        policy = self.policy if isinstance(self.policy, ReviewPolicy) else ReviewPolicy.from_json_dict(self.policy)
        if self.round_number > policy.max_rounds:
            raise ReviewContractError("round_number exceeds review policy max_rounds")
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "sources", _unique_strings("sources", self.sources, nonempty=True))
        object.__setattr__(self, "rationale", _nonblank("rationale", self.rationale))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "rubric_id": self.rubric_id,
            "run_id": self.run_id,
            "round_number": self.round_number,
            "version": self.version,
            "problem_contract_digest": self.problem_contract_digest,
            "goal_graph_digest": self.goal_graph_digest,
            "project_type": self.project_type,
            "problem_types": list(self.problem_types),
            "criteria": [item.to_json_dict() for item in self.criteria],
            "policy": self.policy.to_json_dict(),
            "sources": list(self.sources),
            "rationale": self.rationale,
            "created_by_event_id": self.created_by_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> RubricDefinition:
        payload = _payload(value, cls, "rubric definition")
        if not isinstance(payload["criteria"], list):
            raise ReviewContractError("criteria must be a list")
        payload["criteria"] = [RubricCriterion.from_json_dict(item) for item in payload["criteria"]]
        payload["policy"] = ReviewPolicy.from_json_dict(payload["policy"])
        return cls(**payload)


@dataclass(frozen=True)
class ReviewFinding:
    finding_id: str
    criterion_id: str
    status: CriterionStatus
    normalized_score: float | None
    severity: str
    materiality: Materiality
    confidence: float
    locator_ids: list[str]
    actionable_gap: str
    revision_route: str
    affected_artifact_ids: list[str]
    affected_versions: dict[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "finding_id", _safe_id("finding_id", self.finding_id))
        object.__setattr__(self, "criterion_id", _safe_id("criterion_id", self.criterion_id))
        status = _enum(CriterionStatus, "status", self.status)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "normalized_score", _optional_score("normalized_score", self.normalized_score))
        if self.severity not in _SEVERITIES:
            raise ReviewContractError("severity is not supported")
        object.__setattr__(self, "materiality", _enum(Materiality, "materiality", self.materiality))
        object.__setattr__(self, "confidence", _score("confidence", self.confidence))
        locator_ids = _unique_strings("locator_ids", self.locator_ids)
        if status in {CriterionStatus.FAIL, CriterionStatus.LIMITED} and not locator_ids:
            raise ReviewContractError("failing or limited finding requires an evidence locator")
        object.__setattr__(self, "locator_ids", locator_ids)
        if status in {
            CriterionStatus.FAIL,
            CriterionStatus.LIMITED,
            CriterionStatus.UNVERIFIABLE,
        }:
            object.__setattr__(self, "actionable_gap", _nonblank("actionable_gap", self.actionable_gap))
            object.__setattr__(self, "revision_route", _safe_id("revision_route", self.revision_route))
        else:
            if not isinstance(self.actionable_gap, str) or not isinstance(self.revision_route, str):
                raise ReviewContractError("actionable_gap and revision_route must be strings")
        affected_ids = _unique_strings("affected_artifact_ids", self.affected_artifact_ids)
        object.__setattr__(self, "affected_artifact_ids", affected_ids)
        if not isinstance(self.affected_versions, dict):
            raise ReviewContractError("affected_versions must be an object")
        if set(self.affected_versions) != set(affected_ids):
            raise ReviewContractError("affected_versions must exactly cover affected_artifact_ids")
        normalized_versions = {
            _safe_id("affected artifact ID", artifact_id): _positive_integer(
                "affected artifact version", version
            )
            for artifact_id, version in self.affected_versions.items()
        }
        object.__setattr__(self, "affected_versions", normalized_versions)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "criterion_id": self.criterion_id,
            "status": self.status.value,
            "normalized_score": self.normalized_score,
            "severity": self.severity,
            "materiality": self.materiality.value,
            "confidence": self.confidence,
            "locator_ids": list(self.locator_ids),
            "actionable_gap": self.actionable_gap,
            "revision_route": self.revision_route,
            "affected_artifact_ids": list(self.affected_artifact_ids),
            "affected_versions": dict(self.affected_versions),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewFinding:
        return cls(**_payload(value, cls, "review finding"))


@dataclass(frozen=True)
class ReviewerVerdict:
    verdict_id: str
    run_id: str
    round_id: str
    case_id: str
    reviewer_role: str
    model_route: str
    rubric_digest: str
    packet_digest: str
    attempt: int
    findings: list[ReviewFinding]
    overall_status: CriterionStatus
    confidence: float
    rationale: str
    created_at: str

    def __post_init__(self) -> None:
        for name in ("verdict_id", "run_id", "round_id", "case_id", "reviewer_role"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "model_route", _nonblank("model_route", self.model_route))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "packet_digest", _digest("packet_digest", self.packet_digest))
        object.__setattr__(self, "attempt", _positive_integer("attempt", self.attempt))
        findings = [
            item if isinstance(item, ReviewFinding) else ReviewFinding.from_json_dict(item)
            for item in self.findings
        ]
        if not findings:
            raise ReviewContractError("findings must not be empty")
        if len({item.finding_id for item in findings}) != len(findings):
            raise ReviewContractError("finding IDs must be unique")
        if len({item.criterion_id for item in findings}) != len(findings):
            raise ReviewContractError("criterion IDs must be unique within one verdict")
        object.__setattr__(self, "findings", findings)
        overall = _enum(CriterionStatus, "overall_status", self.overall_status)
        statuses = {item.status for item in findings}
        if CriterionStatus.FAIL in statuses and overall is not CriterionStatus.FAIL:
            raise ReviewContractError("overall_status must fail when any finding fails")
        if overall is CriterionStatus.PASS and any(
            status not in {CriterionStatus.PASS, CriterionStatus.NOT_APPLICABLE}
            for status in statuses
        ):
            raise ReviewContractError("overall_status pass conflicts with findings")
        object.__setattr__(self, "overall_status", overall)
        object.__setattr__(self, "confidence", _score("confidence", self.confidence))
        object.__setattr__(self, "rationale", _nonblank("rationale", self.rationale))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "case_id": self.case_id,
            "reviewer_role": self.reviewer_role,
            "model_route": self.model_route,
            "rubric_digest": self.rubric_digest,
            "packet_digest": self.packet_digest,
            "attempt": self.attempt,
            "findings": [item.to_json_dict() for item in self.findings],
            "overall_status": self.overall_status.value,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewerVerdict:
        payload = _payload(value, cls, "reviewer verdict")
        if not isinstance(payload["findings"], list):
            raise ReviewContractError("findings must be a list")
        payload["findings"] = [ReviewFinding.from_json_dict(item) for item in payload["findings"]]
        return cls(**payload)


@dataclass(frozen=True)
class FactCheckItem:
    claim_id: str
    materiality: Materiality
    status: CriterionStatus
    bibliography_status: CriterionStatus
    proposition_status: CriterionStatus
    locator_ids: list[str]
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _safe_id("claim_id", self.claim_id))
        object.__setattr__(self, "materiality", _enum(Materiality, "materiality", self.materiality))
        status = _enum(CriterionStatus, "status", self.status)
        bibliography = _enum(CriterionStatus, "bibliography_status", self.bibliography_status)
        proposition = _enum(CriterionStatus, "proposition_status", self.proposition_status)
        ranks = {
            CriterionStatus.FAIL: 4,
            CriterionStatus.UNVERIFIABLE: 3,
            CriterionStatus.LIMITED: 2,
            CriterionStatus.PASS: 1,
            CriterionStatus.NOT_APPLICABLE: 0,
        }
        expected = max((bibliography, proposition), key=ranks.__getitem__)
        if status is not expected:
            raise ReviewContractError("fact-check status must reflect bibliography and proposition support")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "bibliography_status", bibliography)
        object.__setattr__(self, "proposition_status", proposition)
        object.__setattr__(self, "locator_ids", _unique_strings("locator_ids", self.locator_ids))
        object.__setattr__(self, "message", _nonblank("message", self.message))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "materiality": self.materiality.value,
            "status": self.status.value,
            "bibliography_status": self.bibliography_status.value,
            "proposition_status": self.proposition_status.value,
            "locator_ids": list(self.locator_ids),
            "message": self.message,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> FactCheckItem:
        return cls(**_payload(value, cls, "fact check item"))


@dataclass(frozen=True)
class FactCheckReport:
    report_id: str
    run_id: str
    round_id: str
    case_id: str
    rubric_digest: str
    packet_digest: str
    items: list[FactCheckItem]
    created_at: str

    def __post_init__(self) -> None:
        for name in ("report_id", "run_id", "round_id", "case_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "packet_digest", _digest("packet_digest", self.packet_digest))
        items = [item if isinstance(item, FactCheckItem) else FactCheckItem.from_json_dict(item) for item in self.items]
        if not items:
            raise ReviewContractError("fact check items must not be empty")
        if len({item.claim_id for item in items}) != len(items):
            raise ReviewContractError("fact check claim IDs must be unique")
        object.__setattr__(self, "items", items)
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def blocking_claim_ids(self) -> tuple[str, ...]:
        return tuple(
            item.claim_id
            for item in self.items
            if item.materiality is Materiality.MATERIAL
            and item.status not in {CriterionStatus.PASS, CriterionStatus.NOT_APPLICABLE}
        )

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "case_id": self.case_id,
            "rubric_digest": self.rubric_digest,
            "packet_digest": self.packet_digest,
            "items": [item.to_json_dict() for item in self.items],
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> FactCheckReport:
        payload = _payload(value, cls, "fact check report")
        if not isinstance(payload["items"], list):
            raise ReviewContractError("items must be a list")
        payload["items"] = [FactCheckItem.from_json_dict(item) for item in payload["items"]]
        return cls(**payload)


@dataclass(frozen=True)
class ReviewCase:
    case_id: str
    run_id: str
    round_id: str
    reviewer_role: str
    criterion_ids: list[str]
    packet_id: str
    packet_digest: str
    state: ReviewCaseState
    assigned_task_id: str
    attempt_count: int
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        for name in ("case_id", "run_id", "round_id", "reviewer_role", "packet_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "criterion_ids", _unique_strings("criterion_ids", self.criterion_ids, nonempty=True))
        object.__setattr__(self, "packet_digest", _digest("packet_digest", self.packet_digest))
        state = _enum(ReviewCaseState, "case state", self.state)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "attempt_count", _nonnegative_integer("attempt_count", self.attempt_count))
        if state is ReviewCaseState.PREPARED:
            if self.assigned_task_id:
                raise ReviewContractError("prepared case must not have assigned_task_id")
        elif state in {ReviewCaseState.ASSIGNED, ReviewCaseState.SUBMITTED, ReviewCaseState.FAILED}:
            object.__setattr__(self, "assigned_task_id", _safe_id("assigned_task_id", self.assigned_task_id))
        elif self.assigned_task_id:
            object.__setattr__(self, "assigned_task_id", _safe_id("assigned_task_id", self.assigned_task_id))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))
        object.__setattr__(self, "updated_at", _timestamp("updated_at", self.updated_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "reviewer_role": self.reviewer_role,
            "criterion_ids": list(self.criterion_ids),
            "packet_id": self.packet_id,
            "packet_digest": self.packet_digest,
            "state": self.state.value,
            "assigned_task_id": self.assigned_task_id,
            "attempt_count": self.attempt_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewCase:
        return cls(**_payload(value, cls, "review case"))


@dataclass(frozen=True)
class ReviewRound:
    round_id: str
    run_id: str
    round_number: int
    rubric_id: str
    rubric_digest: str
    state: ReviewRoundState
    case_ids: list[str]
    deterministic_results: list[DeterministicCheckResult]
    blocked_roles: list[str]
    prior_round_id: str
    blocking_signature: str
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        for name in ("round_id", "run_id", "rubric_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        round_number = _positive_integer("round_number", self.round_number)
        if round_number > 3:
            raise ReviewContractError("round_number must not exceed 3")
        object.__setattr__(self, "round_number", round_number)
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "state", _enum(ReviewRoundState, "round state", self.state))
        object.__setattr__(self, "case_ids", _unique_strings("case_ids", self.case_ids))
        results = [
            item if isinstance(item, DeterministicCheckResult) else DeterministicCheckResult.from_json_dict(item)
            for item in self.deterministic_results
        ]
        if len({item.check_id for item in results}) != len(results):
            raise ReviewContractError("deterministic check IDs must be unique")
        object.__setattr__(self, "deterministic_results", results)
        object.__setattr__(self, "blocked_roles", _unique_strings("blocked_roles", self.blocked_roles))
        if round_number == 1 and self.prior_round_id:
            raise ReviewContractError("round 1 must not reference a prior round")
        if round_number > 1:
            object.__setattr__(self, "prior_round_id", _safe_id("prior_round_id", self.prior_round_id))
        object.__setattr__(self, "blocking_signature", _digest("blocking_signature", self.blocking_signature, allow_blank=True))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))
        object.__setattr__(self, "updated_at", _timestamp("updated_at", self.updated_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "run_id": self.run_id,
            "round_number": self.round_number,
            "rubric_id": self.rubric_id,
            "rubric_digest": self.rubric_digest,
            "state": self.state.value,
            "case_ids": list(self.case_ids),
            "deterministic_results": [item.to_json_dict() for item in self.deterministic_results],
            "blocked_roles": list(self.blocked_roles),
            "prior_round_id": self.prior_round_id,
            "blocking_signature": self.blocking_signature,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewRound:
        payload = _payload(value, cls, "review round")
        if not isinstance(payload["deterministic_results"], list):
            raise ReviewContractError("deterministic_results must be a list")
        payload["deterministic_results"] = [
            DeterministicCheckResult.from_json_dict(item)
            for item in payload["deterministic_results"]
        ]
        return cls(**payload)


@dataclass(frozen=True)
class ReviewDisagreement:
    disagreement_id: str
    criterion_id: str
    verdict_ids: list[str]
    material: bool
    reason: str
    resolved: bool
    arbitration_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "disagreement_id", _safe_id("disagreement_id", self.disagreement_id))
        object.__setattr__(self, "criterion_id", _safe_id("criterion_id", self.criterion_id))
        object.__setattr__(self, "verdict_ids", _unique_strings("verdict_ids", self.verdict_ids, nonempty=True))
        reason = _nonblank("reason", self.reason)
        if (
            len(self.verdict_ids) < 2
            and "low_novelty_confidence" not in reason.split(",")
        ):
            raise ReviewContractError("disagreement requires at least two verdict IDs")
        if type(self.material) is not bool or type(self.resolved) is not bool:
            raise ReviewContractError("material and resolved must be booleans")
        object.__setattr__(self, "reason", reason)
        if self.resolved:
            object.__setattr__(self, "arbitration_id", _safe_id("arbitration_id", self.arbitration_id))
        elif self.arbitration_id:
            raise ReviewContractError("unresolved disagreement must not have arbitration_id")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "disagreement_id": self.disagreement_id,
            "criterion_id": self.criterion_id,
            "verdict_ids": list(self.verdict_ids),
            "material": self.material,
            "reason": self.reason,
            "resolved": self.resolved,
            "arbitration_id": self.arbitration_id,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewDisagreement:
        return cls(**_payload(value, cls, "review disagreement"))


@dataclass(frozen=True)
class ReviewPanelResult:
    panel_id: str
    run_id: str
    round_id: str
    rubric_digest: str
    deterministic_check_ids: list[str]
    verdict_ids: list[str]
    fact_report_id: str
    blocking_criterion_ids: list[str]
    warning_ids: list[str]
    disagreements: list[ReviewDisagreement]
    disposition: str
    created_at: str

    def __post_init__(self) -> None:
        for name in ("panel_id", "run_id", "round_id", "fact_report_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "deterministic_check_ids", _unique_strings("deterministic_check_ids", self.deterministic_check_ids))
        object.__setattr__(self, "verdict_ids", _unique_strings("verdict_ids", self.verdict_ids, nonempty=True))
        object.__setattr__(self, "blocking_criterion_ids", _unique_strings("blocking_criterion_ids", self.blocking_criterion_ids))
        object.__setattr__(self, "warning_ids", _unique_strings("warning_ids", self.warning_ids))
        disagreements = [
            item if isinstance(item, ReviewDisagreement) else ReviewDisagreement.from_json_dict(item)
            for item in self.disagreements
        ]
        if len({item.disagreement_id for item in disagreements}) != len(disagreements):
            raise ReviewContractError("disagreement IDs must be unique")
        object.__setattr__(self, "disagreements", disagreements)
        if self.disposition not in _PANEL_DISPOSITIONS:
            raise ReviewContractError("panel disposition is not supported")
        unresolved_material = [item for item in disagreements if item.material and not item.resolved]
        if self.disposition == "passed":
            if self.blocking_criterion_ids:
                raise ReviewContractError("passed panel must not have blocking criteria")
            if unresolved_material:
                raise ReviewContractError("passed panel cannot contain unresolved material disagreement")
        if self.disposition == "arbitration_required" and not unresolved_material:
            raise ReviewContractError("arbitration_required panel needs an unresolved material disagreement")
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "rubric_digest": self.rubric_digest,
            "deterministic_check_ids": list(self.deterministic_check_ids),
            "verdict_ids": list(self.verdict_ids),
            "fact_report_id": self.fact_report_id,
            "blocking_criterion_ids": list(self.blocking_criterion_ids),
            "warning_ids": list(self.warning_ids),
            "disagreements": [item.to_json_dict() for item in self.disagreements],
            "disposition": self.disposition,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewPanelResult:
        payload = _payload(value, cls, "review panel result")
        if not isinstance(payload["disagreements"], list):
            raise ReviewContractError("disagreements must be a list")
        payload["disagreements"] = [ReviewDisagreement.from_json_dict(item) for item in payload["disagreements"]]
        return cls(**payload)


@dataclass(frozen=True)
class ArbitrationVerdict:
    arbitration_id: str
    run_id: str
    round_id: str
    panel_id: str
    rubric_digest: str
    disagreement_ids: list[str]
    original_verdict_ids: list[str]
    packet_digests: list[str]
    criterion_statuses: dict[str, CriterionStatus]
    rationale: str
    unresolved_criterion_ids: list[str]
    created_at: str

    def __post_init__(self) -> None:
        for name in ("arbitration_id", "run_id", "round_id", "panel_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "disagreement_ids", _unique_strings("disagreement_ids", self.disagreement_ids, nonempty=True))
        object.__setattr__(self, "original_verdict_ids", _unique_strings("original_verdict_ids", self.original_verdict_ids, nonempty=True))
        packet_digests = [_digest("packet digest", item) for item in self.packet_digests]
        if len(packet_digests) != len(self.original_verdict_ids):
            raise ReviewContractError("packet_digests must align with original_verdict_ids")
        object.__setattr__(self, "packet_digests", packet_digests)
        if not isinstance(self.criterion_statuses, dict) or not self.criterion_statuses:
            raise ReviewContractError("criterion_statuses must be a nonempty object")
        statuses = {
            _safe_id("criterion_id", criterion_id): _enum(CriterionStatus, "criterion status", status)
            for criterion_id, status in self.criterion_statuses.items()
        }
        object.__setattr__(self, "criterion_statuses", statuses)
        object.__setattr__(self, "rationale", _nonblank("rationale", self.rationale))
        unresolved = _unique_strings("unresolved_criterion_ids", self.unresolved_criterion_ids)
        if not set(unresolved).issubset(statuses):
            raise ReviewContractError("unresolved criterion IDs must appear in criterion_statuses")
        object.__setattr__(self, "unresolved_criterion_ids", unresolved)
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "arbitration_id": self.arbitration_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "panel_id": self.panel_id,
            "rubric_digest": self.rubric_digest,
            "disagreement_ids": list(self.disagreement_ids),
            "original_verdict_ids": list(self.original_verdict_ids),
            "packet_digests": list(self.packet_digests),
            "criterion_statuses": {key: value.value for key, value in self.criterion_statuses.items()},
            "rationale": self.rationale,
            "unresolved_criterion_ids": list(self.unresolved_criterion_ids),
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ArbitrationVerdict:
        return cls(**_payload(value, cls, "arbitration verdict"))


@dataclass(frozen=True)
class FinalVerification:
    verification_id: str
    run_id: str
    round_id: str
    rubric_digest: str
    panel_digest: str
    artifact_versions: dict[str, int]
    artifact_digests: dict[str, str]
    required_verdict_ids: list[str]
    deterministic_results: list[DeterministicCheckResult]
    unresolved_warning_ids: list[str]
    unresolved_material_claim_ids: list[str]
    failure_signature: str
    package_allowed: bool
    created_by_event_id: str
    created_at: str

    def __post_init__(self) -> None:
        for name in ("verification_id", "run_id", "round_id", "created_by_event_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "panel_digest", _digest("panel_digest", self.panel_digest))
        if not isinstance(self.artifact_versions, dict) or not self.artifact_versions:
            raise ReviewContractError("artifact_versions must be a nonempty object")
        versions = {
            _safe_id("artifact ID", artifact_id): _positive_integer("artifact version", version)
            for artifact_id, version in self.artifact_versions.items()
        }
        if not isinstance(self.artifact_digests, dict) or set(self.artifact_digests) != set(versions):
            raise ReviewContractError("artifact_digests must exactly cover artifact_versions")
        digests = {
            _safe_id("artifact ID", artifact_id): _digest("artifact digest", digest)
            for artifact_id, digest in self.artifact_digests.items()
        }
        object.__setattr__(self, "artifact_versions", versions)
        object.__setattr__(self, "artifact_digests", digests)
        object.__setattr__(self, "required_verdict_ids", _unique_strings("required_verdict_ids", self.required_verdict_ids, nonempty=True))
        results = [
            item if isinstance(item, DeterministicCheckResult) else DeterministicCheckResult.from_json_dict(item)
            for item in self.deterministic_results
        ]
        if not results:
            raise ReviewContractError("deterministic_results must not be empty")
        if len({item.check_id for item in results}) != len(results):
            raise ReviewContractError("deterministic check IDs must be unique")
        object.__setattr__(self, "deterministic_results", results)
        object.__setattr__(self, "unresolved_warning_ids", _unique_strings("unresolved_warning_ids", self.unresolved_warning_ids))
        object.__setattr__(self, "unresolved_material_claim_ids", _unique_strings("unresolved_material_claim_ids", self.unresolved_material_claim_ids))
        if type(self.package_allowed) is not bool:
            raise ReviewContractError("package_allowed must be a boolean")
        failed_blocking = [
            item
            for item in results
            if item.blocking and item.status != CriterionStatus.PASS.value
        ]
        if self.package_allowed:
            if failed_blocking:
                raise ReviewContractError("package cannot be allowed with failed blocking deterministic conditions")
            if self.unresolved_material_claim_ids:
                raise ReviewContractError("package cannot be allowed with an unresolved material claim")
            if self.failure_signature:
                raise ReviewContractError("passing verification must not have failure_signature")
        else:
            object.__setattr__(self, "failure_signature", _digest("failure_signature", self.failure_signature))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "rubric_digest": self.rubric_digest,
            "panel_digest": self.panel_digest,
            "artifact_versions": dict(self.artifact_versions),
            "artifact_digests": dict(self.artifact_digests),
            "required_verdict_ids": list(self.required_verdict_ids),
            "deterministic_results": [item.to_json_dict() for item in self.deterministic_results],
            "unresolved_warning_ids": list(self.unresolved_warning_ids),
            "unresolved_material_claim_ids": list(self.unresolved_material_claim_ids),
            "failure_signature": self.failure_signature,
            "package_allowed": self.package_allowed,
            "created_by_event_id": self.created_by_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> FinalVerification:
        payload = _payload(value, cls, "final verification")
        if not isinstance(payload["deterministic_results"], list):
            raise ReviewContractError("deterministic_results must be a list")
        payload["deterministic_results"] = [
            DeterministicCheckResult.from_json_dict(item)
            for item in payload["deterministic_results"]
        ]
        return cls(**payload)


@dataclass(frozen=True)
class ReviewPreparation:
    run_id: str
    round_record: ReviewRound
    rubric: RubricDefinition
    deterministic_results: list[DeterministicCheckResult]
    ready_cases: list[ReviewCase]
    blocked_roles: list[str]
    revision_candidate_codes: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        round_record = self.round_record if isinstance(self.round_record, ReviewRound) else ReviewRound.from_json_dict(self.round_record)
        rubric = self.rubric if isinstance(self.rubric, RubricDefinition) else RubricDefinition.from_json_dict(self.rubric)
        if round_record.run_id != self.run_id or rubric.run_id != self.run_id:
            raise ReviewContractError("preparation records must belong to run_id")
        if round_record.rubric_id != rubric.rubric_id or round_record.rubric_digest != rubric.digest:
            raise ReviewContractError("review round must bind the exact rubric")
        object.__setattr__(self, "round_record", round_record)
        object.__setattr__(self, "rubric", rubric)
        results = [
            item if isinstance(item, DeterministicCheckResult) else DeterministicCheckResult.from_json_dict(item)
            for item in self.deterministic_results
        ]
        object.__setattr__(self, "deterministic_results", results)
        cases = [item if isinstance(item, ReviewCase) else ReviewCase.from_json_dict(item) for item in self.ready_cases]
        if any(item.run_id != self.run_id or item.round_id != round_record.round_id for item in cases):
            raise ReviewContractError("ready cases must belong to the prepared round")
        if len({item.case_id for item in cases}) != len(cases):
            raise ReviewContractError("ready case IDs must be unique")
        object.__setattr__(self, "ready_cases", cases)
        object.__setattr__(self, "blocked_roles", _unique_strings("blocked_roles", self.blocked_roles))
        object.__setattr__(self, "revision_candidate_codes", _unique_strings("revision_candidate_codes", self.revision_candidate_codes))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "round_record": self.round_record.to_json_dict(),
            "rubric": self.rubric.to_json_dict(),
            "deterministic_results": [item.to_json_dict() for item in self.deterministic_results],
            "ready_cases": [item.to_json_dict() for item in self.ready_cases],
            "blocked_roles": list(self.blocked_roles),
            "revision_candidate_codes": list(self.revision_candidate_codes),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ReviewPreparation:
        payload = _payload(value, cls, "review preparation")
        payload["round_record"] = ReviewRound.from_json_dict(payload["round_record"])
        payload["rubric"] = RubricDefinition.from_json_dict(payload["rubric"])
        if not isinstance(payload["deterministic_results"], list):
            raise ReviewContractError("deterministic_results must be a list")
        payload["deterministic_results"] = [
            DeterministicCheckResult.from_json_dict(item)
            for item in payload["deterministic_results"]
        ]
        if not isinstance(payload["ready_cases"], list):
            raise ReviewContractError("ready_cases must be a list")
        payload["ready_cases"] = [ReviewCase.from_json_dict(item) for item in payload["ready_cases"]]
        return cls(**payload)
