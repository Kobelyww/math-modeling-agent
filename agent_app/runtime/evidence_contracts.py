from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHECK_STATUSES = frozenset(
    {"pass", "fail", "limited", "unverifiable", "not_applicable"}
)
_NUMERIC_TYPES = frozenset({"decimal", "float", "integer"})
_DATA_TYPES = frozenset({*_NUMERIC_TYPES, "text", "boolean", "category"})
_COMPARISON_RULES = frozenset(
    {"exact", "display_rounding", "absolute_tolerance", "relative_tolerance"}
)


class EvidenceContractError(ValueError):
    pass


class EvidenceSource(str, Enum):
    ARTIFACT = "artifact"
    SOURCE_SNAPSHOT = "source_snapshot"


class LocatorKind(str, Enum):
    CSV_CELL = "csv_cell"
    JSON_POINTER = "json_pointer"
    MARKDOWN_BLOCK = "markdown_block"
    FORMULA_ID = "formula_id"
    TABLE_ID = "table_id"
    FIGURE_ID = "figure_id"
    CODE_SPAN = "code_span"
    SOURCE_SPAN = "source_span"


_SELECTOR_FIELDS: dict[LocatorKind, dict[str, type]] = {
    LocatorKind.CSV_CELL: {
        "row_key_column": str,
        "row_key": str,
        "column": str,
    },
    LocatorKind.JSON_POINTER: {"pointer": str},
    LocatorKind.MARKDOWN_BLOCK: {"heading": str, "paragraph_index": int},
    LocatorKind.FORMULA_ID: {"id": str},
    LocatorKind.TABLE_ID: {"id": str},
    LocatorKind.FIGURE_ID: {"id": str},
    LocatorKind.CODE_SPAN: {"start_line": int, "end_line": int},
    LocatorKind.SOURCE_SPAN: {"start": int, "end": int},
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _payload(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceContractError(f"{label} must be an object")
    expected = {item.name for item in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise EvidenceContractError(f"{label} is missing fields: {', '.join(missing)}")
    if unknown:
        raise EvidenceContractError(f"{label} contains unknown fields: {', '.join(unknown)}")
    return dict(value)


def _safe_id(name: str, value: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise EvidenceContractError(f"{name} must be a safe nonblank identifier")
    return value


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceContractError(f"{name} must be nonblank")
    return value.strip()


def _digest(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise EvidenceContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EvidenceContractError(f"{name} must be a positive integer")
    return value


def _optional_nonnegative_integer(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvidenceContractError(f"{name} must be a nonnegative integer or null")
    return value


def _safe_path(name: str, value: Path | str) -> Path:
    if not isinstance(value, (Path, str)):
        raise EvidenceContractError(f"{name} must be a relative path within the run")
    path = Path(value)
    if path.is_absolute() or path == Path(".") or ".." in path.parts:
        raise EvidenceContractError(f"{name} must be a relative path within the run")
    if ".runtime" in path.parts:
        raise EvidenceContractError(f"{name} must reference a public run artifact")
    return path


def _unique_strings(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    if not isinstance(values, list):
        raise EvidenceContractError(f"{name} must be a list")
    normalized = [_nonblank(name, value) for value in values]
    if nonempty and not normalized:
        raise EvidenceContractError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise EvidenceContractError(f"{name} must contain unique values")
    return normalized


def _timestamp(name: str, value: str) -> str:
    value = _nonblank(name, value)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise EvidenceContractError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.utcoffset() is None:
        raise EvidenceContractError(f"{name} must include a timezone")
    return value


def _canonical_uri(value: str) -> str:
    value = _nonblank("canonical_uri", value)
    if not (value.startswith("https://") or value.startswith("doi:")):
        raise EvidenceContractError("canonical_uri must use HTTPS or DOI")
    return value


def _selector(kind: LocatorKind, value: dict[str, Any]) -> dict[str, str | int]:
    if not isinstance(value, dict):
        raise EvidenceContractError("selector must be an object")
    expected = _SELECTOR_FIELDS[kind]
    if set(value) != set(expected):
        raise EvidenceContractError(
            f"selector for {kind.value} must contain exactly: {', '.join(expected)}"
        )
    normalized: dict[str, str | int] = {}
    for name, expected_type in expected.items():
        item = value[name]
        if expected_type is int:
            if isinstance(item, bool) or not isinstance(item, int):
                raise EvidenceContractError(f"selector {name} must be an integer")
            normalized[name] = item
        else:
            normalized[name] = _nonblank(f"selector {name}", item)
    if kind is LocatorKind.MARKDOWN_BLOCK and normalized["paragraph_index"] < 0:
        raise EvidenceContractError("selector paragraph_index must be nonnegative")
    if kind is LocatorKind.CODE_SPAN:
        start_line = int(normalized["start_line"])
        end_line = int(normalized["end_line"])
        if start_line < 1 or end_line < start_line:
            raise EvidenceContractError("selector code line range is invalid")
    if kind is LocatorKind.SOURCE_SPAN:
        start = int(normalized["start"])
        end = int(normalized["end"])
        if start < 0 or end <= start:
            raise EvidenceContractError("selector source span is invalid")
    return normalized


def _contract_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value.to_json_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvidenceLocator:
    locator_id: str
    source_type: EvidenceSource
    locator_kind: LocatorKind
    selector: dict[str, str | int]
    artifact_id: str
    logical_path: Path | None
    artifact_version: int | None
    artifact_digest: str
    source_snapshot_id: str
    source_digest: str
    canonical_uri: str
    unit: str
    display_precision: int | None
    evidence_role: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "locator_id", _safe_id("locator_id", self.locator_id))
        try:
            source_type = EvidenceSource(self.source_type)
            locator_kind = LocatorKind(self.locator_kind)
        except ValueError as exc:
            raise EvidenceContractError("invalid evidence source or locator kind") from exc
        object.__setattr__(self, "source_type", source_type)
        object.__setattr__(self, "locator_kind", locator_kind)
        object.__setattr__(self, "selector", _selector(locator_kind, self.selector))
        object.__setattr__(
            self,
            "display_precision",
            _optional_nonnegative_integer("display_precision", self.display_precision),
        )
        if not isinstance(self.unit, str):
            raise EvidenceContractError("unit must be a string")
        object.__setattr__(self, "evidence_role", _nonblank("evidence_role", self.evidence_role))

        if source_type is EvidenceSource.ARTIFACT:
            if locator_kind is LocatorKind.SOURCE_SPAN:
                raise EvidenceContractError("artifact locator cannot use a source span selector")
            object.__setattr__(self, "artifact_id", _safe_id("artifact identity", self.artifact_id))
            if self.logical_path is None:
                raise EvidenceContractError("artifact identity requires logical_path")
            object.__setattr__(self, "logical_path", _safe_path("logical_path", self.logical_path))
            object.__setattr__(
                self,
                "artifact_version",
                _positive_integer("artifact_version", self.artifact_version),
            )
            object.__setattr__(
                self,
                "artifact_digest",
                _digest("artifact_digest", self.artifact_digest),
            )
            if self.source_snapshot_id or self.source_digest or self.canonical_uri:
                raise EvidenceContractError("artifact locator must not contain source identity")
        else:
            if locator_kind not in {
                LocatorKind.SOURCE_SPAN,
                LocatorKind.MARKDOWN_BLOCK,
                LocatorKind.TABLE_ID,
                LocatorKind.FIGURE_ID,
            }:
                raise EvidenceContractError("source locator kind is not supported")
            object.__setattr__(
                self,
                "source_snapshot_id",
                _safe_id("source identity", self.source_snapshot_id),
            )
            object.__setattr__(self, "source_digest", _digest("source_digest", self.source_digest))
            object.__setattr__(self, "canonical_uri", _canonical_uri(self.canonical_uri))
            if self.artifact_id or self.logical_path is not None or self.artifact_version is not None or self.artifact_digest:
                raise EvidenceContractError("source locator must not contain artifact identity")

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "locator_id": self.locator_id,
            "source_type": self.source_type.value,
            "locator_kind": self.locator_kind.value,
            "selector": dict(self.selector),
            "artifact_id": self.artifact_id,
            "logical_path": self.logical_path.as_posix() if self.logical_path is not None else None,
            "artifact_version": self.artifact_version,
            "artifact_digest": self.artifact_digest,
            "source_snapshot_id": self.source_snapshot_id,
            "source_digest": self.source_digest,
            "canonical_uri": self.canonical_uri,
            "unit": self.unit,
            "display_precision": self.display_precision,
            "evidence_role": self.evidence_role,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> EvidenceLocator:
        payload = _payload(value, cls, "evidence locator")
        logical_path = payload["logical_path"]
        if logical_path is not None:
            if not isinstance(logical_path, str):
                raise EvidenceContractError("logical_path must be a string or null")
            payload["logical_path"] = Path(logical_path)
        return cls(**payload)


@dataclass(frozen=True)
class FrozenResultCell:
    cell_id: str
    result_set_id: str
    artifact_id: str
    artifact_version: int
    artifact_digest: str
    table_id: str
    row_key: str
    column: str
    canonical_value: str
    data_type: str
    unit: str
    display_precision: int | None
    comparison_rule: str

    def __post_init__(self) -> None:
        for name in ("cell_id", "result_set_id", "artifact_id", "table_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "artifact_version", _positive_integer("artifact_version", self.artifact_version))
        object.__setattr__(self, "artifact_digest", _digest("artifact_digest", self.artifact_digest))
        object.__setattr__(self, "row_key", _nonblank("row_key", self.row_key))
        object.__setattr__(self, "column", _nonblank("column", self.column))
        object.__setattr__(self, "canonical_value", _nonblank("canonical_value", self.canonical_value))
        if self.data_type not in _DATA_TYPES:
            raise EvidenceContractError("data_type is not supported")
        if not isinstance(self.unit, str):
            raise EvidenceContractError("unit must be a string")
        object.__setattr__(
            self,
            "display_precision",
            _optional_nonnegative_integer("display_precision", self.display_precision),
        )
        if self.comparison_rule not in _COMPARISON_RULES:
            raise EvidenceContractError("comparison_rule is not supported")
        if self.data_type in _NUMERIC_TYPES:
            try:
                numeric = Decimal(self.canonical_value)
            except InvalidOperation as exc:
                raise EvidenceContractError("canonical_value must be a finite decimal") from exc
            if not numeric.is_finite():
                raise EvidenceContractError("canonical_value must be a finite decimal")
            if self.data_type == "integer" and numeric != numeric.to_integral_value():
                raise EvidenceContractError("integer canonical_value must be integral")

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "result_set_id": self.result_set_id,
            "artifact_id": self.artifact_id,
            "artifact_version": self.artifact_version,
            "artifact_digest": self.artifact_digest,
            "table_id": self.table_id,
            "row_key": self.row_key,
            "column": self.column,
            "canonical_value": self.canonical_value,
            "data_type": self.data_type,
            "unit": self.unit,
            "display_precision": self.display_precision,
            "comparison_rule": self.comparison_rule,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> FrozenResultCell:
        return cls(**_payload(value, cls, "frozen result cell"))


@dataclass(frozen=True)
class SourceSnapshot:
    snapshot_id: str
    run_id: str
    source_id: str
    canonical_uri: str
    title: str
    authors: list[str]
    year: int
    content_digest: str
    retrieved_at: str

    def __post_init__(self) -> None:
        for name in ("snapshot_id", "run_id", "source_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "canonical_uri", _canonical_uri(self.canonical_uri))
        object.__setattr__(self, "title", _nonblank("title", self.title))
        object.__setattr__(self, "authors", _unique_strings("authors", self.authors, nonempty=True))
        if isinstance(self.year, bool) or not isinstance(self.year, int) or not 1000 <= self.year <= 9999:
            raise EvidenceContractError("year must be a four-digit integer")
        object.__setattr__(self, "content_digest", _digest("content_digest", self.content_digest))
        object.__setattr__(self, "retrieved_at", _timestamp("retrieved_at", self.retrieved_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "run_id": self.run_id,
            "source_id": self.source_id,
            "canonical_uri": self.canonical_uri,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "content_digest": self.content_digest,
            "retrieved_at": self.retrieved_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SourceSnapshot:
        return cls(**_payload(value, cls, "source snapshot"))


@dataclass(frozen=True)
class EvidencePacket:
    packet_id: str
    run_id: str
    round_id: str
    case_id: str
    reviewer_role: str
    rubric_digest: str
    criterion_ids: list[str]
    locators: list[EvidenceLocator]
    frozen_cells: list[FrozenResultCell]
    claim_ids: list[str]
    excerpts: dict[str, str]
    token_budget: int
    created_by_event_id: str
    created_at: str

    def __post_init__(self) -> None:
        for name in ("packet_id", "run_id", "round_id", "case_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(self, "reviewer_role", _safe_id("reviewer_role", self.reviewer_role))
        object.__setattr__(self, "rubric_digest", _digest("rubric_digest", self.rubric_digest))
        object.__setattr__(self, "criterion_ids", _unique_strings("criterion_ids", self.criterion_ids, nonempty=True))
        locators = [
            item if isinstance(item, EvidenceLocator) else EvidenceLocator.from_json_dict(item)
            for item in self.locators
        ]
        if len({item.locator_id for item in locators}) != len(locators):
            raise EvidenceContractError("locator IDs must be unique")
        object.__setattr__(self, "locators", locators)
        cells = [
            item if isinstance(item, FrozenResultCell) else FrozenResultCell.from_json_dict(item)
            for item in self.frozen_cells
        ]
        if len({item.cell_id for item in cells}) != len(cells):
            raise EvidenceContractError("frozen cell IDs must be unique")
        object.__setattr__(self, "frozen_cells", cells)
        object.__setattr__(self, "claim_ids", _unique_strings("claim_ids", self.claim_ids))
        if not isinstance(self.excerpts, dict):
            raise EvidenceContractError("excerpts must be an object")
        locator_ids = {item.locator_id for item in locators}
        if not set(self.excerpts).issubset(locator_ids):
            raise EvidenceContractError("excerpt keys must reference packet locator IDs")
        normalized_excerpts = {
            _safe_id("excerpt locator ID", key): _nonblank("excerpt", value)
            for key, value in self.excerpts.items()
        }
        object.__setattr__(self, "excerpts", normalized_excerpts)
        object.__setattr__(self, "token_budget", _positive_integer("token_budget", self.token_budget))
        object.__setattr__(self, "created_by_event_id", _safe_id("created_by_event_id", self.created_by_event_id))
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "run_id": self.run_id,
            "round_id": self.round_id,
            "case_id": self.case_id,
            "reviewer_role": self.reviewer_role,
            "rubric_digest": self.rubric_digest,
            "criterion_ids": list(self.criterion_ids),
            "locators": [item.to_json_dict() for item in self.locators],
            "frozen_cells": [item.to_json_dict() for item in self.frozen_cells],
            "claim_ids": list(self.claim_ids),
            "excerpts": dict(self.excerpts),
            "token_budget": self.token_budget,
            "created_by_event_id": self.created_by_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> EvidencePacket:
        payload = _payload(value, cls, "evidence packet")
        if not isinstance(payload["locators"], list):
            raise EvidenceContractError("locators must be a list")
        if not isinstance(payload["frozen_cells"], list):
            raise EvidenceContractError("frozen_cells must be a list")
        payload["locators"] = [EvidenceLocator.from_json_dict(item) for item in payload["locators"]]
        payload["frozen_cells"] = [FrozenResultCell.from_json_dict(item) for item in payload["frozen_cells"]]
        return cls(**payload)


@dataclass(frozen=True)
class DeterministicCheckResult:
    check_id: str
    criterion_id: str
    status: str
    blocking: bool
    expected_value: str
    observed_value: str
    comparison_rule: str
    locator_ids: list[str]
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "check_id", _safe_id("check_id", self.check_id))
        object.__setattr__(self, "criterion_id", _safe_id("criterion_id", self.criterion_id))
        status = getattr(self.status, "value", self.status)
        if status not in _CHECK_STATUSES:
            raise EvidenceContractError("status is not a recognized criterion status")
        object.__setattr__(self, "status", status)
        if type(self.blocking) is not bool:
            raise EvidenceContractError("blocking must be a boolean")
        for name in ("expected_value", "observed_value"):
            if not isinstance(getattr(self, name), str):
                raise EvidenceContractError(f"{name} must be a string")
        object.__setattr__(self, "comparison_rule", _nonblank("comparison_rule", self.comparison_rule))
        object.__setattr__(self, "locator_ids", _unique_strings("locator_ids", self.locator_ids))
        message = _nonblank("message", self.message)
        if len(message) > 4000:
            raise EvidenceContractError("message must not exceed 4000 characters")
        object.__setattr__(self, "message", message)

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "criterion_id": self.criterion_id,
            "status": self.status,
            "blocking": self.blocking,
            "expected_value": self.expected_value,
            "observed_value": self.observed_value,
            "comparison_rule": self.comparison_rule,
            "locator_ids": list(self.locator_ids),
            "message": self.message,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> DeterministicCheckResult:
        return cls(**_payload(value, cls, "deterministic check result"))
