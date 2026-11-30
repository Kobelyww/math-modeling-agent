from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NUMERIC_RANGE_DASH = re.compile(
    r"(?<=\d)\s*(?:--|[-\u2012\u2013\u2014\u2212])\s*(?=\d)"
)
_NUMERIC_MINUS_SIGN = re.compile(r"(?<!\d)\u2212(?=\d)")
_EXPERIMENT_RELATIONS = frozenset({"supports", "limits", "falsifies"})


class PaperContractError(ValueError):
    pass


class SectionKind(str, Enum):
    TITLE = "title"
    ABSTRACT = "abstract"
    BACKGROUND = "background"
    PROBLEM_RESTATEMENT = "problem_restatement"
    GLOBAL_ANALYSIS = "global_analysis"
    ASSUMPTIONS = "assumptions"
    SYMBOLS = "symbols"
    SUBPROBLEM = "subproblem"
    CROSS_PROBLEM_RESULTS = "cross_problem_results"
    ROBUSTNESS = "robustness"
    MODEL_EVALUATION = "model_evaluation"
    LIMITATIONS = "limitations"
    REFERENCES = "references"
    CONCLUSION = "conclusion"


class SectionState(str, Enum):
    ASSIGNED = "assigned"
    DRAFT = "draft"
    REVIEWED = "reviewed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    STALE = "stale"


GENERATION_DEPENDENCIES: dict[SectionKind, tuple[str, ...]] = {
    SectionKind.SUBPROBLEM: ("frozen_result", "model_contract"),
    SectionKind.SYMBOLS: ("all_symbol_deltas",),
    SectionKind.CONCLUSION: ("verified_claim_map", "all_subproblem_sections"),
    SectionKind.ABSTRACT: ("accepted_conclusion",),
}

_EARLY_SECTION_KINDS = frozenset(
    {
        SectionKind.TITLE,
        SectionKind.BACKGROUND,
        SectionKind.PROBLEM_RESTATEMENT,
        SectionKind.GLOBAL_ANALYSIS,
        SectionKind.ASSUMPTIONS,
    }
)

_DISPLAY_RANK = {
    SectionKind.TITLE: 0,
    SectionKind.ABSTRACT: 1,
    SectionKind.BACKGROUND: 2,
    SectionKind.PROBLEM_RESTATEMENT: 3,
    SectionKind.GLOBAL_ANALYSIS: 4,
    SectionKind.ASSUMPTIONS: 5,
    SectionKind.SYMBOLS: 6,
    SectionKind.SUBPROBLEM: 7,
    SectionKind.CROSS_PROBLEM_RESULTS: 8,
    SectionKind.ROBUSTNESS: 9,
    SectionKind.MODEL_EVALUATION: 10,
    SectionKind.LIMITATIONS: 11,
    SectionKind.REFERENCES: 12,
    SectionKind.CONCLUSION: 13,
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _contract_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value.to_json_dict()).encode("utf-8")).hexdigest()


def _payload(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PaperContractError(f"{label} must be an object")
    expected = {item.name for item in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise PaperContractError(f"{label} is missing fields: {', '.join(missing)}")
    if unknown:
        raise PaperContractError(f"{label} contains unknown fields: {', '.join(unknown)}")
    return dict(value)


def _safe_id(name: str, value: str, *, allow_blank: bool = False) -> str:
    if allow_blank and value == "":
        return value
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise PaperContractError(f"{name} must be a safe nonblank identifier")
    return value


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PaperContractError(f"{name} must be nonblank")
    return value.strip()


def _locked_token_present(markdown: str, token: str) -> bool:
    if token in markdown:
        return True
    normalized_token = _NUMERIC_MINUS_SIGN.sub(
        "-",
        _NUMERIC_RANGE_DASH.sub("--", token),
    )
    normalized_markdown = _NUMERIC_MINUS_SIGN.sub(
        "-",
        _NUMERIC_RANGE_DASH.sub("--", markdown),
    )
    return normalized_token in normalized_markdown


def _digest(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise PaperContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PaperContractError(f"{name} must be a positive integer")
    return value


def _enum(enum_type: type[Enum], name: str, value: Any):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise PaperContractError(f"invalid {name}") from exc


def _unique_strings(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    if not isinstance(values, list):
        raise PaperContractError(f"{name} must be a list")
    normalized = [_nonblank(name, value) for value in values]
    if nonempty and not normalized:
        raise PaperContractError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise PaperContractError(f"{name} must contain unique values")
    return normalized


def _identifier_list(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    normalized = _unique_strings(name, values, nonempty=nonempty)
    for value in normalized:
        _safe_id(name, value)
    return normalized


def _section_path(value: Path | str) -> Path:
    if not isinstance(value, (Path, str)):
        raise PaperContractError("logical_path must be within paper/sections")
    path = Path(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or len(path.parts) < 3
        or path.parts[:2] != ("paper", "sections")
        or path.suffix.lower() != ".md"
    ):
        raise PaperContractError("logical_path must be a Markdown file within paper/sections")
    return path


def _paper_path(name: str, value: Path | str, suffix: str) -> Path:
    if not isinstance(value, (Path, str)):
        raise PaperContractError(f"{name} must be a relative paper path")
    path = Path(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or path.parts[0] != "paper"
        or path.suffix.lower() != suffix
    ):
        raise PaperContractError(f"{name} must be a relative paper path ending in {suffix}")
    return path


def _version_map(
    name: str,
    value: dict[str, int],
    *,
    exact_ids: list[str] | None = None,
) -> dict[str, int]:
    if not isinstance(value, dict):
        raise PaperContractError(f"{name} must be an object")
    if exact_ids is not None and set(value) != set(exact_ids):
        raise PaperContractError(f"{name} must exactly cover source_artifact_ids")
    normalized: dict[str, int] = {}
    for artifact_id, version in value.items():
        normalized[_safe_id(f"{name} artifact ID", artifact_id)] = _positive_integer(
            f"{name} version", version
        )
    return normalized


def _timestamp(name: str, value: str) -> str:
    value = _nonblank(name, value)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise PaperContractError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.utcoffset() is None:
        raise PaperContractError(f"{name} must include a timezone")
    return value


def _normalize_section_identity(
    kind: SectionKind,
    subproblem_id: str,
    claim_ids: list[str],
) -> str:
    if kind is SectionKind.SUBPROBLEM:
        return _safe_id("subproblem_id", subproblem_id)
    if subproblem_id:
        raise PaperContractError("subproblem_id is only valid for subproblem sections")
    if kind in _EARLY_SECTION_KINDS and claim_ids:
        raise PaperContractError("early sections cannot contain result claims")
    return ""


@dataclass(frozen=True)
class SectionArtifact:
    section_id: str
    kind: SectionKind
    subproblem_id: str
    logical_path: Path
    version: int
    digest: str
    source_artifact_ids: list[str]
    source_versions: dict[str, int]
    claim_ids: list[str]
    symbol_ids: list[str]
    citation_ids: list[str]
    formula_ids: list[str]
    table_ids: list[str]
    figure_ids: list[str]
    locked_tokens: list[str]
    writer_role: str
    created_by_event_id: str
    state: SectionState
    model_route: str
    review_finding_ids: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "section_id", _safe_id("section_id", self.section_id))
        kind = _enum(SectionKind, "section kind", self.kind)
        object.__setattr__(self, "kind", kind)
        claim_ids = _identifier_list("claim_ids", self.claim_ids)
        object.__setattr__(self, "claim_ids", claim_ids)
        object.__setattr__(
            self,
            "subproblem_id",
            _normalize_section_identity(kind, self.subproblem_id, claim_ids),
        )
        object.__setattr__(self, "logical_path", _section_path(self.logical_path))
        object.__setattr__(self, "version", _positive_integer("version", self.version))
        object.__setattr__(self, "digest", _digest("digest", self.digest))
        source_ids = _identifier_list(
            "source_artifact_ids", self.source_artifact_ids, nonempty=True
        )
        object.__setattr__(self, "source_artifact_ids", source_ids)
        object.__setattr__(
            self,
            "source_versions",
            _version_map("source_versions", self.source_versions, exact_ids=source_ids),
        )
        if kind is SectionKind.ABSTRACT:
            if not claim_ids:
                raise PaperContractError("abstract must reference current verified claims")
        for field_name in (
            "symbol_ids",
            "citation_ids",
            "formula_ids",
            "table_ids",
            "figure_ids",
            "review_finding_ids",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier_list(field_name, getattr(self, field_name)),
            )
        object.__setattr__(
            self,
            "locked_tokens",
            _unique_strings("locked_tokens", self.locked_tokens),
        )
        object.__setattr__(
            self,
            "writer_role",
            _safe_id("writer_role", self.writer_role),
        )
        object.__setattr__(
            self,
            "created_by_event_id",
            _safe_id("created_by_event_id", self.created_by_event_id),
        )
        object.__setattr__(
            self,
            "state",
            _enum(SectionState, "section state", self.state),
        )
        object.__setattr__(self, "model_route", _nonblank("model_route", self.model_route))

    @property
    def contract_digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "kind": self.kind.value,
            "subproblem_id": self.subproblem_id,
            "logical_path": self.logical_path.as_posix(),
            "version": self.version,
            "digest": self.digest,
            "source_artifact_ids": list(self.source_artifact_ids),
            "source_versions": dict(self.source_versions),
            "claim_ids": list(self.claim_ids),
            "symbol_ids": list(self.symbol_ids),
            "citation_ids": list(self.citation_ids),
            "formula_ids": list(self.formula_ids),
            "table_ids": list(self.table_ids),
            "figure_ids": list(self.figure_ids),
            "locked_tokens": list(self.locked_tokens),
            "writer_role": self.writer_role,
            "created_by_event_id": self.created_by_event_id,
            "state": self.state.value,
            "model_route": self.model_route,
            "review_finding_ids": list(self.review_finding_ids),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SectionArtifact:
        return cls(**_payload(value, cls, "section artifact"))


@dataclass(frozen=True)
class SectionAssignment:
    assignment_id: str
    run_id: str
    section_id: str
    kind: SectionKind
    subproblem_id: str
    logical_path: Path
    source_artifact_ids: list[str]
    source_versions: dict[str, int]
    required_inputs: list[str]
    writer_role: str
    created_by_event_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "assignment_id",
            _safe_id("assignment_id", self.assignment_id),
        )
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        object.__setattr__(self, "section_id", _safe_id("section_id", self.section_id))
        kind = _enum(SectionKind, "section kind", self.kind)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(
            self,
            "subproblem_id",
            _normalize_section_identity(kind, self.subproblem_id, []),
        )
        object.__setattr__(self, "logical_path", _section_path(self.logical_path))
        source_ids = _identifier_list(
            "source_artifact_ids", self.source_artifact_ids, nonempty=True
        )
        object.__setattr__(self, "source_artifact_ids", source_ids)
        object.__setattr__(
            self,
            "source_versions",
            _version_map("source_versions", self.source_versions, exact_ids=source_ids),
        )
        required_inputs = _unique_strings("required_inputs", self.required_inputs)
        required_dependencies = set(GENERATION_DEPENDENCIES.get(kind, ()))
        if not required_dependencies <= set(required_inputs):
            raise PaperContractError(
                "required_inputs must include all section generation dependencies"
            )
        object.__setattr__(self, "required_inputs", required_inputs)
        object.__setattr__(
            self,
            "writer_role",
            _safe_id("writer_role", self.writer_role),
        )
        object.__setattr__(
            self,
            "created_by_event_id",
            _safe_id("created_by_event_id", self.created_by_event_id),
        )

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "assignment_id": self.assignment_id,
            "run_id": self.run_id,
            "section_id": self.section_id,
            "kind": self.kind.value,
            "subproblem_id": self.subproblem_id,
            "logical_path": self.logical_path.as_posix(),
            "source_artifact_ids": list(self.source_artifact_ids),
            "source_versions": dict(self.source_versions),
            "required_inputs": list(self.required_inputs),
            "writer_role": self.writer_role,
            "created_by_event_id": self.created_by_event_id,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SectionAssignment:
        return cls(**_payload(value, cls, "section assignment"))


@dataclass(frozen=True)
class SectionSubmission:
    assignment_id: str
    section_id: str
    writer_role: str
    source_versions: dict[str, int]
    markdown: str
    claim_ids: list[str]
    symbol_ids: list[str]
    citation_ids: list[str]
    formula_ids: list[str]
    table_ids: list[str]
    figure_ids: list[str]
    locked_tokens: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "assignment_id",
            _safe_id("assignment_id", self.assignment_id),
        )
        object.__setattr__(self, "section_id", _safe_id("section_id", self.section_id))
        object.__setattr__(
            self,
            "writer_role",
            _safe_id("writer_role", self.writer_role),
        )
        object.__setattr__(
            self,
            "source_versions",
            _version_map("source_versions", self.source_versions),
        )
        markdown = _nonblank("markdown", self.markdown)
        object.__setattr__(self, "markdown", markdown)
        for field_name in (
            "claim_ids",
            "symbol_ids",
            "citation_ids",
            "formula_ids",
            "table_ids",
            "figure_ids",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier_list(field_name, getattr(self, field_name)),
            )
        locked_tokens = _unique_strings("locked_tokens", self.locked_tokens)
        for token in locked_tokens:
            if not _locked_token_present(markdown, token):
                raise PaperContractError(f"locked token {token!r} is missing from markdown")
        object.__setattr__(self, "locked_tokens", locked_tokens)

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "assignment_id": self.assignment_id,
            "section_id": self.section_id,
            "writer_role": self.writer_role,
            "source_versions": dict(self.source_versions),
            "markdown": self.markdown,
            "claim_ids": list(self.claim_ids),
            "symbol_ids": list(self.symbol_ids),
            "citation_ids": list(self.citation_ids),
            "formula_ids": list(self.formula_ids),
            "table_ids": list(self.table_ids),
            "figure_ids": list(self.figure_ids),
            "locked_tokens": list(self.locked_tokens),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SectionSubmission:
        return cls(**_payload(value, cls, "section submission"))


@dataclass(frozen=True)
class SymbolEntry:
    symbol_id: str
    symbol: str
    meaning: str
    unit: str
    source_subproblem_id: str
    definition_locator_id: str
    first_use_locator_id: str
    used_in_section_ids: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol_id", _safe_id("symbol_id", self.symbol_id))
        object.__setattr__(self, "symbol", _nonblank("symbol", self.symbol))
        object.__setattr__(self, "meaning", _nonblank("meaning", self.meaning))
        object.__setattr__(self, "unit", _nonblank("unit", self.unit))
        object.__setattr__(
            self,
            "source_subproblem_id",
            _safe_id("source_subproblem_id", self.source_subproblem_id),
        )
        object.__setattr__(
            self,
            "definition_locator_id",
            _safe_id("definition_locator_id", self.definition_locator_id),
        )
        object.__setattr__(
            self,
            "first_use_locator_id",
            _safe_id("first_use_locator_id", self.first_use_locator_id),
        )
        object.__setattr__(
            self,
            "used_in_section_ids",
            _identifier_list("used_in_section_ids", self.used_in_section_ids),
        )

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "symbol_id": self.symbol_id,
            "symbol": self.symbol,
            "meaning": self.meaning,
            "unit": self.unit,
            "source_subproblem_id": self.source_subproblem_id,
            "definition_locator_id": self.definition_locator_id,
            "first_use_locator_id": self.first_use_locator_id,
            "used_in_section_ids": list(self.used_in_section_ids),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SymbolEntry:
        return cls(**_payload(value, cls, "symbol entry"))


@dataclass(frozen=True)
class SubproblemSolutionBundle:
    bundle_id: str
    run_id: str
    subproblem_id: str
    objective: str
    analysis_artifact_id: str
    assumptions_artifact_id: str
    model_artifact_id: str
    derivation_artifact_id: str
    algorithm_artifact_id: str
    implementation_entrypoint: str
    experiment_contract_id: str
    frozen_result_ids: list[str]
    result_interpretation_artifact_id: str
    limitation_artifact_id: str
    experiment_conclusion_links: dict[str, str]
    table_ids: list[str]
    figure_ids: list[str]
    diagnostic_artifact_ids: list[str]
    symbol_ids: list[str]
    claim_ids: list[str]
    citation_ids: list[str]

    def __post_init__(self) -> None:
        for field_name in (
            "bundle_id",
            "run_id",
            "subproblem_id",
            "analysis_artifact_id",
            "assumptions_artifact_id",
            "model_artifact_id",
            "derivation_artifact_id",
            "algorithm_artifact_id",
            "experiment_contract_id",
            "result_interpretation_artifact_id",
            "limitation_artifact_id",
        ):
            object.__setattr__(
                self,
                field_name,
                _safe_id(field_name, getattr(self, field_name)),
            )
        object.__setattr__(self, "objective", _nonblank("objective", self.objective))
        entrypoint = _nonblank("implementation_entrypoint", self.implementation_entrypoint)
        entry_path = entrypoint.split(":", 1)[0]
        if Path(entry_path).is_absolute() or ".." in Path(entry_path).parts:
            raise PaperContractError("implementation_entrypoint must be run-relative")
        object.__setattr__(self, "implementation_entrypoint", entrypoint)
        for field_name in (
            "frozen_result_ids",
            "table_ids",
            "figure_ids",
            "diagnostic_artifact_ids",
            "symbol_ids",
            "claim_ids",
            "citation_ids",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier_list(
                    field_name,
                    getattr(self, field_name),
                    nonempty=field_name in {"frozen_result_ids", "claim_ids"},
                ),
            )
        links = self.experiment_conclusion_links
        if not isinstance(links, dict) or not links:
            raise PaperContractError("experiment_conclusion_links must not be empty")
        if not set(links) <= set(self.claim_ids):
            raise PaperContractError(
                "experiment_conclusion_links must reference declared claim_ids"
            )
        normalized_links: dict[str, str] = {}
        for claim_id, relation in links.items():
            _safe_id("experiment_conclusion_links claim ID", claim_id)
            if relation not in _EXPERIMENT_RELATIONS:
                raise PaperContractError(
                    "experiment conclusion relationship must be supports, limits, or falsifies"
                )
            normalized_links[claim_id] = relation
        object.__setattr__(self, "experiment_conclusion_links", normalized_links)

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "run_id": self.run_id,
            "subproblem_id": self.subproblem_id,
            "objective": self.objective,
            "analysis_artifact_id": self.analysis_artifact_id,
            "assumptions_artifact_id": self.assumptions_artifact_id,
            "model_artifact_id": self.model_artifact_id,
            "derivation_artifact_id": self.derivation_artifact_id,
            "algorithm_artifact_id": self.algorithm_artifact_id,
            "implementation_entrypoint": self.implementation_entrypoint,
            "experiment_contract_id": self.experiment_contract_id,
            "frozen_result_ids": list(self.frozen_result_ids),
            "result_interpretation_artifact_id": self.result_interpretation_artifact_id,
            "limitation_artifact_id": self.limitation_artifact_id,
            "experiment_conclusion_links": dict(self.experiment_conclusion_links),
            "table_ids": list(self.table_ids),
            "figure_ids": list(self.figure_ids),
            "diagnostic_artifact_ids": list(self.diagnostic_artifact_ids),
            "symbol_ids": list(self.symbol_ids),
            "claim_ids": list(self.claim_ids),
            "citation_ids": list(self.citation_ids),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> SubproblemSolutionBundle:
        return cls(**_payload(value, cls, "subproblem solution bundle"))


@dataclass(frozen=True)
class PaperAssembly:
    assembly_id: str
    run_id: str
    sections: list[SectionArtifact]
    symbols: list[SymbolEntry]
    display_order: list[str]
    generation_order: list[str]
    markdown_path: Path
    latex_path: Path
    created_by_event_id: str
    created_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "assembly_id", _safe_id("assembly_id", self.assembly_id))
        object.__setattr__(self, "run_id", _safe_id("run_id", self.run_id))
        if not isinstance(self.sections, list) or not all(
            isinstance(section, SectionArtifact) for section in self.sections
        ):
            raise PaperContractError("sections must be a list of section artifacts")
        if not self.sections:
            raise PaperContractError("sections must not be empty")
        section_ids = [section.section_id for section in self.sections]
        if len(set(section_ids)) != len(section_ids):
            raise PaperContractError("section IDs must be unique")
        if any(section.state is not SectionState.ACCEPTED for section in self.sections):
            raise PaperContractError("every assembled section must be accepted")
        object.__setattr__(self, "sections", list(self.sections))
        if not isinstance(self.symbols, list) or not all(
            isinstance(symbol, SymbolEntry) for symbol in self.symbols
        ):
            raise PaperContractError("symbols must be a list of symbol entries")
        symbol_ids = [symbol.symbol_id for symbol in self.symbols]
        if len(set(symbol_ids)) != len(symbol_ids):
            raise PaperContractError("symbol IDs must be unique")
        by_symbol: dict[str, SymbolEntry] = {}
        for symbol in self.symbols:
            existing = by_symbol.get(symbol.symbol)
            if existing is not None:
                if existing.meaning != symbol.meaning or existing.unit != symbol.unit:
                    raise PaperContractError(
                        "one symbol has conflicting meanings or units"
                    )
                raise PaperContractError("symbol registry contains a duplicate symbol")
            by_symbol[symbol.symbol] = symbol
        object.__setattr__(self, "symbols", list(self.symbols))
        display_order = _identifier_list(
            "display_order", self.display_order, nonempty=True
        )
        generation_order = _identifier_list(
            "generation_order", self.generation_order, nonempty=True
        )
        if set(display_order) != set(section_ids) or len(display_order) != len(section_ids):
            raise PaperContractError("display order must contain every section exactly once")
        if set(generation_order) != set(section_ids) or len(generation_order) != len(
            section_ids
        ):
            raise PaperContractError(
                "generation order must contain every section exactly once"
            )
        by_id = {section.section_id: section for section in self.sections}
        ranks = [_DISPLAY_RANK[by_id[section_id].kind] for section_id in display_order]
        if ranks != sorted(ranks):
            raise PaperContractError("display order does not follow the paper layout")
        abstract_ids = [
            section.section_id
            for section in self.sections
            if section.kind is SectionKind.ABSTRACT
        ]
        conclusion_ids = [
            section.section_id
            for section in self.sections
            if section.kind is SectionKind.CONCLUSION
        ]
        if len(abstract_ids) > 1 or len(conclusion_ids) > 1:
            raise PaperContractError("paper may contain only one abstract and conclusion")
        if abstract_ids:
            if not conclusion_ids:
                raise PaperContractError("abstract requires an accepted conclusion")
            abstract_id = abstract_ids[0]
            conclusion_id = conclusion_ids[0]
            if generation_order.index(conclusion_id) > generation_order.index(abstract_id):
                raise PaperContractError("generation order must place conclusion before abstract")
        object.__setattr__(self, "display_order", display_order)
        object.__setattr__(self, "generation_order", generation_order)
        object.__setattr__(
            self,
            "markdown_path",
            _paper_path("markdown_path", self.markdown_path, ".md"),
        )
        object.__setattr__(
            self,
            "latex_path",
            _paper_path("latex_path", self.latex_path, ".tex"),
        )
        object.__setattr__(
            self,
            "created_by_event_id",
            _safe_id("created_by_event_id", self.created_by_event_id),
        )
        object.__setattr__(self, "created_at", _timestamp("created_at", self.created_at))

    @property
    def section_digests(self) -> dict[str, str]:
        return {section.section_id: section.digest for section in self.sections}

    @property
    def digest(self) -> str:
        return _contract_digest(self)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "run_id": self.run_id,
            "sections": [section.to_json_dict() for section in self.sections],
            "symbols": [symbol.to_json_dict() for symbol in self.symbols],
            "display_order": list(self.display_order),
            "generation_order": list(self.generation_order),
            "markdown_path": self.markdown_path.as_posix(),
            "latex_path": self.latex_path.as_posix(),
            "created_by_event_id": self.created_by_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> PaperAssembly:
        payload = _payload(value, cls, "paper assembly")
        sections = payload["sections"]
        symbols = payload["symbols"]
        if not isinstance(sections, list) or not isinstance(symbols, list):
            raise PaperContractError("sections and symbols must be lists")
        payload["sections"] = [
            SectionArtifact.from_json_dict(section) for section in sections
        ]
        payload["symbols"] = [SymbolEntry.from_json_dict(symbol) for symbol in symbols]
        return cls(**payload)


__all__ = [
    "GENERATION_DEPENDENCIES",
    "PaperAssembly",
    "PaperContractError",
    "SectionArtifact",
    "SectionAssignment",
    "SectionKind",
    "SectionState",
    "SectionSubmission",
    "SubproblemSolutionBundle",
    "SymbolEntry",
]
