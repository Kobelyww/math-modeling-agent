from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from urllib.parse import urlparse


SCHEMA_VERSION = 1

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OPEN_MODELING_FULL_TEXT_LICENSE_IDS = frozenset(
    {
        "cc_by_4_0",
        "cc_by_sa_4_0",
        "cc0_1_0",
        "public_domain",
        "equivalent_open",
    }
)
_ATTRIBUTION_LICENSE_IDS = frozenset({"cc_by_4_0", "cc_by_sa_4_0"})


class Corpus(str, Enum):
    CUMCM = "cumcm"
    MCM_ICM = "mcm_icm"
    OPEN_MODELING = "open_modeling"


class RightsStatus(str, Enum):
    APPROVED_FULL_TEXT = "approved_full_text"
    APPROVED_METADATA_ONLY = "approved_metadata_only"
    PRIVATE_USER_SUPPLIED = "private_user_supplied"
    RESTRICTED = "restricted"
    QUARANTINED = "quarantined"
    REMOVED = "removed"


class AccessScope(str, Enum):
    GLOBAL_READ_ONLY = "global_read_only"
    OWNER_PROJECT = "owner_project"


class ExtractionStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    VISUAL_REVIEW_REQUIRED = "visual_review_required"
    FAILED = "failed"


class VerificationStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


class CoverageState(str, Enum):
    FIXTURE = "fixture"
    PILOT = "pilot"
    BROAD = "broad"


class KnowledgeItemType(str, Enum):
    SOURCE_SEGMENT = "source_segment"
    PAPER_PROFILE = "paper_profile"
    METHOD_CARD = "method_card"
    SECTION_PATTERN_CARD = "section_pattern_card"
    REVIEW_RUBRIC_CARD = "review_rubric_card"


class RetrievalPurpose(str, Enum):
    PROBLEM_TAXONOMY = "problem_taxonomy"
    METHOD_PLANNING = "method_planning"
    EXPERIMENT_DESIGN = "experiment_design"
    RESULT_INTERPRETATION = "result_interpretation"
    SECTION_WRITING = "section_writing"
    QUALITY_REVIEW = "quality_review"
    SOURCE_VERIFICATION = "source_verification"


@dataclass(frozen=True)
class DiscoveredSource:
    source_id: str
    contest: str
    year: int
    problem_code: str
    paper_code: str
    title: str
    canonical_url: str
    catalog_url: str
    published_at: str
    retrieved_at: str
    source_author: str
    source_name: str
    content_type: str
    asset_urls: list[str]
    copyright_notice: str
    policy_reasons: list[str]
    recommended_rights_status: RightsStatus
    trust_tier: str
    raw_metadata_sha256: str
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        for value, field_name in (
            (self.contest, "contest"),
            (self.problem_code, "problem_code"),
            (self.paper_code, "paper_code"),
            (self.title, "title"),
            (self.canonical_url, "canonical_url"),
            (self.catalog_url, "catalog_url"),
            (self.retrieved_at, "retrieved_at"),
            (self.content_type, "content_type"),
            (self.trust_tier, "trust_tier"),
        ):
            _require_text(value, field_name)
        if self.year < 1900 or self.year > 2200:
            raise ValueError("discovered source year is invalid")
        _require_sha256(self.raw_metadata_sha256, "raw_metadata_sha256")
        if not self.policy_reasons:
            raise ValueError("discovered source requires policy_reasons")
        if self.recommended_rights_status not in {
            RightsStatus.APPROVED_METADATA_ONLY,
            RightsStatus.QUARANTINED,
            RightsStatus.RESTRICTED,
        }:
            raise ValueError("discovery cannot auto-approve full-text rights")

    @property
    def asset_count(self) -> int:
        return len(self.asset_urls)


@dataclass(frozen=True)
class DiscoveryReport:
    provider: str
    catalog_url: str
    discovered_at: str
    pages_fetched: int
    total_reported: int
    records: list[DiscoveredSource] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_text(self.provider, "provider")
        _require_text(self.catalog_url, "catalog_url")
        _require_text(self.discovered_at, "discovered_at")
        if self.pages_fetched < 0 or self.total_reported < 0:
            raise ValueError("discovery counts must be non-negative")


@dataclass(frozen=True)
class ComapAwardRecord:
    source_id: str
    year: int
    contest: str
    problem_code: str
    team_id: str
    institution: str
    location: str
    designation: str
    special_awards: list[str]
    results_url: str
    results_pdf_url: str
    member_papers_url: str
    retrieved_at: str
    policy_reasons: list[str]
    recommended_rights_status: RightsStatus
    trust_tier: str
    metadata_sha256: str
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        _require_identifier(self.team_id, "team_id")
        for value, field_name in (
            (self.contest, "contest"),
            (self.problem_code, "problem_code"),
            (self.institution, "institution"),
            (self.designation, "designation"),
            (self.results_url, "results_url"),
            (self.results_pdf_url, "results_pdf_url"),
            (self.member_papers_url, "member_papers_url"),
            (self.retrieved_at, "retrieved_at"),
            (self.trust_tier, "trust_tier"),
        ):
            _require_text(value, field_name)
        if self.year < 1985 or self.year > 2200:
            raise ValueError("COMAP award year is invalid")
        expected_contest = "MCM" if self.problem_code in {"A", "B", "C"} else "ICM"
        if self.problem_code not in {"A", "B", "C", "D", "E", "F"}:
            raise ValueError("COMAP problem_code must be A-F")
        if self.contest != expected_contest:
            raise ValueError("COMAP contest does not match problem_code")
        if self.designation not in {"outstanding", "finalist"}:
            raise ValueError("COMAP designation must be outstanding or finalist")
        if self.recommended_rights_status != RightsStatus.APPROVED_METADATA_ONLY:
            raise ValueError("COMAP discovery cannot approve member-paper full text")
        if not self.policy_reasons:
            raise ValueError("COMAP award record requires policy_reasons")
        _require_sha256(self.metadata_sha256, "metadata_sha256")
        for url, field_name in (
            (self.results_url, "results_url"),
            (self.results_pdf_url, "results_pdf_url"),
            (self.member_papers_url, "member_papers_url"),
        ):
            if urlparse(url).scheme != "https":
                raise ValueError(f"{field_name} must be an HTTPS URL")
        try:
            datetime.fromisoformat(self.retrieved_at)
        except ValueError as exc:
            raise ValueError("COMAP retrieved_at must be an ISO-8601 timestamp") from exc


@dataclass(frozen=True)
class ComapDiscoveryReport:
    provider: str
    catalog_url: str
    discovered_at: str
    start_year: int
    end_year: int
    pages_fetched: int
    records: list[ComapAwardRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_text(self.provider, "provider")
        _require_text(self.catalog_url, "catalog_url")
        _require_text(self.discovered_at, "discovered_at")
        if self.start_year > self.end_year:
            raise ValueError("COMAP discovery year range is invalid")
        if self.pages_fetched < 0:
            raise ValueError("COMAP pages_fetched must be non-negative")
        if any(not self.start_year <= record.year <= self.end_year for record in self.records):
            raise ValueError("COMAP discovery record falls outside requested years")


@dataclass(frozen=True)
class VisionReconstruction:
    source_id: str
    page: int
    model: str
    image_sha256: str
    markdown: str
    tables: list[str]
    formulas: list[str]
    figures: list[str]
    confidence: float
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        if self.page < 1:
            raise ValueError("vision reconstruction page must be one-based")
        _require_text(self.model, "vision model")
        _require_sha256(self.image_sha256, "image_sha256")
        _require_text(self.markdown, "vision markdown")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("vision confidence must be finite and between 0 and 1")


@dataclass(frozen=True)
class DistillationFinding:
    item_id: str
    reason: str
    severity: str = "blocking"

    def __post_init__(self) -> None:
        _require_identifier(self.item_id, "distillation finding item_id")
        _require_text(self.reason, "distillation finding reason")
        _require_text(self.severity, "distillation finding severity")


@dataclass(frozen=True)
class DistillationReport:
    source_id: str
    verification_status: VerificationStatus
    model: str
    prompt_version: str
    candidate_path: str
    report_path: str
    created_at: str
    approved_paths: list[str] = field(default_factory=list)
    findings: list[DistillationFinding] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        _require_text(self.model, "distillation model")
        _require_text(self.prompt_version, "distillation prompt_version")
        _require_text(self.report_path, "distillation report_path")
        _require_text(self.created_at, "distillation created_at")
        if self.verification_status == VerificationStatus.APPROVED and self.findings:
            raise ValueError("approved distillation report cannot contain findings")


def _require_schema_version(value: int) -> None:
    if value != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {value}")


def _require_identifier(value: str, field_name: str) -> None:
    if not value or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a stable identifier")


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _require_sha256(value: str, field_name: str = "sha256") -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")


def content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceMetadata:
    source_id: str
    corpus: Corpus
    contest: str
    year: int
    problem_code: str
    title: str
    language: str
    source_type: str
    sha256: str
    mime_type: str
    rights_status: RightsStatus
    access_scope: AccessScope
    award_level: str = ""
    canonical_url: str = ""
    discovered_from: str = ""
    retrieved_at: str = ""
    redistribution_allowed: bool = False
    trust_tier: str = "unverified"
    extraction_status: ExtractionStatus = ExtractionStatus.PENDING
    owner_id: str = ""
    project_id: str = ""
    notes: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    candidate_id: str = ""
    license_id: str = ""
    license_review_id: str = ""
    license_evidence_sha256: str = ""
    attribution_text: str = ""

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        for value, field_name in (
            (self.contest, "contest"),
            (self.problem_code, "problem_code"),
            (self.title, "title"),
            (self.language, "language"),
            (self.source_type, "source_type"),
            (self.mime_type, "mime_type"),
        ):
            _require_text(value, field_name)
        if self.year < 1900 or self.year > 2200:
            raise ValueError("year must be between 1900 and 2200")
        _require_sha256(self.sha256)
        _require_text(self.retrieved_at, "retrieved_at")
        try:
            datetime.fromisoformat(self.retrieved_at)
        except ValueError as exc:
            raise ValueError("retrieved_at must be an ISO-8601 timestamp") from exc

        is_private = self.rights_status == RightsStatus.PRIVATE_USER_SUPPLIED
        if is_private:
            if self.access_scope != AccessScope.OWNER_PROJECT:
                raise ValueError("private source must use owner_project access_scope")
            if not self.owner_id.strip() or not self.project_id.strip():
                raise ValueError("private source requires owner_id and project_id")
        elif self.access_scope == AccessScope.OWNER_PROJECT:
            if not self.owner_id.strip() or not self.project_id.strip():
                raise ValueError("owner_project access_scope requires owner_id and project_id")
        elif not self.canonical_url.strip():
            raise ValueError("global source requires canonical_url")
        if self.candidate_id != "":
            _require_identifier(self.candidate_id, "candidate_id")
        if self.license_id != "":
            _require_text(self.license_id, "license_id")
        if self.license_review_id != "":
            _require_identifier(self.license_review_id, "license_review_id")
        if self.license_evidence_sha256 != "":
            _require_sha256(self.license_evidence_sha256, "license_evidence_sha256")
        if self.attribution_text != "":
            _require_text(self.attribution_text, "attribution_text")

        is_approved_open_modeling = (
            self.corpus == Corpus.OPEN_MODELING
            and self.rights_status == RightsStatus.APPROVED_FULL_TEXT
        )
        if is_approved_open_modeling:
            _require_identifier(self.candidate_id, "candidate_id")
            _require_text(self.license_id, "license_id")
            _require_identifier(self.license_review_id, "license_review_id")
            _require_sha256(self.license_evidence_sha256, "license_evidence_sha256")
            if self.license_id not in _OPEN_MODELING_FULL_TEXT_LICENSE_IDS:
                raise ValueError(
                    "license_id is not approved for global open-modeling full text"
                )
            if self.license_id in _ATTRIBUTION_LICENSE_IDS:
                _require_text(self.attribution_text, "attribution_text")


@dataclass(frozen=True)
class SourceLocator:
    source_id: str
    segment_id: str
    content_sha256: str
    page: int | None = None
    section: str = ""
    region: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.source_id, "source_id")
        _require_identifier(self.segment_id, "segment_id")
        _require_sha256(self.content_sha256, "content_sha256")
        if self.page is not None and self.page < 1:
            raise ValueError("page must be one-based")
        if self.page is None and not self.section.strip() and not self.region.strip():
            raise ValueError("source locator requires page, section, or region")


@dataclass(frozen=True)
class ExtractedSegment:
    source_id: str
    segment_id: str
    content: str
    content_sha256: str
    page: int | None = None
    section: str = ""
    region: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        _require_identifier(self.segment_id, "segment_id")
        _require_text(self.content, "content")
        _require_sha256(self.content_sha256, "content_sha256")
        if self.content_sha256 != content_sha256(self.content):
            raise ValueError("content_sha256 does not match content")
        if self.page is not None and self.page < 1:
            raise ValueError("page must be one-based")
        if self.page is None and not self.section.strip() and not self.region.strip():
            raise ValueError("extracted segment requires page, section, or region")

    def locator(self) -> SourceLocator:
        return SourceLocator(
            source_id=self.source_id,
            segment_id=self.segment_id,
            content_sha256=self.content_sha256,
            page=self.page,
            section=self.section,
            region=self.region,
        )


@dataclass(frozen=True)
class ExtractionWarning:
    code: str
    message: str
    page: int | None = None
    severity: str = "warning"

    def __post_init__(self) -> None:
        _require_identifier(self.code, "warning code")
        _require_text(self.message, "warning message")
        if self.page is not None and self.page < 1:
            raise ValueError("warning page must be one-based")


@dataclass(frozen=True)
class ExtractionReport:
    source_id: str
    extractor_version: str
    page_count: int
    segment_count: int
    text_coverage: float
    status: ExtractionStatus
    warnings: list[ExtractionWarning] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        _require_text(self.extractor_version, "extractor_version")
        if self.page_count < 0 or self.segment_count < 0:
            raise ValueError("page_count and segment_count must be non-negative")
        if not 0.0 <= self.text_coverage <= 1.0:
            raise ValueError("text_coverage must be between 0 and 1")


@dataclass(frozen=True)
class ExperimentConclusionLink:
    experiment: str
    observable: str
    supported_conclusion: str
    unsupported_shortcut: str

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.experiment, "experiment"),
            (self.observable, "observable"),
            (self.supported_conclusion, "supported_conclusion"),
            (self.unsupported_shortcut, "unsupported_shortcut"),
        ):
            _require_text(value, field_name)


@dataclass(frozen=True)
class PaperSubproblemProfile:
    ordinal: int
    task_types: list[str]
    method_card_ids: list[str] = field(default_factory=list)
    experiment_to_conclusion_summary: str = ""

    def __post_init__(self) -> None:
        if self.ordinal < 1:
            raise ValueError("subproblem ordinal must be positive")
        if not self.task_types:
            raise ValueError("subproblem task_types must not be empty")


@dataclass(frozen=True)
class PaperSectionMapEntry:
    section_type: str
    source_locators: list[SourceLocator]

    def __post_init__(self) -> None:
        _require_text(self.section_type, "section_type")
        if not self.source_locators:
            raise ValueError("paper section map requires source locators")


@dataclass(frozen=True)
class PaperProfile:
    paper_id: str
    source_ids: list[str]
    contest: str
    year: int
    problem_code: str
    award_level: str
    language: str
    problem_signals: list[str]
    subproblems: list[PaperSubproblemProfile]
    section_map: list[PaperSectionMapEntry]
    strengths: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    distillation: dict[str, str] = field(default_factory=dict)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.paper_id, "paper_id")
        if not self.source_ids:
            raise ValueError("paper profile requires source_ids")
        for source_id in self.source_ids:
            _require_identifier(source_id, "source_id")
        for value, field_name in (
            (self.contest, "contest"),
            (self.problem_code, "problem_code"),
            (self.language, "language"),
        ):
            _require_text(value, field_name)
        if self.year < 1900 or self.year > 2200:
            raise ValueError("paper profile year is invalid")


@dataclass(frozen=True)
class MethodCard:
    card_id: str
    title: str
    model_families: list[str]
    problem_signals: list[str]
    applicability: list[str] = field(default_factory=list)
    required_inputs: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    variables_pattern: list[str] = field(default_factory=list)
    objective_pattern: list[str] = field(default_factory=list)
    constraint_patterns: list[str] = field(default_factory=list)
    algorithm_strategy: list[str] = field(default_factory=list)
    validation_protocol: list[str] = field(default_factory=list)
    experiment_to_conclusion_links: list[ExperimentConclusionLink] = field(default_factory=list)
    failure_modes: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    source_refs: list[SourceLocator] = field(default_factory=list)
    allowed_uses: list[RetrievalPurpose] = field(default_factory=list)
    confidence: str = "single_source"
    verification_status: VerificationStatus = VerificationStatus.PENDING
    contest_profiles: list[Corpus] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.card_id, "card_id")
        _require_text(self.title, "title")
        if not self.model_families:
            raise ValueError("method card requires model_families")
        if not self.experiment_to_conclusion_links:
            raise ValueError("method card requires experiment_to_conclusion_links")
        if not self.source_refs:
            raise ValueError("method card requires source_refs")
        if not self.allowed_uses:
            raise ValueError("method card requires allowed_uses")
        distinct_sources = {ref.source_id for ref in self.source_refs}
        if self.confidence == "multi_source_verified" and len(distinct_sources) < 2:
            raise ValueError(
                "multi_source_verified method card requires at least two distinct sources"
            )


@dataclass(frozen=True)
class SectionPatternCard:
    card_id: str
    section_type: str
    contest_profiles: list[Corpus]
    purpose: str
    required_inputs: list[str]
    rhetorical_moves: list[str] = field(default_factory=list)
    table_and_figure_patterns: list[str] = field(default_factory=list)
    equation_usage_patterns: list[str] = field(default_factory=list)
    required_experiment_conclusion_links: list[str] = field(default_factory=list)
    anti_patterns: list[str] = field(default_factory=list)
    source_refs: list[SourceLocator] = field(default_factory=list)
    allowed_uses: list[RetrievalPurpose] = field(
        default_factory=lambda: [RetrievalPurpose.SECTION_WRITING, RetrievalPurpose.QUALITY_REVIEW]
    )
    contains_source_excerpt: bool = False
    verification_status: VerificationStatus = VerificationStatus.PENDING
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.card_id, "card_id")
        _require_text(self.section_type, "section_type")
        _require_text(self.purpose, "purpose")
        if not self.contest_profiles:
            raise ValueError("section pattern card requires contest_profiles")
        if not self.required_inputs:
            raise ValueError("section pattern card requires required_inputs")
        if not self.source_refs:
            raise ValueError("section pattern card requires source_refs")
        if RetrievalPurpose.SECTION_WRITING not in self.allowed_uses:
            raise ValueError("section pattern card must allow section_writing")
        if self.contains_source_excerpt:
            raise ValueError("section pattern cards cannot contain source excerpts")


@dataclass(frozen=True)
class ReviewRubricCard:
    card_id: str
    title: str
    contest_profiles: list[Corpus]
    model_families: list[str]
    failure_condition: str
    required_evidence: list[str]
    severity: str
    affected_stage: str
    remediation_pattern: str
    source_refs: list[SourceLocator]
    allowed_uses: list[RetrievalPurpose] = field(
        default_factory=lambda: [RetrievalPurpose.QUALITY_REVIEW]
    )
    verification_status: VerificationStatus = VerificationStatus.PENDING
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.card_id, "card_id")
        for value, field_name in (
            (self.title, "title"),
            (self.failure_condition, "failure_condition"),
            (self.severity, "severity"),
            (self.affected_stage, "affected_stage"),
            (self.remediation_pattern, "remediation_pattern"),
        ):
            _require_text(value, field_name)
        if not self.source_refs:
            raise ValueError("review rubric card requires source_refs")
        if not self.required_evidence:
            raise ValueError("review rubric card requires required_evidence")
        if RetrievalPurpose.QUALITY_REVIEW not in self.allowed_uses:
            raise ValueError("review rubric card must allow quality_review")


@dataclass(frozen=True)
class KnowledgeQuery:
    query_id: str
    workflow_family: str
    stage: str
    purpose: RetrievalPurpose
    index_version: str = ""
    subproblem_id: str = ""
    primary_task_type: str = ""
    secondary_task_types: list[str] = field(default_factory=list)
    problem_signals: list[str] = field(default_factory=list)
    available_inputs: list[str] = field(default_factory=list)
    required_outputs: list[str] = field(default_factory=list)
    language: str = ""
    contest_filter: list[Corpus] = field(default_factory=list)
    text: str = ""
    top_k: int = 6
    owner_id: str = ""
    project_id: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.query_id, "query_id")
        _require_text(self.workflow_family, "workflow_family")
        _require_text(self.stage, "stage")
        if not 1 <= self.top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")
        if bool(self.owner_id) != bool(self.project_id):
            raise ValueError("owner_id and project_id must be provided together")


@dataclass(frozen=True)
class RetrievedKnowledgeItem:
    item_id: str
    item_type: KnowledgeItemType
    score: float
    selection_reasons: list[str]
    allowed_use: RetrievalPurpose
    source_refs: list[SourceLocator]
    content: dict[str, object]

    def __post_init__(self) -> None:
        _require_identifier(self.item_id, "item_id")
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("retrieval score must be finite and between 0 and 1")
        if not self.selection_reasons:
            raise ValueError("retrieved item requires selection_reasons")
        if not self.source_refs:
            raise ValueError("retrieved item requires source_refs")


@dataclass(frozen=True)
class RejectedKnowledgeItem:
    item_id: str
    reason: str

    def __post_init__(self) -> None:
        _require_identifier(self.item_id, "item_id")
        _require_text(self.reason, "rejection reason")


@dataclass(frozen=True)
class RetrievalBundle:
    query_id: str
    index_version: str
    items: list[RetrievedKnowledgeItem] = field(default_factory=list)
    rejected: list[RejectedKnowledgeItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    trace_path: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.query_id, "query_id")
        _require_identifier(self.index_version, "index_version")


@dataclass(frozen=True)
class KnowledgeIndexManifest:
    index_version: str
    coverage_state: CoverageState
    created_at: str
    lexical_backend: str
    embedding_backend: str = "disabled"
    database_sha256: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    source_hashes: dict[str, str] = field(default_factory=dict)
    card_hashes: dict[str, str] = field(default_factory=dict)
    owner_id: str = ""
    project_id: str = ""
    schema_version: int = SCHEMA_VERSION
    snapshot_id: str = ""

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.index_version, "index_version")
        _require_text(self.created_at, "created_at")
        _require_text(self.lexical_backend, "lexical_backend")
        if self.database_sha256:
            _require_sha256(self.database_sha256, "database_sha256")
        if bool(self.owner_id) != bool(self.project_id):
            raise ValueError("owner_id and project_id must be provided together")
        if self.snapshot_id != "":
            _require_identifier(self.snapshot_id, "snapshot_id")
        for digest in [*self.source_hashes.values(), *self.card_hashes.values()]:
            _require_sha256(digest)


KnowledgeCard = PaperProfile | MethodCard | SectionPatternCard | ReviewRubricCard
