from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from ipaddress import ip_address
from urllib.parse import urlparse


PILOT_SCHEMA_VERSION = 1

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RESERVED_REVIEWER_PREFIXES = ("model:", "agent:", "worker:", "system:")


def _immutable(*args: object, **kwargs: object) -> None:
    raise TypeError("pilot contract containers are immutable")


class _ImmutableList(list):
    __slots__ = ()

    __setitem__ = _immutable
    __delitem__ = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable


class _ImmutableDict(dict):
    __slots__ = ()

    __setitem__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


class PilotSourceCategory(str, Enum):
    COMPLETE_MODELING_CASE = "complete_modeling_case"
    MODELING_METHOD = "modeling_method"
    EXPERIMENT_VALIDATION = "experiment_validation"
    WRITING_REPRODUCIBILITY = "writing_reproducibility"


class LicenseId(str, Enum):
    CC_BY_4_0 = "cc_by_4_0"
    CC_BY_SA_4_0 = "cc_by_sa_4_0"
    CC0_1_0 = "cc0_1_0"
    PUBLIC_DOMAIN = "public_domain"
    EQUIVALENT_OPEN = "equivalent_open"
    CC_BY_NC = "cc_by_nc"
    CC_BY_ND = "cc_by_nd"
    CC_BY_NC_ND = "cc_by_nc_nd"
    PROPRIETARY = "proprietary"
    UNKNOWN = "unknown"


class LicenseDisposition(str, Enum):
    APPROVED_FULL_TEXT_CANDIDATE = "approved_full_text_candidate"
    METADATA_ONLY = "metadata_only"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    REJECTED = "rejected"


class SourceLifecycleState(str, Enum):
    DISCOVERED = "discovered"
    LICENSE_REVIEW_REQUIRED = "license_review_required"
    APPROVED_FULL_TEXT_CANDIDATE = "approved_full_text_candidate"
    METADATA_ONLY = "metadata_only"
    REJECTED = "rejected"
    ACQUIRED_QUARANTINE = "acquired_quarantine"
    EXTRACTION_PENDING = "extraction_pending"
    EXTRACTED = "extracted"
    VISUAL_REVIEW_REQUIRED = "visual_review_required"
    EXTRACTION_FAILED = "extraction_failed"
    DISTILLATION_PENDING = "distillation_pending"
    CARD_REVIEW_PENDING = "card_review_pending"
    APPROVED_FOR_INDEX = "approved_for_index"
    QUARANTINED = "quarantined"
    REMOVED = "removed"


class KnowledgeJobType(str, Enum):
    DISCOVERY = "discovery"
    ACQUISITION = "acquisition"
    EXTRACTION = "extraction"
    DISTILLATION = "distillation"
    DETERMINISTIC_VERIFICATION = "deterministic_verification"
    INDEX_BUILD = "index_build"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    RETRYABLE_FAILED = "retryable_failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


def _require_schema_version(value: int) -> None:
    if type(value) is not int or value != PILOT_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {value}")


def _require_identifier(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a stable identifier")


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _require_optional_text(value: str, field_name: str) -> None:
    if value != "":
        _require_text(value, field_name)


def _require_text_list(value: list[str], field_name: str, *, allow_empty: bool) -> None:
    if not isinstance(value, list) or (not allow_empty and not value):
        qualifier = "a list" if allow_empty else "a non-empty list"
        raise ValueError(f"{field_name} must be {qualifier}")
    for item in value:
        _require_text(item, field_name)


def _require_sha256(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")


def _require_count(
    value: int,
    field_name: str,
    *,
    positive: bool = False,
) -> None:
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{field_name} must be a finite {qualifier} integer")


def _require_year(value: int, field_name: str = "year") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1900 <= value <= 2200
    ):
        raise ValueError(f"{field_name} must be between 1900 and 2200")


def _require_ratio(value: float, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{field_name} must be finite and between 0 and 1")


def _require_bool(value: bool, field_name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")


def _require_enum(value: object, enum_type: type[Enum], field_name: str) -> None:
    if not isinstance(value, enum_type):
        raise ValueError(f"{field_name} must be a {enum_type.__name__} member")


def _require_timestamp(value: str, field_name: str) -> datetime:
    _require_text(value, field_name)
    try:
        parsed = datetime.fromisoformat(value)
        offset = parsed.utcoffset()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or offset is None:
        raise ValueError(f"{field_name} must be a timezone-aware ISO-8601 timestamp")
    return parsed


def _require_optional_timestamp(value: str, field_name: str) -> datetime | None:
    if value == "":
        return None
    return _require_timestamp(value, field_name)


def _require_https_url(value: str, field_name: str, *, allow_empty: bool = False) -> str:
    if allow_empty and value == "":
        return ""
    _require_text(value, field_name)
    try:
        parsed = urlparse(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError(f"{field_name} must be HTTPS with a valid hostname") from exc
    if parsed.scheme.lower() != "https" or not hostname:
        raise ValueError(f"{field_name} must be HTTPS with a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not contain username or password")
    if parsed.fragment or "#" in value:
        raise ValueError(f"{field_name} must not contain a fragment")
    return _normalize_hostname(hostname, field_name)


def _normalize_hostname(value: str, field_name: str) -> str:
    _require_text(value, field_name)
    if any(character.isspace() for character in value) or any(
        character in value for character in "/@?#"
    ):
        raise ValueError(f"{field_name} must be a valid DNS or IP hostname")

    candidate = value
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    elif "[" in candidate or "]" in candidate:
        raise ValueError(f"{field_name} must be a valid DNS or IP hostname")
    if candidate.endswith("."):
        candidate = candidate[:-1]
    if not candidate or "%" in candidate:
        raise ValueError(f"{field_name} must be a valid DNS or IP hostname")

    try:
        return ip_address(candidate).compressed.casefold()
    except ValueError:
        if ":" in candidate or (
            "." in candidate
            and all(character.isdigit() or character == "." for character in candidate)
        ):
            raise ValueError(f"{field_name} must be a valid DNS or IP hostname")

    try:
        ascii_hostname = candidate.encode("idna").decode("ascii").casefold()
    except UnicodeError as exc:
        raise ValueError(f"{field_name} must be a valid DNS or IP hostname") from exc
    labels = ascii_hostname.split(".")
    if (
        len(ascii_hostname) > 253
        or any(not label or not _DNS_LABEL_RE.fullmatch(label) for label in labels)
    ):
        raise ValueError(f"{field_name} must be a valid DNS or IP hostname")
    return ascii_hostname


def _normalized_license_text(value: str) -> str:
    normalized_newlines = value.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized_newlines)


def _require_json_compatible(
    value: object,
    field_name: str,
    active_containers: set[int] | None = None,
) -> None:
    if active_containers is None:
        active_containers = set()
    if isinstance(value, Enum):
        raise ValueError(f"{field_name} must contain only JSON-compatible values")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise ValueError(f"{field_name} must not contain non-finite floats")
    if isinstance(value, list):
        marker = id(value)
        if marker in active_containers:
            raise ValueError(f"{field_name} must not contain cyclic containers")
        active_containers.add(marker)
        try:
            for item in value:
                _require_json_compatible(item, field_name, active_containers)
        finally:
            active_containers.remove(marker)
        return
    if isinstance(value, dict):
        marker = id(value)
        if marker in active_containers:
            raise ValueError(f"{field_name} must not contain cyclic containers")
        active_containers.add(marker)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"{field_name} must use string object keys")
                _require_json_compatible(item, field_name, active_containers)
        finally:
            active_containers.remove(marker)
        return
    raise ValueError(f"{field_name} must contain only JSON-compatible values")


def _freeze_container(
    value: object,
    active_containers: set[int] | None = None,
) -> object:
    if active_containers is None:
        active_containers = set()
    if isinstance(value, list):
        marker = id(value)
        if marker in active_containers:
            raise ValueError("pilot contract containers must not be cyclic")
        active_containers.add(marker)
        try:
            return _ImmutableList(
                _freeze_container(item, active_containers) for item in value
            )
        finally:
            active_containers.remove(marker)
    if isinstance(value, dict):
        marker = id(value)
        if marker in active_containers:
            raise ValueError("pilot contract containers must not be cyclic")
        active_containers.add(marker)
        try:
            return _ImmutableDict(
                (key, _freeze_container(item, active_containers))
                for key, item in value.items()
            )
        finally:
            active_containers.remove(marker)
    return value


def _freeze_fields(instance: object, *field_names: str) -> None:
    for field_name in field_names:
        object.__setattr__(
            instance,
            field_name,
            _freeze_container(getattr(instance, field_name)),
        )


@dataclass(frozen=True)
class OpenSourceCandidate:
    candidate_id: str
    provider: str
    provider_record_id: str
    title: str
    authors: list[str]
    year: int
    language: str
    category: PilotSourceCategory
    canonical_url: str
    landing_page_url: str
    asset_url: str
    allowed_asset_hosts: list[str]
    source_type: str
    discovered_at: str
    raw_metadata_sha256: str
    doi: str = ""
    license_hint: str = ""
    abstract: str = ""
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.candidate_id, "candidate_id")
        _require_identifier(self.provider_record_id, "provider_record_id")
        _require_enum(self.category, PilotSourceCategory, "category")
        for value, field_name in (
            (self.provider, "provider"),
            (self.title, "title"),
            (self.language, "language"),
            (self.source_type, "source_type"),
        ):
            _require_text(value, field_name)
        _require_text_list(self.authors, "authors", allow_empty=False)
        _require_year(self.year)
        _require_https_url(self.canonical_url, "canonical_url")
        _require_https_url(self.landing_page_url, "landing_page_url")
        asset_host = _require_https_url(self.asset_url, "asset_url", allow_empty=True)
        _require_text_list(
            self.allowed_asset_hosts,
            "allowed_asset_hosts",
            allow_empty=False,
        )
        normalized_allowed_hosts = [
            _normalize_hostname(host, "allowed_asset_hosts")
            for host in self.allowed_asset_hosts
        ]
        object.__setattr__(self, "allowed_asset_hosts", normalized_allowed_hosts)
        allowed_hosts = set(normalized_allowed_hosts)
        if asset_host and asset_host not in allowed_hosts:
            raise ValueError("allowed_asset_hosts must include the asset URL host")
        _require_timestamp(self.discovered_at, "discovered_at")
        _require_sha256(self.raw_metadata_sha256, "raw_metadata_sha256")
        for value, field_name in (
            (self.doi, "doi"),
            (self.license_hint, "license_hint"),
            (self.abstract, "abstract"),
        ):
            _require_optional_text(value, field_name)
        _freeze_fields(self, "authors", "allowed_asset_hosts")


@dataclass(frozen=True)
class DiscoveryBatchReport:
    batch_id: str
    query_set_version: str
    providers: list[str]
    input_sha256: str
    started_at: str
    completed_at: str
    discovered_count: int
    canonical_count: int
    duplicate_count: int
    suspected_duplicate_count: int
    report_path: str
    warnings: list[str]
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.batch_id, "batch_id")
        _require_identifier(self.query_set_version, "query_set_version")
        _require_text_list(self.providers, "providers", allow_empty=False)
        _require_sha256(self.input_sha256, "input_sha256")
        started_at = _require_timestamp(self.started_at, "started_at")
        completed_at = _require_timestamp(self.completed_at, "completed_at")
        if completed_at < started_at:
            raise ValueError("completed_at must not be earlier than started_at")
        for value, field_name in (
            (self.discovered_count, "discovered_count"),
            (self.canonical_count, "canonical_count"),
            (self.duplicate_count, "duplicate_count"),
            (self.suspected_duplicate_count, "suspected_duplicate_count"),
        ):
            _require_count(value, field_name)
        if self.canonical_count + self.duplicate_count != self.discovered_count:
            raise ValueError("canonical_count + duplicate_count must equal discovered_count")
        if self.suspected_duplicate_count > self.discovered_count:
            raise ValueError("suspected_duplicate_count cannot exceed discovered_count")
        _require_text(self.report_path, "report_path")
        _require_text_list(self.warnings, "warnings", allow_empty=True)
        _freeze_fields(self, "providers", "warnings")


@dataclass(frozen=True)
class LicenseEvidence:
    evidence_url: str
    license_text: str
    captured_at: str
    evidence_text_sha256: str
    allowed_uses: list[str]
    restrictions: list[str]
    attribution_required: bool
    attribution_text: str
    recheck_after: str
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_https_url(self.evidence_url, "evidence_url")
        _require_text(self.license_text, "license_text")
        captured_at = _require_timestamp(self.captured_at, "captured_at")
        _require_sha256(self.evidence_text_sha256, "evidence_text_sha256")
        expected_digest = hashlib.sha256(
            _normalized_license_text(self.license_text).encode("utf-8")
        ).hexdigest()
        if self.evidence_text_sha256 != expected_digest:
            raise ValueError("license text hash does not match normalized exact license text")
        _require_text_list(self.allowed_uses, "allowed_uses", allow_empty=False)
        _require_text_list(self.restrictions, "restrictions", allow_empty=True)
        _require_bool(self.attribution_required, "attribution_required")
        _require_optional_text(self.attribution_text, "attribution_text")
        if self.attribution_required:
            _require_text(self.attribution_text, "attribution_text")
        recheck_after = _require_timestamp(self.recheck_after, "recheck_after")
        if recheck_after <= captured_at:
            raise ValueError("recheck_after must be later than captured_at")
        _freeze_fields(self, "allowed_uses", "restrictions")


@dataclass(frozen=True)
class LicenseAssessment:
    candidate_id: str
    detected_license: LicenseId
    recommended_disposition: LicenseDisposition
    policy_reasons: list[str]
    requires_human_review: bool = True
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.candidate_id, "candidate_id")
        _require_enum(self.detected_license, LicenseId, "detected_license")
        _require_enum(
            self.recommended_disposition,
            LicenseDisposition,
            "recommended_disposition",
        )
        _require_text_list(self.policy_reasons, "policy_reasons", allow_empty=False)
        if self.requires_human_review is not True:
            raise ValueError("requires_human_review must be true during Phase A")
        _freeze_fields(self, "policy_reasons")


@dataclass(frozen=True)
class LicenseReviewEvent:
    review_id: str
    candidate_id: str
    decision: LicenseDisposition
    license_id: LicenseId
    reviewer_id: str
    reviewed_at: str
    evidence: LicenseEvidence
    reason: str
    legal_approval_reference: str = ""
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.review_id, "review_id")
        _require_identifier(self.candidate_id, "candidate_id")
        _require_enum(self.decision, LicenseDisposition, "decision")
        _require_enum(self.license_id, LicenseId, "license_id")
        reviewer = self.reviewer_id.strip() if isinstance(self.reviewer_id, str) else ""
        if self.decision == LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE and (
            not reviewer
            or reviewer.casefold().startswith(_RESERVED_REVIEWER_PREFIXES)
        ):
            raise ValueError("full-text approval requires a human reviewer id")
        _require_text(self.reviewer_id, "reviewer_id")
        _require_identifier(self.reviewer_id, "reviewer_id")
        if not isinstance(self.evidence, LicenseEvidence):
            raise ValueError("license review requires complete evidence")
        reviewed_at = _require_timestamp(self.reviewed_at, "reviewed_at")
        evidence_captured_at = _require_timestamp(
            self.evidence.captured_at,
            "evidence.captured_at",
        )
        if reviewed_at < evidence_captured_at:
            raise ValueError("reviewed_at cannot be earlier than evidence.captured_at")
        _require_text(self.reason, "reason")
        _require_optional_text(self.legal_approval_reference, "legal_approval_reference")


@dataclass(frozen=True)
class CandidateLifecycleEvent:
    event_id: str
    candidate_id: str
    previous_state: SourceLifecycleState | None
    state: SourceLifecycleState
    actor: str
    reason: str
    recorded_at: str
    input_sha256: str
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.event_id, "event_id")
        _require_identifier(self.candidate_id, "candidate_id")
        if self.previous_state is not None:
            _require_enum(self.previous_state, SourceLifecycleState, "previous_state")
        _require_enum(self.state, SourceLifecycleState, "state")
        if self.previous_state is not None and self.previous_state == self.state:
            raise ValueError("previous_state and state must be distinct")
        _require_text(self.actor, "actor")
        _require_text(self.reason, "reason")
        _require_timestamp(self.recorded_at, "recorded_at")
        _require_sha256(self.input_sha256, "input_sha256")


@dataclass(frozen=True)
class KnowledgeJobRecord:
    job_id: str
    job_type: KnowledgeJobType
    stable_key: str
    input_sha256: str
    payload: dict[str, object]
    handler_version: str
    status: JobStatus
    attempts: int
    max_attempts: int
    created_at: str
    updated_at: str
    next_retry_at: str = ""
    lease_owner: str = ""
    lease_expires_at: str = ""
    output_path: str = ""
    output_sha256: str = ""
    last_error_code: str = ""
    last_error_message: str = ""
    schema_version: int = PILOT_SCHEMA_VERSION
    lease_token: str = ""

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.job_id, "job_id")
        _require_enum(self.job_type, KnowledgeJobType, "job_type")
        _require_enum(self.status, JobStatus, "status")
        _require_identifier(self.stable_key, "stable_key")
        _require_sha256(self.input_sha256, "input_sha256")
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a JSON object")
        _require_json_compatible(self.payload, "payload")
        _require_identifier(self.handler_version, "handler_version")
        _require_count(self.attempts, "attempts")
        _require_count(self.max_attempts, "max_attempts", positive=True)
        if self.attempts > self.max_attempts:
            raise ValueError("attempts cannot exceed max_attempts")
        created_at = _require_timestamp(self.created_at, "created_at")
        updated_at = _require_timestamp(self.updated_at, "updated_at")
        if updated_at < created_at:
            raise ValueError("updated_at cannot be earlier than created_at")
        next_retry_at = _require_optional_timestamp(self.next_retry_at, "next_retry_at")
        _require_optional_text(self.lease_owner, "lease_owner")
        _require_optional_text(self.lease_token, "lease_token")
        lease_expires_at = _require_optional_timestamp(
            self.lease_expires_at,
            "lease_expires_at",
        )
        _require_optional_text(self.output_path, "output_path")
        if self.output_sha256:
            _require_sha256(self.output_sha256, "output_sha256")
        _require_optional_text(self.last_error_code, "last_error_code")
        _require_optional_text(self.last_error_message, "last_error_message")

        has_lease = bool(self.lease_owner or self.lease_token or self.lease_expires_at)
        has_output = bool(self.output_path or self.output_sha256)
        if self.status == JobStatus.RUNNING:
            if not self.lease_owner or not self.lease_token or not self.lease_expires_at:
                raise ValueError(
                    "running job requires lease_owner, lease_token, and lease_expires_at"
                )
            if lease_expires_at is None or lease_expires_at <= updated_at:
                raise ValueError("lease_expires_at must be later than updated_at")
            if has_output:
                raise ValueError("running job cannot retain output")
        elif self.status == JobStatus.COMPLETED:
            if has_lease:
                raise ValueError("completed job cannot retain lease")
            if not self.output_path or not self.output_sha256:
                raise ValueError("completed job requires output_path and output_sha256")
        else:
            if has_lease:
                raise ValueError("non-running job cannot retain lease")
            if has_output:
                raise ValueError("non-completed job cannot retain output")

        if self.status == JobStatus.RETRYABLE_FAILED:
            if next_retry_at is None or next_retry_at <= updated_at:
                raise ValueError(
                    "retryable_failed job requires next_retry_at later than updated_at"
                )
            _require_text(self.last_error_code, "last_error_code")
            _require_text(self.last_error_message, "last_error_message")
        elif self.status == JobStatus.BLOCKED:
            _require_text(self.last_error_code, "last_error_code")
            _require_text(self.last_error_message, "last_error_message")
            if next_retry_at is not None:
                raise ValueError("blocked job must not retain next_retry_at")
        elif next_retry_at is not None:
            raise ValueError(f"{self.status.value} job must not retain next_retry_at")
        _freeze_fields(self, "payload")


@dataclass(frozen=True)
class AcquisitionReport:
    candidate_id: str
    source_id: str
    final_url: str
    mime_type: str
    byte_count: int
    page_count: int
    content_sha256: str
    quarantine_path: str
    acquired_path: str
    acquired_at: str
    validation_codes: list[str]
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.candidate_id, "candidate_id")
        _require_identifier(self.source_id, "source_id")
        _require_https_url(self.final_url, "final_url")
        if self.mime_type != "application/pdf":
            raise ValueError("mime_type must be application/pdf")
        _require_count(self.byte_count, "byte_count", positive=True)
        _require_count(self.page_count, "page_count", positive=True)
        _require_sha256(self.content_sha256, "content_sha256")
        _require_text(self.quarantine_path, "quarantine_path")
        _require_text(self.acquired_path, "acquired_path")
        _require_timestamp(self.acquired_at, "acquired_at")
        _require_text_list(self.validation_codes, "validation_codes", allow_empty=False)
        _freeze_fields(self, "validation_codes")


@dataclass(frozen=True)
class PageExtractionAudit:
    source_id: str
    page: int
    page_image_sha256: str
    native_text_chars: int
    image_count: int
    image_area_ratio: float
    table_count: int
    empty_table_cell_ratio: float
    table_columns_consistent: bool
    formula_signal_count: int
    visual_fallback_reasons: list[str]
    visual_reconstruction_applied: bool
    confidence: float
    warnings: list[str]
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.source_id, "source_id")
        _require_count(self.page, "page", positive=True)
        _require_sha256(self.page_image_sha256, "page_image_sha256")
        for value, field_name in (
            (self.native_text_chars, "native_text_chars"),
            (self.image_count, "image_count"),
            (self.table_count, "table_count"),
            (self.formula_signal_count, "formula_signal_count"),
        ):
            _require_count(value, field_name)
        _require_ratio(self.image_area_ratio, "image_area_ratio")
        _require_ratio(self.empty_table_cell_ratio, "empty_table_cell_ratio")
        _require_bool(self.table_columns_consistent, "table_columns_consistent")
        _require_text_list(
            self.visual_fallback_reasons,
            "visual_fallback_reasons",
            allow_empty=True,
        )
        _require_bool(
            self.visual_reconstruction_applied,
            "visual_reconstruction_applied",
        )
        _require_ratio(self.confidence, "confidence")
        _require_text_list(self.warnings, "warnings", allow_empty=True)
        _freeze_fields(self, "visual_fallback_reasons", "warnings")


@dataclass(frozen=True)
class CorpusSnapshot:
    snapshot_id: str
    source_ids: list[str]
    source_hashes: dict[str, str]
    license_review_ids: dict[str, str]
    created_by: str
    created_at: str
    purpose: str
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_identifier(self.snapshot_id, "snapshot_id")
        if not isinstance(self.source_ids, list) or not self.source_ids:
            raise ValueError("source_ids must be a non-empty list")
        for source_id in self.source_ids:
            _require_identifier(source_id, "source_ids")
        if self.source_ids != sorted(self.source_ids) or len(set(self.source_ids)) != len(
            self.source_ids
        ):
            raise ValueError("source_ids must be unique and sorted")
        if not isinstance(self.source_hashes, dict) or set(self.source_hashes) != set(
            self.source_ids
        ):
            raise ValueError("source_hashes keys must exactly match source_ids")
        if not isinstance(self.license_review_ids, dict) or set(
            self.license_review_ids
        ) != set(self.source_ids):
            raise ValueError("license_review_ids keys must exactly match source_ids")
        for digest in self.source_hashes.values():
            _require_sha256(digest, "source_hashes")
        for review_id in self.license_review_ids.values():
            _require_identifier(review_id, "license_review_ids")
        _require_text(self.created_by, "created_by")
        _require_timestamp(self.created_at, "created_at")
        _require_text(self.purpose, "purpose")
        _freeze_fields(self, "source_ids", "source_hashes", "license_review_ids")


@dataclass(frozen=True)
class MilestoneCheck:
    name: str
    passed: bool
    observed: object
    expected: object
    evidence_paths: list[str]

    def __post_init__(self) -> None:
        _require_text(self.name, "name")
        _require_bool(self.passed, "passed")
        _require_json_compatible(self.observed, "observed")
        _require_json_compatible(self.expected, "expected")
        _require_text_list(self.evidence_paths, "evidence_paths", allow_empty=True)
        _freeze_fields(self, "observed", "expected", "evidence_paths")


@dataclass(frozen=True)
class MilestoneReport:
    milestone: str
    snapshot_id: str
    index_version: str
    generated_at: str
    passed: bool
    checks: list[MilestoneCheck]
    metrics: dict[str, object]
    report_path: str
    schema_version: int = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_text(self.milestone, "milestone")
        _require_identifier(self.snapshot_id, "snapshot_id")
        _require_identifier(self.index_version, "index_version")
        _require_timestamp(self.generated_at, "generated_at")
        _require_bool(self.passed, "passed")
        if not isinstance(self.checks, list) or not self.checks:
            raise ValueError("checks must be a non-empty list")
        if any(not isinstance(check, MilestoneCheck) for check in self.checks):
            raise ValueError("checks must contain MilestoneCheck values")
        if self.passed is not all(check.passed for check in self.checks):
            raise ValueError("passed must equal all(check.passed)")
        if not isinstance(self.metrics, dict) or any(
            not isinstance(key, str) for key in self.metrics
        ):
            raise ValueError("metrics must be an object with string keys")
        _require_json_compatible(self.metrics, "metrics")
        _require_text(self.report_path, "report_path")
        _freeze_fields(self, "checks", "metrics")
