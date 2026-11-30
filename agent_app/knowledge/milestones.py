from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import threading
import unicodedata
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - milestone persistence is POSIX-only
    fcntl = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.candidates import CandidateStore, CandidateStoreError
from agent_app.knowledge.contracts import (
    AccessScope,
    DistillationReport,
    ExtractionReport,
    ExtractionStatus,
    RightsStatus,
    KnowledgeItemType,
    SourceLocator,
    SourceMetadata,
    VerificationStatus,
)
from agent_app.knowledge.index import (
    KnowledgeIndex,
    KnowledgeIndexBuildError,
    KnowledgeIndexService,
)
from agent_app.knowledge.jobs import KnowledgeJobError, KnowledgeJobStore
from agent_app.knowledge.licensing import (
    GLOBAL_FULL_TEXT_LICENSES,
    LICENSE_AUTHORITY_HOSTS,
    REQUIRED_GLOBAL_USES,
    RESERVED_REVIEWER_PREFIXES,
    LicenseReviewError,
    LicenseReviewService,
)
from agent_app.knowledge.pilot_contracts import (
    CorpusSnapshot,
    JobStatus,
    KnowledgeJobRecord,
    KnowledgeJobType,
    LicenseDisposition,
    LicenseReviewEvent,
    MilestoneCheck,
    MilestoneReport,
    OpenSourceCandidate,
    PageExtractionAudit,
    PilotSourceCategory,
    SourceLifecycleState,
)
from agent_app.knowledge.registry import SourceRegistry, SourceRegistryError
from agent_app.knowledge.snapshots import CorpusSnapshotService, SnapshotBuildError


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_MAX_EVALUATION_ARTIFACT_BYTES = 64 * 1024 * 1024
_SECURE_DIR_FD_SUPPORTED = (
    os.name == "posix"
    and fcntl is not None
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.link in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.link in os.supports_follow_symlinks
)
_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


class MilestoneEvaluationError(RuntimeError):
    pass


def _process_lock_for(path: Path) -> threading.RLock:
    key = str(path.absolute())
    with _PROCESS_LOCKS_GUARD:
        return _PROCESS_LOCKS.setdefault(key, threading.RLock())


class Milestone30Evaluator:
    REQUIRED_CATEGORY_COUNTS = {
        PilotSourceCategory.COMPLETE_MODELING_CASE: 8,
        PilotSourceCategory.MODELING_METHOD: 14,
        PilotSourceCategory.EXPERIMENT_VALIDATION: 5,
        PilotSourceCategory.WRITING_REPRODUCIBILITY: 3,
    }
    REQUIRED_JOB_TYPES = frozenset(
        {
            KnowledgeJobType.DISCOVERY,
            KnowledgeJobType.ACQUISITION,
            KnowledgeJobType.EXTRACTION,
            KnowledgeJobType.DISTILLATION,
            KnowledgeJobType.DETERMINISTIC_VERIFICATION,
            KnowledgeJobType.INDEX_BUILD,
        }
    )
    BLOCKING_EXTRACTION_CODES = frozenset(
        {
            "native_extraction_failed",
            "visual_fallback_required",
            "visual_reconstruction_failed",
            "visual_reconstruction_low_confidence",
            "table_column_mismatch",
            "page_hash_mismatch",
        }
    )
    REQUIRED_LANGUAGE_COUNTS = {"en": 12, "zh-CN": 18}
    MIN_VISUAL_CONFIDENCE = 0.8

    def __init__(
        self,
        knowledge_root: Path | str,
        *,
        snapshots: CorpusSnapshotService,
        candidates: CandidateStore,
        licenses: LicenseReviewService,
        registry: SourceRegistry,
        jobs: KnowledgeJobStore,
        indexes: KnowledgeIndexService,
        language_deviation_reason: str = "",
    ) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        self.snapshots = snapshots
        self.candidates = candidates
        self.licenses = licenses
        self.registry = registry
        self.jobs = jobs
        self.indexes = indexes
        if not isinstance(language_deviation_reason, str):
            raise ValueError("language_deviation_reason must be a string")
        self.language_deviation_reason = language_deviation_reason.strip()
        for name, service in (
            ("snapshots", snapshots),
            ("candidates", candidates),
            ("licenses", licenses),
            ("registry", registry),
            ("jobs", jobs),
        ):
            service_root = Path(getattr(service, "knowledge_root", "")).resolve()
            if service_root != self.knowledge_root:
                raise ValueError(f"{name} must use the milestone knowledge root")
        index_knowledge_root = Path(
            getattr(indexes, "knowledge_root", "")
        ).resolve()
        if index_knowledge_root != self.knowledge_root:
            raise ValueError("indexes must use the milestone knowledge root")

    def evaluate(
        self,
        snapshot_id: str,
        index_version: str,
    ) -> MilestoneReport:
        self._require_identifier(snapshot_id, "snapshot_id")
        self._require_identifier(index_version, "index_version")
        try:
            snapshot = self.snapshots.load(snapshot_id)
        except SnapshotBuildError as exc:
            raise MilestoneEvaluationError(
                f"unable to load immutable milestone snapshot: {exc}"
            ) from exc
        checks, metrics = self._run_checks(snapshot, index_version)
        report_path = self._report_path(snapshot_id, index_version)
        report = MilestoneReport(
            milestone="cumcm_open_pilot_30",
            snapshot_id=snapshot_id,
            index_version=index_version,
            generated_at=snapshot.created_at,
            passed=all(check.passed for check in checks),
            checks=checks,
            metrics=metrics,
            report_path=str(report_path),
        )
        self._write_report(report)
        return report

    def load(self, report_path: Path | str) -> MilestoneReport:
        path = Path(report_path)
        if not path.is_absolute():
            path = self.knowledge_root / path
        try:
            relative = path.absolute().relative_to(self.knowledge_root)
        except ValueError as exc:
            raise MilestoneEvaluationError(
                "milestone report must exist inside evaluations/milestone_30"
            ) from exc
        if (
            len(relative.parts) != 4
            or relative.parts[:2] != ("evaluations", "milestone_30")
            or not relative.parts[3].endswith(".json")
        ):
            raise MilestoneEvaluationError(
                "milestone report path has an invalid layout"
            )
        snapshot_id = relative.parts[2]
        index_version = relative.parts[3][:-5]
        self._require_identifier(snapshot_id, "snapshot_id")
        self._require_identifier(index_version, "index_version")
        expected_path = self._report_path(snapshot_id, index_version)
        if path.absolute() != expected_path:
            raise MilestoneEvaluationError("milestone report path is not canonical")
        with self._report_directory_descriptor(
            snapshot_id,
            create=False,
        ) as report_descriptor:
            with self._report_lock(report_descriptor, snapshot_id):
                return self._read_report_at(
                    report_descriptor,
                    index_version,
                    expected_path,
                )

    def _run_checks(
        self,
        snapshot: CorpusSnapshot,
        index_version: str,
    ) -> tuple[list[MilestoneCheck], dict[str, object]]:
        snapshot_path = (
            self.knowledge_root
            / "registry"
            / "snapshots"
            / f"{snapshot.snapshot_id}.json"
        )
        sources, source_errors = self._load_sources(snapshot)
        candidates, candidate_errors = self._load_candidates(sources)
        reviews, review_errors = self._load_reviews(sources)
        index, index_error = self._open_index(index_version)
        reports, audits, extraction_errors = self._load_extraction_artifacts(
            snapshot.source_ids
        )
        distillation_reports, distillation_errors = (
            self._load_distillation_reports(snapshot.source_ids)
        )
        cards, card_error = self._load_index_cards(index)
        jobs, jobs_error = self._load_jobs()
        related_jobs = self._related_jobs(
            jobs,
            snapshot,
            sources,
            index_version,
        )
        verification_report_hashes = self._verification_report_hashes(related_jobs)

        category_counts = Counter(
            candidate.category.value for candidate in candidates.values()
        )
        language_counts = Counter(source.language for source in sources.values())
        source_type_counts = Counter(
            source.source_type for source in sources.values()
        )
        task_counts = Counter(
            task
            for card in cards
            for task in self._string_list(card.get("model_families"))
        )
        card_counts = Counter(str(card.get("item_type", "unknown")) for card in cards)
        warning_counts, blocking_risks, mimo_count, audited_pages = (
            self._extraction_metrics(reports, audits, extraction_errors)
        )
        attempts_by_type = Counter(
            job.job_type.value for job in related_jobs for _ in range(job.attempts)
        )
        retries_by_type = Counter()
        for job in related_jobs:
            retries_by_type[job.job_type.value] += max(0, job.attempts - 1)
        production_version, pointer_valid = self._production_pointer_version()

        index_source_ids = (
            sorted(index.manifest.source_hashes) if index is not None else []
        )
        source_count_passed = (
            len(snapshot.source_ids) == 30
            and len(index_source_ids) == 30
            and index_source_ids == snapshot.source_ids
            and not source_errors
        )
        category_expected = {
            category.value: count
            for category, count in self.REQUIRED_CATEGORY_COUNTS.items()
        }
        category_observed = {
            category.value: category_counts.get(category.value, 0)
            for category in self.REQUIRED_CATEGORY_COUNTS
        }
        human_review_failures = self._human_review_failures(
            snapshot,
            sources,
            reviews,
            review_errors,
        )
        license_failures = self._license_failures(
            snapshot,
            sources,
            candidates,
            reviews,
            candidate_errors,
            review_errors,
        )
        extraction_failures = self._verified_extraction_failures(
            snapshot,
            sources,
            reports,
            extraction_errors,
        )
        locator_failures = self._card_locator_failures(
            index,
            cards,
            set(snapshot.source_ids),
        )
        card_verification_failures = self._card_verification_failures(
            index,
            cards,
            card_error,
            set(snapshot.source_ids),
            distillation_reports,
            distillation_errors,
            verification_report_hashes,
        )
        job_failures = self._job_failures(
            related_jobs,
            jobs_error,
            snapshot,
            index_version,
        )
        immutable_index_failures = self._immutable_index_failures(
            snapshot,
            index,
            index_error,
            related_jobs,
            index_version,
        )
        language_observed = {
            language: language_counts.get(language, 0)
            for language in sorted(
                set(language_counts) | set(self.REQUIRED_LANGUAGE_COUNTS)
            )
        }
        language_target_met = language_observed == self.REQUIRED_LANGUAGE_COUNTS
        language_passed = language_target_met or bool(
            self.language_deviation_reason
        )

        extraction_paths = [
            str(self._extraction_report_path(source_id))
            for source_id in snapshot.source_ids
        ]
        extraction_audit_paths = [
            str(self._page_audits_path(source_id))
            for source_id in snapshot.source_ids
        ]
        version_dir = self.indexes.versions_root / index_version
        checks = [
            self._check(
                "source_count",
                source_count_passed,
                {
                    "snapshot": len(snapshot.source_ids),
                    "index": len(index_source_ids),
                    "source_errors": source_errors,
                },
                {"snapshot": 30, "index": 30, "exact_same_sources": True},
                [str(snapshot_path), str(version_dir / "manifest.json")],
            ),
            self._check(
                "category_allocation",
                category_observed == category_expected and not candidate_errors,
                {
                    "counts": category_observed,
                    "candidate_errors": candidate_errors,
                },
                category_expected,
                [str(self.candidates.candidates_path), str(snapshot_path)],
            ),
            self._check(
                "human_license_review",
                not human_review_failures,
                human_review_failures,
                "latest snapshot-bound review for every source is human",
                [str(self.licenses.reviews_path), str(snapshot_path)],
            ),
            self._check(
                "license_evidence",
                not license_failures,
                license_failures,
                "current global license evidence is official, complete, and unexpired",
                [str(self.licenses.reviews_path), str(snapshot_path)],
            ),
            self._check(
                "verified_extraction",
                not extraction_failures,
                extraction_failures,
                "source metadata and extraction report are verified",
                extraction_paths,
            ),
            self._check(
                "unresolved_extraction_risk",
                not blocking_risks,
                blocking_risks,
                "no blocking warning or unresolved visual page",
                extraction_paths + extraction_audit_paths,
            ),
            self._check(
                "card_source_locators",
                not locator_failures,
                locator_failures,
                "every card locator resolves inside the selected snapshot",
                [str(version_dir / "metadata.sqlite3"), str(snapshot_path)],
            ),
            self._check(
                "card_verification",
                not card_verification_failures,
                card_verification_failures,
                "every indexed card is deterministically approved",
                [
                    str(version_dir / "metadata.sqlite3"),
                    str(self.knowledge_root / "distilled" / "distillation_reports"),
                    str(self.jobs.database_path),
                ],
            ),
            self._check(
                "durable_pipeline_jobs",
                not job_failures,
                job_failures,
                {
                    "completed_types": sorted(
                        job_type.value for job_type in self.REQUIRED_JOB_TYPES
                    ),
                    "no_blocking_status": True,
                    "verified_outputs": True,
                },
                [str(self.jobs.database_path)],
            ),
            self._check(
                "immutable_index",
                not immutable_index_failures,
                immutable_index_failures,
                {
                    "snapshot_id": snapshot.snapshot_id,
                    "source_hashes": snapshot.source_hashes,
                    "manifest_and_database_digests": "verified",
                },
                [
                    str(version_dir / "manifest.json"),
                    str(version_dir / "manifest.sha256"),
                    str(version_dir / "metadata.sqlite3"),
                ],
            ),
            self._check(
                "nonproduction_index",
                pointer_valid and production_version != index_version,
                {
                    "production_pointer_version": production_version,
                    "pointer_valid": pointer_valid,
                },
                {"must_not_equal": index_version},
                [str(self.indexes.current_path)],
            ),
            self._check(
                "language_availability",
                language_passed,
                {
                    "counts": language_observed,
                    "target_met": language_target_met,
                    "deviation_reason": self.language_deviation_reason,
                },
                {
                    "target_counts": self.REQUIRED_LANGUAGE_COUNTS,
                    "human_reason_required_on_deviation": True,
                },
                [str(self.registry.events_path), str(snapshot_path)],
            ),
        ]
        metrics: dict[str, object] = {
            "source_count": len(snapshot.source_ids),
            "category_counts": dict(sorted(category_observed.items())),
            "language_counts": dict(sorted(language_observed.items())),
            "language_target_met": language_target_met,
            "language_deviation_reason": self.language_deviation_reason,
            "source_type_counts": dict(sorted(source_type_counts.items())),
            "task_counts": dict(sorted(task_counts.items())),
            "mimo_fallback_count": mimo_count,
            "mimo_fallback_rate": (
                mimo_count / audited_pages if audited_pages else 0.0
            ),
            "extraction_warning_counts": dict(sorted(warning_counts.items())),
            "card_counts_by_type": dict(sorted(card_counts.items())),
            "job_attempts_by_type": dict(sorted(attempts_by_type.items())),
            "job_retries_by_type": dict(sorted(retries_by_type.items())),
            "production_pointer_version": production_version,
        }
        return checks, metrics

    def _load_sources(
        self,
        snapshot: CorpusSnapshot,
    ) -> tuple[dict[str, SourceMetadata], list[str]]:
        sources: dict[str, SourceMetadata] = {}
        errors: list[str] = []
        for source_id in snapshot.source_ids:
            try:
                source = self.registry.get(source_id)
            except SourceRegistryError:
                errors.append(f"{source_id}:missing_registry_source")
                continue
            if snapshot.source_hashes.get(source_id) != source.sha256:
                errors.append(f"{source_id}:source_hash_changed")
            sources[source_id] = source
        return sources, sorted(errors)

    def _load_candidates(
        self,
        sources: dict[str, SourceMetadata],
    ) -> tuple[dict[str, OpenSourceCandidate], list[str]]:
        candidates: dict[str, OpenSourceCandidate] = {}
        errors: list[str] = []
        for source_id, source in sources.items():
            try:
                candidate = self.candidates.get(source.candidate_id)
            except CandidateStoreError:
                errors.append(f"{source_id}:missing_candidate")
                continue
            candidates[source_id] = candidate
        return candidates, sorted(errors)

    def _load_reviews(
        self,
        sources: dict[str, SourceMetadata],
    ) -> tuple[dict[str, LicenseReviewEvent], list[str]]:
        reviews: dict[str, LicenseReviewEvent] = {}
        errors: list[str] = []
        for source_id, source in sources.items():
            try:
                history = self.licenses.history(source.candidate_id)
            except LicenseReviewError:
                errors.append(f"{source_id}:unreadable_review_history")
                continue
            if not history:
                errors.append(f"{source_id}:missing_review")
                continue
            reviews[source_id] = history[-1]
        return reviews, sorted(errors)

    def _open_index(
        self,
        index_version: str,
    ) -> tuple[KnowledgeIndex | None, str]:
        try:
            return self.indexes.open_version(index_version), ""
        except (KnowledgeIndexBuildError, OSError, ValueError) as exc:
            return None, type(exc).__name__

    def _load_extraction_artifacts(
        self,
        source_ids: list[str],
    ) -> tuple[
        dict[str, ExtractionReport],
        dict[str, list[PageExtractionAudit]],
        list[str],
    ]:
        reports: dict[str, ExtractionReport] = {}
        audits: dict[str, list[PageExtractionAudit]] = {}
        errors: list[str] = []
        for source_id in source_ids:
            try:
                reports[source_id] = self._load_json_dataclass(
                    self._extraction_report_path(source_id),
                    ExtractionReport,
                )
            except (MilestoneEvaluationError, TypeError, ValueError):
                errors.append(f"{source_id}:missing_or_invalid_extraction_report")
            try:
                audits[source_id] = self._load_jsonl_dataclasses(
                    self._page_audits_path(source_id),
                    PageExtractionAudit,
                )
            except (MilestoneEvaluationError, TypeError, ValueError):
                errors.append(f"{source_id}:missing_or_invalid_page_audit")
        return reports, audits, sorted(errors)

    def _load_distillation_reports(
        self,
        source_ids: list[str],
    ) -> tuple[dict[str, DistillationReport], list[str]]:
        reports: dict[str, DistillationReport] = {}
        errors: list[str] = []
        for source_id in source_ids:
            path = self._distillation_report_path(source_id)
            try:
                report = self._load_json_dataclass(path, DistillationReport)
            except (MilestoneEvaluationError, TypeError, ValueError):
                errors.append(f"{source_id}:missing_or_invalid_distillation_report")
                continue
            reports[source_id] = report
        return reports, sorted(errors)

    @staticmethod
    def _load_index_cards(
        index: KnowledgeIndex | None,
    ) -> tuple[list[dict[str, object]], str]:
        if index is None:
            return [], "index_unavailable"
        try:
            return index.iter_cards(), ""
        except (KnowledgeIndexBuildError, sqlite3.Error) as exc:
            return [], type(exc).__name__

    def _load_jobs(self) -> tuple[list[KnowledgeJobRecord], str]:
        try:
            return self.jobs.list_jobs(), ""
        except (KnowledgeJobError, OSError, ValueError) as exc:
            return [], type(exc).__name__

    def _verification_report_hashes(
        self,
        jobs: list[KnowledgeJobRecord],
    ) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for job in jobs:
            if (
                job.job_type != KnowledgeJobType.DETERMINISTIC_VERIFICATION
                or job.status != JobStatus.COMPLETED
            ):
                continue
            payload = self._job_output_payload(job)
            raw_hashes = payload.get("distillation_report_sha256")
            if isinstance(raw_hashes, dict):
                for source_id, digest in raw_hashes.items():
                    if (
                        isinstance(source_id, str)
                        and isinstance(digest, str)
                        and re.fullmatch(r"[0-9a-f]{64}", digest)
                    ):
                        hashes[source_id] = digest
            source_id = job.payload.get("source_id")
            report_sha256 = payload.get("report_sha256")
            if (
                isinstance(source_id, str)
                and isinstance(report_sha256, str)
                and re.fullmatch(r"[0-9a-f]{64}", report_sha256)
            ):
                hashes[source_id] = report_sha256
        return hashes

    def _related_jobs(
        self,
        jobs: list[KnowledgeJobRecord],
        snapshot: CorpusSnapshot,
        sources: dict[str, SourceMetadata],
        index_version: str,
    ) -> list[KnowledgeJobRecord]:
        selected_sources = set(snapshot.source_ids)
        selected_candidates = {
            source.candidate_id for source in sources.values()
        }
        related: list[KnowledgeJobRecord] = []
        for job in jobs:
            payload = job.payload
            if payload.get("snapshot_id") == snapshot.snapshot_id:
                if (
                    job.job_type != KnowledgeJobType.INDEX_BUILD
                    or payload.get("index_version") == index_version
                ):
                    related.append(job)
                continue
            if job.job_type == KnowledgeJobType.DISCOVERY:
                if (
                    job.status == JobStatus.COMPLETED
                    and self._discovery_candidate_ids(job) & selected_candidates
                ):
                    related.append(job)
                continue
            if (
                job.job_type == KnowledgeJobType.ACQUISITION
                and payload.get("candidate_id") in selected_candidates
            ):
                related.append(job)
                continue
            if (
                job.job_type
                in {
                    KnowledgeJobType.EXTRACTION,
                    KnowledgeJobType.DISTILLATION,
                    KnowledgeJobType.DETERMINISTIC_VERIFICATION,
                }
                and payload.get("source_id") in selected_sources
            ):
                related.append(job)
        return related

    @staticmethod
    def _human_review_failures(
        snapshot: CorpusSnapshot,
        sources: dict[str, SourceMetadata],
        reviews: dict[str, LicenseReviewEvent],
        review_errors: list[str],
    ) -> list[str]:
        failures = list(review_errors)
        for source_id in snapshot.source_ids:
            source = sources.get(source_id)
            review = reviews.get(source_id)
            if source is None or review is None:
                continue
            if review.review_id != snapshot.license_review_ids.get(source_id):
                failures.append(f"{source_id}:latest_review_changed")
            if review.reviewer_id.casefold().startswith(
                RESERVED_REVIEWER_PREFIXES
            ):
                failures.append(f"{source_id}:machine_reviewer")
        return sorted(set(failures))

    def _license_failures(
        self,
        snapshot: CorpusSnapshot,
        sources: dict[str, SourceMetadata],
        candidates: dict[str, OpenSourceCandidate],
        reviews: dict[str, LicenseReviewEvent],
        candidate_errors: list[str],
        review_errors: list[str],
    ) -> list[str]:
        failures = [*candidate_errors, *review_errors]
        now = datetime.now(timezone.utc)
        for source_id in snapshot.source_ids:
            source = sources.get(source_id)
            candidate = candidates.get(source_id)
            review = reviews.get(source_id)
            if source is None or candidate is None or review is None:
                continue
            evidence = review.evidence
            uses = {value.strip().casefold() for value in evidence.allowed_uses}
            evidence_hash = hashlib.sha256(
                unicodedata.normalize(
                    "NFC",
                    evidence.license_text.replace("\r\n", "\n").replace("\r", "\n"),
                ).encode("utf-8")
            ).hexdigest()
            try:
                recheck_after = datetime.fromisoformat(evidence.recheck_after)
            except ValueError:
                recheck_after = datetime.min.replace(tzinfo=timezone.utc)
            official = self._is_official_evidence(candidate, evidence.evidence_url)
            state = None
            try:
                state = self.candidates.current_state(source.candidate_id)
            except CandidateStoreError:
                pass
            conditions = {
                "snapshot_review": review.review_id
                == snapshot.license_review_ids.get(source_id),
                "approved_decision": review.decision
                == LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
                "global_license": review.license_id in GLOBAL_FULL_TEXT_LICENSES,
                "required_uses": REQUIRED_GLOBAL_USES.issubset(uses),
                "evidence_hash": evidence_hash == evidence.evidence_text_sha256,
                "source_evidence_hash": source.license_evidence_sha256
                == evidence.evidence_text_sha256,
                "source_review_id": source.license_review_id == review.review_id,
                "source_license_id": source.license_id == review.license_id.value,
                "official_url": official,
                "future_recheck": recheck_after > now,
                "source_rights": source.rights_status
                == RightsStatus.APPROVED_FULL_TEXT,
                "source_scope": source.access_scope == AccessScope.GLOBAL_READ_ONLY,
                "candidate_state": state == SourceLifecycleState.APPROVED_FOR_INDEX,
            }
            for condition, passed in conditions.items():
                if not passed:
                    failures.append(f"{source_id}:{condition}")
        return sorted(set(failures))

    @staticmethod
    def _is_official_evidence(
        candidate: OpenSourceCandidate,
        evidence_url: str,
    ) -> bool:
        hostname = (urlsplit(evidence_url).hostname or "").casefold().rstrip(".")
        candidate_hosts = {
            (urlsplit(url).hostname or "").casefold().rstrip(".")
            for url in (
                candidate.canonical_url,
                candidate.landing_page_url,
                candidate.asset_url,
            )
            if url
        }
        candidate_hosts.update(host.casefold().rstrip(".") for host in candidate.allowed_asset_hosts)
        return hostname in candidate_hosts or any(
            hostname == authority or hostname.endswith(f".{authority}")
            for authority in LICENSE_AUTHORITY_HOSTS
        )

    @staticmethod
    def _verified_extraction_failures(
        snapshot: CorpusSnapshot,
        sources: dict[str, SourceMetadata],
        reports: dict[str, ExtractionReport],
        extraction_errors: list[str],
    ) -> list[str]:
        failures = list(extraction_errors)
        for source_id in snapshot.source_ids:
            source = sources.get(source_id)
            report = reports.get(source_id)
            if source is None:
                failures.append(f"{source_id}:missing_source")
            elif source.extraction_status != ExtractionStatus.VERIFIED:
                failures.append(f"{source_id}:source_not_verified")
            if report is None:
                continue
            if report.source_id != source_id:
                failures.append(f"{source_id}:report_source_mismatch")
            if report.status != ExtractionStatus.VERIFIED:
                failures.append(f"{source_id}:report_not_verified")
        return sorted(set(failures))

    def _extraction_metrics(
        self,
        reports: dict[str, ExtractionReport],
        audits: dict[str, list[PageExtractionAudit]],
        extraction_errors: list[str],
    ) -> tuple[Counter[str], list[str], int, int]:
        warning_counts: Counter[str] = Counter()
        blocking = list(extraction_errors)
        mimo_count = 0
        audited_pages = 0
        for source_id, report in reports.items():
            for warning in report.warnings:
                warning_counts[warning.code] += 1
                if warning.code in self.BLOCKING_EXTRACTION_CODES:
                    blocking.append(f"{source_id}:{warning.code}")
        for source_id, source_audits in audits.items():
            report = reports.get(source_id)
            if report is not None and len(source_audits) != report.page_count:
                blocking.append(f"{source_id}:page_audit_count_mismatch")
            observed_pages = [audit.page for audit in source_audits]
            if len(observed_pages) != len(set(observed_pages)):
                blocking.append(f"{source_id}:duplicate_page_audit")
            if report is not None and sorted(observed_pages) != list(
                range(1, report.page_count + 1)
            ):
                blocking.append(f"{source_id}:incomplete_page_audit_coverage")
            for audit in source_audits:
                audited_pages += 1
                if audit.source_id != source_id:
                    blocking.append(
                        f"{source_id}:page_{audit.page}:audit_source_mismatch"
                    )
                if audit.visual_reconstruction_applied:
                    mimo_count += 1
                    if audit.confidence < self.MIN_VISUAL_CONFIDENCE:
                        warning_counts[
                            "visual_reconstruction_low_confidence"
                        ] += 1
                        blocking.append(
                            f"{source_id}:page_{audit.page}:"
                            "visual_reconstruction_low_confidence"
                        )
                for code in [*audit.warnings, *audit.visual_fallback_reasons]:
                    warning_counts[code] += 1
                    if code in self.BLOCKING_EXTRACTION_CODES:
                        blocking.append(f"{source_id}:page_{audit.page}:{code}")
                if audit.visual_fallback_reasons and not audit.visual_reconstruction_applied:
                    blocking.append(
                        f"{source_id}:page_{audit.page}:visual_fallback_required"
                    )
                if not audit.table_columns_consistent:
                    warning_counts["table_column_mismatch"] += 1
                    blocking.append(
                        f"{source_id}:page_{audit.page}:table_column_mismatch"
                    )
        return warning_counts, sorted(set(blocking)), mimo_count, audited_pages

    @staticmethod
    def _card_locator_failures(
        index: KnowledgeIndex | None,
        cards: list[dict[str, object]],
        selected_sources: set[str],
    ) -> list[str]:
        if index is None:
            return ["index_unavailable"]
        failures: list[str] = []
        for card in cards:
            item_id = str(card.get("item_id", "unknown"))
            source_ids = set(Milestone30Evaluator._string_list(card.get("source_ids")))
            if not source_ids:
                failures.append(f"{item_id}:missing_source_ids")
            elif not source_ids.issubset(selected_sources):
                failures.append(f"{item_id}:source_outside_snapshot")
            refs = card.get("source_refs_json")
            if not isinstance(refs, list):
                failures.append(f"{item_id}:invalid_source_refs")
                continue
            locator_sources: set[str] = set()
            for raw_ref in refs:
                try:
                    locator = from_json_dict(SourceLocator, raw_ref)
                except (TypeError, ValueError):
                    failures.append(f"{item_id}:invalid_locator")
                    continue
                locator_sources.add(locator.source_id)
                if locator.source_id not in selected_sources:
                    failures.append(f"{item_id}:locator_outside_snapshot")
                elif not index.source_locator_exists(locator):
                    failures.append(f"{item_id}:stale_locator")
            if locator_sources != source_ids:
                failures.append(f"{item_id}:source_locator_set_mismatch")
        return sorted(set(failures))

    def _card_verification_failures(
        self,
        index: KnowledgeIndex | None,
        cards: list[dict[str, object]],
        card_error: str,
        selected_sources: set[str],
        reports: dict[str, DistillationReport],
        report_errors: list[str],
        trusted_report_hashes: dict[str, str],
    ) -> list[str]:
        failures: list[str] = list(report_errors)
        if index is None:
            failures.append("index_unavailable")
        if card_error:
            failures.append(card_error)
        if not cards:
            failures.append("no_indexed_cards")
        if index is not None and len(cards) != index.manifest.counts.get("cards", -1):
            failures.append("card_count_mismatch")
        manifest_hashes = index.manifest.card_hashes if index is not None else {}
        card_ids = {str(card.get("item_id", "")) for card in cards}
        if set(manifest_hashes) != card_ids:
            failures.append("manifest_card_set_mismatch")
        covered_sources: set[str] = set()
        for source_id in selected_sources:
            report = reports.get(source_id)
            if report is None:
                failures.append(f"{source_id}:missing_approval_report")
                continue
            report_path = self._distillation_report_path(source_id)
            if report.source_id != source_id:
                failures.append(f"{source_id}:approval_report_source_mismatch")
            if report.verification_status != VerificationStatus.APPROVED:
                failures.append(f"{source_id}:approval_report_not_approved")
            trusted_hash = trusted_report_hashes.get(source_id)
            try:
                actual_hash = hashlib.sha256(
                    self._read_regular_file(
                        report_path,
                        "distillation verification report",
                    )
                ).hexdigest()
            except MilestoneEvaluationError:
                actual_hash = ""
            if not trusted_hash or actual_hash != trusted_hash:
                failures.append(f"{source_id}:approval_report_not_receipt_bound")
        for card in cards:
            item_id = str(card.get("item_id", "unknown"))
            if card.get("verification_status") != VerificationStatus.APPROVED.value:
                failures.append(f"{item_id}:not_approved")
            source_ids = set(self._string_list(card.get("source_ids")))
            covered_sources.update(source_ids)
            content = card.get("content_json")
            if not isinstance(content, dict):
                failures.append(f"{item_id}:invalid_content_json")
                continue
            content_digest = hashlib.sha256(self._json_bytes(content)).hexdigest()
            if manifest_hashes.get(item_id) != content_digest:
                failures.append(f"{item_id}:manifest_card_hash_mismatch")
            artifact_path = self._card_artifact_path(card)
            if artifact_path is None:
                failures.append(f"{item_id}:unknown_card_type")
                continue
            try:
                artifact_payload = json.loads(
                    self._read_regular_file(
                        artifact_path,
                        "approved card artifact",
                    ).decode("utf-8")
                )
            except (
                MilestoneEvaluationError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ):
                failures.append(f"{item_id}:missing_or_invalid_card_artifact")
                continue
            if artifact_payload != content:
                failures.append(f"{item_id}:card_artifact_content_mismatch")
            for source_id in source_ids:
                report = reports.get(source_id)
                if report is None:
                    continue
                approved_paths = {
                    self._resolve_artifact_path(value)
                    for value in report.approved_paths
                    if isinstance(value, str) and value
                }
                if artifact_path.resolve() not in approved_paths:
                    failures.append(f"{item_id}:not_bound_to_approval_report")
        if covered_sources != selected_sources:
            failures.append("approved_card_source_coverage_mismatch")
        return sorted(set(failures))

    def _job_failures(
        self,
        jobs: list[KnowledgeJobRecord],
        jobs_error: str,
        snapshot: CorpusSnapshot,
        index_version: str,
    ) -> list[str]:
        failures: list[str] = [jobs_error] if jobs_error else []
        expected_sources = snapshot.source_ids
        expected_source_set = set(expected_sources)
        expected_candidates: set[str] = set()
        for source_id in snapshot.source_ids:
            try:
                expected_candidates.add(self.registry.get(source_id).candidate_id)
            except SourceRegistryError:
                continue
        for job_type in self.REQUIRED_JOB_TYPES:
            completed = [
                job
                for job in jobs
                if job.job_type == job_type and job.status == JobStatus.COMPLETED
            ]
            if not completed:
                failures.append(f"{job_type.value}:missing_completed_job")
            for job in completed:
                if not self._job_output_is_valid(job):
                    failures.append(f"{job.job_id}:invalid_output")
            if job_type in {
                KnowledgeJobType.ACQUISITION,
                KnowledgeJobType.EXTRACTION,
                KnowledgeJobType.DISTILLATION,
                KnowledgeJobType.DETERMINISTIC_VERIFICATION,
            }:
                covered_sources = self._covered_job_sources(
                    completed,
                    job_type,
                    snapshot,
                )
                for source_id in sorted(expected_source_set - covered_sources):
                    failures.append(
                        f"{job_type.value}:{source_id}:missing_completed_job"
                    )
            if job_type == KnowledgeJobType.DISCOVERY:
                discovered_candidates: set[str] = set()
                for job in completed:
                    discovered_candidates.update(self._discovery_candidate_ids(job))
                for candidate_id in sorted(
                    expected_candidates - discovered_candidates
                ):
                    failures.append(
                        f"discovery:{candidate_id}:missing_completed_job"
                    )
            if job_type == KnowledgeJobType.INDEX_BUILD:
                for job in completed:
                    if job.payload.get("snapshot_id") != snapshot.snapshot_id:
                        failures.append(f"{job.job_id}:snapshot_binding_mismatch")
                    if job.payload.get("index_version") != index_version:
                        failures.append(f"{job.job_id}:index_binding_mismatch")
                    if job.payload.get("source_ids") != expected_sources:
                        failures.append(f"{job.job_id}:source_binding_mismatch")
        blocked_statuses = {
            JobStatus.RUNNING,
            JobStatus.RETRYABLE_FAILED,
            JobStatus.BLOCKED,
        }
        failures.extend(
            f"{job.job_id}:{job.status.value}"
            for job in jobs
            if job.status in blocked_statuses
        )
        return sorted(set(failures))

    def _discovery_candidate_ids(self, job: KnowledgeJobRecord) -> set[str]:
        result = self._job_output_payload(job)
        report_path = result.get("report_path")
        report_sha256 = result.get("report_sha256")
        if (
            not isinstance(report_path, str)
            or not isinstance(report_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", report_sha256)
        ):
            return set()
        try:
            path = self._path_within_root(report_path, "discovery report")
            content = self._read_regular_file(path, "discovery report")
            if hashlib.sha256(content).hexdigest() != report_sha256:
                return set()
            payload = json.loads(content.decode("utf-8"))
        except (
            MilestoneEvaluationError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            return set()
        registrations = payload.get("registrations") if isinstance(payload, dict) else None
        if not isinstance(registrations, list):
            return set()
        return {
            candidate_id
            for registration in registrations
            if isinstance(registration, dict)
            for candidate_id in [registration.get("candidate_id")]
            if isinstance(candidate_id, str) and candidate_id
        }

    def _covered_job_sources(
        self,
        jobs: list[KnowledgeJobRecord],
        job_type: KnowledgeJobType,
        snapshot: CorpusSnapshot,
    ) -> set[str]:
        expected_sources = set(snapshot.source_ids)
        source_by_candidate: dict[str, str] = {}
        for source_id in snapshot.source_ids:
            try:
                source = self.registry.get(source_id)
            except SourceRegistryError:
                continue
            source_by_candidate[source.candidate_id] = source_id
        covered: set[str] = set()
        for job in jobs:
            aggregate_sources = job.payload.get("source_ids")
            if (
                isinstance(aggregate_sources, list)
                and all(isinstance(source_id, str) for source_id in aggregate_sources)
                and set(aggregate_sources) == expected_sources
            ):
                covered.update(expected_sources)
                continue
            if job_type == KnowledgeJobType.ACQUISITION:
                source_id = source_by_candidate.get(
                    str(job.payload.get("candidate_id", ""))
                )
                result = self._job_output_payload(job)
                report = result.get("report")
                if not isinstance(report, dict) or report.get("source_id") != source_id:
                    continue
            else:
                source_id = job.payload.get("source_id")
            if isinstance(source_id, str) and source_id in expected_sources:
                covered.add(source_id)
        return covered

    def _job_output_is_valid(self, job: KnowledgeJobRecord) -> bool:
        return self._job_output_bytes(job) is not None

    def _job_output_bytes(self, job: KnowledgeJobRecord) -> bytes | None:
        if not job.output_path or not job.output_sha256:
            return None
        try:
            path = self._path_within_root(job.output_path, "job output")
            if path.name != f"{job.output_sha256}.artifact":
                return None
            content = self._read_regular_file(path, "job output")
        except MilestoneEvaluationError:
            return None
        if hashlib.sha256(content).hexdigest() != job.output_sha256:
            return None
        return content

    def _job_output_payload(self, job: KnowledgeJobRecord) -> dict[str, object]:
        content = self._job_output_bytes(job)
        if content is None:
            return {}
        try:
            payload = json.loads(content.decode("utf-8"))
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            return {}
        if not isinstance(payload, dict):
            return {}
        result = payload.get("result")
        if isinstance(result, dict):
            expected_envelope = {
                "job_id": job.job_id,
                "job_type": job.job_type.value,
                "input_sha256": job.input_sha256,
                "handler_version": job.handler_version,
            }
            if any(
                payload.get(field) != expected
                for field, expected in expected_envelope.items()
            ):
                return {}
            return result
        return payload

    def _path_within_root(self, value: Path | str, label: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.knowledge_root / path
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(self.knowledge_root)
        except (OSError, ValueError) as exc:
            raise MilestoneEvaluationError(
                f"{label} must remain within the knowledge root"
            ) from exc
        return resolved

    def _immutable_index_failures(
        self,
        snapshot: CorpusSnapshot,
        index: KnowledgeIndex | None,
        index_error: str,
        jobs: list[KnowledgeJobRecord],
        index_version: str,
    ) -> list[str]:
        failures: list[str] = [index_error] if index_error else []
        if index is None:
            failures.append("index_unavailable")
            return sorted(set(failures))
        manifest = index.manifest
        if manifest.snapshot_id != snapshot.snapshot_id:
            failures.append("snapshot_id_mismatch")
        if manifest.source_hashes != snapshot.source_hashes:
            failures.append("snapshot_source_hashes_mismatch")
        if not manifest.database_sha256:
            failures.append("missing_database_digest")
        manifest_path = index.version_dir / "manifest.json"
        try:
            manifest_digest = hashlib.sha256(
                self._read_regular_file(manifest_path, "index manifest")
            ).hexdigest()
        except MilestoneEvaluationError:
            manifest_digest = ""
            failures.append("unreadable_index_manifest")
        receipts = [
            self._job_output_payload(job)
            for job in jobs
            if (
                job.job_type == KnowledgeJobType.INDEX_BUILD
                and job.status == JobStatus.COMPLETED
                and job.payload.get("snapshot_id") == snapshot.snapshot_id
                and job.payload.get("index_version") == index_version
                and job.payload.get("source_ids") == snapshot.source_ids
            )
        ]
        if not receipts:
            failures.append("missing_snapshot_bound_index_receipt")
        elif not any(
            receipt.get("snapshot_id") == snapshot.snapshot_id
            and receipt.get("index_version") == index_version
            and receipt.get("source_ids") == snapshot.source_ids
            and receipt.get("manifest_sha256") == manifest_digest
            for receipt in receipts
        ):
            failures.append("index_manifest_not_receipt_bound")
        return sorted(set(failures))

    def _production_pointer_version(self) -> tuple[str, bool]:
        if not self.indexes.current_path.exists():
            return "", True
        try:
            payload = json.loads(
                self._read_regular_file(
                    self.indexes.current_path,
                    "production index pointer",
                ).decode("utf-8")
            )
            version = payload["index_version"]
        except (
            MilestoneEvaluationError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ):
            return "", False
        return (version, True) if isinstance(version, str) and version else ("", False)

    def _write_report(self, report: MilestoneReport) -> None:
        report_bytes = self._json_bytes(to_json_dict(report))
        digest_bytes = (
            hashlib.sha256(report_bytes).hexdigest().encode("ascii") + b"\n"
        )
        report_name, digest_name = self._report_names(report.index_version)
        with self._report_directory_descriptor(
            report.snapshot_id,
            create=True,
        ) as report_descriptor:
            with self._report_lock(report_descriptor, report.snapshot_id):
                report_exists = self._entry_exists_at(
                    report_descriptor,
                    report_name,
                )
                digest_exists = self._entry_exists_at(
                    report_descriptor,
                    digest_name,
                )
                if digest_exists and not report_exists:
                    metadata = os.stat(
                        digest_name,
                        dir_fd=report_descriptor,
                        follow_symlinks=False,
                    )
                    if not stat.S_ISREG(metadata.st_mode):
                        raise MilestoneEvaluationError(
                            "orphan milestone digest is not a regular file"
                        )
                    os.unlink(digest_name, dir_fd=report_descriptor)
                    os.fsync(report_descriptor)
                    digest_exists = False
                if report_exists and not digest_exists:
                    existing_report = self._read_regular_at(
                        report_descriptor,
                        report_name,
                        "milestone report",
                    )
                    if existing_report != report_bytes:
                        raise MilestoneEvaluationError(
                            "conflicting incomplete milestone report publication"
                        )
                    self._write_new_file_at(
                        report_descriptor,
                        digest_name,
                        digest_bytes,
                    )
                    return
                if report_exists and digest_exists:
                    existing_report = self._read_regular_at(
                        report_descriptor,
                        report_name,
                        "milestone report",
                    )
                    existing_digest = self._read_regular_at(
                        report_descriptor,
                        digest_name,
                        "milestone report digest",
                    )
                    if (
                        existing_report != report_bytes
                        or existing_digest != digest_bytes
                    ):
                        raise MilestoneEvaluationError(
                            "conflicting milestone report already exists"
                        )
                    return
                self._write_new_file_at(
                    report_descriptor,
                    digest_name,
                    digest_bytes,
                )
                try:
                    self._write_new_file_at(
                        report_descriptor,
                        report_name,
                        report_bytes,
                    )
                except Exception:
                    try:
                        os.unlink(digest_name, dir_fd=report_descriptor)
                        os.fsync(report_descriptor)
                    except FileNotFoundError:
                        pass
                    raise

    def _report_path(self, snapshot_id: str, index_version: str) -> Path:
        return (
            self.knowledge_root
            / "evaluations"
            / "milestone_30"
            / snapshot_id
            / f"{index_version}.json"
        )

    @contextmanager
    def _report_directory_descriptor(
        self,
        snapshot_id: str,
        *,
        create: bool,
    ) -> Iterator[int]:
        if not _SECURE_DIR_FD_SUPPORTED:
            raise MilestoneEvaluationError(
                "secure milestone report persistence is unavailable on this platform"
            )
        self._require_identifier(snapshot_id, "snapshot_id")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current = os.open(self.knowledge_root, flags)
            descriptors.append(current)
            for part in ("evaluations", "milestone_30", snapshot_id):
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=current)
                    except FileExistsError:
                        pass
                    else:
                        os.fsync(current)
                current = os.open(part, flags, dir_fd=current)
                descriptors.append(current)
        except OSError as exc:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
            descriptors.clear()
            raise MilestoneEvaluationError(
                "milestone report directory must be a regular directory"
            ) from exc
        try:
            yield descriptors[-1]
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @contextmanager
    def _report_lock(
        self,
        report_descriptor: int,
        snapshot_id: str,
    ) -> Iterator[None]:
        lock_name = ".milestone-report.lock"
        lock_path = self._report_path(snapshot_id, "lock").parent / lock_name
        with _process_lock_for(lock_path):
            descriptor = os.open(
                lock_name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=report_descriptor,
            )
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise MilestoneEvaluationError(
                        "milestone report lock must be a regular file"
                    )
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    @staticmethod
    def _write_new_file_at(
        report_descriptor: int,
        name: str,
        content: bytes,
    ) -> None:
        temp_name = f".{name}.{uuid4().hex}.tmp"
        descriptor = os.open(
            temp_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW,
            0o600,
            dir_fd=report_descriptor,
        )
        try:
            offset = 0
            while offset < len(content):
                written = os.write(descriptor, content[offset:])
                if written <= 0:
                    raise MilestoneEvaluationError(
                        f"short write while publishing {name}"
                    )
                offset += written
            os.fsync(descriptor)
            os.fchmod(descriptor, 0o400)
        finally:
            os.close(descriptor)
        try:
            try:
                os.link(
                    temp_name,
                    name,
                    src_dir_fd=report_descriptor,
                    dst_dir_fd=report_descriptor,
                    follow_symlinks=False,
                )
            except FileExistsError as exc:
                raise MilestoneEvaluationError(
                    f"conflicting milestone report already exists: {name}"
                ) from exc
            os.fsync(report_descriptor)
        finally:
            try:
                os.unlink(temp_name, dir_fd=report_descriptor)
            except FileNotFoundError:
                pass
            os.fsync(report_descriptor)

    def _read_report_at(
        self,
        report_descriptor: int,
        index_version: str,
        report_path: Path,
    ) -> MilestoneReport:
        report_name, digest_name = self._report_names(index_version)
        report_bytes = self._read_regular_at(
            report_descriptor,
            report_name,
            "milestone report",
        )
        digest_bytes = self._read_regular_at(
            report_descriptor,
            digest_name,
            "milestone report digest",
        )
        try:
            stored_digest = digest_bytes.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise MilestoneEvaluationError("invalid milestone report digest") from exc
        if stored_digest != hashlib.sha256(report_bytes).hexdigest():
            raise MilestoneEvaluationError("milestone report digest mismatch")
        try:
            report = from_json_dict(
                MilestoneReport,
                json.loads(report_bytes.decode("utf-8")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise MilestoneEvaluationError(f"invalid milestone report: {exc}") from exc
        if report.report_path != str(report_path):
            raise MilestoneEvaluationError(
                "milestone report path does not match content"
            )
        return report

    @staticmethod
    def _report_names(index_version: str) -> tuple[str, str]:
        Milestone30Evaluator._require_identifier(index_version, "index_version")
        report_name = f"{index_version}.json"
        return report_name, f"{report_name}.sha256"

    @staticmethod
    def _entry_exists_at(directory_descriptor: int, name: str) -> bool:
        try:
            os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    @staticmethod
    def _read_regular_at(
        directory_descriptor: int,
        name: str,
        label: str,
    ) -> bytes:
        try:
            descriptor = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=directory_descriptor,
            )
        except OSError as exc:
            raise MilestoneEvaluationError(
                f"{label} must be a readable regular file"
            ) from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise MilestoneEvaluationError(f"{label} must be a regular file")
            if before.st_size > _MAX_EVALUATION_ARTIFACT_BYTES:
                raise MilestoneEvaluationError(f"{label} exceeds the byte limit")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(
                    descriptor,
                    min(
                        1024 * 1024,
                        _MAX_EVALUATION_ARTIFACT_BYTES + 1 - total,
                    ),
                )
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_EVALUATION_ARTIFACT_BYTES:
                    raise MilestoneEvaluationError(f"{label} exceeds the byte limit")
                chunks.append(chunk)
            after = os.fstat(descriptor)
            identity = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            if identity != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                raise MilestoneEvaluationError(f"{label} changed while reading")
            path_metadata = os.stat(
                name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(path_metadata.st_mode)
                or identity
                != (
                    path_metadata.st_dev,
                    path_metadata.st_ino,
                    path_metadata.st_size,
                    path_metadata.st_mtime_ns,
                )
            ):
                raise MilestoneEvaluationError(f"{label} changed while reading")
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    @staticmethod
    def _read_regular_file(path: Path, label: str) -> bytes:
        try:
            descriptor = os.open(
                path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
        except OSError as exc:
            raise MilestoneEvaluationError(
                f"{label} must be a readable regular file"
            ) from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise MilestoneEvaluationError(f"{label} must be a regular file")
            if before.st_size > _MAX_EVALUATION_ARTIFACT_BYTES:
                raise MilestoneEvaluationError(f"{label} exceeds the byte limit")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(
                    descriptor,
                    min(
                        1024 * 1024,
                        _MAX_EVALUATION_ARTIFACT_BYTES + 1 - total,
                    ),
                )
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_EVALUATION_ARTIFACT_BYTES:
                    raise MilestoneEvaluationError(f"{label} exceeds the byte limit")
                chunks.append(chunk)
            after = os.fstat(descriptor)
            before_identity = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            after_identity = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            )
            try:
                path_metadata = os.stat(path, follow_symlinks=False)
            except OSError as exc:
                raise MilestoneEvaluationError(f"{label} path changed") from exc
            path_identity = (
                path_metadata.st_dev,
                path_metadata.st_ino,
                path_metadata.st_size,
                path_metadata.st_mtime_ns,
            )
            if (
                before_identity != after_identity
                or before_identity != path_identity
                or not stat.S_ISREG(path_metadata.st_mode)
            ):
                raise MilestoneEvaluationError(f"{label} changed while reading")
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    @classmethod
    def _load_json_dataclass(cls, path: Path, data_type: type):
        try:
            payload = json.loads(
                cls._read_regular_file(path, path.name).decode("utf-8")
            )
            return from_json_dict(data_type, payload)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise MilestoneEvaluationError(f"invalid artifact {path}: {exc}") from exc

    @classmethod
    def _load_jsonl_dataclasses(cls, path: Path, data_type: type) -> list:
        try:
            text = cls._read_regular_file(path, path.name).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MilestoneEvaluationError(f"invalid artifact {path}: {exc}") from exc
        values = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                values.append(from_json_dict(data_type, json.loads(line)))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise MilestoneEvaluationError(
                    f"invalid artifact {path}:{line_number}: {exc}"
                ) from exc
        if not values:
            raise MilestoneEvaluationError(f"artifact has no records: {path}")
        return values

    def _extraction_report_path(self, source_id: str) -> Path:
        return self.knowledge_root / "extracted" / source_id / "extraction_report.json"

    def _page_audits_path(self, source_id: str) -> Path:
        return self.knowledge_root / "extracted" / source_id / "page_quality.jsonl"

    def _distillation_report_path(self, source_id: str) -> Path:
        return (
            self.knowledge_root
            / "distilled"
            / "distillation_reports"
            / f"{source_id}.json"
        )

    def _card_artifact_path(self, card: dict[str, object]) -> Path | None:
        item_id = str(card.get("item_id", ""))
        directories = {
            KnowledgeItemType.PAPER_PROFILE.value: "paper_profiles",
            KnowledgeItemType.METHOD_CARD.value: "method_cards",
            KnowledgeItemType.SECTION_PATTERN_CARD.value: "section_cards",
            KnowledgeItemType.REVIEW_RUBRIC_CARD.value: "review_cards",
        }
        directory = directories.get(str(card.get("item_type", "")))
        if directory is None or not _IDENTIFIER_RE.fullmatch(item_id):
            return None
        return self.knowledge_root / "distilled" / directory / f"{item_id}.json"

    def _resolve_artifact_path(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.knowledge_root / path
        return path.resolve()

    @staticmethod
    def _string_list(value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, str)]

    @staticmethod
    def _check(
        name: str,
        passed: bool,
        observed: object,
        expected: object,
        evidence_paths: list[str],
    ) -> MilestoneCheck:
        return MilestoneCheck(
            name=name,
            passed=passed,
            observed=observed,
            expected=expected,
            evidence_paths=sorted(set(evidence_paths)),
        )

    @staticmethod
    def _json_bytes(value: object) -> bytes:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @staticmethod
    def _require_identifier(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
            raise MilestoneEvaluationError(f"{field_name} must be an identifier")
