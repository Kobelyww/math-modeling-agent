from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator
from uuid import uuid4

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.infra.paths import ensure_within
from agent_app.knowledge.acquisition import (
    AcquisitionBlocked,
    AcquisitionRetryable,
    source_id_for_candidate,
)
from agent_app.knowledge.candidates import CandidateStore, CandidateStoreError
from agent_app.knowledge.contracts import (
    AccessScope,
    Corpus,
    CoverageState,
    DistillationReport,
    ExtractionReport,
    ExtractionStatus,
    RightsStatus,
    SourceMetadata,
    VerificationStatus,
)
from agent_app.knowledge.distillation import (
    PROMPT_VERSION,
    DistillationCandidateArtifact,
    KnowledgeDistillationError,
)
from agent_app.knowledge.extraction import KnowledgeExtractionError
from agent_app.knowledge.index import KnowledgeIndexBuildError
from agent_app.knowledge.jobs import KnowledgeJobError, KnowledgeJobSpec, KnowledgeJobStore
from agent_app.knowledge.licensing import LicenseReviewError
from agent_app.knowledge.model_clients import (
    ModelClientResponseError,
    ModelClientTransientError,
)
from agent_app.knowledge.pilot_contracts import (
    AcquisitionReport,
    DiscoveryBatchReport,
    JobStatus,
    KnowledgeJobRecord,
    KnowledgeJobType,
    SourceLifecycleState,
)
from agent_app.knowledge.providers.base import (
    ProviderDiscoveryError,
    ProviderDiscoveryTransientError,
)
from agent_app.knowledge.registry import SourceRegistry, SourceRegistryError
from agent_app.knowledge.snapshots import (
    CorpusSnapshotService,
    SnapshotBuildError,
    SnapshotRightsError,
)


_MAX_BOUND_ARTIFACT_BYTES = 64 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


class PilotPipelineError(RuntimeError):
    """Base class for errors with an explicit worker retry policy."""

    retryable = False

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PipelineRetryableError(PilotPipelineError):
    retryable = True


class PipelineBlockedError(PilotPipelineError):
    retryable = False


@dataclass(frozen=True)
class PilotRuntimeServices:
    candidates: CandidateStore
    discovery: object
    licenses: object
    jobs: KnowledgeJobStore
    registry: SourceRegistry
    acquisition: object
    extraction: object
    distillation: object
    indexes: object


@dataclass(frozen=True)
class _StageOutput:
    path: Path
    sha256: str
    result: dict[str, object]


class PilotKnowledgePipeline:
    HANDLER_VERSIONS = {
        KnowledgeJobType.DISCOVERY: "pilot-discovery-v7",
        KnowledgeJobType.ACQUISITION: "pilot-acquisition-v1",
        KnowledgeJobType.EXTRACTION: "pilot-extraction-v1",
        KnowledgeJobType.DISTILLATION: "pilot-distillation-v1",
        KnowledgeJobType.DETERMINISTIC_VERIFICATION: "pilot-verification-v1",
        KnowledgeJobType.INDEX_BUILD: "pilot-index-build-v1",
    }

    def __init__(
        self,
        services: PilotRuntimeServices,
        *,
        clock: Callable[[], datetime] | None = None,
        lease_seconds: int = 300,
    ) -> None:
        if not isinstance(services, PilotRuntimeServices):
            raise ValueError("services must be PilotRuntimeServices")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int):
            raise ValueError("lease_seconds must be an integer")
        if not 1 <= lease_seconds <= 86_400:
            raise ValueError("lease_seconds must be between 1 and 86400")
        self.services = services
        self.clock = clock or (lambda: datetime.now().astimezone())
        if not callable(self.clock):
            raise ValueError("clock must be callable")
        self.lease_seconds = lease_seconds
        self.knowledge_root = Path(self.services.jobs.knowledge_root).resolve()
        for service_name in ("candidates", "registry"):
            service_root = Path(
                getattr(self.services, service_name).knowledge_root
            ).resolve()
            if service_root != self.knowledge_root:
                raise ValueError(f"{service_name} must use the job-store knowledge root")

    def enqueue_discovery(
        self,
        *,
        query_set_path: Path | str,
        provider_names: list[str],
        max_records_per_query: int,
        manual_manifest_path: Path | str | None = None,
    ) -> KnowledgeJobRecord:
        supplied_query_path = Path(query_set_path)
        query_hash = self._external_file_sha256(
            supplied_query_path,
            "query set",
        )
        query_path = supplied_query_path.resolve(strict=True)
        supplied_manifest_path = (
            Path(manual_manifest_path)
            if manual_manifest_path is not None
            else None
        )
        manifest_hash = (
            self._external_file_sha256(
                supplied_manifest_path,
                "manual manifest",
            )
            if supplied_manifest_path is not None
            else ""
        )
        manifest_path = (
            supplied_manifest_path.resolve(strict=True)
            if supplied_manifest_path is not None
            else None
        )
        payload: dict[str, object] = {
            "query_set_path": str(query_path),
            "query_set_sha256": query_hash,
            "provider_names": list(provider_names),
            "max_records_per_query": max_records_per_query,
            "manual_manifest_path": str(manifest_path) if manifest_path else "",
            "manual_manifest_sha256": manifest_hash,
        }
        return self.services.jobs.enqueue(
            KnowledgeJobSpec(
                job_type=KnowledgeJobType.DISCOVERY,
                stable_key=f"discover:{query_hash[:20]}",
                input_sha256=self._job_input_hash(
                    KnowledgeJobType.DISCOVERY,
                    payload,
                ),
                payload=payload,
                handler_version=self.HANDLER_VERSIONS[KnowledgeJobType.DISCOVERY],
            )
        )

    def enqueue_acquisition(self, candidate_id: str) -> KnowledgeJobRecord:
        review = self.services.licenses.latest_approved_review(candidate_id)
        review_sha256 = self._hash_json(to_json_dict(review))
        payload = {
            "candidate_id": candidate_id,
            "license_review_id": review.review_id,
            "license_review_sha256": review_sha256,
        }
        return self.services.jobs.enqueue(
            KnowledgeJobSpec(
                job_type=KnowledgeJobType.ACQUISITION,
                stable_key=f"acquire:{candidate_id}",
                input_sha256=self._job_input_hash(
                    KnowledgeJobType.ACQUISITION,
                    payload,
                ),
                payload=payload,
                handler_version=self.HANDLER_VERSIONS[KnowledgeJobType.ACQUISITION],
            )
        )

    def enqueue_index_build(
        self,
        *,
        snapshot_id: str,
        snapshot_sha256: str,
        index_version: str,
        coverage_state: CoverageState,
        publish: bool = False,
    ) -> KnowledgeJobRecord:
        if not isinstance(coverage_state, CoverageState):
            raise ValueError("coverage_state must be CoverageState")
        snapshot_service = CorpusSnapshotService(
            self.knowledge_root,
            candidates=self.services.candidates,
            licenses=self.services.licenses,
            registry=self.services.registry,
        )
        snapshot = snapshot_service.load(
            snapshot_id,
            expected_sha256=snapshot_sha256,
        )
        source_ids = list(snapshot.source_ids)
        payload = {
            "snapshot_id": snapshot_id,
            "snapshot_sha256": snapshot_sha256,
            "index_version": index_version,
            "source_ids": source_ids,
            "coverage_state": coverage_state.value,
            "publish": publish,
        }
        return self.services.jobs.enqueue(
            KnowledgeJobSpec(
                job_type=KnowledgeJobType.INDEX_BUILD,
                stable_key=f"index:{snapshot_id}:{index_version}",
                input_sha256=self._job_input_hash(
                    KnowledgeJobType.INDEX_BUILD,
                    payload,
                ),
                payload=payload,
                handler_version=self.HANDLER_VERSIONS[KnowledgeJobType.INDEX_BUILD],
            )
        )

    def run_once(
        self,
        *,
        worker_id: str,
        job_types: set[KnowledgeJobType] | None = None,
    ) -> KnowledgeJobRecord | None:
        now = self._now()
        self.services.jobs.recover_expired_leases(now=now)
        selected_types = job_types or set(self.HANDLER_VERSIONS)
        job = self.services.jobs.claim(
            worker_id=worker_id,
            job_types=selected_types,
            lease_seconds=self.lease_seconds,
            now=now,
        )
        if job is None:
            return None
        return self._dispatch_and_record(job)

    def run_until_idle(
        self,
        *,
        worker_id: str,
        max_jobs: int,
        job_types: set[KnowledgeJobType] | None = None,
    ) -> list[KnowledgeJobRecord]:
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise ValueError("max_jobs must be a positive integer")
        processed: list[KnowledgeJobRecord] = []
        for _ in range(max_jobs):
            result = self.run_once(worker_id=worker_id, job_types=job_types)
            if result is None:
                break
            processed.append(result)
        return processed

    def _dispatch_and_record(self, job: KnowledgeJobRecord) -> KnowledgeJobRecord:
        try:
            handler = {
                KnowledgeJobType.DISCOVERY: self._handle_discovery,
                KnowledgeJobType.ACQUISITION: self._handle_acquisition,
                KnowledgeJobType.EXTRACTION: self._handle_extraction,
                KnowledgeJobType.DISTILLATION: self._handle_distillation,
                KnowledgeJobType.DETERMINISTIC_VERIFICATION: self._handle_verification,
                KnowledgeJobType.INDEX_BUILD: self._handle_index_build,
            }[job.job_type]
            output = handler(job)
            return self.services.jobs.complete(
                job.job_id,
                lease_token=job.lease_token,
                output_path=output.path,
                output_sha256=output.sha256,
                now=self._now(),
            )
        except (LicenseReviewError, SnapshotRightsError):
            self._audit_rights_withdrawal(job)
            return self._fail_job(
                job,
                code="rights_withdrawn",
                message="current license approval is no longer valid",
                retryable=False,
            )
        except PilotPipelineError as exc:
            return self._fail_job(
                job,
                code=exc.code,
                message=str(exc),
                retryable=exc.retryable,
            )
        except AcquisitionBlocked as exc:
            return self._fail_job(
                job,
                code=exc.code,
                message="acquisition was blocked by policy or upstream response",
                retryable=False,
            )
        except AcquisitionRetryable as exc:
            return self._fail_job(
                job,
                code=exc.code,
                message="acquisition failed with a transient upstream error",
                retryable=True,
            )
        except (TimeoutError, ConnectionError) as exc:
            return self._fail_job(
                job,
                code="transient_service_error",
                message=type(exc).__name__,
                retryable=True,
            )
        except ModelClientTransientError:
            return self._fail_job(
                job,
                code="model_client_transient_error",
                message="model client is temporarily unavailable",
                retryable=True,
            )
        except ModelClientResponseError:
            return self._fail_job(
                job,
                code="model_client_response_error",
                message="model client rejected the request or response",
                retryable=False,
            )
        except ProviderDiscoveryTransientError:
            return self._fail_job(
                job,
                code="discovery_transient_error",
                message="discovery provider is temporarily unavailable",
                retryable=True,
            )
        except (
            CandidateStoreError,
            KnowledgeDistillationError,
            KnowledgeExtractionError,
            KnowledgeIndexBuildError,
            KnowledgeJobError,
            SnapshotBuildError,
            ProviderDiscoveryError,
            SourceRegistryError,
            TypeError,
            ValueError,
        ) as exc:
            return self._fail_job(
                job,
                code="invalid_stage_artifact",
                message=type(exc).__name__,
                retryable=False,
            )
        except OSError as exc:
            return self._fail_job(
                job,
                code="storage_unavailable",
                message=type(exc).__name__,
                retryable=True,
            )
        except Exception as exc:  # pragma: no cover - defensive worker boundary
            return self._fail_job(
                job,
                code="unhandled_pipeline_error",
                message=type(exc).__name__,
                retryable=False,
            )

    def _fail_job(
        self,
        job: KnowledgeJobRecord,
        *,
        code: str,
        message: str,
        retryable: bool,
    ) -> KnowledgeJobRecord:
        return self.services.jobs.fail(
            job.job_id,
            lease_token=job.lease_token,
            error_code=code,
            message=message,
            retryable=retryable,
            now=self._now(),
        )

    def _handle_discovery(self, job: KnowledgeJobRecord) -> _StageOutput:
        payload = job.payload
        receipt = self._load_receipt(job)
        if receipt is not None:
            self._validate_discovery_result(receipt.result)
            return receipt
        query_path = Path(self._required_text(payload, "query_set_path"))
        query_snapshot = self._verify_external_file(
            query_path,
            self._required_sha256(payload, "query_set_sha256"),
            "query set",
        )
        manifest_text = self._optional_text(payload, "manual_manifest_path")
        manifest_path = Path(manifest_text) if manifest_text else None
        manifest_snapshot: bytes | None = None
        if manifest_path is not None:
            manifest_snapshot = self._verify_external_file(
                manifest_path,
                self._required_sha256(payload, "manual_manifest_sha256"),
                "manual manifest",
            )
        provider_names = payload.get("provider_names")
        max_records = payload.get("max_records_per_query")
        if not isinstance(provider_names, list) or any(
            not isinstance(name, str) or not name for name in provider_names
        ):
            raise PipelineBlockedError("invalid_discovery_payload", "invalid providers")
        if isinstance(max_records, bool) or not isinstance(max_records, int):
            raise PipelineBlockedError("invalid_discovery_payload", "invalid query cap")
        with self._lease_heartbeat(job):
            report = self.services.discovery.discover_query_set(
                query_path,
                list(provider_names),
                max_records,
                manual_manifest_path=manifest_path,
                query_set_snapshot=query_snapshot,
                manual_manifest_snapshot=manifest_snapshot,
                discovery_run_version=job.handler_version,
            )
        if not isinstance(report, DiscoveryBatchReport):
            raise PipelineBlockedError(
                "invalid_discovery_report",
                "discovery returned an invalid report",
            )
        report_path = self._root_path(report.report_path)
        _, report_sha256 = self._read_bound_file(report_path)
        result = {
            "report": to_json_dict(report),
            "report_path": str(report_path),
            "report_sha256": report_sha256,
        }
        return self._write_receipt(job, result)

    def _handle_acquisition(self, job: KnowledgeJobRecord) -> _StageOutput:
        candidate_id = self._required_text(job.payload, "candidate_id")
        with self._approved_review(job, candidate_id) as review:
            receipt = self._load_receipt(job)
            if receipt is None:
                report = self.services.acquisition.acquire(candidate_id)
                if not isinstance(report, AcquisitionReport):
                    raise PipelineBlockedError(
                        "invalid_acquisition_report",
                        "acquisition returned an invalid report",
                    )
                report_path = Path(
                    self.services.acquisition.report_path(
                        candidate_id,
                        report.content_sha256,
                    )
                )
                report_bytes, report_sha256 = self._read_bound_file(report_path)
                stored_report = self._decode_dataclass(
                    AcquisitionReport,
                    report_bytes,
                    "acquisition report",
                )
                if to_json_dict(stored_report) != to_json_dict(report):
                    raise PipelineBlockedError(
                        "acquisition_report_mismatch",
                        "acquisition report does not match the returned artifact",
                    )
                self._validate_acquisition_report(report, candidate_id)
                self._read_bound_file(
                    Path(report.acquired_path),
                    expected_sha256=report.content_sha256,
                )
                receipt = self._write_receipt(
                    job,
                    {
                        "report": to_json_dict(report),
                        "acquisition_report_path": str(report_path.resolve()),
                        "acquisition_report_sha256": report_sha256,
                        "acquired_path": str(Path(report.acquired_path).resolve()),
                        "acquired_sha256": report.content_sha256,
                    },
                )
            report = self._validate_acquisition_result(receipt.result, candidate_id)
            source = self._source_metadata(report, review)
            self._ensure_source_registered(source)
            self._ensure_candidate_state(
                candidate_id,
                SourceLifecycleState.ACQUIRED_QUARANTINE,
                actor="pilot_pipeline:acquisition",
                reason="Licensed PDF passed bounded acquisition validation.",
                input_sha256=receipt.sha256,
                already_after={
                    SourceLifecycleState.EXTRACTION_PENDING,
                    SourceLifecycleState.EXTRACTED,
                    SourceLifecycleState.VISUAL_REVIEW_REQUIRED,
                    SourceLifecycleState.EXTRACTION_FAILED,
                    SourceLifecycleState.DISTILLATION_PENDING,
                    SourceLifecycleState.CARD_REVIEW_PENDING,
                    SourceLifecycleState.APPROVED_FOR_INDEX,
                },
            )
            self._ensure_candidate_state(
                candidate_id,
                SourceLifecycleState.EXTRACTION_PENDING,
                actor="pilot_pipeline:acquisition",
                reason="Acquired source is registered and ready for extraction.",
                input_sha256=receipt.sha256,
                already_after={
                    SourceLifecycleState.EXTRACTED,
                    SourceLifecycleState.VISUAL_REVIEW_REQUIRED,
                    SourceLifecycleState.EXTRACTION_FAILED,
                    SourceLifecycleState.DISTILLATION_PENDING,
                    SourceLifecycleState.CARD_REVIEW_PENDING,
                    SourceLifecycleState.APPROVED_FOR_INDEX,
                },
            )
            self._enqueue_downstream(
                upstream_job=job,
                upstream_output=receipt,
                job_type=KnowledgeJobType.EXTRACTION,
                stable_key=f"extract:{report.source_id}",
                payload={
                    "candidate_id": candidate_id,
                    "source_id": report.source_id,
                    "license_review_id": review.review_id,
                    "license_review_sha256": self._hash_json(to_json_dict(review)),
                    "acquisition_report_path": receipt.result[
                        "acquisition_report_path"
                    ],
                    "acquisition_report_sha256": receipt.result[
                        "acquisition_report_sha256"
                    ],
                    "acquired_path": receipt.result["acquired_path"],
                    "acquired_sha256": receipt.result["acquired_sha256"],
                },
            )
            return receipt

    def _handle_extraction(self, job: KnowledgeJobRecord) -> _StageOutput:
        self._require_upstream_completed(job)
        candidate_id = self._required_text(job.payload, "candidate_id")
        source_id = self._required_text(job.payload, "source_id")
        with self._approved_review(job, candidate_id):
            source = self.services.registry.get(source_id)
            self._validate_source_rights(source, candidate_id)
            receipt = self._load_receipt(job)
            if receipt is None:
                acquisition_report = self._load_acquisition_report_from_job(job)
                acquired_path = Path(
                    self._required_text(job.payload, "acquired_path")
                )
                acquired_sha256 = self._required_sha256(
                    job.payload,
                    "acquired_sha256",
                )
                self._read_bound_file(
                    acquired_path,
                    expected_sha256=acquired_sha256,
                )
                if acquisition_report.content_sha256 != acquired_sha256:
                    raise PipelineBlockedError(
                        "acquired_hash_mismatch",
                        "acquired PDF is not bound to its acquisition report",
                    )
                self._prepare_extraction_retry(job, source)
                source = self.services.registry.get(source_id)
                try:
                    report = self.services.extraction.extract_pdf(source, acquired_path)
                except Exception:
                    self._record_extraction_failure(job, source_id, candidate_id)
                    raise
                if not isinstance(report, ExtractionReport):
                    raise PipelineBlockedError(
                        "invalid_extraction_report",
                        "extraction returned an invalid report",
                    )
                report_path = Path(self.services.extraction.report_path(source_id))
                report_bytes, report_sha256 = self._read_bound_file(report_path)
                stored_report = self._decode_dataclass(
                    ExtractionReport,
                    report_bytes,
                    "extraction report",
                )
                if to_json_dict(stored_report) != to_json_dict(report):
                    raise PipelineBlockedError(
                        "extraction_report_mismatch",
                        "extraction report does not match the returned artifact",
                    )
                artifacts: dict[str, dict[str, str]] = {
                    "report": {
                        "path": str(report_path.resolve()),
                        "sha256": report_sha256,
                    }
                }
                if report.status == ExtractionStatus.VERIFIED:
                    segments_path = self._extraction_artifact_path(
                        "segments_path",
                        source_id,
                        "segments.jsonl",
                    )
                    document_path = self._extraction_artifact_path(
                        "document_path",
                        source_id,
                        "document.md",
                    )
                    _, segments_sha256 = self._read_bound_file(segments_path)
                    _, document_sha256 = self._read_bound_file(document_path)
                    artifacts["segments"] = {
                        "path": str(segments_path),
                        "sha256": segments_sha256,
                    }
                    artifacts["document"] = {
                        "path": str(document_path),
                        "sha256": document_sha256,
                    }
                receipt = self._write_receipt(
                    job,
                    {
                        "report": to_json_dict(report),
                        "artifacts": artifacts,
                    },
                )
            report = self._validate_extraction_result(receipt.result, source_id)
            self.services.registry.record_extraction_status(
                source_id,
                report.status,
                reason="Pilot extraction completed with a hash-bound report.",
            )
            if report.status == ExtractionStatus.VERIFIED:
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.EXTRACTED,
                    actor="pilot_pipeline:extraction",
                    reason="Page-level extraction passed deterministic quality checks.",
                    input_sha256=receipt.sha256,
                    already_after={
                        SourceLifecycleState.DISTILLATION_PENDING,
                        SourceLifecycleState.CARD_REVIEW_PENDING,
                        SourceLifecycleState.APPROVED_FOR_INDEX,
                    },
                )
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.DISTILLATION_PENDING,
                    actor="pilot_pipeline:extraction",
                    reason="Verified extraction is ready for knowledge distillation.",
                    input_sha256=receipt.sha256,
                    already_after={
                        SourceLifecycleState.CARD_REVIEW_PENDING,
                        SourceLifecycleState.APPROVED_FOR_INDEX,
                    },
                )
                artifacts = self._artifact_map(receipt.result)
                self._enqueue_downstream(
                    upstream_job=job,
                    upstream_output=receipt,
                    job_type=KnowledgeJobType.DISTILLATION,
                    stable_key=f"distill:{source_id}",
                    payload={
                        "candidate_id": candidate_id,
                        "source_id": source_id,
                        "license_review_id": job.payload["license_review_id"],
                        "license_review_sha256": job.payload[
                            "license_review_sha256"
                        ],
                        "extraction_report_path": artifacts["report"]["path"],
                        "extraction_report_sha256": artifacts["report"]["sha256"],
                        "segments_path": artifacts["segments"]["path"],
                        "segments_sha256": artifacts["segments"]["sha256"],
                        "distillation_model": self._distillation_model_name(),
                        "prompt_version": PROMPT_VERSION,
                    },
                )
            elif report.status == ExtractionStatus.VISUAL_REVIEW_REQUIRED:
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.VISUAL_REVIEW_REQUIRED,
                    actor="pilot_pipeline:extraction",
                    reason="Extraction requires manual visual review before distillation.",
                    input_sha256=receipt.sha256,
                )
            elif report.status == ExtractionStatus.FAILED:
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.EXTRACTION_FAILED,
                    actor="pilot_pipeline:extraction",
                    reason="Extraction failed deterministic validation.",
                    input_sha256=receipt.sha256,
                )
                raise PipelineBlockedError(
                    "extraction_failed",
                    "extraction did not produce a reviewable artifact",
                )
            else:
                raise PipelineBlockedError(
                    "invalid_extraction_status",
                    "extraction returned a non-terminal status",
                )
            return receipt

    def _handle_distillation(self, job: KnowledgeJobRecord) -> _StageOutput:
        self._require_upstream_completed(job)
        candidate_id = self._required_text(job.payload, "candidate_id")
        source_id = self._required_text(job.payload, "source_id")
        with self._approved_review(job, candidate_id):
            source = self.services.registry.get(source_id)
            self._validate_source_rights(source, candidate_id)
            if source.extraction_status != ExtractionStatus.VERIFIED:
                raise PipelineBlockedError(
                    "extraction_not_verified",
                    "distillation requires verified extraction",
                )
            receipt = self._load_receipt(job)
            if receipt is None:
                self._read_bound_file(
                    Path(
                        self._required_text(
                            job.payload,
                            "extraction_report_path",
                        )
                    ),
                    expected_sha256=self._required_sha256(
                        job.payload,
                        "extraction_report_sha256",
                    ),
                )
                self._read_bound_file(
                    Path(self._required_text(job.payload, "segments_path")),
                    expected_sha256=self._required_sha256(
                        job.payload,
                        "segments_sha256",
                    ),
                )
                artifact = self._generate_or_recover_reserved_candidate(
                    job,
                    source_id,
                )
                self._validate_candidate_artifact(artifact, source_id)
                receipt = self._write_receipt(
                    job,
                    {"candidate_artifact": to_json_dict(artifact)},
                )
            artifact = self._candidate_artifact_from_result(receipt.result, source_id)
            self._enqueue_downstream(
                upstream_job=job,
                upstream_output=receipt,
                job_type=KnowledgeJobType.DETERMINISTIC_VERIFICATION,
                stable_key=f"verify:{source_id}:{artifact.content_sha256}",
                payload={
                    "candidate_id": candidate_id,
                    "source_id": source_id,
                    "license_review_id": job.payload["license_review_id"],
                    "license_review_sha256": job.payload["license_review_sha256"],
                    "extraction_report_path": job.payload[
                        "extraction_report_path"
                    ],
                    "extraction_report_sha256": job.payload[
                        "extraction_report_sha256"
                    ],
                    "segments_path": job.payload["segments_path"],
                    "segments_sha256": job.payload["segments_sha256"],
                    **to_json_dict(artifact),
                },
            )
            return receipt

    def _handle_verification(self, job: KnowledgeJobRecord) -> _StageOutput:
        self._require_upstream_completed(job)
        candidate_id = self._required_text(job.payload, "candidate_id")
        source_id = self._required_text(job.payload, "source_id")
        with self._approved_review(job, candidate_id):
            source = self.services.registry.get(source_id)
            self._validate_source_rights(source, candidate_id)
            receipt = self._load_receipt(job)
            if receipt is None:
                extraction_report_sha256 = self._required_sha256(
                    job.payload,
                    "extraction_report_sha256",
                )
                segments_sha256 = self._required_sha256(
                    job.payload,
                    "segments_sha256",
                )
                self._read_bound_file(
                    Path(
                        self._required_text(
                            job.payload,
                            "extraction_report_path",
                        )
                    ),
                    expected_sha256=extraction_report_sha256,
                )
                self._read_bound_file(
                    Path(self._required_text(job.payload, "segments_path")),
                    expected_sha256=segments_sha256,
                )
                artifact = self._candidate_artifact_from_payload(
                    job.payload,
                    source_id,
                )
                report = self.services.distillation.verify_candidate(
                    artifact,
                    extraction_report_sha256=extraction_report_sha256,
                    segments_sha256=segments_sha256,
                )
                if not isinstance(report, DistillationReport):
                    raise PipelineBlockedError(
                        "invalid_verification_report",
                        "verifier returned an invalid report",
                    )
                report_path = Path(report.report_path)
                _, report_sha256 = self._read_bound_file(report_path)
                approved_artifacts: dict[str, str] = {}
                for approved_path in report.approved_paths:
                    path = Path(approved_path)
                    _, digest = self._read_bound_file(path)
                    approved_artifacts[str(path.resolve())] = digest
                receipt = self._write_receipt(
                    job,
                    {
                        "report": to_json_dict(report),
                        "report_path": str(report_path.resolve()),
                        "report_sha256": report_sha256,
                        "approved_artifacts": approved_artifacts,
                    },
                )
            report = self._validate_verification_result(receipt.result, source_id)
            if report.verification_status == VerificationStatus.APPROVED:
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.APPROVED_FOR_INDEX,
                    actor="pilot_pipeline:verification",
                    reason="Deterministic card verification approved all published artifacts.",
                    input_sha256=receipt.sha256,
                )
            elif report.verification_status == VerificationStatus.REJECTED:
                self._ensure_candidate_state(
                    candidate_id,
                    SourceLifecycleState.CARD_REVIEW_PENDING,
                    actor="pilot_pipeline:verification",
                    reason="Deterministic verification requires card review.",
                    input_sha256=receipt.sha256,
                )
            else:
                raise PipelineBlockedError(
                    "invalid_verification_status",
                    "verification returned a non-terminal status",
                )
            return receipt

    def _generate_or_recover_reserved_candidate(
        self,
        job: KnowledgeJobRecord,
        source_id: str,
    ) -> DistillationCandidateArtifact:
        reservation, created = self._load_or_create_generation_reservation(
            job,
            source_id,
        )
        if not created:
            recovered = self._recover_reserved_candidate(reservation, source_id)
            if recovered is None:
                raise PipelineBlockedError(
                    "paid_call_outcome_unknown",
                    "a prior paid generation call has no recoverable artifact",
                )
            return recovered
        extraction_report_sha256 = self._required_sha256(
            job.payload,
            "extraction_report_sha256",
        )
        segments_sha256 = self._required_sha256(
            job.payload,
            "segments_sha256",
        )
        with self._lease_heartbeat(job):
            return self.services.distillation.generate_candidate(
                source_id,
                extraction_report_sha256=extraction_report_sha256,
                segments_sha256=segments_sha256,
                reservation_id=job.job_id,
            )

    def _load_or_create_generation_reservation(
        self,
        job: KnowledgeJobRecord,
        source_id: str,
    ) -> tuple[dict[str, object], bool]:
        existing = self._load_generation_reservation(job)
        if existing is not None:
            self._validate_generation_reservation(existing, job, source_id)
            return existing, False
        reservation = {
            "job_id": job.job_id,
            "input_sha256": job.input_sha256,
            "handler_version": job.handler_version,
            "source_id": source_id,
            "extraction_report_sha256": self._required_sha256(
                job.payload,
                "extraction_report_sha256",
            ),
            "segments_sha256": self._required_sha256(
                job.payload,
                "segments_sha256",
            ),
            "candidate_namespace": job.job_id,
            "model": self._required_text(job.payload, "distillation_model"),
            "prompt_version": self._required_text(job.payload, "prompt_version"),
            "reserved_at": job.created_at,
        }
        content = self._canonical_bytes(reservation)
        digest = hashlib.sha256(content).hexdigest()
        directory = self._receipt_directory(job)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"generation_reservation_{digest}.json"
        won_reservation = self._write_immutable_file(path, content)
        loaded = self._load_generation_reservation(job)
        if loaded is None:
            raise PipelineRetryableError(
                "generation_reservation_failed",
                "paid generation reservation was not durable",
            )
        self._validate_generation_reservation(loaded, job, source_id)
        return loaded, won_reservation

    def _load_generation_reservation(
        self,
        job: KnowledgeJobRecord,
    ) -> dict[str, object] | None:
        directory = self._receipt_directory(job)
        if not directory.exists():
            return None
        paths = sorted(directory.glob("generation_reservation_*.json"))
        if not paths:
            return None
        if len(paths) != 1:
            raise PipelineBlockedError(
                "ambiguous_generation_reservation",
                "multiple paid-call reservations exist for one job",
            )
        path = paths[0]
        digest = path.stem.removeprefix("generation_reservation_")
        if len(digest) != 64:
            raise PipelineBlockedError(
                "invalid_generation_reservation",
                "paid-call reservation filename is invalid",
            )
        content, _ = self._read_bound_file(path, expected_sha256=digest)
        try:
            value = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PipelineBlockedError(
                "invalid_generation_reservation",
                "paid-call reservation is not valid JSON",
            ) from exc
        if not isinstance(value, dict):
            raise PipelineBlockedError(
                "invalid_generation_reservation",
                "paid-call reservation must be a JSON object",
            )
        return value

    def _validate_generation_reservation(
        self,
        reservation: dict[str, object],
        job: KnowledgeJobRecord,
        source_id: str,
    ) -> None:
        expected = {
            "job_id": job.job_id,
            "input_sha256": job.input_sha256,
            "handler_version": job.handler_version,
            "source_id": source_id,
            "extraction_report_sha256": self._required_sha256(
                job.payload,
                "extraction_report_sha256",
            ),
            "segments_sha256": self._required_sha256(
                job.payload,
                "segments_sha256",
            ),
            "candidate_namespace": job.job_id,
            "model": self._required_text(job.payload, "distillation_model"),
            "prompt_version": self._required_text(job.payload, "prompt_version"),
            "reserved_at": job.created_at,
        }
        if any(reservation.get(key) != value for key, value in expected.items()):
            raise PipelineBlockedError(
                "generation_reservation_mismatch",
                "paid-call reservation is not bound to the current job",
            )
        for key in ("model", "prompt_version", "reserved_at"):
            self._required_text(reservation, key)
        try:
            reserved_at = datetime.fromisoformat(str(reservation["reserved_at"]))
        except ValueError as exc:
            raise PipelineBlockedError(
                "invalid_generation_reservation",
                "paid-call reservation timestamp is invalid",
            ) from exc
        if reserved_at.tzinfo is None:
            raise PipelineBlockedError(
                "invalid_generation_reservation",
                "paid-call reservation timestamp must be timezone-aware",
            )

    def _recover_reserved_candidate(
        self,
        reservation: dict[str, object],
        source_id: str,
    ) -> DistillationCandidateArtifact | None:
        current = self._candidate_artifacts(
            source_id,
            reservation_id=str(reservation["candidate_namespace"]),
        )
        created_names = sorted(current)
        if not created_names:
            return None
        if len(created_names) != 1:
            raise PipelineBlockedError(
                "ambiguous_generated_candidate",
                "paid generation produced multiple unbound candidates",
            )
        name = created_names[0]
        path, digest = current[name]
        return DistillationCandidateArtifact(
            source_id=source_id,
            model=str(reservation["model"]),
            prompt_version=str(reservation["prompt_version"]),
            candidate_path=str(path),
            content_sha256=digest,
            created_at=str(reservation["reserved_at"]),
        )

    def _candidate_artifacts(
        self,
        source_id: str,
        *,
        reservation_id: str,
    ) -> dict[str, tuple[Path, str]]:
        directory = ensure_within(
            self.knowledge_root
            / "quarantine"
            / "distillation"
            / source_id
            / "reservations"
            / reservation_id,
            self.knowledge_root,
        )
        if not directory.exists():
            return {}
        if directory.is_symlink() or not directory.is_dir():
            raise PipelineBlockedError(
                "invalid_candidate_directory",
                "distillation candidate directory is invalid",
            )
        artifacts: dict[str, tuple[Path, str]] = {}
        for path in sorted(directory.glob("candidate_*.json")):
            digest = path.stem.removeprefix("candidate_")
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise PipelineBlockedError(
                    "invalid_candidate_artifact",
                    "distillation candidate filename is invalid",
                )
            _, actual = self._read_bound_file(path, expected_sha256=digest)
            artifacts[path.name] = (path.resolve(), actual)
        return artifacts

    def _distillation_model_name(self) -> str:
        service = self.services.distillation
        generator = getattr(service, "generator", None)
        if generator is None:
            generator = getattr(getattr(service, "delegate", None), "generator", None)
        value = getattr(generator, "model_name", "configured_reasoning_model")
        if not isinstance(value, str) or not value.strip():
            return "configured_reasoning_model"
        return value

    @contextmanager
    def _lease_heartbeat(self, job: KnowledgeJobRecord) -> Iterator[None]:
        try:
            self.services.jobs.heartbeat(
                job.job_id,
                worker_id=job.lease_owner,
                lease_token=job.lease_token,
                lease_seconds=self.lease_seconds,
                now=self._now(),
            )
        except KnowledgeJobError as exc:
            raise PipelineRetryableError(
                "lease_heartbeat_failed",
                "unable to extend the long-running stage lease",
            ) from exc
        stop = threading.Event()
        failures: list[Exception] = []
        interval = max(0.1, min(30.0, self.lease_seconds / 3))

        def heartbeat() -> None:
            while not stop.wait(interval):
                try:
                    self.services.jobs.heartbeat(
                        job.job_id,
                        worker_id=job.lease_owner,
                        lease_token=job.lease_token,
                        lease_seconds=self.lease_seconds,
                        now=self._now(),
                    )
                except Exception as exc:  # captured and sanitized by the caller
                    failures[:] = [exc]
                    LOGGER.warning(
                        "knowledge job heartbeat failed; retrying (%s)",
                        type(exc).__name__,
                    )
                    continue
                failures.clear()

        thread = threading.Thread(
            target=heartbeat,
            name=f"pilot-heartbeat-{job.job_id}",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=max(1.0, min(5.0, interval * 2)))
        if failures:
            raise PipelineRetryableError(
                "lease_heartbeat_failed",
                "long-running stage lease heartbeat did not recover",
            )

    def _handle_index_build(self, job: KnowledgeJobRecord) -> _StageOutput:
        publish = job.payload.get("publish")
        if publish is not False:
            raise PipelineBlockedError(
                "unsafe_index_publish",
                "pilot index jobs must use publish=false",
            )
        build_index = getattr(self.services.indexes, "build_index", None)
        if not callable(build_index) or not self._supports_safe_index_build(build_index):
            raise PipelineBlockedError(
                "unsafe_index_api",
                "index service does not expose explicit non-production builds",
            )
        snapshot_id = self._required_text(job.payload, "snapshot_id")
        snapshot_sha256 = self._required_sha256(job.payload, "snapshot_sha256")
        index_version = self._required_text(job.payload, "index_version")
        source_ids = job.payload.get("source_ids")
        if not isinstance(source_ids, list) or any(
            not isinstance(source_id, str) or not source_id
            for source_id in source_ids
        ):
            raise PipelineBlockedError(
                "invalid_index_payload",
                "index job has invalid source bindings",
            )
        try:
            coverage_state = CoverageState(
                self._required_text(job.payload, "coverage_state")
            )
        except ValueError as exc:
            raise PipelineBlockedError(
                "invalid_coverage_state",
                "invalid index coverage state",
            ) from exc
        snapshot_service = CorpusSnapshotService(
            self.knowledge_root,
            candidates=self.services.candidates,
            licenses=self.services.licenses,
            registry=self.services.registry,
        )
        with snapshot_service.load_for_index(
            snapshot_id,
            expected_sha256=snapshot_sha256,
        ) as snapshot:
            if source_ids != snapshot.source_ids:
                raise PipelineBlockedError(
                    "snapshot_source_binding_mismatch",
                    "index job sources do not match the immutable snapshot",
                )
            receipt = self._load_receipt(job)
            if receipt is not None:
                self._validate_index_result(receipt.result)
                return receipt
            current_path = getattr(self.services.indexes, "current_path", None)
            pointer_before = self._optional_pointer_bytes(current_path)
            manifest = build_index(
                index_version,
                coverage_state,
                snapshot=snapshot,
                publish=False,
            )
            pointer_after = self._optional_pointer_bytes(current_path)
            if pointer_after != pointer_before:
                raise PipelineBlockedError(
                    "unsafe_index_publish",
                    "non-production index build changed the current pointer",
                )
            versions_root = Path(
                getattr(
                    self.services.indexes,
                    "versions_root",
                    self.knowledge_root / "indexes" / "versions",
                )
            )
            manifest_path = versions_root / index_version / "manifest.json"
            _, manifest_sha256 = self._read_bound_file(manifest_path)
            return self._write_receipt(
                job,
                {
                    "snapshot_id": snapshot.snapshot_id,
                    "index_version": index_version,
                    "source_ids": list(snapshot.source_ids),
                    "manifest": to_json_dict(manifest),
                    "manifest_path": str(manifest_path.resolve()),
                    "manifest_sha256": manifest_sha256,
                },
            )

    @contextmanager
    def _approved_review(
        self,
        job: KnowledgeJobRecord,
        candidate_id: str,
    ) -> Iterator[object]:
        guard = getattr(self.services.licenses, "current_approved_review_guard", None)
        if callable(guard):
            with guard(candidate_id) as review:
                self._validate_review_binding(job, review)
                yield review
            return
        review = self.services.licenses.latest_approved_review(candidate_id)
        self._validate_review_binding(job, review)
        yield review

    def _validate_review_binding(self, job: KnowledgeJobRecord, review: object) -> None:
        expected_id = self._required_text(job.payload, "license_review_id")
        expected_sha256 = self._required_sha256(
            job.payload,
            "license_review_sha256",
        )
        if getattr(review, "review_id", None) != expected_id:
            raise PipelineBlockedError(
                "license_review_changed",
                "the approved license review changed; enqueue a new job",
            )
        if self._hash_json(to_json_dict(review)) != expected_sha256:
            raise PipelineBlockedError(
                "license_review_hash_mismatch",
                "the approved license review failed its hash binding",
            )

    def _audit_rights_withdrawal(self, job: KnowledgeJobRecord) -> None:
        candidate_id = job.payload.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            return
        source_id = job.payload.get("source_id")
        reason = "Current approved license review was withdrawn."
        if isinstance(source_id, str) and source_id:
            try:
                source = self.services.registry.get(source_id)
                if source.rights_status != RightsStatus.REMOVED:
                    self.services.registry.quarantine(source_id, reason)
            except SourceRegistryError:
                pass
        try:
            current = self.services.candidates.current_state(candidate_id)
            if current != SourceLifecycleState.REMOVED:
                self.services.candidates.transition(
                    candidate_id,
                    SourceLifecycleState.REMOVED,
                    actor="pilot_pipeline:rights_withdrawal",
                    reason=reason,
                    input_sha256=job.input_sha256,
                )
        except CandidateStoreError:
            pass

    def _validate_acquisition_report(
        self,
        report: AcquisitionReport,
        candidate_id: str,
    ) -> None:
        expected_source_id = source_id_for_candidate(
            candidate_id,
            report.content_sha256,
        )
        if report.candidate_id != candidate_id or report.source_id != expected_source_id:
            raise PipelineBlockedError(
                "acquisition_identity_mismatch",
                "acquisition report has an invalid source identity",
            )

    def _validate_acquisition_result(
        self,
        result: dict[str, object],
        candidate_id: str,
    ) -> AcquisitionReport:
        report_payload = result.get("report")
        if not isinstance(report_payload, dict):
            raise PipelineBlockedError(
                "invalid_acquisition_receipt",
                "acquisition receipt has no report",
            )
        report = from_json_dict(AcquisitionReport, report_payload)
        self._validate_acquisition_report(report, candidate_id)
        report_path = Path(self._required_text(result, "acquisition_report_path"))
        report_bytes, _ = self._read_bound_file(
            report_path,
            expected_sha256=self._required_sha256(
                result,
                "acquisition_report_sha256",
            ),
        )
        stored = self._decode_dataclass(
            AcquisitionReport,
            report_bytes,
            "acquisition report",
        )
        if to_json_dict(stored) != to_json_dict(report):
            raise PipelineBlockedError(
                "acquisition_report_mismatch",
                "acquisition receipt does not match its report",
            )
        acquired_path = Path(self._required_text(result, "acquired_path"))
        acquired_sha256 = self._required_sha256(result, "acquired_sha256")
        self._read_bound_file(acquired_path, expected_sha256=acquired_sha256)
        if acquired_sha256 != report.content_sha256:
            raise PipelineBlockedError(
                "acquired_hash_mismatch",
                "acquired PDF hash differs from its report",
            )
        return report

    def _source_metadata(self, report: AcquisitionReport, review: object) -> SourceMetadata:
        candidate = self.services.candidates.get(report.candidate_id)
        evidence = review.evidence
        return SourceMetadata(
            source_id=report.source_id,
            corpus=Corpus.OPEN_MODELING,
            contest="CUMCM_OPEN",
            year=candidate.year,
            problem_code="GENERAL",
            title=candidate.title,
            language=candidate.language,
            source_type=candidate.source_type,
            sha256=report.content_sha256,
            mime_type=report.mime_type,
            rights_status=RightsStatus.APPROVED_FULL_TEXT,
            access_scope=AccessScope.GLOBAL_READ_ONLY,
            canonical_url=candidate.canonical_url,
            discovered_from=candidate.provider,
            retrieved_at=report.acquired_at,
            redistribution_allowed=True,
            trust_tier="human_license_reviewed",
            extraction_status=ExtractionStatus.PENDING,
            notes=list(report.validation_codes),
            candidate_id=candidate.candidate_id,
            license_id=review.license_id.value,
            license_review_id=review.review_id,
            license_evidence_sha256=evidence.evidence_text_sha256,
            attribution_text=evidence.attribution_text,
        )

    def _ensure_source_registered(self, source: SourceMetadata) -> None:
        try:
            current = self.services.registry.get(source.source_id)
        except SourceRegistryError:
            self.services.registry.register(source)
            return
        normalized = replace(current, extraction_status=source.extraction_status)
        if to_json_dict(normalized) != to_json_dict(source):
            raise PipelineBlockedError(
                "source_registry_conflict",
                "registered source metadata differs from the acquisition artifact",
            )

    def _validate_source_rights(
        self,
        source: SourceMetadata,
        candidate_id: str,
    ) -> None:
        if source.rights_status != RightsStatus.APPROVED_FULL_TEXT:
            raise LicenseReviewError(
                f"source {source.source_id} no longer has approved full-text rights"
            )
        if (
            source.candidate_id != candidate_id
            or source.access_scope != AccessScope.GLOBAL_READ_ONLY
        ):
            raise PipelineBlockedError(
                "source_rights_invalid",
                "source is not eligible for open-modeling processing",
            )

    def _load_acquisition_report_from_job(
        self,
        job: KnowledgeJobRecord,
    ) -> AcquisitionReport:
        path = Path(self._required_text(job.payload, "acquisition_report_path"))
        content, _ = self._read_bound_file(
            path,
            expected_sha256=self._required_sha256(
                job.payload,
                "acquisition_report_sha256",
            ),
        )
        report = self._decode_dataclass(
            AcquisitionReport,
            content,
            "acquisition report",
        )
        if report.source_id != self._required_text(job.payload, "source_id"):
            raise PipelineBlockedError(
                "acquisition_identity_mismatch",
                "acquisition report source differs from the extraction job",
            )
        return report

    def _prepare_extraction_retry(
        self,
        job: KnowledgeJobRecord,
        source: SourceMetadata,
    ) -> None:
        candidate_id = self._required_text(job.payload, "candidate_id")
        if source.extraction_status == ExtractionStatus.FAILED:
            self.services.registry.record_extraction_status(
                source.source_id,
                ExtractionStatus.PENDING,
                reason="Retrying a transient pilot extraction failure.",
            )
        if self.services.candidates.current_state(candidate_id) == (
            SourceLifecycleState.EXTRACTION_FAILED
        ):
            self.services.candidates.transition(
                candidate_id,
                SourceLifecycleState.EXTRACTION_PENDING,
                actor="pilot_pipeline:extraction_retry",
                reason="Retrying a transient extraction failure.",
                input_sha256=job.input_sha256,
            )

    def _record_extraction_failure(
        self,
        job: KnowledgeJobRecord,
        source_id: str,
        candidate_id: str,
    ) -> None:
        try:
            self.services.registry.record_extraction_status(
                source_id,
                ExtractionStatus.FAILED,
                reason="Extraction service failed before publishing a report.",
            )
        except (SourceRegistryError, ValueError):
            pass
        try:
            self._ensure_candidate_state(
                candidate_id,
                SourceLifecycleState.EXTRACTION_FAILED,
                actor="pilot_pipeline:extraction",
                reason="Extraction service failed before publishing a report.",
                input_sha256=job.input_sha256,
            )
        except CandidateStoreError:
            pass

    def _validate_extraction_result(
        self,
        result: dict[str, object],
        source_id: str,
    ) -> ExtractionReport:
        report_payload = result.get("report")
        if not isinstance(report_payload, dict):
            raise PipelineBlockedError(
                "invalid_extraction_receipt",
                "extraction receipt has no report",
            )
        report = from_json_dict(ExtractionReport, report_payload)
        if report.source_id != source_id:
            raise PipelineBlockedError(
                "extraction_identity_mismatch",
                "extraction report source differs from the job",
            )
        artifacts = self._artifact_map(result)
        required = {"report"}
        if report.status == ExtractionStatus.VERIFIED:
            required.update({"segments", "document"})
        if not required.issubset(artifacts):
            raise PipelineBlockedError(
                "incomplete_extraction_receipt",
                "extraction receipt is missing required artifacts",
            )
        for binding in artifacts.values():
            self._read_bound_file(
                Path(binding["path"]),
                expected_sha256=binding["sha256"],
            )
        return report

    def _candidate_artifact_from_result(
        self,
        result: dict[str, object],
        source_id: str,
    ) -> DistillationCandidateArtifact:
        payload = result.get("candidate_artifact")
        if not isinstance(payload, dict):
            raise PipelineBlockedError(
                "invalid_distillation_receipt",
                "distillation receipt has no candidate artifact",
            )
        artifact = from_json_dict(DistillationCandidateArtifact, payload)
        self._validate_candidate_artifact(artifact, source_id)
        return artifact

    def _candidate_artifact_from_payload(
        self,
        payload: dict[str, object],
        source_id: str,
    ) -> DistillationCandidateArtifact:
        artifact = from_json_dict(
            DistillationCandidateArtifact,
            {
                field.name: payload.get(field.name)
                for field in fields(DistillationCandidateArtifact)
            },
        )
        self._validate_candidate_artifact(artifact, source_id)
        return artifact

    def _validate_candidate_artifact(
        self,
        artifact: object,
        source_id: str,
    ) -> None:
        if not isinstance(artifact, DistillationCandidateArtifact):
            raise PipelineBlockedError(
                "invalid_candidate_artifact",
                "distillation did not return a candidate artifact",
            )
        if artifact.source_id != source_id:
            raise PipelineBlockedError(
                "candidate_source_mismatch",
                "distillation candidate source differs from the job",
            )
        path = Path(artifact.candidate_path)
        self._read_bound_file(path, expected_sha256=artifact.content_sha256)
        if path.name != f"candidate_{artifact.content_sha256}.json":
            raise PipelineBlockedError(
                "candidate_name_mismatch",
                "candidate filename is not content addressed",
            )

    def _validate_verification_result(
        self,
        result: dict[str, object],
        source_id: str,
    ) -> DistillationReport:
        report_payload = result.get("report")
        if not isinstance(report_payload, dict):
            raise PipelineBlockedError(
                "invalid_verification_receipt",
                "verification receipt has no report",
            )
        report = from_json_dict(DistillationReport, report_payload)
        if report.source_id != source_id:
            raise PipelineBlockedError(
                "verification_source_mismatch",
                "verification report source differs from the job",
            )
        report_path = Path(self._required_text(result, "report_path"))
        self._read_bound_file(
            report_path,
            expected_sha256=self._required_sha256(result, "report_sha256"),
        )
        approved = result.get("approved_artifacts")
        if not isinstance(approved, dict):
            raise PipelineBlockedError(
                "invalid_verification_receipt",
                "verification receipt has invalid approved artifacts",
            )
        for path_text, digest in approved.items():
            if not isinstance(path_text, str) or not isinstance(digest, str):
                raise PipelineBlockedError(
                    "invalid_verification_receipt",
                    "verification artifact binding is invalid",
                )
            self._read_bound_file(Path(path_text), expected_sha256=digest)
        if report.verification_status == VerificationStatus.APPROVED and not approved:
            raise PipelineBlockedError(
                "missing_approved_artifacts",
                "approved verification has no published artifacts",
            )
        return report

    def _validate_discovery_result(self, result: dict[str, object]) -> None:
        report_payload = result.get("report")
        if not isinstance(report_payload, dict):
            raise PipelineBlockedError(
                "invalid_discovery_receipt",
                "discovery receipt has no report",
            )
        from_json_dict(DiscoveryBatchReport, report_payload)
        self._read_bound_file(
            Path(self._required_text(result, "report_path")),
            expected_sha256=self._required_sha256(result, "report_sha256"),
        )

    def _validate_index_result(self, result: dict[str, object]) -> None:
        if not isinstance(result.get("manifest"), dict):
            raise PipelineBlockedError(
                "invalid_index_receipt",
                "index receipt has no manifest",
            )
        self._read_bound_file(
            Path(self._required_text(result, "manifest_path")),
            expected_sha256=self._required_sha256(result, "manifest_sha256"),
        )

    def _ensure_candidate_state(
        self,
        candidate_id: str,
        target: SourceLifecycleState,
        *,
        actor: str,
        reason: str,
        input_sha256: str,
        already_after: set[SourceLifecycleState] | None = None,
    ) -> None:
        current = self.services.candidates.current_state(candidate_id)
        if current == target or current in (already_after or set()):
            return
        self.services.candidates.transition(
            candidate_id,
            target,
            actor=actor,
            reason=reason,
            input_sha256=input_sha256,
        )

    def _enqueue_downstream(
        self,
        *,
        upstream_job: KnowledgeJobRecord,
        upstream_output: _StageOutput,
        job_type: KnowledgeJobType,
        stable_key: str,
        payload: dict[str, object],
    ) -> KnowledgeJobRecord:
        downstream_payload = {
            **payload,
            "upstream_job_id": upstream_job.job_id,
            "upstream_output_sha256": upstream_output.sha256,
        }
        return self.services.jobs.enqueue(
            KnowledgeJobSpec(
                job_type=job_type,
                stable_key=stable_key,
                input_sha256=self._job_input_hash(job_type, downstream_payload),
                payload=downstream_payload,
                handler_version=self.HANDLER_VERSIONS[job_type],
            )
        )

    def _require_upstream_completed(self, job: KnowledgeJobRecord) -> None:
        upstream_job_id = self._required_text(job.payload, "upstream_job_id")
        upstream_sha256 = self._required_sha256(
            job.payload,
            "upstream_output_sha256",
        )
        upstream = self.services.jobs.get(upstream_job_id)
        if upstream.status != JobStatus.COMPLETED:
            raise PipelineRetryableError(
                "upstream_not_completed",
                "upstream stage has not committed its output",
            )
        if upstream.output_sha256 != upstream_sha256:
            raise PipelineBlockedError(
                "upstream_output_mismatch",
                "upstream job output differs from the downstream hash binding",
            )

    def _job_input_hash(
        self,
        job_type: KnowledgeJobType,
        payload: dict[str, object],
    ) -> str:
        return self._hash_json(
            {
                "handler_version": self.HANDLER_VERSIONS[job_type],
                "payload": payload,
            }
        )

    def _receipt_directory(self, job: KnowledgeJobRecord) -> Path:
        return ensure_within(
            self.knowledge_root
            / "traces"
            / "pilot_pipeline"
            / job.job_type.value
            / job.job_id,
            self.knowledge_root,
        )

    def _load_receipt(self, job: KnowledgeJobRecord) -> _StageOutput | None:
        directory = self._receipt_directory(job)
        if not directory.exists():
            return None
        if directory.is_symlink() or not directory.is_dir():
            raise PipelineBlockedError(
                "invalid_stage_receipt",
                "stage receipt directory is invalid",
            )
        paths = sorted(directory.glob("receipt_*.json"))
        if not paths:
            return None
        if len(paths) != 1:
            raise PipelineBlockedError(
                "ambiguous_stage_receipt",
                "multiple immutable receipts exist for one job",
            )
        path = paths[0]
        digest = path.stem.removeprefix("receipt_")
        if len(digest) != 64:
            raise PipelineBlockedError(
                "invalid_stage_receipt",
                "stage receipt filename is invalid",
            )
        content, actual_digest = self._read_bound_file(
            path,
            expected_sha256=digest,
        )
        try:
            envelope = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PipelineBlockedError(
                "invalid_stage_receipt",
                "stage receipt is not valid JSON",
            ) from exc
        if not isinstance(envelope, dict) or not isinstance(
            envelope.get("result"),
            dict,
        ):
            raise PipelineBlockedError(
                "invalid_stage_receipt",
                "stage receipt envelope is invalid",
            )
        expected = {
            "job_id": job.job_id,
            "job_type": job.job_type.value,
            "input_sha256": job.input_sha256,
            "handler_version": job.handler_version,
        }
        if any(envelope.get(key) != value for key, value in expected.items()):
            raise PipelineBlockedError(
                "stage_receipt_binding_mismatch",
                "stage receipt is not bound to the claimed job",
            )
        return _StageOutput(path=path, sha256=actual_digest, result=envelope["result"])

    def _write_receipt(
        self,
        job: KnowledgeJobRecord,
        result: dict[str, object],
    ) -> _StageOutput:
        existing = self._load_receipt(job)
        if existing is not None:
            if existing.result != result:
                raise PipelineBlockedError(
                    "stage_receipt_conflict",
                    "immutable stage receipt has conflicting content",
                )
            return existing
        envelope = {
            "job_id": job.job_id,
            "job_type": job.job_type.value,
            "input_sha256": job.input_sha256,
            "handler_version": job.handler_version,
            "result": result,
        }
        content = self._canonical_bytes(envelope)
        digest = hashlib.sha256(content).hexdigest()
        directory = self._receipt_directory(job)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"receipt_{digest}.json"
        self._write_immutable_file(path, content)
        loaded = self._load_receipt(job)
        if loaded is None:
            raise PipelineRetryableError(
                "receipt_publication_failed",
                "stage receipt was not visible after publication",
            )
        return loaded

    def _read_bound_file(
        self,
        path: Path,
        expected_sha256: str | None = None,
    ) -> tuple[bytes, str]:
        supplied = path if path.is_absolute() else self.knowledge_root / path
        if supplied.is_symlink():
            raise PipelineBlockedError(
                "artifact_not_regular",
                "stage artifact must be a regular file",
            )
        try:
            resolved = supplied.resolve(strict=True)
            resolved.relative_to(self.knowledge_root)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            raise PipelineBlockedError(
                "artifact_outside_knowledge_root",
                "stage artifact must exist inside knowledge_root",
            ) from exc
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(resolved, flags)
        except OSError as exc:
            raise PipelineBlockedError(
                "artifact_not_regular",
                "stage artifact must be a readable regular file",
            ) from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise PipelineBlockedError(
                    "artifact_not_regular",
                    "stage artifact must be a regular file",
                )
            if before.st_size > _MAX_BOUND_ARTIFACT_BYTES:
                raise PipelineBlockedError(
                    "artifact_too_large",
                    "stage artifact exceeds the verification limit",
                )
            chunks: list[bytes] = []
            total = 0
            digest = hashlib.sha256()
            while True:
                chunk = os.read(descriptor, min(1024 * 1024, _MAX_BOUND_ARTIFACT_BYTES + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_BOUND_ARTIFACT_BYTES:
                    raise PipelineBlockedError(
                        "artifact_too_large",
                        "stage artifact exceeds the verification limit",
                    )
                digest.update(chunk)
                chunks.append(chunk)
            after = os.fstat(descriptor)
            identity_before = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            identity_after = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            )
            if identity_after != identity_before:
                raise PipelineBlockedError(
                    "artifact_changed",
                    "stage artifact changed during verification",
                )
            actual = digest.hexdigest()
            if expected_sha256 is not None and actual != expected_sha256:
                raise PipelineBlockedError(
                    "artifact_hash_mismatch",
                    "stage artifact failed its SHA-256 binding",
                )
            return b"".join(chunks), actual
        finally:
            os.close(descriptor)

    def _verify_external_file(
        self,
        path: Path,
        expected_sha256: str,
        label: str,
    ) -> bytes:
        content, actual = self._external_file_bytes_and_sha256(path, label)
        if actual != expected_sha256:
            raise PipelineBlockedError(
                "discovery_input_hash_mismatch",
                f"{label} failed its SHA-256 binding",
            )
        return content

    @classmethod
    def _external_file_sha256(cls, path: Path, label: str) -> str:
        return cls._external_file_bytes_and_sha256(path, label)[1]

    @staticmethod
    def _external_file_bytes_and_sha256(
        path: Path,
        label: str,
    ) -> tuple[bytes, str]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError as exc:
            raise ValueError(f"{label} must be a regular file") from exc
        try:
            before = os.fstat(descriptor)
            path_before = os.stat(path, follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode) or (
                before.st_dev,
                before.st_ino,
            ) != (
                path_before.st_dev,
                path_before.st_ino,
            ):
                raise ValueError(f"{label} must be a regular file")
            digest = hashlib.sha256()
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_BOUND_ARTIFACT_BYTES:
                    raise ValueError(f"{label} exceeds the byte limit")
                digest.update(chunk)
                chunks.append(chunk)
            after = os.fstat(descriptor)
            path_after = os.stat(path, follow_symlinks=False)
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
            ) or (after.st_dev, after.st_ino) != (
                path_after.st_dev,
                path_after.st_ino,
            ):
                raise ValueError(f"{label} changed while hashing")
            return b"".join(chunks), digest.hexdigest()
        except OSError as exc:
            raise ValueError(f"{label} changed while hashing") from exc
        finally:
            os.close(descriptor)

    @staticmethod
    def _write_immutable_file(path: Path, content: bytes) -> bool:
        if path.exists():
            if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
                raise PipelineBlockedError(
                    "immutable_artifact_conflict",
                    "immutable receipt path has conflicting content",
                )
            return False
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary, flags, 0o600)
        try:
            view = memoryview(content)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("short write while publishing receipt")
                view = view[written:]
            os.fsync(descriptor)
            os.fchmod(descriptor, 0o400)
        finally:
            os.close(descriptor)
        created = False
        try:
            try:
                os.link(temporary, path, follow_symlinks=False)
                created = True
            except FileExistsError:
                if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
                    raise PipelineBlockedError(
                        "immutable_artifact_conflict",
                        "immutable receipt appeared with conflicting content",
                    )
            directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        return created

    def _extraction_artifact_path(
        self,
        method_name: str,
        source_id: str,
        fallback_name: str,
    ) -> Path:
        method = getattr(self.services.extraction, method_name, None)
        if callable(method):
            return Path(method(source_id))
        return self.knowledge_root / "extracted" / source_id / fallback_name

    @staticmethod
    def _artifact_map(result: dict[str, object]) -> dict[str, dict[str, str]]:
        value = result.get("artifacts")
        if not isinstance(value, dict):
            raise PipelineBlockedError(
                "invalid_artifact_map",
                "stage receipt has no artifact map",
            )
        normalized: dict[str, dict[str, str]] = {}
        for name, binding in value.items():
            if (
                not isinstance(name, str)
                or not isinstance(binding, dict)
                or not isinstance(binding.get("path"), str)
                or not isinstance(binding.get("sha256"), str)
            ):
                raise PipelineBlockedError(
                    "invalid_artifact_map",
                    "stage receipt artifact binding is invalid",
                )
            normalized[name] = {
                "path": binding["path"],
                "sha256": binding["sha256"],
            }
        return normalized

    @staticmethod
    def _decode_dataclass(cls: type, content: bytes, label: str):
        try:
            payload = json.loads(content.decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("expected JSON object")
            return from_json_dict(cls, payload)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise PipelineBlockedError(
                "invalid_json_artifact",
                f"{label} is invalid",
            ) from exc

    def _root_path(self, path: Path | str) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.knowledge_root / candidate

    @staticmethod
    def _supports_safe_index_build(method: object) -> bool:
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return False
        publish = signature.parameters.get("publish")
        snapshot = signature.parameters.get("snapshot")
        return (
            publish is not None
            and snapshot is not None
            and publish.kind != inspect.Parameter.VAR_KEYWORD
            and snapshot.kind != inspect.Parameter.VAR_KEYWORD
        )

    @staticmethod
    def _optional_pointer_bytes(path: object) -> bytes | None:
        if path is None:
            return None
        candidate = Path(path)
        if not candidate.exists():
            return None
        if candidate.is_symlink() or not candidate.is_file():
            raise PipelineBlockedError(
                "unsafe_index_pointer",
                "current index pointer is not a regular file",
            )
        return candidate.read_bytes()

    def _validate_extraction_artifact_binding(
        self,
        path: Path,
        digest: str,
    ) -> None:
        self._read_bound_file(path, expected_sha256=digest)

    @staticmethod
    def _required_text(payload: dict[str, object], key: str) -> str:
        value = payload.get(key)
        if not isinstance(value, str) or not value or value != value.strip():
            raise PipelineBlockedError(
                "invalid_job_payload",
                f"job payload field {key} must be nonblank text",
            )
        return value

    @staticmethod
    def _optional_text(payload: dict[str, object], key: str) -> str:
        value = payload.get(key, "")
        if not isinstance(value, str) or value != value.strip():
            raise PipelineBlockedError(
                "invalid_job_payload",
                f"job payload field {key} must be text",
            )
        return value

    @classmethod
    def _required_sha256(cls, payload: dict[str, object], key: str) -> str:
        value = cls._required_text(payload, key)
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise PipelineBlockedError(
                "invalid_job_payload",
                f"job payload field {key} must be a SHA-256 digest",
            )
        return value

    @staticmethod
    def _canonical_bytes(value: object) -> bytes:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            + b"\n"
        )

    @classmethod
    def _hash_json(cls, value: object) -> str:
        return hashlib.sha256(cls._canonical_bytes(value)).hexdigest()

    def _now(self) -> datetime:
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return value
