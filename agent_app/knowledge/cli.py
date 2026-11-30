from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import unicodedata
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

from dotenv import dotenv_values

from agent_app.config import APP_ROOT, load_settings
from agent_app.knowledge.contracts import CoverageState
from agent_app.knowledge.comap_discovery import ComapKnowledgeDiscoveryService
from agent_app.knowledge.acquisition import SecureAcquisitionService
from agent_app.knowledge.candidates import CandidateStore
from agent_app.knowledge.discovery import CumcmKnowledgeDiscoveryService
from agent_app.knowledge.distillation import KnowledgeDistillationService
from agent_app.knowledge.evaluation import run_fixture_bilingual_evaluation
from agent_app.knowledge.extraction import PaperExtractionService
from agent_app.knowledge.index import KnowledgeIndexService
from agent_app.knowledge.jobs import KnowledgeJobStore
from agent_app.knowledge.licensing import (
    ATTRIBUTION_LICENSES,
    REQUIRED_GLOBAL_USES,
    LicenseReviewService,
)
from agent_app.knowledge.milestones import Milestone30Evaluator
from agent_app.knowledge.model_clients import (
    DEFAULT_MIMO_API_BASE,
    MimoSearchJsonGenerator,
    ModelClientResponseError,
    create_pilot_model_clients,
)
from agent_app.knowledge.pilot_contracts import (
    JobStatus,
    KnowledgeJobRecord,
    KnowledgeJobType,
    LicenseDisposition,
    LicenseEvidence,
    LicenseId,
    SourceLifecycleState,
)
from agent_app.knowledge.pilot_pipeline import (
    PilotKnowledgePipeline,
    PilotRuntimeServices,
)
from agent_app.knowledge.providers import OpenKnowledgeDiscoveryService, create_provider
from agent_app.knowledge.registry import SourceRegistry
from agent_app.knowledge.snapshots import CorpusSnapshotService
from agent_app.knowledge.vision import MimoVisionClient


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SECRET_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:authorization|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|"
    r"token|secret|password|passwd|cookie|session)\b\s*[:=]\s*"
    r"(?:bearer\s+|basic\s+)?[^\s,;]+|"
    r"\b(?:bearer|basic)\s+[^\s,;]+|"
    r"\bsk-[A-Za-z0-9_-]{8,}"
    r")"
)
_URL_CREDENTIAL_RE = re.compile(r"(?i)\b(https?://)([^/@\s:]+):([^/@\s]+)@")
_SECRET_ENV_NAME_RE = re.compile(
    r"(?i)(?:api[_-]?key|authorization|token|secret|password|passwd|cookie|session)"
)
_MAX_INPUT_BYTES = 1_000_000
_MAX_OUTPUT_BYTES = 64 * 1024
_PILOT_INDEX_VERSION = "kb_cumcm_open_pilot_30"
_PROVIDER_NAMES = (
    "openalex",
    "crossref",
    "zenodo",
    "github",
    "mimo_search",
    "manifest",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent_app.knowledge.cli",
        description="Manage the governed competition-paper knowledge corpus.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser(
        "discover-cumcm",
        help="Discover official-partner CUMCM metadata without downloading paper assets.",
    )
    discover.add_argument(
        "--root",
        type=Path,
        default=Path("agent_app/knowledge_base"),
        help="Knowledge corpus root (default: agent_app/knowledge_base).",
    )
    discover.add_argument("--max-pages", type=int, default=20)
    discover.add_argument("--max-records", type=int, default=200)
    comap = commands.add_parser(
        "discover-comap",
        help="Discover official COMAP award metadata without downloading PDFs or papers.",
    )
    comap.add_argument(
        "--root",
        type=Path,
        default=Path("agent_app/knowledge_base"),
        help="Knowledge corpus root (default: agent_app/knowledge_base).",
    )
    comap.add_argument("--start-year", type=int, required=True)
    comap.add_argument("--end-year", type=int, required=True)
    evaluation = commands.add_parser(
        "evaluate-bilingual-fixture",
        help="Evaluate cross-language retrieval against redistributable fixtures.",
    )
    evaluation.add_argument(
        "--root",
        type=Path,
        default=Path("agent_app/knowledge_base"),
        help="Knowledge runtime root used for the evaluation report.",
    )
    evaluation.add_argument(
        "--fixture-root",
        type=Path,
        default=Path("agent_app/tests/fixtures/competition_knowledge"),
    )

    enqueue_discovery = commands.add_parser("enqueue-open-discovery")
    enqueue_discovery.add_argument("--root", type=Path, required=True)
    enqueue_discovery.add_argument("--query-set", type=Path, required=True)
    enqueue_discovery.add_argument(
        "--providers",
        nargs="+",
        choices=_PROVIDER_NAMES,
        required=True,
    )
    enqueue_discovery.add_argument("--manual-manifest", type=Path)
    enqueue_discovery.add_argument(
        "--max-records-per-query",
        type=_discovery_cap,
        default=50,
    )

    license_queue = commands.add_parser("list-license-queue")
    license_queue.add_argument("--root", type=Path, required=True)
    license_queue.add_argument(
        "--state",
        choices=[state.value for state in SourceLifecycleState],
        default=SourceLifecycleState.LICENSE_REVIEW_REQUIRED.value,
    )
    license_queue.add_argument("--format", choices=("json", "markdown"), default="json")

    review = commands.add_parser("review-license")
    review.add_argument("--root", type=Path, required=True)
    review.add_argument("--candidate-id", type=_identifier, required=True)
    review.add_argument(
        "--decision",
        choices=(
            LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE.value,
            LicenseDisposition.METADATA_ONLY.value,
            LicenseDisposition.REJECTED.value,
        ),
        required=True,
    )
    review.add_argument(
        "--license-id",
        choices=[license_id.value for license_id in LicenseId],
        required=True,
    )
    review.add_argument("--reviewer-id", type=_identifier, required=True)
    review.add_argument("--evidence-url", type=_https_url, required=True)
    review.add_argument("--evidence-file", type=Path, required=True)
    review.add_argument("--attribution-text", type=_nonblank, required=True)
    review.add_argument("--recheck-after", type=_iso_timestamp, required=True)
    review.add_argument("--reason", type=_nonblank, required=True)

    acquisition = commands.add_parser("enqueue-approved-acquisition")
    acquisition.add_argument("--root", type=Path, required=True)
    acquisition_selection = acquisition.add_mutually_exclusive_group(required=True)
    acquisition_selection.add_argument("--candidate-id", type=_identifier)
    acquisition_selection.add_argument("--selection-file", type=Path)

    worker = commands.add_parser("run-pilot-worker")
    worker.add_argument("--root", type=Path, required=True)
    worker.add_argument("--worker-id", type=_identifier, required=True)
    worker.add_argument("--max-jobs", type=_positive_int, required=True)
    worker.add_argument(
        "--job-types",
        nargs="+",
        choices=[job_type.value for job_type in KnowledgeJobType],
        default=[job_type.value for job_type in KnowledgeJobType],
    )

    snapshot = commands.add_parser("create-pilot-snapshot")
    snapshot.add_argument("--root", type=Path, required=True)
    snapshot.add_argument("--snapshot-id", type=_identifier, required=True)
    snapshot.add_argument("--selection-file", type=Path, required=True)
    snapshot.add_argument("--created-by", type=_identifier, required=True)
    snapshot.add_argument("--purpose", type=_nonblank, required=True)

    index = commands.add_parser("enqueue-pilot-index")
    index.add_argument("--root", type=Path, required=True)
    index.add_argument("--snapshot-id", type=_identifier, required=True)
    index.add_argument("--index-version", type=_identifier, required=True)
    index.add_argument("--publish", action="store_true", default=False)

    milestone = commands.add_parser("evaluate-milestone-30")
    milestone.add_argument("--root", type=Path, required=True)
    milestone.add_argument("--snapshot-id", type=_identifier, required=True)
    milestone.add_argument("--index-version", type=_identifier, required=True)
    milestone.add_argument("--language-deviation-reason", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "discover-cumcm": _discover_cumcm,
        "discover-comap": _discover_comap,
        "evaluate-bilingual-fixture": _evaluate_bilingual_fixture,
        "enqueue-open-discovery": _enqueue_open_discovery,
        "list-license-queue": _list_license_queue,
        "review-license": _review_license,
        "enqueue-approved-acquisition": _enqueue_approved_acquisition,
        "run-pilot-worker": _run_pilot_worker,
        "create-pilot-snapshot": _create_pilot_snapshot,
        "enqueue-pilot-index": _enqueue_pilot_index,
        "evaluate-milestone-30": _evaluate_milestone_30,
    }
    try:
        return handlers[args.command](args)
    except Exception as exc:
        _print_error(exc)
        return 2


class _UnavailableGenerator:
    model_name = "unavailable-without-worker-model"

    def generate_json(self, _role: str, _messages: list[dict[str, str]]):
        raise ModelClientResponseError(
            "distillation model was not configured for this worker"
        )


def _enqueue_open_discovery(args: argparse.Namespace) -> int:
    if len(set(args.providers)) != len(args.providers):
        raise ValueError("providers must not contain duplicates")
    if "manifest" in args.providers and args.manual_manifest is None:
        raise ValueError("manifest provider requires --manual-manifest")
    require_mimo = "mimo_search" in args.providers
    if require_mimo:
        _mimo_configuration(required=True)
    pipeline = _build_pipeline(
        args.root,
        job_types=set(),
        require_mimo_search=False,
    )
    job = pipeline.enqueue_discovery(
        query_set_path=args.query_set,
        provider_names=list(args.providers),
        max_records_per_query=args.max_records_per_query,
        manual_manifest_path=args.manual_manifest,
    )
    _print_json(_job_summary(job))
    return 0


def _list_license_queue(args: argparse.Namespace) -> int:
    store = CandidateStore(args.root)
    licenses = LicenseReviewService(args.root, store)
    state = SourceLifecycleState(args.state)
    candidates = store.list_candidates(state=state)
    rows = []
    for candidate in candidates[:200]:
        row: dict[str, object] = {
            "candidate_id": candidate.candidate_id,
            "state": state.value,
            "provider": candidate.provider,
            "category": candidate.category.value,
            "language": candidate.language,
            "official_url": candidate.canonical_url,
            "license_id": "",
            "review_id": "",
            "reviewer_id": "",
            "reviewed_at": "",
            "evidence_sha256": "",
            "recheck_after": "",
            "attribution_status": "not_reviewed",
        }
        history = licenses.history(candidate.candidate_id)
        if history:
            review = history[-1]
            evidence = review.evidence
            if evidence.attribution_required:
                attribution_status = (
                    "required_captured"
                    if evidence.attribution_text.strip()
                    else "required_missing"
                )
            else:
                attribution_status = "not_required"
            row.update(
                {
                    "license_id": review.license_id.value,
                    "review_id": review.review_id,
                    "reviewer_id": review.reviewer_id,
                    "reviewed_at": review.reviewed_at,
                    "evidence_sha256": evidence.evidence_text_sha256,
                    "recheck_after": evidence.recheck_after,
                    "attribution_status": attribution_status,
                }
            )
        rows.append(row)
    if args.format == "markdown":
        _print_bounded_text(_bounded_license_queue_markdown(len(candidates), rows))
        return 0
    _print_json(
        _bounded_license_queue_json(
            state=state.value,
            count=len(candidates),
            rows=rows,
        )
    )
    return 0


def _review_license(args: argparse.Namespace) -> int:
    evidence_text = _read_text_file(args.evidence_file, label="license evidence")
    license_id = LicenseId(args.license_id)
    attribution_required = license_id in ATTRIBUTION_LICENSES
    evidence = LicenseEvidence(
        evidence_url=args.evidence_url,
        license_text=evidence_text,
        captured_at=datetime.now().astimezone().replace(microsecond=0).isoformat(),
        evidence_text_sha256=hashlib.sha256(
            unicodedata.normalize(
                "NFC",
                evidence_text.replace("\r\n", "\n").replace("\r", "\n"),
            ).encode("utf-8")
        ).hexdigest(),
        allowed_uses=sorted(REQUIRED_GLOBAL_USES),
        restrictions=[],
        attribution_required=attribution_required,
        attribution_text=args.attribution_text,
        recheck_after=args.recheck_after,
    )
    candidates = CandidateStore(args.root)
    service = LicenseReviewService(args.root, candidates)
    review = service.record_review(
        candidate_id=args.candidate_id,
        decision=LicenseDisposition(args.decision),
        license_id=license_id,
        reviewer_id=args.reviewer_id,
        evidence=evidence,
        reason=args.reason,
    )
    _print_json(
        {
            "review_id": review.review_id,
            "candidate_id": review.candidate_id,
            "decision": review.decision.value,
            "license_id": review.license_id.value,
            "reviewer_id": review.reviewer_id,
            "reviewed_at": review.reviewed_at,
            "evidence_sha256": review.evidence.evidence_text_sha256,
        }
    )
    return 0


def _enqueue_approved_acquisition(args: argparse.Namespace) -> int:
    candidate_ids = (
        [args.candidate_id]
        if args.candidate_id
        else _read_selection_file(args.selection_file, field_name="candidate_ids")
    )
    candidates = CandidateStore(args.root)
    licenses = LicenseReviewService(args.root, candidates)
    pipeline = _build_pipeline(args.root, job_types=set())
    # Keep all current approvals stable until the complete batch is enqueued.
    with ExitStack() as approval_guards:
        for candidate_id in candidate_ids:
            approval_guards.enter_context(
                licenses.current_approved_review_guard(candidate_id)
            )
        jobs = [pipeline.enqueue_acquisition(candidate_id) for candidate_id in candidate_ids]
    _print_json(
        {
            "count": len(jobs),
            "job_ids": [job.job_id for job in jobs[:100]],
            "candidate_ids": candidate_ids[:100],
            "status": JobStatus.PENDING.value,
        }
    )
    return 0


def _run_pilot_worker(args: argparse.Namespace) -> int:
    job_types = {KnowledgeJobType(value) for value in args.job_types}
    jobs = KnowledgeJobStore(args.root)
    require_mimo_search = _pending_mimo_discovery(jobs, job_types)
    pipeline = _build_pipeline(
        args.root,
        job_types=job_types,
        require_mimo_search=require_mimo_search,
        jobs=jobs,
    )
    processed = pipeline.run_until_idle(
        worker_id=args.worker_id,
        max_jobs=args.max_jobs,
        job_types=job_types,
    )
    statuses = {}
    for job in processed:
        statuses[job.status.value] = statuses.get(job.status.value, 0) + 1
    _print_json(
        {
            "worker_id": args.worker_id,
            "processed_count": len(processed),
            "statuses": statuses,
            "job_ids": [job.job_id for job in processed[:100]],
        }
    )
    return 0


def _create_pilot_snapshot(args: argparse.Namespace) -> int:
    source_ids = _read_selection_file(args.selection_file, field_name="source_ids")
    candidates = CandidateStore(args.root)
    licenses = LicenseReviewService(args.root, candidates)
    registry = SourceRegistry(args.root)
    snapshots = CorpusSnapshotService(
        args.root,
        candidates=candidates,
        licenses=licenses,
        registry=registry,
    )
    snapshot = snapshots.create(
        snapshot_id=args.snapshot_id,
        source_ids=source_ids,
        created_by=args.created_by,
        purpose=args.purpose,
    )
    path = args.root.resolve() / "registry" / "snapshots" / f"{snapshot.snapshot_id}.json"
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "source_count": len(snapshot.source_ids),
            "snapshot_sha256": _sha256_file(path),
            "snapshot_path": str(path),
            "created_by": snapshot.created_by,
        }
    )
    return 0


def _enqueue_pilot_index(args: argparse.Namespace) -> int:
    if args.publish and args.index_version == _PILOT_INDEX_VERSION:
        raise ValueError("publish is forbidden for the Phase A pilot index")
    candidates = CandidateStore(args.root)
    licenses = LicenseReviewService(args.root, candidates)
    registry = SourceRegistry(args.root)
    snapshots = CorpusSnapshotService(
        args.root,
        candidates=candidates,
        licenses=licenses,
        registry=registry,
    )
    snapshot_path = (
        args.root.resolve()
        / "registry"
        / "snapshots"
        / f"{args.snapshot_id}.json"
    )
    snapshot_sha256 = _sha256_file(snapshot_path)
    with snapshots.load_for_index(
        args.snapshot_id,
        expected_sha256=snapshot_sha256,
    ):
        pipeline = _build_pipeline(args.root, job_types=set())
        job = pipeline.enqueue_index_build(
            snapshot_id=args.snapshot_id,
            snapshot_sha256=snapshot_sha256,
            index_version=args.index_version,
            coverage_state=CoverageState.PILOT,
            publish=args.publish,
        )
    _print_json(_job_summary(job))
    return 0


def _evaluate_milestone_30(args: argparse.Namespace) -> int:
    candidates = CandidateStore(args.root)
    licenses = LicenseReviewService(args.root, candidates)
    registry = SourceRegistry(args.root)
    snapshots = CorpusSnapshotService(
        args.root,
        candidates=candidates,
        licenses=licenses,
        registry=registry,
    )
    evaluator = Milestone30Evaluator(
        args.root,
        snapshots=snapshots,
        candidates=candidates,
        licenses=licenses,
        registry=registry,
        jobs=KnowledgeJobStore(args.root),
        indexes=KnowledgeIndexService(args.root),
        language_deviation_reason=args.language_deviation_reason,
    )
    report = evaluator.evaluate(args.snapshot_id, args.index_version)
    _print_json(
        {
            "milestone": report.milestone,
            "snapshot_id": report.snapshot_id,
            "index_version": report.index_version,
            "passed": report.passed,
            "failed_checks": [
                check.name for check in report.checks if not check.passed
            ],
            "report_path": report.report_path,
            "report_sha256": _sha256_file(Path(report.report_path)),
        }
    )
    return 0


def _build_pipeline(
    root: Path,
    *,
    job_types: set[KnowledgeJobType],
    require_mimo_search: bool = False,
    jobs: KnowledgeJobStore | None = None,
) -> PilotKnowledgePipeline:
    root = root.resolve()
    candidates = CandidateStore(root)
    licenses = LicenseReviewService(root, candidates)
    registry = SourceRegistry(root)
    jobs = jobs or KnowledgeJobStore(root)
    generator = _UnavailableGenerator()
    vision_client = None
    search_generator = None
    mimo_search_max_results = 5

    if KnowledgeJobType.DISTILLATION in job_types:
        settings = load_settings()
        clients = create_pilot_model_clients(settings)
        generator = clients.distillation_generator
        vision_client = clients.vision_client
        search_generator = clients.search_generator

    mimo_needed = require_mimo_search or KnowledgeJobType.EXTRACTION in job_types
    if mimo_needed and search_generator is None:
        mimo = _mimo_configuration(required=require_mimo_search)
        if mimo is not None:
            mimo_search_max_results = mimo["search_max_results"]
            vision_client = MimoVisionClient(
                api_key=mimo["api_key"],
                api_base=mimo["api_base"],
                model=mimo["model"],
                timeout=mimo["timeout"],
            )
            search_generator = MimoSearchJsonGenerator(
                api_key=mimo["api_key"],
                api_base=mimo["api_base"],
                model=mimo["model"],
                timeout=mimo["search_timeout"],
            )
    if require_mimo_search and search_generator is None:
        raise RuntimeError("Missing MIMO_API_KEY in .env")

    providers = {
        name: create_provider(name, **options)
        for name, options in (
            ("openalex", {}),
            ("crossref", {}),
            ("zenodo", {}),
            ("github", {"token": os.getenv("GITHUB_TOKEN")}),
        )
    }
    if search_generator is not None:
        providers["mimo_search"] = create_provider(
            "mimo_search",
            generator=search_generator,
            max_results_per_query=mimo_search_max_results,
        )
    discovery = OpenKnowledgeDiscoveryService(root, candidates, providers)
    services = PilotRuntimeServices(
        candidates=candidates,
        discovery=discovery,
        licenses=licenses,
        jobs=jobs,
        registry=registry,
        acquisition=SecureAcquisitionService(root, candidates, licenses),
        extraction=PaperExtractionService(root, vision_client=vision_client),
        distillation=KnowledgeDistillationService(root, generator=generator),
        indexes=KnowledgeIndexService(root),
    )
    return PilotKnowledgePipeline(services)


def _pending_mimo_discovery(
    jobs: KnowledgeJobStore,
    selected_types: set[KnowledgeJobType],
) -> bool:
    if KnowledgeJobType.DISCOVERY not in selected_types:
        return False
    return any(
        isinstance(job.payload.get("provider_names"), list)
        and "mimo_search" in job.payload["provider_names"]
        for job in jobs.list_jobs()
        if job.job_type == KnowledgeJobType.DISCOVERY
        and job.status in {JobStatus.PENDING, JobStatus.RETRYABLE_FAILED}
    )


def _mimo_configuration(*, required: bool) -> dict[str, object] | None:
    file_values = _agent_env_values()

    def configured(name: str, default: str = "") -> str:
        value = os.environ[name] if name in os.environ else file_values.get(name, default)
        return value.strip() if isinstance(value, str) else default

    api_key = configured("MIMO_API_KEY")
    if not api_key:
        if required:
            raise RuntimeError("Missing MIMO_API_KEY in .env")
        return None
    timeout_text = configured("TOOL_TIMEOUT", "30")
    try:
        timeout = int(timeout_text)
    except ValueError as exc:
        raise RuntimeError("Invalid TOOL_TIMEOUT in .env") from exc
    if not 1 <= timeout <= 86_400:
        raise RuntimeError("TOOL_TIMEOUT must be between 1 and 86400")
    search_timeout_text = configured(
        "MIMO_SEARCH_TIMEOUT",
        str(max(timeout, 120)),
    )
    try:
        search_timeout = int(search_timeout_text)
    except ValueError as exc:
        raise RuntimeError("Invalid MIMO_SEARCH_TIMEOUT in .env") from exc
    if not 1 <= search_timeout <= 86_400:
        raise RuntimeError("MIMO_SEARCH_TIMEOUT must be between 1 and 86400")
    search_max_results_text = configured("MIMO_SEARCH_MAX_RESULTS", "5")
    try:
        search_max_results = int(search_max_results_text)
    except ValueError as exc:
        raise RuntimeError("Invalid MIMO_SEARCH_MAX_RESULTS in .env") from exc
    if not 1 <= search_max_results <= 100:
        raise RuntimeError("MIMO_SEARCH_MAX_RESULTS must be between 1 and 100")
    return {
        "api_key": api_key,
        "api_base": configured("MIMO_API_BASE", DEFAULT_MIMO_API_BASE),
        "model": configured(
            "MIMO_VISION_MODEL",
            configured("MIMO_MODEL", "mimo-v2.5-pro"),
        ),
        "timeout": timeout,
        "search_timeout": search_timeout,
        "search_max_results": search_max_results,
    }


def _agent_env_values() -> dict[str, str]:
    for path in (APP_ROOT / ".env", APP_ROOT.parent / ".env"):
        if not path.is_file():
            continue
        try:
            values = dotenv_values(path)
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("Unable to read agent .env configuration") from exc
        return {
            key: value
            for key, value in values.items()
            if isinstance(key, str) and isinstance(value, str)
        }
    return {}


def _read_selection_file(path: Path, *, field_name: str) -> list[str]:
    text = _read_text_file(path, label="selection file")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        values = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        if isinstance(payload, dict):
            payload = payload.get(field_name)
        if not isinstance(payload, list):
            raise ValueError(f"selection file must contain {field_name}")
        values = payload
    if not values or any(
        not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value)
        for value in values
    ):
        raise ValueError("selection file contains an invalid identifier")
    if len(values) > 1000 or len(set(values)) != len(values):
        raise ValueError("selection file identifiers must be unique and bounded")
    return sorted(values)


def _read_text_file(path: Path, *, label: str) -> str:
    try:
        return _read_file_bytes(path, label=label).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be UTF-8") from exc


def _read_file_bytes(path: Path, *, label: str) -> bytes:
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise ValueError(f"unable to read {label}") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > _MAX_INPUT_BYTES:
            raise ValueError(f"{label} must be a bounded regular file")
        chunks = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, _MAX_INPUT_BYTES + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_INPUT_BYTES:
                raise ValueError(f"{label} exceeds the byte limit")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"{label} changed while reading")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(_read_file_bytes(path, label=path.name)).hexdigest()


def _job_summary(job: KnowledgeJobRecord) -> dict[str, object]:
    return {
        "job_id": job.job_id,
        "job_type": job.job_type.value,
        "status": job.status.value,
        "attempts": job.attempts,
        "input_sha256": job.input_sha256,
    }


def _print_json(summary: dict[str, object]) -> None:
    encoded = _json_text(summary)
    if len(encoded.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        raise ValueError("CLI summary exceeds the output limit")
    print(encoded)


def _print_bounded_text(value: str) -> None:
    if len(value.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        raise ValueError("CLI summary exceeds the output limit")
    print(value)


def _markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _bounded_license_queue_json(
    *,
    state: str,
    count: int,
    rows: list[dict[str, object]],
) -> dict[str, object]:
    best: dict[str, object] | None = None
    lower = 0
    upper = len(rows)
    while lower <= upper:
        size = (lower + upper) // 2
        summary: dict[str, object] = {
            "state": state,
            "count": count,
            "returned_count": size,
            "omitted_count": count - size,
            "candidates": rows[:size],
        }
        if len(_json_text(summary).encode("utf-8")) + 1 <= _MAX_OUTPUT_BYTES:
            best = summary
            lower = size + 1
        else:
            upper = size - 1
    if best is None:
        raise ValueError("license queue summary cannot fit the output limit")
    return best


def _bounded_license_queue_markdown(
    count: int,
    rows: list[dict[str, object]],
) -> str:
    best = ""
    lower = 0
    upper = len(rows)
    while lower <= upper:
        size = (lower + upper) // 2
        rendered = _render_license_queue_markdown(count, rows[:size])
        if len(rendered.encode("utf-8")) + 1 <= _MAX_OUTPUT_BYTES:
            best = rendered
            lower = size + 1
        else:
            upper = size - 1
    if not best:
        raise ValueError("license queue summary cannot fit the output limit")
    return best


def _render_license_queue_markdown(
    count: int,
    rows: list[dict[str, object]],
) -> str:
    lines = [
        f"# License queue ({count})",
        "",
        "| Candidate | State | Category | Language | Official URL | License | "
        "Review | Reviewer | Reviewed at | Evidence SHA-256 | Recheck after | "
        "Attribution |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    fields = (
        "candidate_id",
        "state",
        "category",
        "language",
        "official_url",
        "license_id",
        "review_id",
        "reviewer_id",
        "reviewed_at",
        "evidence_sha256",
        "recheck_after",
        "attribution_status",
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_markdown_cell(row[field]) for field in fields)
            + " |"
        )
    omitted = count - len(rows)
    if omitted:
        lines.extend(("", f"{omitted} additional rows omitted."))
    return "\n".join(lines)


def _json_text(summary: dict[str, object]) -> str:
    return json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)


def _print_error(exc: Exception) -> None:
    message = _redact_error_message(str(exc))
    encoded = json.dumps(
        {"error": type(exc).__name__, "message": message},
        ensure_ascii=False,
        sort_keys=True,
    )
    print(encoded, file=sys.stderr)


def _redact_error_message(value: str) -> str:
    message = value[:32_000]
    for name, secret in os.environ.items():
        if _SECRET_ENV_NAME_RE.search(name) and len(secret) >= 4:
            message = message.replace(secret, "[REDACTED]")
    message = _URL_CREDENTIAL_RE.sub(r"\1[REDACTED]@", message)
    message = _SECRET_RE.sub("[REDACTED]", message)
    message = " ".join(message.split())
    return (message or "[REDACTED]")[:500]


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if not 1 <= parsed <= 10000:
        raise argparse.ArgumentTypeError("must be between 1 and 10000")
    return parsed


def _discovery_cap(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 500:
        raise argparse.ArgumentTypeError("must be between 1 and 500")
    return parsed


def _identifier(value: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise argparse.ArgumentTypeError("must be a stable identifier")
    return value


def _nonblank(value: str) -> str:
    if not value.strip() or value != value.strip():
        raise argparse.ArgumentTypeError("must be nonblank trimmed text")
    return value


def _https_url(value: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise argparse.ArgumentTypeError("must be an HTTPS URL")
    return value


def _iso_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return value


def _discover_cumcm(args: argparse.Namespace) -> int:
    service = CumcmKnowledgeDiscoveryService()
    report = service.discover(
        max_pages=args.max_pages,
        max_records=args.max_records,
    )
    persisted = service.persist_report(report, args.root)
    coverage = service.build_coverage_report(report)
    summary = {
        "provider": report.provider,
        "record_count": len(report.records),
        "registered_count": len(persisted.registration_results),
        "pages_fetched": report.pages_fetched,
        "total_reported": report.total_reported,
        "catalog_complete": coverage["catalog_complete"],
        "excluded_item_count": coverage["excluded_item_count"],
        "rights_status": coverage["by_rights_status"],
        "asset_reference_count": coverage["asset_reference_count"],
        "downloaded_asset_count": 0,
        "report_path": str(persisted.report_path),
        "coverage_path": str(persisted.coverage_path),
        "warnings": report.warnings,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _discover_comap(args: argparse.Namespace) -> int:
    service = ComapKnowledgeDiscoveryService()
    report = service.discover(
        start_year=args.start_year,
        end_year=args.end_year,
    )
    persisted = service.persist_report(report, args.root)
    coverage = service.build_coverage_report(report)
    summary = {
        "provider": report.provider,
        "start_year": report.start_year,
        "end_year": report.end_year,
        "pages_fetched": report.pages_fetched,
        "record_count": len(report.records),
        "registered_count": len(persisted.registration_results),
        "by_contest": coverage["by_contest"],
        "by_problem_code": coverage["by_problem_code"],
        "by_designation": coverage["by_designation"],
        "rights_status": coverage["by_rights_status"],
        "results_pdf_reference_count": coverage["results_pdf_reference_count"],
        "downloaded_document_count": 0,
        "report_path": str(persisted.report_path),
        "coverage_path": str(persisted.coverage_path),
        "warnings": report.warnings,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _evaluate_bilingual_fixture(args: argparse.Namespace) -> int:
    report = run_fixture_bilingual_evaluation(
        fixture_root=args.fixture_root,
        output_root=args.root / "traces" / "evaluation",
    )
    summary = {
        "index_version": report.index_version,
        "case_count": report.case_count,
        "passed_count": report.passed_count,
        "top1_accuracy": report.top1_accuracy,
        "no_match_accuracy": report.no_match_accuracy,
        "contest_filter_violation_count": report.contest_filter_violation_count,
        "direction_accuracy": report.direction_accuracy,
        "report_path": report.report_path,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
