from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.candidates import CandidateStore
from agent_app.knowledge.pilot_contracts import (
    DiscoveryBatchReport,
    OpenSourceCandidate,
    PilotSourceCategory,
)
from agent_app.knowledge.providers.base import (
    DEFAULT_MAX_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_USER_AGENT,
    DiscoveryProvider,
    DiscoveryQuery,
    MetadataTransport,
    ProviderDiscoveryError,
    ProviderDiscoveryTransientError,
    ProviderPage,
    UrllibMetadataTransport,
    canonical_json_bytes,
    canonical_json_sha256,
)
from agent_app.knowledge.providers.crossref import (
    CROSSREF_API,
    CrossrefDiscoveryProvider,
)
from agent_app.knowledge.providers.github import GITHUB_API, GitHubDiscoveryProvider
from agent_app.knowledge.providers.manifest import ManifestDiscoveryProvider
from agent_app.knowledge.providers.mimo_search import (
    MimoSearchDiscoveryProvider,
    SearchJsonGenerator,
)
from agent_app.knowledge.providers.openalex import (
    OPENALEX_API,
    OpenAlexDiscoveryProvider,
)
from agent_app.knowledge.providers.zenodo import ZENODO_API, ZenodoDiscoveryProvider


QUERY_SET_VERSION = "cumcm_open_queries_v1"
MAX_REPORT_WARNINGS = 100
MAX_WARNING_CHARS = 240
MAX_QUERY_CHECKPOINT_BYTES = 16 * 1024 * 1024

PROVIDER_CLASSES = {
    "openalex": OpenAlexDiscoveryProvider,
    "crossref": CrossrefDiscoveryProvider,
    "zenodo": ZenodoDiscoveryProvider,
    "github": GitHubDiscoveryProvider,
    "mimo_search": MimoSearchDiscoveryProvider,
    "manifest": ManifestDiscoveryProvider,
}

_QUERY_SET_FIELDS = frozenset({"version", "queries"})
_QUERY_FIELDS = frozenset({"query_id", "text", "language", "category"})
_REPORT_FIELDS = frozenset(
    {
        "report",
        "provider_summaries",
        "query_summaries",
        "registrations",
        "content_sha256",
    }
)
_DISCOVERY_REPORT_FIELDS = frozenset(
    {
        "batch_id",
        "query_set_version",
        "providers",
        "input_sha256",
        "started_at",
        "completed_at",
        "discovered_count",
        "canonical_count",
        "duplicate_count",
        "suspected_duplicate_count",
        "report_path",
        "warnings",
        "schema_version",
    }
)
_PROVIDER_SUMMARY_FIELDS = frozenset(
    {
        "query_count",
        "failed_query_count",
        "discovered_count",
        "canonical_count",
        "duplicate_count",
        "suspected_duplicate_count",
        "truncated_count",
        "warning_count",
    }
)
_QUERY_SUMMARY_FIELDS = frozenset(
    {
        "provider_count",
        "failed_provider_count",
        "discovered_count",
        "canonical_count",
        "duplicate_count",
        "suspected_duplicate_count",
        "truncated_count",
    }
)
_REGISTRATION_FIELDS = frozenset(
    {
        "provider",
        "query_id",
        "candidate_id",
        "canonical_candidate_id",
        "duplicate",
        "store_duplicate",
        "exact_repeat",
        "suspected_duplicate_ids",
        "raw_metadata_sha256",
    }
)
_BATCH_STATE_FIELDS = frozenset(
    {
        "batch_id",
        "input_sha256",
        "started_at",
        "discovered_at",
        "content_sha256",
    }
)
_QUERY_CHECKPOINT_FIELDS = frozenset(
    {
        "batch_id",
        "input_sha256",
        "provider",
        "query_id",
        "discovered_at",
        "results",
        "warnings",
        "content_sha256",
    }
)
_QUERY_CHECKPOINT_RESULT_FIELDS = frozenset({"candidate", "raw_record"})
_QUERY_REGISTRATION_FIELDS = frozenset(
    {
        "batch_id",
        "input_sha256",
        "provider",
        "query_id",
        "query_checkpoint_sha256",
        "discovered_count",
        "canonical_count",
        "duplicate_count",
        "suspected_duplicate_count",
        "truncated_count",
        "provider_warning_count",
        "warnings",
        "registrations",
        "content_sha256",
    }
)
_QUERY_REGISTRATION_COUNT_FIELDS = (
    "discovered_count",
    "canonical_count",
    "duplicate_count",
    "suspected_duplicate_count",
    "truncated_count",
    "provider_warning_count",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SECURE_DIR_FD_SUPPORTED = (
    os.name == "posix"
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and hasattr(os, "link")
    and os.link in os.supports_dir_fd
    and os.link in os.supports_follow_symlinks
)


class DiscoveryCheckpointError(ProviderDiscoveryError):
    """An immutable per-query checkpoint failed validation or persistence."""


def create_provider(name: str, **kwargs: object) -> DiscoveryProvider:
    if not isinstance(name, str) or name not in PROVIDER_CLASSES:
        raise ValueError(f"unknown provider: {name}")
    provider_class = PROVIDER_CLASSES[name]
    try:
        return provider_class(**kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid options for provider {name}: {exc}") from None


class OpenKnowledgeDiscoveryService:
    def __init__(
        self,
        knowledge_root: Path | str,
        candidate_store: CandidateStore,
        providers: dict[str, DiscoveryProvider],
    ) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        if not hasattr(candidate_store, "register"):
            raise ValueError("candidate_store must provide register")
        if not isinstance(providers, dict):
            raise ValueError("providers must be a dictionary")
        for name, provider in providers.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("provider names must be nonblank strings")
            if not hasattr(provider, "discover"):
                raise ValueError(f"provider {name} must implement discover")
        self.candidate_store = candidate_store
        self.providers = dict(providers)

    def discover_query_set(
        self,
        query_set_path: Path | str,
        provider_names: list[str],
        max_records_per_query: int,
        manual_manifest_path: Path | str | None = None,
        *,
        query_set_snapshot: bytes | None = None,
        manual_manifest_snapshot: bytes | None = None,
        discovery_run_version: str = "open-knowledge-discovery-v1",
    ) -> DiscoveryBatchReport:
        self._validate_cap(max_records_per_query)
        if (
            not isinstance(discovery_run_version, str)
            or not discovery_run_version.strip()
            or len(discovery_run_version) > 128
        ):
            raise ProviderDiscoveryError(
                "discovery_run_version must be bounded nonblank text"
            )
        selected_names, selected_providers = self._select_providers(
            provider_names,
            manual_manifest_path=manual_manifest_path,
        )
        query_path = Path(query_set_path)
        query_bytes = self._input_snapshot_or_path(
            query_set_snapshot,
            query_path,
            label="query set",
        )
        query_set_version, queries = self._parse_query_set(
            query_bytes,
            path=query_path,
            max_records_per_query=max_records_per_query,
        )
        manifest_bytes = b""
        effective_manifest_path: Path | None = None
        if manual_manifest_path is not None:
            effective_manifest_path = Path(manual_manifest_path)
        elif "manifest" in selected_names:
            configured_path = getattr(selected_providers["manifest"], "path", None)
            if configured_path is None:
                raise ProviderDiscoveryError(
                    "manifest provider requires a hashable manifest path"
                )
            effective_manifest_path = Path(configured_path)
        if effective_manifest_path is not None:
            manifest_bytes = self._input_snapshot_or_path(
                manual_manifest_snapshot,
                effective_manifest_path,
                label="manual manifest",
            )
            selected_providers = dict(selected_providers)
            selected_providers["manifest"] = ManifestDiscoveryProvider(
                effective_manifest_path,
                snapshot_bytes=manifest_bytes,
            )
        input_sha256 = self._input_hash(
            query_bytes=query_bytes,
            provider_names=selected_names,
            max_records_per_query=max_records_per_query,
            manual_manifest_bytes=manifest_bytes,
            manual_manifest_present=effective_manifest_path is not None,
            discovery_run_version=discovery_run_version,
        )
        batch_id = f"batch_open_{input_sha256[:20]}"
        relative_report_path = (
            Path("traces") / "discovery" / "open" / f"{batch_id}.json"
        )
        relative_state_path = relative_report_path.with_name(f"{batch_id}.state.json")
        batch_state = self._load_or_create_batch_state(
            relative_state_path,
            batch_id=batch_id,
            input_sha256=input_sha256,
        )
        existing_report = self._read_output_bytes(relative_report_path)
        if existing_report is not None:
            return self._load_immutable_report(
                existing_report,
                expected_batch_id=batch_id,
                expected_input_sha256=input_sha256,
                expected_provider_names=selected_names,
                expected_query_ids=[query.query_id for query in queries],
                expected_query_set_version=query_set_version,
                expected_relative_path=relative_report_path.as_posix(),
                expected_started_at=batch_state["started_at"],
            )

        started_at = batch_state["started_at"]
        discovered_at = batch_state["discovered_at"]
        registrations: list[dict[str, object]] = []
        report_warnings: list[str] = []
        seen_candidate_ids: set[str] = set()
        discovered_count = 0
        duplicate_count = 0
        suspected_duplicate_count = 0
        provider_summaries = {
            name: self._empty_provider_summary(len(queries)) for name in selected_names
        }
        query_summaries = {
            query.query_id: self._empty_query_summary(len(selected_names))
            for query in queries
        }

        for provider_name in selected_names:
            provider = selected_providers[provider_name]
            provider_summary = provider_summaries[provider_name]
            for query in queries:
                query_summary = query_summaries[query.query_id]
                try:
                    results, provider_warnings, query_checkpoint_sha256 = (
                        self._query_results(
                            batch_id=batch_id,
                            input_sha256=input_sha256,
                            provider_name=provider_name,
                            provider=provider,
                            query=query,
                            discovered_at=discovered_at,
                        )
                    )
                    completion = self._load_query_registration(
                        batch_id=batch_id,
                        input_sha256=input_sha256,
                        provider_name=provider_name,
                        query_id=query.query_id,
                        query_checkpoint_sha256=query_checkpoint_sha256,
                    )
                    if completion is None:
                        completion = self._register_query_results(
                            batch_id=batch_id,
                            input_sha256=input_sha256,
                            provider_name=provider_name,
                            query_id=query.query_id,
                            query_checkpoint_sha256=query_checkpoint_sha256,
                            results=results,
                            provider_warnings=provider_warnings,
                            max_records_per_query=max_records_per_query,
                            seen_candidate_ids=seen_candidate_ids,
                        )
                        self._write_query_registration(completion)
                except DiscoveryCheckpointError:
                    raise
                except ProviderDiscoveryTransientError:
                    raise
                except ProviderDiscoveryError as exc:
                    provider_summary["failed_query_count"] += 1
                    query_summary["failed_provider_count"] += 1
                    self._append_warning(
                        report_warnings,
                        f"{provider_name}/{query.query_id}: {exc}",
                    )
                    continue
                self._apply_query_registration(
                    completion,
                    provider_summary=provider_summary,
                    query_summary=query_summary,
                    registrations=registrations,
                    report_warnings=report_warnings,
                    seen_candidate_ids=seen_candidate_ids,
                )
                discovered_count += completion["discovered_count"]
                duplicate_count += completion["duplicate_count"]
                suspected_duplicate_count += completion[
                    "suspected_duplicate_count"
                ]

        completed_at = self._now()
        report = DiscoveryBatchReport(
            batch_id=batch_id,
            query_set_version=query_set_version,
            providers=selected_names,
            input_sha256=input_sha256,
            started_at=started_at,
            completed_at=completed_at,
            discovered_count=discovered_count,
            canonical_count=discovered_count - duplicate_count,
            duplicate_count=duplicate_count,
            suspected_duplicate_count=suspected_duplicate_count,
            report_path=relative_report_path.as_posix(),
            warnings=report_warnings,
        )
        content_without_hash = {
            "report": to_json_dict(report),
            "provider_summaries": provider_summaries,
            "query_summaries": query_summaries,
            "registrations": registrations,
        }
        payload = {
            **content_without_hash,
            "content_sha256": canonical_json_sha256(content_without_hash),
        }
        self._atomic_write_immutable(
            relative_report_path,
            self._pretty_json_bytes(payload),
        )
        return report

    def _select_providers(
        self,
        provider_names: list[str],
        *,
        manual_manifest_path: Path | str | None,
    ) -> tuple[list[str], dict[str, DiscoveryProvider]]:
        if not isinstance(provider_names, list) or any(
            not isinstance(name, str) or not name.strip() for name in provider_names
        ):
            raise ProviderDiscoveryError(
                "provider_names must be a list of nonblank strings"
            )
        if len(set(provider_names)) != len(provider_names):
            raise ProviderDiscoveryError(
                "provider_names must not contain duplicate names"
            )
        available = dict(self.providers)
        effective_names = list(provider_names)
        if manual_manifest_path is not None:
            available["manifest"] = ManifestDiscoveryProvider(manual_manifest_path)
            if "manifest" not in effective_names:
                effective_names.append("manifest")
        if not effective_names:
            raise ProviderDiscoveryError("provider_names must not be empty")
        unknown = sorted(set(effective_names) - set(available))
        if unknown:
            raise ProviderDiscoveryError(
                f"unknown provider name(s): {', '.join(unknown)}"
            )
        selected_names = sorted(effective_names)
        return selected_names, {name: available[name] for name in selected_names}

    @staticmethod
    def _validate_cap(value: int) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 500
        ):
            raise ValueError("max_records_per_query must be between 1 and 500")

    @staticmethod
    def _read_input_bytes(path: Path, *, label: str) -> bytes:
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ProviderDiscoveryError(
                f"{path}: unable to read {label}: {type(exc).__name__}"
            ) from None

    @classmethod
    def _input_snapshot_or_path(
        cls,
        snapshot: bytes | None,
        path: Path,
        *,
        label: str,
    ) -> bytes:
        if snapshot is None:
            return cls._read_input_bytes(path, label=label)
        if type(snapshot) is not bytes:
            raise ProviderDiscoveryError(f"{label} snapshot must be immutable bytes")
        if not snapshot or len(snapshot) > DEFAULT_MAX_BYTES:
            raise ProviderDiscoveryError(f"{label} snapshot exceeds the byte limit")
        return bytes(snapshot)

    def _parse_query_set(
        self,
        encoded: bytes,
        *,
        path: Path,
        max_records_per_query: int,
    ) -> tuple[str, list[DiscoveryQuery]]:
        try:
            text = encoded.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProviderDiscoveryError(
                f"{path}: query set is not UTF-8 at byte {exc.start}"
            ) from None
        try:
            payload = json.loads(text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            detail = (
                f"line {exc.lineno} column {exc.colno}"
                if isinstance(exc, json.JSONDecodeError)
                else "non-finite value"
            )
            raise ProviderDiscoveryError(
                f"{path}: query set is invalid JSON at {detail}"
            ) from None
        if type(payload) is not dict or set(payload) != _QUERY_SET_FIELDS:
            raise ProviderDiscoveryError(f"{path}: query set schema is invalid")
        version = payload["version"]
        if version != QUERY_SET_VERSION:
            raise ProviderDiscoveryError(
                f"{path}: unsupported query set version: {version}"
            )
        raw_queries = payload["queries"]
        if type(raw_queries) is not list or not raw_queries:
            raise ProviderDiscoveryError(
                f"{path}: query set schema requires a non-empty queries list"
            )
        queries: list[DiscoveryQuery] = []
        seen_ids: set[str] = set()
        for index, raw_query in enumerate(raw_queries, start=1):
            if type(raw_query) is not dict or set(raw_query) != _QUERY_FIELDS:
                raise ProviderDiscoveryError(f"{path}: query {index} schema is invalid")
            query_id = raw_query["query_id"]
            if isinstance(query_id, str) and query_id in seen_ids:
                raise ProviderDiscoveryError(f"{path}: duplicate query_id: {query_id}")
            try:
                category = PilotSourceCategory(raw_query["category"])
                query = DiscoveryQuery(
                    query_id=query_id,
                    text=raw_query["text"],
                    language=raw_query["language"],
                    category=category,
                    max_records=max_records_per_query,
                )
            except (TypeError, ValueError) as exc:
                raise ProviderDiscoveryError(
                    f"{path}: invalid query {index}: {exc}"
                ) from None
            seen_ids.add(query.query_id)
            queries.append(query)
        return version, queries

    @staticmethod
    def _input_hash(
        *,
        query_bytes: bytes,
        provider_names: list[str],
        max_records_per_query: int,
        manual_manifest_bytes: bytes,
        manual_manifest_present: bool = False,
        discovery_run_version: str = "open-knowledge-discovery-v1",
    ) -> str:
        return canonical_json_sha256(
            {
                "query_file_sha256": hashlib.sha256(query_bytes).hexdigest(),
                "providers": sorted(provider_names),
                "max_records_per_query": max_records_per_query,
                "discovery_run_version": discovery_run_version,
                "manual_manifest_sha256": (
                    hashlib.sha256(manual_manifest_bytes).hexdigest()
                    if manual_manifest_present
                    else ""
                ),
            }
        )

    def _load_or_create_batch_state(
        self,
        relative_path: Path,
        *,
        batch_id: str,
        input_sha256: str,
    ) -> dict[str, str]:
        existing = self._read_output_bytes(relative_path)
        if existing is not None:
            return self._validate_batch_state(
                existing,
                expected_batch_id=batch_id,
                expected_input_sha256=input_sha256,
            )
        started_at = self._now()
        content = {
            "batch_id": batch_id,
            "input_sha256": input_sha256,
            "started_at": started_at,
            "discovered_at": started_at,
        }
        payload = {
            **content,
            "content_sha256": canonical_json_sha256(content),
        }
        self._atomic_write_immutable(relative_path, self._pretty_json_bytes(payload))
        return content

    @staticmethod
    def _validate_batch_state(
        raw: bytes,
        *,
        expected_batch_id: str,
        expected_input_sha256: str,
    ) -> dict[str, str]:
        try:
            payload = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            if type(payload) is not dict or set(payload) != _BATCH_STATE_FIELDS:
                raise ValueError("batch state schema mismatch")
            digest = payload["content_sha256"]
            if type(digest) is not str or not _SHA256.fullmatch(digest):
                raise ValueError("batch state hash is invalid")
            content = {
                key: payload[key]
                for key in _BATCH_STATE_FIELDS
                if key != "content_sha256"
            }
            if canonical_json_sha256(content) != digest:
                raise ValueError("batch state hash mismatch")
            if (
                payload["batch_id"] != expected_batch_id
                or payload["input_sha256"] != expected_input_sha256
                or payload["started_at"] != payload["discovered_at"]
            ):
                raise ValueError("batch state identity mismatch")
            for field_name in ("started_at", "discovered_at"):
                value = payload[field_name]
                if type(value) is not str:
                    raise ValueError("batch state timestamp is invalid")
                parsed = datetime.fromisoformat(value)
                if parsed.utcoffset() is None:
                    raise ValueError("batch state timestamp is not timezone-aware")
            return content
        except Exception:
            raise ProviderDiscoveryError(
                "immutable batch state failed hash or content validation"
            ) from None

    def _load_immutable_report(
        self,
        raw: bytes,
        *,
        expected_batch_id: str,
        expected_input_sha256: str,
        expected_provider_names: list[str],
        expected_query_ids: list[str],
        expected_query_set_version: str,
        expected_relative_path: str,
        expected_started_at: str,
    ) -> DiscoveryBatchReport:
        try:
            text = raw.decode("utf-8")
            payload = json.loads(text, parse_constant=_reject_json_constant)
            if type(payload) is not dict or set(payload) != _REPORT_FIELDS:
                raise ValueError("report envelope schema mismatch")
            digest = payload["content_sha256"]
            if type(digest) is not str or not _SHA256.fullmatch(digest):
                raise ValueError("report content hash is invalid")
            content_without_hash = {
                key: payload[key] for key in _REPORT_FIELDS if key != "content_sha256"
            }
            if canonical_json_sha256(content_without_hash) != digest:
                raise ValueError("report content hash mismatch")
            report_payload = payload["report"]
            if (
                type(report_payload) is not dict
                or set(report_payload) != _DISCOVERY_REPORT_FIELDS
            ):
                raise ValueError("report schema mismatch")
            report = from_json_dict(DiscoveryBatchReport, report_payload)
            if (
                report.batch_id != expected_batch_id
                or report.input_sha256 != expected_input_sha256
                or list(report.providers) != expected_provider_names
                or report.query_set_version != expected_query_set_version
                or report.report_path != expected_relative_path
                or report.started_at != expected_started_at
            ):
                raise ValueError("report identity mismatch")
            if type(payload["provider_summaries"]) is not dict or set(
                payload["provider_summaries"]
            ) != set(expected_provider_names):
                raise ValueError("provider summaries are invalid")
            if type(payload["query_summaries"]) is not dict or set(
                payload["query_summaries"]
            ) != set(expected_query_ids):
                raise ValueError("query summaries are invalid")
            if type(payload["registrations"]) is not list:
                raise ValueError("registrations are invalid")
            self._validate_persisted_details(
                report,
                provider_summaries=payload["provider_summaries"],
                query_summaries=payload["query_summaries"],
                registrations=payload["registrations"],
                expected_provider_names=expected_provider_names,
                expected_query_ids=expected_query_ids,
            )
            return report
        except Exception:
            raise ProviderDiscoveryError(
                "immutable discovery report failed hash or content validation"
            ) from None

    def _query_results(
        self,
        *,
        batch_id: str,
        input_sha256: str,
        provider_name: str,
        provider: DiscoveryProvider,
        query: DiscoveryQuery,
        discovered_at: str,
    ) -> tuple[
        list[tuple[OpenSourceCandidate, dict[str, object]]],
        list[str],
        str,
    ]:
        checkpoint_path = self._query_checkpoint_path(
            batch_id,
            provider_name,
            query.query_id,
        )
        try:
            checkpoint = self._read_output_bytes(checkpoint_path)
        except ProviderDiscoveryError as exc:
            raise DiscoveryCheckpointError(
                "unable to read immutable query checkpoint"
            ) from exc
        if checkpoint is not None:
            results, warnings = self._load_query_checkpoint(
                checkpoint,
                expected_batch_id=batch_id,
                expected_input_sha256=input_sha256,
                expected_provider=provider_name,
                expected_query_id=query.query_id,
                expected_discovered_at=discovered_at,
            )
            return results, warnings, hashlib.sha256(checkpoint).hexdigest()

        results = provider.discover(query, discovered_at=discovered_at)
        if not isinstance(results, list):
            raise ProviderDiscoveryError(
                f"provider {provider_name} returned a non-list result"
            )
        validated = [
            self._validate_provider_result(item, provider_name=provider_name)
            for item in results
        ]
        warnings = self._checkpoint_warnings(provider)
        content = {
            "batch_id": batch_id,
            "input_sha256": input_sha256,
            "provider": provider_name,
            "query_id": query.query_id,
            "discovered_at": discovered_at,
            "results": [
                {
                    "candidate": to_json_dict(candidate),
                    "raw_record": raw_record,
                }
                for candidate, raw_record in validated
            ],
            "warnings": warnings,
        }
        encoded = self._pretty_json_bytes(
            {
                **content,
                "content_sha256": canonical_json_sha256(content),
            }
        )
        if len(encoded) > MAX_QUERY_CHECKPOINT_BYTES:
            raise DiscoveryCheckpointError("query checkpoint exceeds the size limit")
        try:
            self._atomic_write_immutable(checkpoint_path, encoded)
        except ProviderDiscoveryError as exc:
            raise DiscoveryCheckpointError(
                "unable to persist immutable query checkpoint"
            ) from exc
        return validated, warnings, hashlib.sha256(encoded).hexdigest()

    def _load_query_registration(
        self,
        *,
        batch_id: str,
        input_sha256: str,
        provider_name: str,
        query_id: str,
        query_checkpoint_sha256: str,
    ) -> dict[str, object] | None:
        path = self._query_registration_path(batch_id, provider_name, query_id)
        try:
            raw = self._read_output_bytes(path)
        except ProviderDiscoveryError as exc:
            raise DiscoveryCheckpointError(
                "unable to read immutable query registration checkpoint"
            ) from exc
        if raw is None:
            return None
        return self._decode_query_registration(
            raw,
            expected_batch_id=batch_id,
            expected_input_sha256=input_sha256,
            expected_provider=provider_name,
            expected_query_id=query_id,
            expected_query_checkpoint_sha256=query_checkpoint_sha256,
        )

    def _register_query_results(
        self,
        *,
        batch_id: str,
        input_sha256: str,
        provider_name: str,
        query_id: str,
        query_checkpoint_sha256: str,
        results: list[tuple[OpenSourceCandidate, dict[str, object]]],
        provider_warnings: list[str],
        max_records_per_query: int,
        seen_candidate_ids: set[str],
    ) -> dict[str, object]:
        truncated_count = max(0, len(results) - max_records_per_query)
        warnings = list(provider_warnings)
        if truncated_count:
            warnings.insert(
                0,
                f"provider returned {truncated_count} result(s) over the query cap",
            )
        query_registrations: list[dict[str, object]] = []
        duplicate_count = 0
        suspected_duplicate_count = 0
        bounded_results = [
            self._validate_provider_result(item, provider_name=provider_name)
            for item in results[:max_records_per_query]
        ]
        actor = f"open_knowledge:{provider_name}:{query_id}"
        register_many = getattr(self.candidate_store, "register_many", None)
        if callable(register_many):
            registration_results = register_many(bounded_results, actor=actor)
        else:
            registration_results = [
                self.candidate_store.register(candidate, raw_record, actor=actor)
                for candidate, raw_record in bounded_results
            ]
        if (
            not isinstance(registration_results, list)
            or len(registration_results) != len(bounded_results)
        ):
            raise ProviderDiscoveryError(
                "candidate store returned invalid batch registration results"
            )

        for (candidate, _raw_record), registration in zip(
            bounded_results,
            registration_results,
            strict=True,
        ):
            exact_repeat = candidate.candidate_id in seen_candidate_ids
            seen_candidate_ids.add(candidate.candidate_id)
            duplicate = exact_repeat or registration.duplicate
            suspected = list(registration.suspected_duplicate_ids)
            duplicate_count += int(duplicate)
            suspected_duplicate_count += int(bool(suspected))
            query_registrations.append(
                {
                    "provider": provider_name,
                    "query_id": query_id,
                    "candidate_id": candidate.candidate_id,
                    "canonical_candidate_id": registration.canonical_candidate_id,
                    "duplicate": duplicate,
                    "store_duplicate": registration.duplicate,
                    "exact_repeat": exact_repeat,
                    "suspected_duplicate_ids": sorted(suspected),
                    "raw_metadata_sha256": candidate.raw_metadata_sha256,
                }
            )
        discovered_count = len(query_registrations)
        content = {
            "batch_id": batch_id,
            "input_sha256": input_sha256,
            "provider": provider_name,
            "query_id": query_id,
            "query_checkpoint_sha256": query_checkpoint_sha256,
            "discovered_count": discovered_count,
            "canonical_count": discovered_count - duplicate_count,
            "duplicate_count": duplicate_count,
            "suspected_duplicate_count": suspected_duplicate_count,
            "truncated_count": truncated_count,
            "provider_warning_count": len(provider_warnings),
            "warnings": warnings,
            "registrations": query_registrations,
        }
        return {
            **content,
            "content_sha256": canonical_json_sha256(content),
        }

    def _write_query_registration(self, completion: dict[str, object]) -> None:
        path = self._query_registration_path(
            str(completion["batch_id"]),
            str(completion["provider"]),
            str(completion["query_id"]),
        )
        encoded = self._pretty_json_bytes(completion)
        if len(encoded) > MAX_QUERY_CHECKPOINT_BYTES:
            raise DiscoveryCheckpointError(
                "query registration checkpoint exceeds the size limit"
            )
        try:
            self._atomic_write_immutable(path, encoded)
        except ProviderDiscoveryError as exc:
            raise DiscoveryCheckpointError(
                "unable to persist immutable query registration checkpoint"
            ) from exc

    @classmethod
    def _decode_query_registration(
        cls,
        raw: bytes,
        *,
        expected_batch_id: str,
        expected_input_sha256: str,
        expected_provider: str,
        expected_query_id: str,
        expected_query_checkpoint_sha256: str,
    ) -> dict[str, object]:
        try:
            if len(raw) > MAX_QUERY_CHECKPOINT_BYTES:
                raise ValueError("registration checkpoint exceeds the size limit")
            payload = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            if type(payload) is not dict or set(payload) != _QUERY_REGISTRATION_FIELDS:
                raise ValueError("registration checkpoint schema mismatch")
            digest = payload["content_sha256"]
            if type(digest) is not str or not _SHA256.fullmatch(digest):
                raise ValueError("registration checkpoint hash is invalid")
            content = {
                key: payload[key]
                for key in _QUERY_REGISTRATION_FIELDS
                if key != "content_sha256"
            }
            if canonical_json_sha256(content) != digest:
                raise ValueError("registration checkpoint hash mismatch")
            if (
                payload["batch_id"] != expected_batch_id
                or payload["input_sha256"] != expected_input_sha256
                or payload["provider"] != expected_provider
                or payload["query_id"] != expected_query_id
                or payload["query_checkpoint_sha256"]
                != expected_query_checkpoint_sha256
            ):
                raise ValueError("registration checkpoint identity mismatch")
            if any(
                type(payload[field_name]) is not int or payload[field_name] < 0
                for field_name in _QUERY_REGISTRATION_COUNT_FIELDS
            ):
                raise ValueError("registration checkpoint count is invalid")
            warnings = payload["warnings"]
            if (
                type(warnings) is not list
                or len(warnings) > MAX_REPORT_WARNINGS + 1
                or any(
                    type(warning) is not str
                    or not warning
                    or cls._sanitize_warning(warning) != warning
                    for warning in warnings
                )
            ):
                raise ValueError("registration checkpoint warnings are invalid")
            cls._validate_query_registrations(
                payload,
                expected_provider=expected_provider,
                expected_query_id=expected_query_id,
            )
            return payload
        except Exception:
            raise DiscoveryCheckpointError(
                "immutable query registration checkpoint failed validation"
            ) from None

    @classmethod
    def _validate_query_registrations(
        cls,
        payload: dict[str, object],
        *,
        expected_provider: str,
        expected_query_id: str,
    ) -> None:
        registrations = payload["registrations"]
        if type(registrations) is not list:
            raise TypeError("query registrations must be a list")
        duplicate_count = 0
        suspected_count = 0
        for registration in registrations:
            if (
                type(registration) is not dict
                or set(registration) != _REGISTRATION_FIELDS
                or registration["provider"] != expected_provider
                or registration["query_id"] != expected_query_id
            ):
                raise ValueError("query registration schema mismatch")
            for field_name in (
                "candidate_id",
                "canonical_candidate_id",
                "raw_metadata_sha256",
            ):
                if type(registration[field_name]) is not str or not registration[
                    field_name
                ]:
                    raise ValueError("query registration identifier is invalid")
            if not _SHA256.fullmatch(registration["raw_metadata_sha256"]):
                raise ValueError("query registration raw hash is invalid")
            for field_name in ("duplicate", "store_duplicate", "exact_repeat"):
                if type(registration[field_name]) is not bool:
                    raise ValueError("query registration boolean is invalid")
            if registration["duplicate"] != (
                registration["store_duplicate"] or registration["exact_repeat"]
            ):
                raise ValueError("query registration duplicate decision is invalid")
            suspected_ids = registration["suspected_duplicate_ids"]
            if (
                type(suspected_ids) is not list
                or any(type(item) is not str or not item for item in suspected_ids)
                or suspected_ids != sorted(set(suspected_ids))
            ):
                raise ValueError("query registration suspected IDs are invalid")
            duplicate_count += int(registration["duplicate"])
            suspected_count += int(bool(suspected_ids))
        discovered_count = payload["discovered_count"]
        if (
            discovered_count != len(registrations)
            or payload["canonical_count"]
            != discovered_count - duplicate_count
            or payload["duplicate_count"] != duplicate_count
            or payload["suspected_duplicate_count"] != suspected_count
            or payload["provider_warning_count"] > len(payload["warnings"])
        ):
            raise ValueError("query registration totals mismatch")

    @classmethod
    def _apply_query_registration(
        cls,
        completion: dict[str, object],
        *,
        provider_summary: dict[str, int],
        query_summary: dict[str, int],
        registrations: list[dict[str, object]],
        report_warnings: list[str],
        seen_candidate_ids: set[str],
    ) -> None:
        for field_name in (
            "discovered_count",
            "canonical_count",
            "duplicate_count",
            "suspected_duplicate_count",
            "truncated_count",
        ):
            value = int(completion[field_name])
            provider_summary[field_name] += value
            query_summary[field_name] += value
        provider_summary["warning_count"] += int(
            completion["provider_warning_count"]
        )
        query_registrations = completion["registrations"]
        if not isinstance(query_registrations, list):  # validated before use
            raise DiscoveryCheckpointError("query registrations are invalid")
        registrations.extend(query_registrations)
        for registration in query_registrations:
            seen_candidate_ids.add(str(registration["candidate_id"]))
        prefix = f"{completion['provider']}/{completion['query_id']}: "
        for warning in completion["warnings"]:
            cls._append_warning(report_warnings, prefix + str(warning))

    @staticmethod
    def _query_registration_path(
        batch_id: str,
        provider_name: str,
        query_id: str,
    ) -> Path:
        result_path = OpenKnowledgeDiscoveryService._query_checkpoint_path(
            batch_id,
            provider_name,
            query_id,
        )
        return result_path.with_name(
            result_path.name.replace(".checkpoint.json", ".registration.json")
        )

    @staticmethod
    def _query_checkpoint_path(
        batch_id: str,
        provider_name: str,
        query_id: str,
    ) -> Path:
        identifier = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
        if any(
            identifier.fullmatch(value) is None
            for value in (batch_id, provider_name, query_id)
        ):
            raise DiscoveryCheckpointError("query checkpoint identity is invalid")
        return (
            Path("traces")
            / "discovery"
            / "open"
            / f"{batch_id}.{provider_name}.{query_id}.checkpoint.json"
        )

    @classmethod
    def _checkpoint_warnings(cls, provider: DiscoveryProvider) -> list[str]:
        values = getattr(provider, "warnings", [])
        if not isinstance(values, (list, tuple)):
            return []
        return [
            cls._sanitize_warning(value)
            for value in values
            if isinstance(value, str)
        ][:MAX_REPORT_WARNINGS]

    @classmethod
    def _load_query_checkpoint(
        cls,
        raw: bytes,
        *,
        expected_batch_id: str,
        expected_input_sha256: str,
        expected_provider: str,
        expected_query_id: str,
        expected_discovered_at: str,
    ) -> tuple[list[tuple[OpenSourceCandidate, dict[str, object]]], list[str]]:
        try:
            if len(raw) > MAX_QUERY_CHECKPOINT_BYTES:
                raise ValueError("checkpoint exceeds the size limit")
            payload = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            if type(payload) is not dict or set(payload) != _QUERY_CHECKPOINT_FIELDS:
                raise ValueError("checkpoint envelope schema mismatch")
            digest = payload["content_sha256"]
            if type(digest) is not str or not _SHA256.fullmatch(digest):
                raise ValueError("checkpoint content hash is invalid")
            content = {
                key: payload[key]
                for key in _QUERY_CHECKPOINT_FIELDS
                if key != "content_sha256"
            }
            if canonical_json_sha256(content) != digest:
                raise ValueError("checkpoint content hash mismatch")
            if (
                payload["batch_id"] != expected_batch_id
                or payload["input_sha256"] != expected_input_sha256
                or payload["provider"] != expected_provider
                or payload["query_id"] != expected_query_id
                or payload["discovered_at"] != expected_discovered_at
            ):
                raise ValueError("checkpoint identity mismatch")
            result_payloads = payload["results"]
            warnings = payload["warnings"]
            if type(result_payloads) is not list:
                raise TypeError("checkpoint results must be a list")
            if (
                type(warnings) is not list
                or len(warnings) > MAX_REPORT_WARNINGS
                or any(
                    type(warning) is not str
                    or not warning
                    or len(warning) > MAX_WARNING_CHARS
                    for warning in warnings
                )
            ):
                raise TypeError("checkpoint warnings are invalid")
            results: list[tuple[OpenSourceCandidate, dict[str, object]]] = []
            for result_payload in result_payloads:
                if (
                    type(result_payload) is not dict
                    or set(result_payload) != _QUERY_CHECKPOINT_RESULT_FIELDS
                    or type(result_payload["candidate"]) is not dict
                    or type(result_payload["raw_record"]) is not dict
                ):
                    raise TypeError("checkpoint result schema mismatch")
                candidate = from_json_dict(
                    OpenSourceCandidate,
                    result_payload["candidate"],
                )
                raw_record = result_payload["raw_record"]
                if (
                    candidate.discovered_at != expected_discovered_at
                    or candidate.raw_metadata_sha256
                    != canonical_json_sha256(raw_record)
                ):
                    raise ValueError("checkpoint candidate binding mismatch")
                results.append(
                    cls._validate_provider_result(
                        (candidate, raw_record),
                        provider_name=expected_provider,
                    )
                )
            return results, list(warnings)
        except Exception:
            raise DiscoveryCheckpointError(
                "immutable query checkpoint failed hash or content validation"
            ) from None

    @staticmethod
    def _validate_provider_result(
        item: object,
        *,
        provider_name: str,
    ) -> tuple[OpenSourceCandidate, dict[str, object]]:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], OpenSourceCandidate)
            or not isinstance(item[1], dict)
        ):
            raise ProviderDiscoveryError(
                f"provider {provider_name} returned an invalid candidate/raw-record pair"
            )
        candidate, raw_record = item
        if candidate.provider != provider_name:
            raise ProviderDiscoveryError(
                f"provider {provider_name} returned candidate for {candidate.provider}"
            )
        return candidate, raw_record

    @staticmethod
    def _empty_provider_summary(query_count: int) -> dict[str, int]:
        return {
            "query_count": query_count,
            "failed_query_count": 0,
            "discovered_count": 0,
            "canonical_count": 0,
            "duplicate_count": 0,
            "suspected_duplicate_count": 0,
            "truncated_count": 0,
            "warning_count": 0,
        }

    @staticmethod
    def _empty_query_summary(provider_count: int) -> dict[str, int]:
        return {
            "provider_count": provider_count,
            "failed_provider_count": 0,
            "discovered_count": 0,
            "canonical_count": 0,
            "duplicate_count": 0,
            "suspected_duplicate_count": 0,
            "truncated_count": 0,
        }

    @classmethod
    def _validate_persisted_details(
        cls,
        report: DiscoveryBatchReport,
        *,
        provider_summaries: dict[str, object],
        query_summaries: dict[str, object],
        registrations: list[object],
        expected_provider_names: list[str],
        expected_query_ids: list[str],
    ) -> None:
        for summary in provider_summaries.values():
            cls._validate_count_summary(summary, _PROVIDER_SUMMARY_FIELDS)
            if summary["query_count"] != len(expected_query_ids):
                raise ValueError("provider query_count mismatch")
        for summary in query_summaries.values():
            cls._validate_count_summary(summary, _QUERY_SUMMARY_FIELDS)
            if summary["provider_count"] != len(expected_provider_names):
                raise ValueError("query provider_count mismatch")

        provider_counts: Counter[str] = Counter()
        provider_duplicates: Counter[str] = Counter()
        provider_suspected: Counter[str] = Counter()
        query_counts: Counter[str] = Counter()
        query_duplicates: Counter[str] = Counter()
        query_suspected: Counter[str] = Counter()
        duplicate_count = 0
        suspected_count = 0
        for registration in registrations:
            if (
                type(registration) is not dict
                or set(registration) != _REGISTRATION_FIELDS
            ):
                raise ValueError("registration schema mismatch")
            provider = registration["provider"]
            query_id = registration["query_id"]
            if (
                provider not in expected_provider_names
                or query_id not in expected_query_ids
            ):
                raise ValueError("registration provenance mismatch")
            for field_name in (
                "candidate_id",
                "canonical_candidate_id",
                "raw_metadata_sha256",
            ):
                if (
                    type(registration[field_name]) is not str
                    or not registration[field_name]
                ):
                    raise ValueError("registration identifier is invalid")
            if not _SHA256.fullmatch(registration["raw_metadata_sha256"]):
                raise ValueError("registration raw hash is invalid")
            for field_name in ("duplicate", "store_duplicate", "exact_repeat"):
                if type(registration[field_name]) is not bool:
                    raise ValueError("registration boolean is invalid")
            suspected_ids = registration["suspected_duplicate_ids"]
            if (
                type(suspected_ids) is not list
                or any(type(item) is not str or not item for item in suspected_ids)
                or suspected_ids != sorted(set(suspected_ids))
            ):
                raise ValueError("registration suspected IDs are invalid")
            duplicate = registration["duplicate"]
            suspected = bool(suspected_ids)
            duplicate_count += int(duplicate)
            suspected_count += int(suspected)
            provider_counts[provider] += 1
            provider_duplicates[provider] += int(duplicate)
            provider_suspected[provider] += int(suspected)
            query_counts[query_id] += 1
            query_duplicates[query_id] += int(duplicate)
            query_suspected[query_id] += int(suspected)

        if (
            len(registrations) != report.discovered_count
            or duplicate_count != report.duplicate_count
            or suspected_count != report.suspected_duplicate_count
        ):
            raise ValueError("registration totals mismatch")
        for provider in expected_provider_names:
            summary = provider_summaries[provider]
            cls._validate_summary_registration_counts(
                summary,
                discovered=provider_counts[provider],
                duplicates=provider_duplicates[provider],
                suspected=provider_suspected[provider],
            )
        for query_id in expected_query_ids:
            summary = query_summaries[query_id]
            cls._validate_summary_registration_counts(
                summary,
                discovered=query_counts[query_id],
                duplicates=query_duplicates[query_id],
                suspected=query_suspected[query_id],
            )
        if any(
            cls._sanitize_warning(warning) != warning for warning in report.warnings
        ):
            raise ValueError("report warning contains unredacted or unbounded content")

    @staticmethod
    def _validate_count_summary(
        summary: object, expected_fields: frozenset[str]
    ) -> None:
        if type(summary) is not dict or set(summary) != expected_fields:
            raise ValueError("summary schema mismatch")
        if any(type(value) is not int or value < 0 for value in summary.values()):
            raise ValueError("summary count is invalid")

    @staticmethod
    def _validate_summary_registration_counts(
        summary: dict[str, object],
        *,
        discovered: int,
        duplicates: int,
        suspected: int,
    ) -> None:
        if (
            summary["discovered_count"] != discovered
            or summary["duplicate_count"] != duplicates
            or summary["canonical_count"] != discovered - duplicates
            or summary["suspected_duplicate_count"] != suspected
        ):
            raise ValueError("summary registration counts mismatch")

    @staticmethod
    def _append_warning(warnings: list[str], value: str) -> None:
        if len(warnings) >= MAX_REPORT_WARNINGS:
            return
        warnings.append(OpenKnowledgeDiscoveryService._sanitize_warning(value))

    @staticmethod
    def _sanitize_warning(value: str) -> str:
        sanitized = re.sub(
            r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+",
            r"\1[REDACTED]",
            value,
        )
        sanitized = re.sub(
            r"(?i)(x-api-key\s*[:=]\s*)[^\s,;]+",
            r"\1[REDACTED]",
            sanitized,
        )
        sanitized = re.sub(r"\s+", " ", sanitized).strip()[:MAX_WARNING_CHARS]
        return sanitized or "provider warning"

    @staticmethod
    def _secure_dir_fd_enabled() -> bool:
        return _SECURE_DIR_FD_SUPPORTED

    def _relative_output_path(self, path: Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            try:
                candidate = candidate.relative_to(self.knowledge_root)
            except ValueError:
                raise ProviderDiscoveryError(
                    "output path resolves outside knowledge_root"
                ) from None
        parts = candidate.parts
        if (
            len(parts) != 4
            or parts[:3] != ("traces", "discovery", "open")
            or any(part in {"", ".", ".."} for part in parts)
            or Path(parts[-1]).name != parts[-1]
        ):
            raise ProviderDiscoveryError("output path resolves outside knowledge_root")
        return Path(*parts)

    @contextmanager
    def _output_directory_descriptor(self, relative_directory: Path, *, create: bool):
        parts = relative_directory.parts
        if parts != ("traces", "discovery", "open"):
            raise ProviderDiscoveryError("output path resolves outside knowledge_root")
        if create:
            self.knowledge_root.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current_descriptor = os.open(self.knowledge_root, flags)
            descriptors.append(current_descriptor)
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=current_descriptor)
                    except FileExistsError:
                        pass
                current_descriptor = os.open(
                    part,
                    flags,
                    dir_fd=current_descriptor,
                )
                descriptors.append(current_descriptor)
        except FileNotFoundError:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
            raise
        except OSError:
            for descriptor in reversed(descriptors):
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            raise ProviderDiscoveryError(
                "output path is unsafe or resolves outside knowledge_root"
            ) from None
        try:
            yield descriptors[-1]
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    def _read_output_bytes(self, path: Path) -> bytes | None:
        relative_path = self._relative_output_path(path)
        if not self._secure_dir_fd_enabled():
            raise ProviderDiscoveryError(
                "secure descriptor-relative output persistence is unavailable"
            )
        try:
            with self._output_directory_descriptor(
                relative_path.parent,
                create=False,
            ) as parent_descriptor:
                try:
                    descriptor = os.open(
                        relative_path.name,
                        os.O_RDONLY | os.O_NOFOLLOW,
                        dir_fd=parent_descriptor,
                    )
                except FileNotFoundError:
                    return None
                try:
                    return self._read_all(descriptor)
                finally:
                    os.close(descriptor)
        except FileNotFoundError:
            return None
        except OSError:
            raise ProviderDiscoveryError(
                "output path is unsafe or resolves outside knowledge_root"
            ) from None

    def _atomic_write_immutable(self, path: Path, content: bytes) -> None:
        if type(content) is not bytes:
            raise ProviderDiscoveryError("immutable output content must be bytes")
        relative_path = self._relative_output_path(path)
        if not self._secure_dir_fd_enabled():
            raise ProviderDiscoveryError(
                "secure descriptor-relative output persistence is unavailable"
            )
        self._atomic_write_secure(relative_path, content)

    def _atomic_write_secure(self, relative_path: Path, content: bytes) -> None:
        with self._output_directory_descriptor(
            relative_path.parent,
            create=True,
        ) as parent_descriptor:
            existing = self._read_existing_secure(
                parent_descriptor,
                relative_path.name,
            )
            if existing is not None:
                self._require_matching_immutable_content(existing, content)
                return
            temporary_name = f".{relative_path.name}.{uuid4().hex}.tmp"
            temporary_created = False
            try:
                descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=parent_descriptor,
                )
                temporary_created = True
                try:
                    self._write_all(descriptor, content)
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                try:
                    os.link(
                        temporary_name,
                        relative_path.name,
                        src_dir_fd=parent_descriptor,
                        dst_dir_fd=parent_descriptor,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    existing = self._read_existing_secure(
                        parent_descriptor,
                        relative_path.name,
                    )
                    if existing is None:
                        raise ProviderDiscoveryError(
                            "immutable output destination changed during publication"
                        ) from None
                    self._require_matching_immutable_content(existing, content)
                except OSError:
                    raise ProviderDiscoveryError(
                        "unable to publish immutable output without clobbering"
                    ) from None
            finally:
                if temporary_created:
                    try:
                        os.unlink(temporary_name, dir_fd=parent_descriptor)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        raise ProviderDiscoveryError(
                            "unable to clean immutable output temporary file"
                        ) from None
                    os.fsync(parent_descriptor)

    @classmethod
    def _read_existing_secure(
        cls,
        parent_descriptor: int,
        name: str,
    ) -> bytes | None:
        try:
            return cls._read_file_at(parent_descriptor, name)
        except OSError:
            raise ProviderDiscoveryError(
                "immutable output destination is unsafe"
            ) from None

    @staticmethod
    def _require_matching_immutable_content(existing: bytes, content: bytes) -> None:
        if existing != content:
            raise ProviderDiscoveryError(
                "immutable output already exists with conflicting content"
            )

    @classmethod
    def _read_file_at(cls, parent_descriptor: int, name: str) -> bytes | None:
        try:
            descriptor = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=parent_descriptor,
            )
        except FileNotFoundError:
            return None
        try:
            return cls._read_all(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _read_all(descriptor: int) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    @staticmethod
    def _write_all(descriptor: int, content: bytes) -> None:
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise ProviderDiscoveryError("failed to persist immutable output")
            offset += written

    @staticmethod
    def _pretty_json_bytes(payload: object) -> bytes:
        return (
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().replace(microsecond=0).isoformat()


def _reject_json_constant(value: str) -> object:
    raise ValueError(value)


__all__ = [
    "CROSSREF_API",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_USER_AGENT",
    "GITHUB_API",
    "OPENALEX_API",
    "PROVIDER_CLASSES",
    "QUERY_SET_VERSION",
    "ZENODO_API",
    "CrossrefDiscoveryProvider",
    "DiscoveryProvider",
    "DiscoveryQuery",
    "GitHubDiscoveryProvider",
    "ManifestDiscoveryProvider",
    "MetadataTransport",
    "MimoSearchDiscoveryProvider",
    "OpenAlexDiscoveryProvider",
    "OpenKnowledgeDiscoveryService",
    "ProviderDiscoveryError",
    "ProviderDiscoveryTransientError",
    "ProviderPage",
    "SearchJsonGenerator",
    "UrllibMetadataTransport",
    "ZenodoDiscoveryProvider",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "create_provider",
]
