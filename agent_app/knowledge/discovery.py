from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import urljoin, urlparse
from uuid import uuid4

from agent_app.domain.serialization import to_json_dict
from agent_app.knowledge.contracts import (
    AccessScope,
    Corpus,
    DiscoveredSource,
    DiscoveryReport,
    ExtractionStatus,
    RightsStatus,
    SourceMetadata,
)
from agent_app.knowledge.registry import RegistrationResult, SourceRegistry, SourceRegistryError


DEFAULT_CUMCM_CATALOG_URL = "https://dxs.moe.gov.cn/zx/json/hd/sxjm/sxjmlw/"
_ALLOWED_DISCOVERY_HOSTS = {"dxs.moe.gov.cn"}
_ALLOWED_PAGINATION_PREFIXES = (
    "/zx/json/hd/sxjm/sxjmlw/",
    "/front/ui/catalog/57587/Json/",
)
_PAGINATION_FILENAME = re.compile(r"index_[1-9]\d*\.json")
_CUMCM_CATALOG_PATH = re.compile(
    r"/(?:hd/sxjm/sxjmlw/)?(?P<year>20\d{2})qgdxssxjmjslwzs(?:/|$)",
    re.IGNORECASE,
)
_TITLE_YEAR = re.compile(r"(?P<year>20\d{2})")
_PARENTHESIZED_PAPER_CODE = re.compile(r"[（(](?P<paper>[A-F]\d+)[）)]", re.IGNORECASE)
_EMBEDDED_PAPER_CODE = re.compile(
    r"^\d[A-F]\d+[-_](?P<paper>[A-F]\d{2,})",
    re.IGNORECASE,
)
_LEADING_PAPER_CODE = re.compile(r"^(?P<paper>[A-F]\d{2,})(?:\s|[-_—])", re.IGNORECASE)
_SAFE_ID_PART = re.compile(r"[^a-z0-9]+")
_INCLUDED_WARNING_PREFIXES = ("missing_problem_code:",)


class KnowledgeDiscoveryError(RuntimeError):
    pass


@dataclass(frozen=True)
class DiscoveryPersistenceResult:
    report_path: Path
    coverage_path: Path
    registration_results: list[RegistrationResult]


class JsonTransport(Protocol):
    def get_json(self, url: str) -> object:
        raise NotImplementedError


class UrllibJsonTransport:
    def __init__(self, *, timeout: int = 30, max_bytes: int = 5_000_000) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes

    def get_json(self, url: str) -> object:
        self._validate_url(url)
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "AgentApp-KnowledgeDiscovery/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                final_url = response.geturl()
                self._validate_url(final_url)
                raw = response.read(self.max_bytes + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise KnowledgeDiscoveryError(f"unable to retrieve discovery catalog: {exc}") from exc
        if len(raw) > self.max_bytes:
            raise KnowledgeDiscoveryError("discovery catalog exceeds maximum response size")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KnowledgeDiscoveryError(f"discovery catalog is not valid UTF-8 JSON: {exc}") from exc

    @staticmethod
    def _validate_url(url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_DISCOVERY_HOSTS:
            raise KnowledgeDiscoveryError(f"discovery URL is not allowed: {url}")


class CumcmKnowledgeDiscoveryService:
    def __init__(
        self,
        *,
        transport: JsonTransport | None = None,
        catalog_url: str = DEFAULT_CUMCM_CATALOG_URL,
    ) -> None:
        self.transport = transport or UrllibJsonTransport()
        self.catalog_url = catalog_url
        self._validate_catalog_url(catalog_url, field_name="catalog_url")

    def discover(
        self,
        *,
        max_pages: int = 5,
        max_records: int = 50,
        discovered_at: datetime | None = None,
    ) -> DiscoveryReport:
        if max_pages < 1 or max_pages > 100:
            raise ValueError("max_pages must be between 1 and 100")
        if max_records < 1 or max_records > 1000:
            raise ValueError("max_records must be between 1 and 1000")
        timestamp = (discovered_at or datetime.now().astimezone()).replace(microsecond=0)
        timestamp_text = timestamp.isoformat()
        current_url = self.catalog_url
        seen_urls: set[str] = set()
        records: list[DiscoveredSource] = []
        warnings: list[str] = []
        pages_fetched = 0
        total_reported = 0

        while current_url and pages_fetched < max_pages and len(records) < max_records:
            if current_url in seen_urls:
                raise KnowledgeDiscoveryError(f"discovery pagination loop detected: {current_url}")
            seen_urls.add(current_url)
            payload = self.transport.get_json(current_url)
            page = self._parse_page(payload, current_url)
            pages_fetched += 1
            if pages_fetched == 1:
                total_reported = self._safe_int(page.get("total"), default=0)
            data = page.get("data")
            if not isinstance(data, list):
                raise KnowledgeDiscoveryError("discovery page data must be a list")
            for raw_item in data:
                if len(records) >= max_records:
                    break
                parsed, warning = self._parse_item(raw_item, timestamp_text)
                if warning:
                    warnings.append(warning)
                if parsed is not None:
                    records.append(parsed)

            if len(records) >= max_records:
                break
            next_page = page.get("nextPageUrl")
            if not isinstance(next_page, str) or not next_page.strip() or next_page == "#":
                break
            current_url = self._resolve_next_page(current_url, next_page)

        return DiscoveryReport(
            provider="china_university_student_online",
            catalog_url=self.catalog_url,
            discovered_at=timestamp_text,
            pages_fetched=pages_fetched,
            total_reported=total_reported,
            records=records,
            warnings=warnings,
        )

    def register_report(
        self,
        report: DiscoveryReport,
        registry: SourceRegistry,
    ) -> list[RegistrationResult]:
        results: list[RegistrationResult] = []
        for record in report.records:
            source = SourceMetadata(
                source_id=record.source_id,
                corpus=Corpus.CUMCM,
                contest=record.contest,
                year=record.year,
                problem_code=record.problem_code,
                title=record.title,
                language="zh-CN",
                source_type="official_partner_catalog",
                sha256=record.raw_metadata_sha256,
                mime_type="application/json",
                rights_status=record.recommended_rights_status,
                access_scope=AccessScope.GLOBAL_READ_ONLY,
                award_level="displayed_paper",
                canonical_url=record.canonical_url,
                discovered_from=record.catalog_url,
                retrieved_at=record.retrieved_at,
                redistribution_allowed=False,
                trust_tier=record.trust_tier,
                extraction_status=ExtractionStatus.PENDING,
                notes=[
                    *record.policy_reasons,
                    f"asset_count={record.asset_count}",
                    *([record.copyright_notice] if record.copyright_notice else []),
                ],
            )
            try:
                existing = registry.get(source.source_id)
            except SourceRegistryError:
                existing = None
            if existing is None:
                results.append(registry.register(source))
            elif existing.sha256 == source.sha256:
                results.append(registry.register(existing))
            else:
                results.append(
                    registry.refresh_metadata(
                        source,
                        "official partner catalog metadata changed",
                    )
                )
        return results

    def persist_report(
        self,
        report: DiscoveryReport,
        knowledge_root: Path | str,
    ) -> DiscoveryPersistenceResult:
        root = Path(knowledge_root).resolve()
        report_payload = to_json_dict(report)
        report_bytes = self._json_bytes(report_payload)
        report_digest = hashlib.sha256(report_bytes).hexdigest()
        report_path = (
            root
            / "traces"
            / "discovery"
            / self._report_filename(report, report_digest)
        )
        coverage_path = root / "registry" / "cumcm_coverage.json"

        self._atomic_write_bytes(report_path, report_bytes)
        registration_results = self.register_report(report, SourceRegistry(root))
        coverage = self.build_coverage_report(report, report_digest=report_digest)
        self._atomic_write_bytes(coverage_path, self._json_bytes(coverage))
        return DiscoveryPersistenceResult(
            report_path=report_path,
            coverage_path=coverage_path,
            registration_results=registration_results,
        )

    @staticmethod
    def build_coverage_report(
        report: DiscoveryReport,
        *,
        report_digest: str = "",
    ) -> dict[str, object]:
        unique_records: dict[str, DiscoveredSource] = {}
        for record in report.records:
            existing = unique_records.get(record.source_id)
            if existing is not None and to_json_dict(existing) != to_json_dict(record):
                raise KnowledgeDiscoveryError(
                    f"discovery report contains conflicting source_id: {record.source_id}"
                )
            unique_records[record.source_id] = record

        by_problem = Counter(record.problem_code for record in unique_records.values())
        by_rights = Counter(
            record.recommended_rights_status.value for record in unique_records.values()
        )
        year_records: dict[int, list[DiscoveredSource]] = {}
        for record in unique_records.values():
            year_records.setdefault(record.year, []).append(record)
        by_year: dict[str, dict[str, object]] = {}
        for year in sorted(year_records):
            records = year_records[year]
            by_year[str(year)] = {
                "record_count": len(records),
                "by_problem_code": CumcmKnowledgeDiscoveryService._sorted_counts(
                    Counter(record.problem_code for record in records)
                ),
                "by_rights_status": CumcmKnowledgeDiscoveryService._sorted_counts(
                    Counter(record.recommended_rights_status.value for record in records)
                ),
            }

        record_count = len(unique_records)
        included_warning_count = sum(
            warning.startswith(_INCLUDED_WARNING_PREFIXES)
            for warning in report.warnings
        )
        excluded_item_count = len(report.warnings) - included_warning_count
        accounted_item_count = record_count + excluded_item_count
        return {
            "schema_version": report.schema_version,
            "provider": report.provider,
            "catalog_url": report.catalog_url,
            "generated_at": report.discovered_at,
            "report_sha256": report_digest,
            "pages_fetched": report.pages_fetched,
            "total_reported": report.total_reported,
            "record_count": record_count,
            "duplicate_record_count": len(report.records) - record_count,
            "warning_count": len(report.warnings),
            "included_warning_count": included_warning_count,
            "excluded_item_count": excluded_item_count,
            "accounted_item_count": accounted_item_count,
            "catalog_complete": (
                report.total_reported > 0
                and accounted_item_count == report.total_reported
            ),
            "asset_reference_count": sum(
                record.asset_count for record in unique_records.values()
            ),
            "downloaded_asset_count": 0,
            "by_year": by_year,
            "by_problem_code": CumcmKnowledgeDiscoveryService._sorted_counts(by_problem),
            "by_rights_status": CumcmKnowledgeDiscoveryService._sorted_counts(by_rights),
        }

    @staticmethod
    def _parse_page(payload: object, url: str) -> dict[str, object]:
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            raise KnowledgeDiscoveryError(f"unexpected discovery page shape: {url}")
        return payload[0]

    def _parse_item(
        self,
        raw_item: object,
        retrieved_at: str,
    ) -> tuple[DiscoveredSource | None, str]:
        if not isinstance(raw_item, dict):
            return None, "malformed_item:not_an_object"
        item_id = str(raw_item.get("id") or "").strip()
        content_type = str(raw_item.get("contentType") or "").strip()
        title = str(raw_item.get("title") or "").strip()
        if content_type.lower() == "special" or "论文展示公告" in title:
            return None, f"non_paper:{item_id or 'unknown'}"
        year = self._cumcm_year(raw_item, title)
        if year is None:
            return None, f"unrecognized_title:{item_id or 'unknown'}:{title}"
        canonical_url = str(raw_item.get("artUrl") or "").strip()
        try:
            self._validate_catalog_url(canonical_url, field_name="canonical_url")
        except KnowledgeDiscoveryError:
            return None, f"invalid_canonical_url:{item_id or 'unknown'}"

        paper_code = self._paper_code(title)
        parse_warning = ""
        if paper_code:
            problem_code = paper_code[0]
        else:
            problem_code = "UNKNOWN"
            paper_code = f"ITEM-{item_id or 'UNKNOWN'}"
            parse_warning = f"missing_problem_code:{item_id or 'unknown'}"
        safe_item_id = self._safe_id_part(item_id or paper_code.lower())
        source_id = (
            f"src_cumcm_{year}_{problem_code.lower()}_"
            f"{paper_code.lower()}_{safe_item_id}"
        )
        asset_urls = self._asset_urls(raw_item.get("extendjson"))
        copyright_notice = str(raw_item.get("_abstract") or "").strip()
        published_at = str(raw_item.get("publishDate") or "").strip()
        source_author = str(raw_item.get("author") or "").strip()
        source_name = str(raw_item.get("source") or "").strip()
        policy_reasons = ["no_explicit_full_text_permission"]
        if problem_code == "UNKNOWN":
            policy_reasons.append("problem_code_unavailable_in_official_metadata")
        if "请勿转载" in copyright_notice or (
            "未经" in copyright_notice and "许可" in copyright_notice
        ):
            policy_reasons.insert(0, "explicit_no_repost_notice")
        canonical_record = json.dumps(
            {
                "item_id": item_id,
                "title": title,
                "canonical_url": canonical_url,
                "catalog_link": str(raw_item.get("catalogLink") or "").strip(),
                "catalog_name": str(raw_item.get("catalogName") or "").strip(),
                "published_at": published_at,
                "source_author": source_author,
                "source_name": source_name,
                "content_type": content_type or "unknown",
                "asset_urls": asset_urls,
                "copyright_notice": copyright_notice,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return (
            DiscoveredSource(
                source_id=source_id,
                contest="CUMCM",
                year=year,
                problem_code=problem_code,
                paper_code=paper_code,
                title=title,
                canonical_url=canonical_url,
                catalog_url=self.catalog_url,
                published_at=published_at,
                retrieved_at=retrieved_at,
                source_author=source_author,
                source_name=source_name,
                content_type=content_type or "unknown",
                asset_urls=asset_urls,
                copyright_notice=copyright_notice,
                policy_reasons=policy_reasons,
                recommended_rights_status=RightsStatus.APPROVED_METADATA_ONLY,
                trust_tier="official_partner",
                raw_metadata_sha256=hashlib.sha256(canonical_record).hexdigest(),
            ),
            parse_warning,
        )

    def _resolve_next_page(self, current_url: str, next_page: str) -> str:
        resolved = urljoin(current_url, next_page.strip())
        try:
            self._validate_catalog_url(resolved, field_name="nextPageUrl")
        except KnowledgeDiscoveryError as exc:
            raise KnowledgeDiscoveryError(f"invalid nextPageUrl: {next_page}") from exc
        parsed = urlparse(resolved)
        valid_path = any(
            parsed.path.startswith(prefix)
            and _PAGINATION_FILENAME.fullmatch(parsed.path.removeprefix(prefix))
            for prefix in _ALLOWED_PAGINATION_PREFIXES
        )
        if parsed.query or parsed.fragment or not valid_path:
            raise KnowledgeDiscoveryError(f"invalid nextPageUrl path: {next_page}")
        return resolved

    @staticmethod
    def _validate_catalog_url(url: str, *, field_name: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_DISCOVERY_HOSTS:
            raise KnowledgeDiscoveryError(f"{field_name} is outside the allowed official partner domain")

    @staticmethod
    def _asset_urls(value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        result: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            url = str(item.get("imagePath") or "").strip()
            if url.startswith("https://"):
                result.append(urlparse(url)._replace(query="", fragment="").geturl())
        return result

    @staticmethod
    def _safe_id_part(value: str) -> str:
        return _SAFE_ID_PART.sub("_", value.lower()).strip("_") or "unknown"

    @staticmethod
    def _safe_int(value: object, *, default: int) -> int:
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return default

    @classmethod
    def _cumcm_year(cls, raw_item: dict[str, object], title: str) -> int | None:
        catalog_link = str(raw_item.get("catalogLink") or "").strip()
        if catalog_link:
            try:
                cls._validate_catalog_url(catalog_link, field_name="catalogLink")
            except KnowledgeDiscoveryError:
                return None
            match = _CUMCM_CATALOG_PATH.search(urlparse(catalog_link).path)
            return int(match.group("year")) if match else None
        if "深圳杯" in title or "全国大学生数学建模竞赛" not in title:
            return None
        match = _TITLE_YEAR.search(title)
        return int(match.group("year")) if match else None

    @staticmethod
    def _paper_code(title: str) -> str:
        for pattern in (
            _PARENTHESIZED_PAPER_CODE,
            _EMBEDDED_PAPER_CODE,
            _LEADING_PAPER_CODE,
        ):
            match = pattern.search(title)
            if match:
                return match.group("paper").upper()
        return ""

    @staticmethod
    def _sorted_counts(counts: Counter[str]) -> dict[str, int]:
        return {key: counts[key] for key in sorted(counts)}

    @staticmethod
    def _report_filename(report: DiscoveryReport, digest: str) -> str:
        try:
            discovered_at = datetime.fromisoformat(report.discovered_at)
            timestamp = discovered_at.strftime("%Y%m%dT%H%M%S%z")
        except ValueError:
            timestamp = "unknown_time"
        return f"cumcm_{timestamp}_{digest[:12]}.json"

    @staticmethod
    def _json_bytes(payload: object) -> bytes:
        return (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    @staticmethod
    def _atomic_write_bytes(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temp_path.write_bytes(content)
            temp_path.replace(path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
