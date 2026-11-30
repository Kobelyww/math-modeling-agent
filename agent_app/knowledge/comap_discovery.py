from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from urllib.parse import urljoin, urlparse
from uuid import uuid4

from agent_app.domain.serialization import to_json_dict
from agent_app.knowledge.contracts import (
    AccessScope,
    ComapAwardRecord,
    ComapDiscoveryReport,
    Corpus,
    ExtractionStatus,
    RightsStatus,
    SourceMetadata,
)
from agent_app.knowledge.discovery import KnowledgeDiscoveryError
from agent_app.knowledge.registry import RegistrationResult, SourceRegistry, SourceRegistryError


COMAP_RESULTS_CATALOG_URL = (
    "https://www.contest.comap.com/undergraduate/contests/mcm/previous-contests.php"
)
COMAP_MEMBER_PAPERS_URL = "https://www.comap.org/?view=article&id=67"
COMAP_PERMISSION_URL = "https://www.comap.com/permissions-use"
_RESULTS_URL_TEMPLATE = (
    "https://www.contest.comap.com/undergraduate/contests/mcm/"
    "contests/{year}/results/index.html"
)
_ALLOWED_HOST = "www.contest.comap.com"
_RESULTS_PATH = re.compile(
    r"^/undergraduate/contests/mcm/contests/(?P<year>20\d{2})/results/"
    r"(?:index\.html)?$"
)
_RESULT_PDF_PATH = re.compile(
    r"^/undergraduate/contests/mcm/contests/(?P<year>20\d{2})/results/"
    r"(?P<file_year>20\d{2})(?:_MCM_Problem_[A-C]|_ICM_Problem_[D-F])_Results\.pdf$"
)
_TEAM_LINE = re.compile(r"^(?P<team>\d{5,10})\s+(?P<institution>.+)$")
_SPECIAL_AWARD_NAMES = (
    "AMS Award",
    "ASA Award",
    "Ben Fusaro Award",
    "COMAP Scholarship Award",
    "Frank Giordano Award",
    "INFORMS Award",
    "Leonhard Euler Award",
    "MAA Award",
    "Rachel Carson Award",
    "SIAM Award",
    "Veena Mendiratta Award",
    "Vilfredo Pareto Award",
)
_WHITESPACE = re.compile(r"\s+")


class ComapHtmlTransport(Protocol):
    def get_text(self, url: str) -> str:
        raise NotImplementedError


class UrllibComapHtmlTransport:
    def __init__(self, *, timeout: int = 30, max_bytes: int = 2_000_000) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes

    def get_text(self, url: str) -> str:
        self.validate_url(url)
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "text/html,application/xhtml+xml",
                "User-Agent": "AgentApp-COMAP-MetadataDiscovery/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                self.validate_url(response.geturl())
                raw = response.read(self.max_bytes + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise KnowledgeDiscoveryError(
                f"unable to retrieve COMAP results page: {exc}"
            ) from exc
        if len(raw) > self.max_bytes:
            raise KnowledgeDiscoveryError("COMAP results page exceeds maximum response size")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("windows-1252")

    @staticmethod
    def validate_url(url: str) -> None:
        parsed = urlparse(url)
        try:
            port = parsed.port
        except ValueError as exc:
            raise KnowledgeDiscoveryError(f"COMAP results URL is not allowed: {url}") from exc
        if (
            parsed.scheme != "https"
            or parsed.hostname != _ALLOWED_HOST
            or port not in {None, 443}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or not _RESULTS_PATH.fullmatch(parsed.path)
        ):
            raise KnowledgeDiscoveryError(f"COMAP results URL is not allowed: {url}")


@dataclass(frozen=True)
class ComapDiscoveryPersistenceResult:
    report_path: Path
    coverage_path: Path
    registration_results: list[RegistrationResult]


@dataclass(frozen=True)
class _ParsedTeam:
    problem_code: str
    team_id: str
    institution: str
    paragraph: str


class _ComapResultsCollector(HTMLParser):
    def __init__(self, *, results_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.results_url = results_url
        self.current_problem = ""
        self.problem_pdf_urls: dict[str, str] = {}
        self.teams: list[_ParsedTeam] = []
        self.warnings: list[str] = []
        self._in_paragraph = False
        self._paragraph_parts: list[str] = []
        self._strong_parts: list[str] = []
        self._strong_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.lower(): value or "" for key, value in attrs}
        if tag.lower() == "p":
            self._finish_paragraph()
            self._in_paragraph = True
        if tag.lower() == "a":
            anchor = (attributes.get("name") or attributes.get("id") or "").upper()
            if anchor in {"A", "B", "C", "D", "E", "F"}:
                self.current_problem = anchor
            href = attributes.get("href", "").strip()
            if self.current_problem and href.lower().endswith("_results.pdf"):
                candidate = urljoin(self.results_url, href)
                if self._valid_pdf_url(candidate, self.current_problem):
                    self.problem_pdf_urls[self.current_problem] = candidate
                else:
                    self.warnings.append(
                        f"invalid_results_pdf_url:{self.current_problem}:{candidate}"
                    )
        if tag.lower() == "strong" and self._in_paragraph:
            self._strong_depth += 1
        if tag.lower() == "br" and self._in_paragraph:
            self._paragraph_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "strong" and self._strong_depth:
            self._strong_depth -= 1
        if tag.lower() == "p":
            self._finish_paragraph()

    def handle_data(self, data: str) -> None:
        if not self._in_paragraph:
            return
        self._paragraph_parts.append(data)
        if self._strong_depth:
            self._strong_parts.append(data)

    def finish(self) -> None:
        self._finish_paragraph()

    def _finish_paragraph(self) -> None:
        if not self._in_paragraph:
            return
        paragraph = _normalize_text(" ".join(self._paragraph_parts))
        strong = _normalize_text(" ".join(self._strong_parts))
        if self.current_problem and strong:
            match = _TEAM_LINE.fullmatch(strong)
            if match:
                self.teams.append(
                    _ParsedTeam(
                        problem_code=self.current_problem,
                        team_id=match.group("team"),
                        institution=match.group("institution"),
                        paragraph=paragraph,
                    )
                )
        self._in_paragraph = False
        self._paragraph_parts = []
        self._strong_parts = []
        self._strong_depth = 0

    @staticmethod
    def _valid_pdf_url(url: str, problem_code: str) -> bool:
        parsed = urlparse(url)
        try:
            port = parsed.port
        except ValueError:
            return False
        if (
            parsed.scheme != "https"
            or parsed.hostname != _ALLOWED_HOST
            or port not in {None, 443}
            or parsed.query
            or parsed.fragment
        ):
            return False
        match = _RESULT_PDF_PATH.fullmatch(parsed.path)
        if not match or match.group("year") != match.group("file_year"):
            return False
        expected = "MCM" if problem_code in {"A", "B", "C"} else "ICM"
        return f"_{expected}_Problem_{problem_code}_Results.pdf" in parsed.path


class ComapResultsParser:
    def parse(
        self,
        html: str,
        *,
        year: int,
        results_url: str,
        retrieved_at: str,
    ) -> tuple[list[ComapAwardRecord], list[str]]:
        UrllibComapHtmlTransport.validate_url(results_url)
        url_match = _RESULTS_PATH.fullmatch(urlparse(results_url).path)
        if url_match is None or int(url_match.group("year")) != year:
            raise KnowledgeDiscoveryError("COMAP results URL year does not match requested year")
        collector = _ComapResultsCollector(results_url=results_url)
        try:
            collector.feed(html)
            collector.close()
            collector.finish()
        except (ValueError, TypeError) as exc:
            raise KnowledgeDiscoveryError(f"unable to parse COMAP results HTML: {exc}") from exc
        if not collector.teams:
            raise KnowledgeDiscoveryError("COMAP results page contains no award records")

        records: list[ComapAwardRecord] = []
        warnings = list(collector.warnings)
        seen: set[tuple[str, str]] = set()
        for team in collector.teams:
            key = (team.problem_code, team.team_id)
            if key in seen:
                raise KnowledgeDiscoveryError(
                    f"duplicate COMAP award record: {team.problem_code}:{team.team_id}"
                )
            seen.add(key)
            pdf_url = collector.problem_pdf_urls.get(team.problem_code, "")
            if not pdf_url:
                warnings.append(
                    f"missing_results_pdf:{year}:{team.problem_code}:{team.team_id}"
                )
                continue
            records.append(
                self._record(
                    team,
                    year=year,
                    results_url=results_url,
                    results_pdf_url=pdf_url,
                    retrieved_at=retrieved_at,
                )
            )
        if not records:
            raise KnowledgeDiscoveryError("COMAP results page contains no usable award records")
        return records, warnings

    @staticmethod
    def _record(
        team: _ParsedTeam,
        *,
        year: int,
        results_url: str,
        results_pdf_url: str,
        retrieved_at: str,
    ) -> ComapAwardRecord:
        contest = "MCM" if team.problem_code in {"A", "B", "C"} else "ICM"
        remainder = team.paragraph
        prefix = f"{team.team_id} {team.institution}"
        if prefix in remainder:
            remainder = remainder.split(prefix, 1)[1]
        location = remainder
        for separator in (" — ", " - "):
            if separator in location:
                location = location.split(separator, 1)[0]
                break
        location = location.strip(" ,-")
        designation = "finalist" if "finalist" in team.paragraph.lower() else "outstanding"
        awards = sorted(
            award for award in _SPECIAL_AWARD_NAMES if award.lower() in team.paragraph.lower()
        )
        policy_reasons = [
            "comap_member_papers_require_membership",
            "no_shared_full_text_permission",
            "official_results_metadata_only",
        ]
        metadata = {
            "year": year,
            "contest": contest,
            "problem_code": team.problem_code,
            "team_id": team.team_id,
            "institution": team.institution,
            "location": location,
            "designation": designation,
            "special_awards": awards,
            "results_url": results_url,
            "results_pdf_url": results_pdf_url,
            "member_papers_url": COMAP_MEMBER_PAPERS_URL,
            "policy_reasons": policy_reasons,
        }
        digest = hashlib.sha256(
            json.dumps(
                metadata,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return ComapAwardRecord(
            source_id=f"src_mcm_icm_{year}_{team.problem_code.lower()}_{team.team_id}",
            year=year,
            contest=contest,
            problem_code=team.problem_code,
            team_id=team.team_id,
            institution=team.institution,
            location=location,
            designation=designation,
            special_awards=awards,
            results_url=results_url,
            results_pdf_url=results_pdf_url,
            member_papers_url=COMAP_MEMBER_PAPERS_URL,
            retrieved_at=retrieved_at,
            policy_reasons=policy_reasons,
            recommended_rights_status=RightsStatus.APPROVED_METADATA_ONLY,
            trust_tier="official",
            metadata_sha256=digest,
        )


class ComapKnowledgeDiscoveryService:
    def __init__(
        self,
        *,
        transport: ComapHtmlTransport | None = None,
        parser: ComapResultsParser | None = None,
    ) -> None:
        self.transport = transport or UrllibComapHtmlTransport()
        self.parser = parser or ComapResultsParser()

    @staticmethod
    def results_url(year: int) -> str:
        return _RESULTS_URL_TEMPLATE.format(year=year)

    def discover(
        self,
        *,
        start_year: int,
        end_year: int,
        discovered_at: datetime | None = None,
    ) -> ComapDiscoveryReport:
        current_year = datetime.now().year
        if start_year < 1999 or end_year > current_year or start_year > end_year:
            raise ValueError("COMAP discovery year range is invalid")
        if end_year - start_year + 1 > 10:
            raise ValueError("COMAP discovery year range cannot exceed 10 years")
        timestamp = (discovered_at or datetime.now().astimezone()).replace(microsecond=0)
        timestamp_text = timestamp.isoformat()
        records: list[ComapAwardRecord] = []
        warnings: list[str] = []
        pages_fetched = 0
        for year in range(start_year, end_year + 1):
            url = self.results_url(year)
            html = self.transport.get_text(url)
            parsed, page_warnings = self.parser.parse(
                html,
                year=year,
                results_url=url,
                retrieved_at=timestamp_text,
            )
            records.extend(parsed)
            warnings.extend(page_warnings)
            pages_fetched += 1
        return ComapDiscoveryReport(
            provider="comap_official_results",
            catalog_url=COMAP_RESULTS_CATALOG_URL,
            discovered_at=timestamp_text,
            start_year=start_year,
            end_year=end_year,
            pages_fetched=pages_fetched,
            records=records,
            warnings=warnings,
        )

    def register_report(
        self,
        report: ComapDiscoveryReport,
        registry: SourceRegistry,
    ) -> list[RegistrationResult]:
        results: list[RegistrationResult] = []
        for record in report.records:
            source = SourceMetadata(
                source_id=record.source_id,
                corpus=Corpus.MCM_ICM,
                contest=record.contest,
                year=record.year,
                problem_code=record.problem_code,
                title=(
                    f"{record.year} {record.contest} Problem {record.problem_code} "
                    f"{record.designation.title()} Team {record.team_id}"
                ),
                language="en",
                source_type="official_results_metadata",
                sha256=record.metadata_sha256,
                mime_type="text/html",
                rights_status=RightsStatus.APPROVED_METADATA_ONLY,
                access_scope=AccessScope.GLOBAL_READ_ONLY,
                award_level=record.designation,
                canonical_url=record.results_url,
                discovered_from=report.catalog_url,
                retrieved_at=record.retrieved_at,
                redistribution_allowed=False,
                trust_tier=record.trust_tier,
                extraction_status=ExtractionStatus.PENDING,
                notes=[
                    *record.policy_reasons,
                    f"team_id={record.team_id}",
                    f"institution={record.institution}",
                    f"location={record.location}",
                    f"special_awards={','.join(record.special_awards)}",
                    f"results_pdf_url={record.results_pdf_url}",
                    f"member_papers_url={record.member_papers_url}",
                    f"permission_url={COMAP_PERMISSION_URL}",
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
                        "official COMAP results metadata changed",
                    )
                )
        return results

    def persist_report(
        self,
        report: ComapDiscoveryReport,
        knowledge_root: Path | str,
    ) -> ComapDiscoveryPersistenceResult:
        root = Path(knowledge_root).resolve()
        report_bytes = self._json_bytes(to_json_dict(report))
        digest = hashlib.sha256(report_bytes).hexdigest()
        timestamp = datetime.fromisoformat(report.discovered_at).strftime("%Y%m%dT%H%M%S%z")
        report_path = (
            root
            / "traces"
            / "discovery"
            / f"comap_{report.start_year}_{report.end_year}_{timestamp}_{digest[:12]}.json"
        )
        coverage_path = root / "registry" / "comap_coverage.json"
        self._atomic_write(report_path, report_bytes)
        registrations = self.register_report(report, SourceRegistry(root))
        coverage = self.build_coverage_report(report, report_digest=digest)
        self._atomic_write(coverage_path, self._json_bytes(coverage))
        return ComapDiscoveryPersistenceResult(
            report_path=report_path,
            coverage_path=coverage_path,
            registration_results=registrations,
        )

    @staticmethod
    def build_coverage_report(
        report: ComapDiscoveryReport,
        *,
        report_digest: str = "",
    ) -> dict[str, object]:
        unique: dict[str, ComapAwardRecord] = {}
        for record in report.records:
            existing = unique.get(record.source_id)
            if existing is not None and to_json_dict(existing) != to_json_dict(record):
                raise KnowledgeDiscoveryError(
                    f"conflicting COMAP source_id in report: {record.source_id}"
                )
            unique[record.source_id] = record
        records = list(unique.values())
        by_year = Counter(str(record.year) for record in records)
        by_contest = Counter(record.contest for record in records)
        by_problem = Counter(record.problem_code for record in records)
        by_designation = Counter(record.designation for record in records)
        by_rights = Counter(record.recommended_rights_status.value for record in records)
        by_special_award = Counter(
            award for record in records for award in record.special_awards
        )
        pdf_urls = {record.results_pdf_url for record in records}
        return {
            "schema_version": report.schema_version,
            "provider": report.provider,
            "catalog_url": report.catalog_url,
            "generated_at": report.discovered_at,
            "start_year": report.start_year,
            "end_year": report.end_year,
            "pages_fetched": report.pages_fetched,
            "report_sha256": report_digest,
            "record_count": len(records),
            "duplicate_record_count": len(report.records) - len(records),
            "warning_count": len(report.warnings),
            "by_year": _sorted_counts(by_year),
            "by_contest": _sorted_counts(by_contest),
            "by_problem_code": _sorted_counts(by_problem),
            "by_designation": _sorted_counts(by_designation),
            "by_special_award": _sorted_counts(by_special_award),
            "by_rights_status": _sorted_counts(by_rights),
            "results_pdf_reference_count": len(pdf_urls),
            "member_paper_reference_count": len(records),
            "downloaded_document_count": 0,
        }

    @staticmethod
    def _json_bytes(payload: object) -> bytes:
        return (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temp_path.write_bytes(content)
            temp_path.replace(path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


def _normalize_text(value: str) -> str:
    return _WHITESPACE.sub(" ", value).strip()


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}
