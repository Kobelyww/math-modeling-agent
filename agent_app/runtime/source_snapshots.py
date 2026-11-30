from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from agent_app.runtime.contracts import NewRunEvent, RuntimeStatus
from agent_app.runtime.database import canonical_json
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidenceContractError,
    SourceSnapshot,
)
from agent_app.runtime.review_contracts import CriterionStatus, Materiality
from agent_app.runtime.review_ledger import ReviewLedger, ReviewLedgerConflict


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_BIBLIOGRAPHY_FIELDS = frozenset({"title", "authors", "year", "canonical_uri"})


class SourceSnapshotError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class SourceSnapshotStore:
    def __init__(
        self,
        run_dir: Path | str,
        review_ledger: ReviewLedger,
        *,
        max_content_bytes: int = 2_000_000,
        max_excerpt_chars: int = 20_000,
    ) -> None:
        raw_run_dir = Path(run_dir)
        if raw_run_dir.is_symlink():
            raise SourceSnapshotError(
                "source_storage_symlink",
                "run directory must not be a symlink",
            )
        self.run_dir = raw_run_dir.resolve()
        if not self.run_dir.is_dir():
            raise ValueError("run_dir must be an existing directory")
        if not isinstance(review_ledger, ReviewLedger):
            raise TypeError("review_ledger must be a ReviewLedger")
        runtime_dir = self.run_dir / ".runtime"
        try:
            review_ledger.database.path.relative_to(runtime_dir)
        except ValueError as exc:
            raise ValueError(
                "review ledger database must be inside the run's private runtime directory"
            ) from exc
        if (
            isinstance(max_content_bytes, bool)
            or not isinstance(max_content_bytes, int)
            or max_content_bytes < 1
        ):
            raise ValueError("max_content_bytes must be a positive integer")
        if (
            isinstance(max_excerpt_chars, bool)
            or not isinstance(max_excerpt_chars, int)
            or max_excerpt_chars < 1
        ):
            raise ValueError("max_excerpt_chars must be a positive integer")
        self.review_ledger = review_ledger
        self.runtime_dir = runtime_dir
        self.sources_dir = runtime_dir / "sources"
        self.max_content_bytes = max_content_bytes
        self.max_excerpt_chars = max_excerpt_chars

    def capture(
        self,
        run_id: str,
        source_id: str,
        canonical_uri: str,
        title: str,
        authors: Sequence[str],
        year: int,
        content: str,
        retrieved_at: str,
    ) -> SourceSnapshot:
        run_id = self._safe_id("run_id", run_id)
        source_id = self._safe_id("source_id", source_id)
        normalized_uri = self._normalize_uri(canonical_uri)
        if not isinstance(content, str) or not content.strip():
            raise SourceSnapshotError(
                "source_content_empty",
                "captured source content must be nonblank actual source text",
            )
        content_bytes = content.encode("utf-8")
        if len(content_bytes) > self.max_content_bytes:
            raise SourceSnapshotError(
                "source_content_too_large",
                "captured source exceeds the configured private storage limit",
            )
        content_digest = hashlib.sha256(content_bytes).hexdigest()
        snapshot_id = self._snapshot_id(
            run_id=run_id,
            source_id=source_id,
            canonical_uri=normalized_uri,
            content_digest=content_digest,
        )
        try:
            snapshot = SourceSnapshot(
                snapshot_id=snapshot_id,
                run_id=run_id,
                source_id=source_id,
                canonical_uri=normalized_uri,
                title=title,
                authors=list(authors),
                year=year,
                content_digest=content_digest,
                retrieved_at=retrieved_at,
            )
        except (EvidenceContractError, TypeError) as exc:
            raise SourceSnapshotError("source_metadata_invalid", str(exc)) from exc

        existing = self._get_by_source(run_id, source_id)
        if existing is not None and existing != snapshot:
            raise SourceSnapshotError(
                "source_identity_conflict",
                "source ID already refers to different metadata or content",
            )
        self._store_content(content_digest, content_bytes)
        try:
            return self.review_ledger.save_source_snapshot(snapshot)
        except ReviewLedgerConflict as exc:
            raise SourceSnapshotError("source_identity_conflict", str(exc)) from exc

    def get(self, snapshot_id: str) -> SourceSnapshot | None:
        snapshot_id = self._safe_id("snapshot_id", snapshot_id)
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM source_snapshots
                WHERE source_snapshot_id = ?
                """,
                (snapshot_id,),
            ).fetchone()
        if row is None:
            return None
        return SourceSnapshot.from_json_dict(json.loads(row["payload_json"]))

    def read_excerpt(
        self,
        snapshot_id: str,
        start: int,
        end: int,
        expected_digest: str,
    ) -> str:
        snapshot = self.get(snapshot_id)
        if snapshot is None:
            raise SourceSnapshotError(
                "source_snapshot_missing",
                "source snapshot metadata does not exist",
            )
        if _SHA256.fullmatch(expected_digest) is None:
            raise SourceSnapshotError(
                "source_digest_invalid",
                "expected source digest must be a lowercase SHA-256 value",
            )
        if expected_digest != snapshot.content_digest:
            raise SourceSnapshotError(
                "source_digest_mismatch",
                "requested source digest is not current for the snapshot",
            )
        content = self._read_content(snapshot.content_digest)
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(content)
            or end - start > self.max_excerpt_chars
        ):
            raise SourceSnapshotError(
                "source_span_invalid",
                "source span is outside the snapshot or exceeds the excerpt limit",
            )
        return content[start:end]

    def verify_bibliography(
        self,
        snapshot: SourceSnapshot,
        cited_metadata: Mapping[str, object],
    ) -> DeterministicCheckResult:
        if not isinstance(snapshot, SourceSnapshot):
            raise TypeError("snapshot must be a SourceSnapshot")
        expected = {
            "title": self._normalized_text(snapshot.title),
            "authors": [self._normalized_text(author) for author in snapshot.authors],
            "year": snapshot.year,
            "canonical_uri": snapshot.canonical_uri,
        }
        try:
            observed = self._normalize_cited_metadata(cited_metadata)
        except SourceSnapshotError as exc:
            observed = {"error": exc.code}
        passed = observed == expected
        return DeterministicCheckResult(
            check_id=f"check:fact.bibliography:{snapshot.snapshot_id}",
            criterion_id="fact.bibliography",
            status=CriterionStatus.PASS if passed else CriterionStatus.FAIL,
            blocking=True,
            expected_value=canonical_json(expected),
            observed_value=canonical_json(observed),
            comparison_rule="normalized_bibliographic_identity",
            locator_ids=[snapshot.snapshot_id],
            message=(
                "Cited bibliographic identity matches the captured source snapshot."
                if passed
                else "Cited bibliographic identity does not match the source snapshot."
            ),
        )

    def verify_proposition(
        self,
        snapshot_id: str,
        proposition: str,
        start: int,
        end: int,
        expected_digest: str,
    ) -> DeterministicCheckResult:
        proposition = self._nonblank("proposition", proposition)
        excerpt = self.read_excerpt(snapshot_id, start, end, expected_digest)
        supported = self._normalized_text(proposition) in self._normalized_text(excerpt)
        return DeterministicCheckResult(
            check_id=f"check:fact.proposition:{snapshot_id}",
            criterion_id="fact.proposition",
            status=(
                CriterionStatus.PASS
                if supported
                else CriterionStatus.UNVERIFIABLE
            ),
            blocking=True,
            expected_value=proposition,
            observed_value=f"source_span:{start}:{end}",
            comparison_rule="exact_normalized_source_span",
            locator_ids=[snapshot_id],
            message=(
                "The proposition is explicitly present in the captured source span."
                if supported
                else (
                    "The captured source span does not explicitly support the proposition; "
                    "semantic support was not fabricated."
                )
            ),
        )

    @staticmethod
    def materiality_disposition(
        materiality: Materiality,
        source_available: bool,
    ) -> CriterionStatus:
        try:
            normalized = Materiality(materiality)
        except ValueError as exc:
            raise ValueError("invalid fact materiality") from exc
        if type(source_available) is not bool:
            raise TypeError("source_available must be a boolean")
        if source_available:
            return CriterionStatus.PASS
        if normalized is Materiality.MATERIAL:
            return CriterionStatus.UNVERIFIABLE
        return CriterionStatus.LIMITED

    def record_unavailable(
        self,
        *,
        run_id: str,
        source_id: str,
        canonical_uri: str,
        reason_code: str,
    ) -> RuntimeStatus:
        run_id = self._safe_id("run_id", run_id)
        source_id = self._safe_id("source_id", source_id)
        reason_code = self._safe_id("reason_code", reason_code)
        normalized_uri = self._normalize_uri(canonical_uri)
        self.review_ledger.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="review.source_waiting_external",
                actor_id="source_snapshot_store",
                payload={
                    "source_id": source_id,
                    "canonical_uri": normalized_uri,
                    "reason_code": reason_code,
                    "status": RuntimeStatus.WAITING_EXTERNAL.value,
                },
                idempotency_key=(
                    f"source-unavailable:{source_id}:{reason_code}"
                ),
            )
        )
        return RuntimeStatus.WAITING_EXTERNAL

    def _get_by_source(self, run_id: str, source_id: str) -> SourceSnapshot | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM source_snapshots
                WHERE run_id = ? AND source_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (run_id, source_id),
            ).fetchone()
        if row is None:
            return None
        return SourceSnapshot.from_json_dict(json.loads(row["payload_json"]))

    def _store_content(self, content_digest: str, content: bytes) -> None:
        sources_dir = self._ensure_sources_dir()
        destination = sources_dir / f"{content_digest}.txt"
        if destination.is_symlink():
            raise SourceSnapshotError(
                "source_storage_symlink",
                "source content destination must not be a symlink",
            )
        if destination.exists():
            observed = hashlib.sha256(destination.read_bytes()).hexdigest()
            if observed != content_digest:
                raise SourceSnapshotError(
                    "source_content_collision",
                    "existing private source content does not match its digest",
                )
            return
        temporary = sources_dir / f".{content_digest}.{uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.chmod(0o600)
            os.replace(temporary, destination)
            destination.chmod(0o600)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _read_content(self, content_digest: str) -> str:
        sources_dir = self._ensure_sources_dir()
        path = sources_dir / f"{content_digest}.txt"
        if path.is_symlink():
            raise SourceSnapshotError(
                "source_storage_symlink",
                "source content path must not be a symlink",
            )
        try:
            content = path.read_bytes()
        except FileNotFoundError as exc:
            raise SourceSnapshotError(
                "source_content_missing",
                "source snapshot content is missing from private storage",
            ) from exc
        observed = hashlib.sha256(content).hexdigest()
        if observed != content_digest:
            raise SourceSnapshotError(
                "source_content_changed",
                "private source content no longer matches its digest",
            )
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:  # pragma: no cover - capture writes UTF-8
            raise SourceSnapshotError(
                "source_content_not_utf8",
                "private source content is not valid UTF-8",
            ) from exc

    def _ensure_sources_dir(self) -> Path:
        if self.runtime_dir.is_symlink() or self.sources_dir.is_symlink():
            raise SourceSnapshotError(
                "source_storage_symlink",
                "private source storage must not contain symlinks",
            )
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        resolved = self.sources_dir.resolve()
        try:
            resolved.relative_to(self.runtime_dir.resolve())
        except ValueError as exc:
            raise SourceSnapshotError(
                "source_storage_escape",
                "private source storage escapes the runtime directory",
            ) from exc
        if not resolved.is_dir():
            raise SourceSnapshotError(
                "source_storage_invalid",
                "private source storage is not a directory",
            )
        return resolved

    @staticmethod
    def _snapshot_id(
        *,
        run_id: str,
        source_id: str,
        canonical_uri: str,
        content_digest: str,
    ) -> str:
        identity = canonical_json(
            {
                "run_id": run_id,
                "source_id": source_id,
                "canonical_uri": canonical_uri,
                "content_digest": content_digest,
            }
        )
        return f"snapshot_{hashlib.sha256(identity.encode('utf-8')).hexdigest()}"

    @classmethod
    def _normalize_uri(cls, value: str) -> str:
        value = cls._nonblank("canonical_uri", value)
        if value.casefold().startswith("doi:"):
            doi = value[4:].strip().casefold()
            if _DOI.fullmatch(doi) is None:
                raise SourceSnapshotError("source_uri_invalid", "DOI is invalid")
            return f"https://doi.org/{doi}"
        parsed = urlsplit(value)
        if parsed.scheme.casefold() != "https":
            raise SourceSnapshotError(
                "source_uri_insecure",
                "source URI must use HTTPS or DOI",
            )
        if not parsed.hostname or parsed.username or parsed.password:
            raise SourceSnapshotError(
                "source_uri_invalid",
                "source URI host is invalid",
            )
        host = parsed.hostname.casefold()
        port = parsed.port
        netloc = host if port in {None, 443} else f"{host}:{port}"
        path = parsed.path
        if host == "doi.org":
            doi = path.lstrip("/").casefold()
            if _DOI.fullmatch(doi) is None:
                raise SourceSnapshotError("source_uri_invalid", "DOI URL is invalid")
            path = f"/{doi}"
        return urlunsplit(("https", netloc, path, parsed.query, ""))

    @classmethod
    def _normalize_cited_metadata(
        cls,
        value: Mapping[str, object],
    ) -> dict[str, object]:
        if not isinstance(value, Mapping) or set(value) != _BIBLIOGRAPHY_FIELDS:
            raise SourceSnapshotError(
                "bibliography_metadata_invalid",
                "cited metadata must contain title, authors, year, and canonical_uri",
            )
        authors = value["authors"]
        if isinstance(authors, (str, bytes)) or not isinstance(authors, Sequence):
            raise SourceSnapshotError(
                "bibliography_metadata_invalid",
                "cited authors must be a sequence",
            )
        year = value["year"]
        if isinstance(year, bool) or not isinstance(year, int):
            raise SourceSnapshotError(
                "bibliography_metadata_invalid",
                "cited year must be an integer",
            )
        return {
            "title": cls._normalized_text(str(value["title"])),
            "authors": [cls._normalized_text(str(author)) for author in authors],
            "year": year,
            "canonical_uri": cls._normalize_uri(str(value["canonical_uri"])),
        }

    @staticmethod
    def _normalized_text(value: str) -> str:
        return " ".join(value.split()).casefold()

    @staticmethod
    def _safe_id(name: str, value: str) -> str:
        if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
            raise SourceSnapshotError(
                "source_identity_invalid",
                f"{name} must be a safe nonblank identifier",
            )
        return value

    @staticmethod
    def _nonblank(name: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise SourceSnapshotError(
                "source_value_invalid",
                f"{name} must be nonblank",
            )
        return value.strip()


__all__ = ["SourceSnapshotError", "SourceSnapshotStore"]
