from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX platforms
    msvcrt = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.contracts import (
    Corpus,
    CoverageState,
    ExtractedSegment,
    ExtractionStatus,
    KnowledgeCard,
    KnowledgeIndexManifest,
    KnowledgeItemType,
    MethodCard,
    PaperProfile,
    RetrievalPurpose,
    ReviewRubricCard,
    SectionPatternCard,
    SourceLocator,
    SourceMetadata,
    VerificationStatus,
)
from agent_app.knowledge.registry import SourceRegistry, SourceRegistryError
from agent_app.knowledge.pilot_contracts import CorpusSnapshot


_INDEX_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SEARCH_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_POINTER_BYTES = 64 * 1024
_MAX_DIGEST_BYTES = 256
_MAX_SOURCE_ARTIFACT_BYTES = 64 * 1024 * 1024
_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


class KnowledgeIndexBuildError(RuntimeError):
    pass


def _process_lock_for(path: Path) -> threading.RLock:
    key = str(path.absolute())
    with _PROCESS_LOCKS_GUARD:
        return _PROCESS_LOCKS.setdefault(key, threading.RLock())


@dataclass(frozen=True)
class _LoadedCard:
    card: KnowledgeCard
    item_id: str
    item_type: KnowledgeItemType
    payload: dict[str, object]
    digest: str
    source_refs: list[SourceLocator]


class KnowledgeIndex:
    def __init__(
        self,
        version_dir: Path,
        manifest: KnowledgeIndexManifest,
        database_identity: tuple[int, int, int, int],
    ) -> None:
        self.version_dir = version_dir
        self.manifest = manifest
        self.database_path = version_dir / "metadata.sqlite3"
        self._database_identity = database_identity

    def connect(self) -> sqlite3.Connection:
        connection = KnowledgeIndexService._connect_verified_database(
            self.database_path,
            label="index database",
            expected_digest=self.manifest.database_sha256,
            expected_identity=self._database_identity,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def list_card_ids(self) -> list[str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT item_id FROM knowledge_cards ORDER BY item_id"
            ).fetchall()
        return [str(row["item_id"]) for row in rows]

    def get_card(self, item_id: str) -> dict[str, object] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM knowledge_cards WHERE item_id = ?",
                (item_id,),
            ).fetchone()
        return self._decode_card_row(row) if row is not None else None

    def iter_cards(self) -> list[dict[str, object]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_cards ORDER BY item_id"
            ).fetchall()
        return [self._decode_card_row(row) for row in rows]

    def search_cards(self, query: str, limit: int = 20) -> list[dict[str, object]]:
        tokens = _SEARCH_TOKEN_RE.findall(query.lower())
        if not tokens or limit < 1:
            return []
        fts_query = " OR ".join(f'"{token}"' for token in tokens[:24])
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*, bm25(knowledge_cards_fts) AS lexical_rank
                FROM knowledge_cards_fts
                JOIN knowledge_cards AS c
                  ON c.item_id = knowledge_cards_fts.item_id
                WHERE knowledge_cards_fts MATCH ?
                ORDER BY lexical_rank ASC, c.item_id ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [self._decode_card_row(row) for row in rows]

    def source_locator_exists(self, locator: SourceLocator) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM source_segments
                WHERE source_id = ? AND segment_id = ? AND content_sha256 = ?
                """,
                (locator.source_id, locator.segment_id, locator.content_sha256),
            ).fetchone()
        return row is not None

    @staticmethod
    def _decode_card_row(row: sqlite3.Row) -> dict[str, object]:
        result = dict(row)
        for key in (
            "contest_profiles",
            "model_families",
            "problem_signals",
            "required_inputs",
            "allowed_uses",
            "source_ids",
            "source_refs_json",
            "content_json",
        ):
            result[key] = json.loads(str(result[key]))
        return result


class KnowledgeIndexService:
    def __init__(
        self,
        knowledge_root: Path | str,
        index_root: Path | str | None = None,
    ) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        configured_index_root = (
            Path(index_root) if index_root is not None else self.knowledge_root / "indexes"
        )
        self.index_root = configured_index_root.absolute()
        self.versions_root = self.index_root / "versions"
        self.current_path = self.index_root / "current.json"

    def build_index(
        self,
        index_version: str,
        coverage_state: CoverageState,
        *,
        owner_id: str = "",
        project_id: str = "",
        snapshot: CorpusSnapshot | None = None,
        publish: bool = True,
    ) -> KnowledgeIndexManifest:
        if type(publish) is not bool:
            raise ValueError("publish must be a boolean")
        if snapshot is not None and not isinstance(snapshot, CorpusSnapshot):
            raise ValueError("snapshot must be a CorpusSnapshot")
        self._prepare_index_directories()
        with self._publication_lock():
            manifest = self._build_version(
                index_version,
                coverage_state,
                owner_id=owner_id,
                project_id=project_id,
                snapshot=snapshot,
            )
            if publish:
                self._publish_version_unlocked(index_version)
            return manifest

    def publish_version(self, index_version: str) -> None:
        self._prepare_index_directories()
        with self._publication_lock():
            self._publish_version_unlocked(index_version)

    def _publish_version_unlocked(self, index_version: str) -> None:
        index = self.open_version(index_version)
        manifest_bytes, _ = self._read_regular_file(
            index.version_dir / "manifest.json",
            max_bytes=_MAX_MANIFEST_BYTES,
            label="index manifest",
        )
        self._publish_current(
            index_version,
            hashlib.sha256(manifest_bytes).hexdigest(),
        )

    def _build_version(
        self,
        index_version: str,
        coverage_state: CoverageState,
        *,
        owner_id: str,
        project_id: str,
        snapshot: CorpusSnapshot | None,
    ) -> KnowledgeIndexManifest:
        self._validate_version(index_version)
        if bool(owner_id) != bool(project_id):
            raise ValueError("owner_id and project_id must be provided together")
        final_dir = self.versions_root / index_version
        if self._entry_exists(final_dir):
            raise KnowledgeIndexBuildError(f"index version already exists: {index_version}")
        temp_dir = self.versions_root / f".{index_version}.{uuid4().hex}.tmp"

        try:
            temp_dir.mkdir(parents=True, exist_ok=False)
            registry = SourceRegistry(self.knowledge_root)
            indexable_sources = [
                source
                for source in registry.list_indexable(
                    owner_id=owner_id,
                    project_id=project_id,
                )
                if source.extraction_status == ExtractionStatus.VERIFIED
            ]
            if snapshot is not None:
                indexable_by_id = {
                    source.source_id: source for source in indexable_sources
                }
                missing_source_ids = [
                    source_id
                    for source_id in snapshot.source_ids
                    if source_id not in indexable_by_id
                ]
                if missing_source_ids:
                    raise KnowledgeIndexBuildError(
                        "snapshot source is no longer indexable: "
                        + ", ".join(missing_source_ids)
                    )
                indexable_sources = [
                    indexable_by_id[source_id] for source_id in snapshot.source_ids
                ]
                changed_source_ids = [
                    source.source_id
                    for source in indexable_sources
                    if source.sha256 != snapshot.source_hashes[source.source_id]
                ]
                if changed_source_ids:
                    raise KnowledgeIndexBuildError(
                        "snapshot source hash changed: " + ", ".join(changed_source_ids)
                    )
            source_by_id = {source.source_id: source for source in indexable_sources}
            segments = self._load_segments(indexable_sources)
            cards = self._load_cards(registry, source_by_id, segments)
            database_path = temp_dir / "metadata.sqlite3"
            self._write_database(database_path, indexable_sources, segments, cards)
            self._validate_database(database_path)
            self._fsync_file(database_path)
            database_digest, _ = self._sha256_regular_file(
                database_path,
                label="index database",
            )

            counts = self._counts(indexable_sources, segments, cards)
            manifest = KnowledgeIndexManifest(
                index_version=index_version,
                coverage_state=coverage_state,
                created_at=datetime.now().astimezone().replace(microsecond=0).isoformat(),
                lexical_backend="sqlite_fts5",
                embedding_backend="disabled",
                database_sha256=database_digest,
                counts=counts,
                source_hashes={
                    source.source_id: source.sha256 for source in indexable_sources
                },
                card_hashes={card.item_id: card.digest for card in cards},
                owner_id=owner_id,
                project_id=project_id,
                snapshot_id=snapshot.snapshot_id if snapshot is not None else "",
            )
            manifest_bytes = self._json_bytes(to_json_dict(manifest))
            self._write_fsynced_file(temp_dir / "manifest.json", manifest_bytes)
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            self._write_fsynced_file(
                temp_dir / "manifest.sha256",
                (manifest_digest + "\n").encode("ascii"),
            )

            self._fsync_directory(temp_dir)
            os.replace(temp_dir, final_dir)
            self._fsync_directory(self.versions_root)
            return manifest
        except Exception:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
                self._fsync_directory(self.versions_root)
            raise

    def open_current(self) -> KnowledgeIndex:
        try:
            pointer_bytes, _ = self._read_regular_file(
                self.current_path,
                max_bytes=_MAX_POINTER_BYTES,
                label="current index pointer",
            )
            pointer = json.loads(pointer_bytes.decode("utf-8"))
            index_version = str(pointer["index_version"])
            expected_digest = str(pointer["manifest_sha256"])
        except KnowledgeIndexBuildError as exc:
            if not self.current_path.exists():
                raise KnowledgeIndexBuildError(
                    "no current knowledge index is published"
                ) from exc
            raise
        except (
            UnicodeDecodeError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise KnowledgeIndexBuildError(f"invalid current index pointer: {exc}") from exc
        return self._open_version(index_version, expected_digest=expected_digest)

    def open_version(self, index_version: str) -> KnowledgeIndex:
        return self._open_version(index_version)

    def _open_version(
        self,
        index_version: str,
        *,
        expected_digest: str = "",
    ) -> KnowledgeIndex:
        self._validate_version(index_version)
        supplied_version_dir = self.versions_root / index_version
        if (
            self.index_root.is_symlink()
            or self.versions_root.is_symlink()
            or supplied_version_dir.is_symlink()
        ):
            raise KnowledgeIndexBuildError("index version directory must not be a symlink")
        try:
            canonical_index_root = self.index_root.resolve(strict=True)
            version_dir = supplied_version_dir.resolve(strict=True)
            version_dir.relative_to(canonical_index_root)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            raise KnowledgeIndexBuildError(
                f"incomplete knowledge index version: {index_version}"
            ) from exc
        manifest_path = version_dir / "manifest.json"
        digest_path = version_dir / "manifest.sha256"
        database_path = version_dir / "metadata.sqlite3"
        manifest_bytes, _ = self._read_regular_file(
            manifest_path,
            max_bytes=_MAX_MANIFEST_BYTES,
            label="index manifest",
        )
        actual_digest = hashlib.sha256(manifest_bytes).hexdigest()
        digest_bytes, _ = self._read_regular_file(
            digest_path,
            max_bytes=_MAX_DIGEST_BYTES,
            label="index manifest digest",
        )
        try:
            stored_digest = digest_bytes.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise KnowledgeIndexBuildError("invalid index manifest digest") from exc
        if actual_digest != stored_digest or (expected_digest and actual_digest != expected_digest):
            raise KnowledgeIndexBuildError(
                f"manifest digest mismatch for knowledge index: {index_version}"
            )
        try:
            manifest = from_json_dict(
                KnowledgeIndexManifest,
                json.loads(manifest_bytes.decode("utf-8")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise KnowledgeIndexBuildError(f"invalid index manifest: {exc}") from exc
        if manifest.index_version != index_version:
            raise KnowledgeIndexBuildError("manifest index_version does not match directory")
        actual_database_digest, database_identity = self._sha256_regular_file(
            database_path,
            label="index database",
        )
        if (
            not manifest.database_sha256
            or actual_database_digest != manifest.database_sha256
        ):
            raise KnowledgeIndexBuildError(
                f"database digest mismatch for knowledge index: {index_version}"
            )
        self._validate_database(
            database_path,
            expected_digest=manifest.database_sha256,
            expected_identity=database_identity,
        )
        self._require_path_identity(
            database_path,
            database_identity,
            label="index database",
        )
        return KnowledgeIndex(version_dir, manifest, database_identity)

    def _load_segments(
        self,
        sources: list[SourceMetadata],
    ) -> dict[tuple[str, str], ExtractedSegment]:
        segments: dict[tuple[str, str], ExtractedSegment] = {}
        for source in sources:
            path = self.knowledge_root / "extracted" / source.source_id / "segments.jsonl"
            self._require_path_within(
                path,
                self.knowledge_root,
                label=f"extracted segments for {source.source_id}",
            )
            encoded, _ = self._read_regular_file(
                path,
                max_bytes=_MAX_SOURCE_ARTIFACT_BYTES,
                label=f"extracted segments for {source.source_id}",
            )
            try:
                text = encoded.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise KnowledgeIndexBuildError(
                    f"invalid segment encoding for source: {source.source_id}"
                ) from exc
            for line_number, raw_line in enumerate(
                text.splitlines(),
                start=1,
            ):
                if not raw_line.strip():
                    continue
                try:
                    segment = from_json_dict(ExtractedSegment, json.loads(raw_line))
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    raise KnowledgeIndexBuildError(
                        f"invalid segment {path}:{line_number}: {exc}"
                    ) from exc
                if segment.source_id != source.source_id:
                    raise KnowledgeIndexBuildError(
                        f"segment source mismatch in {path}:{line_number}"
                    )
                key = (segment.source_id, segment.segment_id)
                if key in segments:
                    raise KnowledgeIndexBuildError(f"duplicate source segment: {key}")
                segments[key] = segment
        return segments

    def _load_cards(
        self,
        registry: SourceRegistry,
        source_by_id: dict[str, SourceMetadata],
        segments: dict[tuple[str, str], ExtractedSegment],
    ) -> list[_LoadedCard]:
        card_locations: tuple[tuple[str, type, KnowledgeItemType], ...] = (
            ("paper_profiles", PaperProfile, KnowledgeItemType.PAPER_PROFILE),
            ("method_cards", MethodCard, KnowledgeItemType.METHOD_CARD),
            ("section_cards", SectionPatternCard, KnowledgeItemType.SECTION_PATTERN_CARD),
            ("review_cards", ReviewRubricCard, KnowledgeItemType.REVIEW_RUBRIC_CARD),
        )
        loaded: list[_LoadedCard] = []
        seen_ids: set[str] = set()
        for directory_name, card_type, item_type in card_locations:
            directory = self.knowledge_root / "distilled" / directory_name
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.json")):
                self._require_path_within(
                    path,
                    self.knowledge_root,
                    label=f"knowledge card {path.name}",
                )
                try:
                    encoded, _ = self._read_regular_file(
                        path,
                        max_bytes=_MAX_MANIFEST_BYTES,
                        label=f"knowledge card {path.name}",
                    )
                    payload = json.loads(encoded.decode("utf-8"))
                    card = from_json_dict(card_type, payload)
                except (
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    raise KnowledgeIndexBuildError(f"invalid knowledge card {path}: {exc}") from exc
                if card.verification_status != VerificationStatus.APPROVED:
                    continue
                item_id = self._card_id(card)
                if item_id in seen_ids:
                    raise KnowledgeIndexBuildError(f"duplicate knowledge card id: {item_id}")
                seen_ids.add(item_id)
                source_refs = self._card_source_refs(card)
                source_ids = set(self._card_source_ids(card, source_refs))
                blocked = False
                for source_id in source_ids:
                    try:
                        registry.get(source_id)
                    except SourceRegistryError as exc:
                        raise KnowledgeIndexBuildError(
                            f"knowledge card {item_id} references unknown source {source_id}"
                        ) from exc
                    if source_id not in source_by_id:
                        blocked = True
                if blocked:
                    continue
                for locator in source_refs:
                    segment = segments.get((locator.source_id, locator.segment_id))
                    if segment is None or segment.content_sha256 != locator.content_sha256:
                        raise KnowledgeIndexBuildError(
                            f"knowledge card {item_id} has an unresolved source locator"
                        )
                canonical_payload = to_json_dict(card)
                digest = hashlib.sha256(self._json_bytes(canonical_payload)).hexdigest()
                loaded.append(
                    _LoadedCard(
                        card=card,
                        item_id=item_id,
                        item_type=item_type,
                        payload=canonical_payload,
                        digest=digest,
                        source_refs=source_refs,
                    )
                )
        return loaded

    def _write_database(
        self,
        database_path: Path,
        sources: list[SourceMetadata],
        segments: dict[tuple[str, str], ExtractedSegment],
        cards: list[_LoadedCard],
    ) -> None:
        connection = sqlite3.connect(database_path)
        try:
            connection.executescript(
                """
                PRAGMA journal_mode=DELETE;
                PRAGMA synchronous=FULL;
                CREATE TABLE source_metadata (
                    source_id TEXT PRIMARY KEY,
                    corpus TEXT NOT NULL,
                    contest TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    problem_code TEXT NOT NULL,
                    language TEXT NOT NULL,
                    rights_status TEXT NOT NULL,
                    access_scope TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE source_segments (
                    item_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    segment_id TEXT NOT NULL,
                    page INTEGER,
                    section TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    content TEXT NOT NULL,
                    locator_json TEXT NOT NULL,
                    UNIQUE(source_id, segment_id),
                    FOREIGN KEY(source_id) REFERENCES source_metadata(source_id)
                );
                CREATE VIRTUAL TABLE source_segments_fts USING fts5(
                    item_id UNINDEXED,
                    content,
                    section,
                    tokenize='unicode61'
                );
                CREATE TABLE knowledge_cards (
                    item_id TEXT PRIMARY KEY,
                    item_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    contest_profiles TEXT NOT NULL,
                    model_families TEXT NOT NULL,
                    problem_signals TEXT NOT NULL,
                    required_inputs TEXT NOT NULL,
                    allowed_uses TEXT NOT NULL,
                    source_ids TEXT NOT NULL,
                    source_refs_json TEXT NOT NULL,
                    content_json TEXT NOT NULL,
                    search_text TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE knowledge_cards_fts USING fts5(
                    item_id UNINDEXED,
                    search_text,
                    tokenize='unicode61'
                );
                """
            )
            for source in sources:
                connection.execute(
                    """
                    INSERT INTO source_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source.source_id,
                        source.corpus.value,
                        source.contest,
                        source.year,
                        source.problem_code,
                        source.language,
                        source.rights_status.value,
                        source.access_scope.value,
                        source.owner_id,
                        source.project_id,
                        source.sha256,
                        self._json_text(to_json_dict(source)),
                    ),
                )
            for segment in segments.values():
                item_id = f"{segment.source_id}:{segment.segment_id}"
                locator = segment.locator()
                connection.execute(
                    """
                    INSERT INTO source_segments VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item_id,
                        segment.source_id,
                        segment.segment_id,
                        segment.page,
                        segment.section,
                        segment.content_sha256,
                        segment.content,
                        self._json_text(to_json_dict(locator)),
                    ),
                )
                connection.execute(
                    "INSERT INTO source_segments_fts(item_id, content, section) VALUES (?, ?, ?)",
                    (item_id, segment.content, segment.section),
                )
            for loaded in cards:
                fields = self._card_index_fields(loaded.card, loaded.source_refs)
                search_text = " ".join(self._flatten_strings(loaded.payload))
                connection.execute(
                    """
                    INSERT INTO knowledge_cards VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        loaded.item_id,
                        loaded.item_type.value,
                        fields["title"],
                        loaded.card.verification_status.value,
                        fields["confidence"],
                        self._json_text(fields["contest_profiles"]),
                        self._json_text(fields["model_families"]),
                        self._json_text(fields["problem_signals"]),
                        self._json_text(fields["required_inputs"]),
                        self._json_text(fields["allowed_uses"]),
                        self._json_text(fields["source_ids"]),
                        self._json_text([to_json_dict(ref) for ref in loaded.source_refs]),
                        self._json_text(loaded.payload),
                        search_text,
                    ),
                )
                connection.execute(
                    "INSERT INTO knowledge_cards_fts(item_id, search_text) VALUES (?, ?)",
                    (loaded.item_id, search_text),
                )
            connection.commit()
        except sqlite3.Error as exc:
            connection.rollback()
            raise KnowledgeIndexBuildError(f"unable to build SQLite knowledge index: {exc}") from exc
        finally:
            connection.close()

    def _validate_database(
        self,
        database_path: Path,
        *,
        expected_digest: str = "",
        expected_identity: tuple[int, int, int, int] | None = None,
    ) -> None:
        try:
            connection = self._connect_verified_database(
                database_path,
                label="index database",
                expected_digest=expected_digest,
                expected_identity=expected_identity,
            )
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            connection.execute("SELECT count(*) FROM knowledge_cards_fts").fetchone()
            connection.execute("SELECT count(*) FROM source_segments_fts").fetchone()
        except sqlite3.Error as exc:
            raise KnowledgeIndexBuildError(f"knowledge index integrity check failed: {exc}") from exc
        finally:
            if "connection" in locals():
                connection.close()
        if integrity is None or integrity[0] != "ok":
            raise KnowledgeIndexBuildError("knowledge index integrity check did not return ok")

    @classmethod
    def _connect_verified_database(
        cls,
        database_path: Path,
        *,
        label: str,
        expected_digest: str = "",
        expected_identity: tuple[int, int, int, int] | None = None,
    ) -> sqlite3.Connection:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(database_path, flags)
        except OSError as exc:
            raise KnowledgeIndexBuildError(
                f"{label} must be a readable regular file"
            ) from exc
        connection: sqlite3.Connection | None = None
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise KnowledgeIndexBuildError(f"{label} must be a regular file")
            identity = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            descriptor_uri = cls._database_descriptor_uri(descriptor)
            fallback_chunks: list[bytes] | None = [] if descriptor_uri is None else None
            digest = hashlib.sha256()
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                if fallback_chunks is not None:
                    fallback_chunks.append(chunk)
            after = os.fstat(descriptor)
            if identity != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                raise KnowledgeIndexBuildError(f"{label} changed while hashing")
            if expected_digest and digest.hexdigest() != expected_digest:
                raise KnowledgeIndexBuildError(
                    "index database changed after version validation"
                )
            if expected_identity is not None and identity != expected_identity:
                raise KnowledgeIndexBuildError(
                    "index database changed after version validation"
                )
            cls._require_path_identity(database_path, identity, label=label)

            if descriptor_uri is not None:
                connection = sqlite3.connect(
                    descriptor_uri + "?mode=ro&immutable=1",
                    uri=True,
                )
            else:  # pragma: no cover - descriptor paths exist on supported POSIX hosts
                connection = sqlite3.connect(":memory:")
                connection.deserialize(b"".join(fallback_chunks or []))
            if identity != cls._identity_from_stat(os.fstat(descriptor)):
                raise KnowledgeIndexBuildError(f"{label} changed while opening")
            cls._require_path_identity(database_path, identity, label=label)
            connection.execute("PRAGMA query_only=ON")
            return connection
        except sqlite3.Error as exc:
            if connection is not None:
                connection.close()
            raise KnowledgeIndexBuildError(
                f"unable to open verified index database: {exc}"
            ) from exc
        except Exception:
            if connection is not None:
                connection.close()
            raise
        finally:
            os.close(descriptor)

    @staticmethod
    def _database_descriptor_uri(descriptor: int) -> str | None:
        for directory in (Path("/proc/self/fd"), Path("/dev/fd")):
            if directory.is_dir():
                return (directory / str(descriptor)).as_uri()
        return None

    @staticmethod
    def _identity_from_stat(metadata: os.stat_result) -> tuple[int, int, int, int]:
        return (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        )

    def _publish_current(self, index_version: str, manifest_digest: str) -> None:
        pointer = {
            "index_version": index_version,
            "manifest_sha256": manifest_digest,
        }
        temp_path = self.current_path.with_name(f".current.{uuid4().hex}.tmp")
        try:
            self._write_fsynced_file(temp_path, self._json_bytes(pointer))
            os.replace(temp_path, self.current_path)
            self._fsync_directory(self.index_root)
        finally:
            if temp_path.exists():
                temp_path.unlink()
                self._fsync_directory(self.index_root)

    def _prepare_index_directories(self) -> None:
        self.index_root.mkdir(parents=True, exist_ok=True)
        root_metadata = self.index_root.lstat()
        if self.index_root.is_symlink() or not stat.S_ISDIR(root_metadata.st_mode):
            raise KnowledgeIndexBuildError("index_root must be a regular directory")
        if not self._entry_exists(self.versions_root):
            try:
                os.mkdir(self.versions_root, 0o700)
            except FileExistsError:
                pass
            else:
                self._fsync_directory(self.index_root)
        try:
            metadata = self.versions_root.lstat()
        except OSError as exc:
            raise KnowledgeIndexBuildError(
                "index versions root is unavailable"
            ) from exc
        if self.versions_root.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
            raise KnowledgeIndexBuildError(
                "index versions root must be a regular directory"
            )

    @contextmanager
    def _publication_lock(self) -> Iterator[None]:
        lock_path = self.index_root / ".index-publication.lock"
        with _process_lock_for(lock_path):
            descriptor = os.open(
                lock_path,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            locked_with = ""
            try:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise KnowledgeIndexBuildError("index publication lock is invalid")
                if fcntl is not None:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                    locked_with = "fcntl"
                elif msvcrt is not None:
                    if metadata.st_size == 0:
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        os.write(descriptor, b"\0")
                        os.fsync(descriptor)
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
                    locked_with = "msvcrt"
                else:  # pragma: no cover - no supported host has neither backend
                    raise KnowledgeIndexBuildError(
                        "cross-process index locking is unavailable"
                    )
                yield
            finally:
                if locked_with == "fcntl":
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                elif locked_with == "msvcrt":
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                os.close(descriptor)

    @staticmethod
    def _entry_exists(path: Path) -> bool:
        try:
            os.lstat(path)
        except FileNotFoundError:
            return False
        return True

    @staticmethod
    def _require_path_within(path: Path, root: Path, *, label: str) -> None:
        if path.is_symlink():
            raise KnowledgeIndexBuildError(f"{label} must not be a symlink")
        try:
            path.resolve(strict=True).relative_to(root.resolve())
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            raise KnowledgeIndexBuildError(
                f"{label} must exist inside the configured root"
            ) from exc

    @staticmethod
    def _write_fsynced_file(path: Path, content: bytes) -> None:
        descriptor = os.open(
            path,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        try:
            offset = 0
            while offset < len(content):
                written = os.write(descriptor, content[offset:])
                if written <= 0:
                    raise KnowledgeIndexBuildError(
                        f"short write while publishing {path.name}"
                    )
                offset += written
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _fsync_file(path: Path) -> None:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise KnowledgeIndexBuildError(f"{path.name} is not a regular file")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _read_regular_file(
        path: Path,
        *,
        max_bytes: int,
        label: str,
    ) -> tuple[bytes, tuple[int, int, int, int]]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError as exc:
            raise KnowledgeIndexBuildError(
                f"{label} must be a readable regular file"
            ) from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise KnowledgeIndexBuildError(f"{label} must be a regular file")
            if before.st_size > max_bytes:
                raise KnowledgeIndexBuildError(f"{label} exceeds the byte limit")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(descriptor, min(1024 * 1024, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise KnowledgeIndexBuildError(f"{label} exceeds the byte limit")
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
                raise KnowledgeIndexBuildError(f"{label} changed while reading")
            KnowledgeIndexService._require_path_identity(
                path,
                identity,
                label=label,
            )
            return b"".join(chunks), identity
        finally:
            os.close(descriptor)

    @staticmethod
    def _sha256_regular_file(
        path: Path,
        *,
        label: str,
    ) -> tuple[str, tuple[int, int, int, int]]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError as exc:
            raise KnowledgeIndexBuildError(
                f"{label} must be a readable regular file"
            ) from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise KnowledgeIndexBuildError(f"{label} must be a regular file")
            digest = hashlib.sha256()
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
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
                raise KnowledgeIndexBuildError(f"{label} changed while hashing")
            KnowledgeIndexService._require_path_identity(
                path,
                identity,
                label=label,
            )
            return digest.hexdigest(), identity
        finally:
            os.close(descriptor)

    @staticmethod
    def _require_path_identity(
        path: Path,
        identity: tuple[int, int, int, int],
        *,
        label: str,
    ) -> None:
        try:
            metadata = os.stat(path, follow_symlinks=False)
        except OSError as exc:
            raise KnowledgeIndexBuildError(f"{label} path is unavailable") from exc
        if not stat.S_ISREG(metadata.st_mode) or identity != (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        ):
            raise KnowledgeIndexBuildError(f"{label} path changed during verification")

    @staticmethod
    def _counts(
        sources: list[SourceMetadata],
        segments: dict[tuple[str, str], ExtractedSegment],
        cards: list[_LoadedCard],
    ) -> dict[str, int]:
        per_type = {
            KnowledgeItemType.PAPER_PROFILE: 0,
            KnowledgeItemType.METHOD_CARD: 0,
            KnowledgeItemType.SECTION_PATTERN_CARD: 0,
            KnowledgeItemType.REVIEW_RUBRIC_CARD: 0,
        }
        for card in cards:
            per_type[card.item_type] += 1
        return {
            "sources": len(sources),
            "segments": len(segments),
            "paper_profiles": per_type[KnowledgeItemType.PAPER_PROFILE],
            "method_cards": per_type[KnowledgeItemType.METHOD_CARD],
            "section_pattern_cards": per_type[KnowledgeItemType.SECTION_PATTERN_CARD],
            "review_rubric_cards": per_type[KnowledgeItemType.REVIEW_RUBRIC_CARD],
            "cards": len(cards),
        }

    @staticmethod
    def _card_id(card: KnowledgeCard) -> str:
        if isinstance(card, PaperProfile):
            return card.paper_id
        return card.card_id

    @staticmethod
    def _card_source_refs(card: KnowledgeCard) -> list[SourceLocator]:
        if isinstance(card, PaperProfile):
            return [
                locator
                for section in card.section_map
                for locator in section.source_locators
            ]
        return list(card.source_refs)

    @staticmethod
    def _card_source_ids(
        card: KnowledgeCard,
        source_refs: list[SourceLocator],
    ) -> list[str]:
        source_ids = [ref.source_id for ref in source_refs]
        if isinstance(card, PaperProfile):
            source_ids.extend(card.source_ids)
        return sorted(set(source_ids))

    @classmethod
    def _card_index_fields(
        cls,
        card: KnowledgeCard,
        source_refs: list[SourceLocator],
    ) -> dict[str, object]:
        if isinstance(card, PaperProfile):
            contest = card.contest.upper()
            corpus = (
                Corpus.CUMCM
                if contest == "CUMCM"
                else Corpus.MCM_ICM
                if contest in {"MCM", "ICM"}
                else Corpus.OPEN_MODELING
            )
            return {
                "title": card.paper_id,
                "confidence": "verified_profile",
                "contest_profiles": [corpus.value],
                "model_families": sorted(
                    {task for subproblem in card.subproblems for task in subproblem.task_types}
                ),
                "problem_signals": card.problem_signals,
                "required_inputs": [],
                "allowed_uses": [RetrievalPurpose.PROBLEM_TAXONOMY.value],
                "source_ids": cls._card_source_ids(card, source_refs),
            }
        if isinstance(card, MethodCard):
            return {
                "title": card.title,
                "confidence": card.confidence,
                "contest_profiles": [item.value for item in card.contest_profiles],
                "model_families": card.model_families,
                "problem_signals": card.problem_signals,
                "required_inputs": card.required_inputs,
                "allowed_uses": [item.value for item in card.allowed_uses],
                "source_ids": cls._card_source_ids(card, source_refs),
            }
        if isinstance(card, SectionPatternCard):
            return {
                "title": card.purpose,
                "confidence": "verified_pattern",
                "contest_profiles": [item.value for item in card.contest_profiles],
                "model_families": [],
                "problem_signals": [card.section_type],
                "required_inputs": card.required_inputs,
                "allowed_uses": [item.value for item in card.allowed_uses],
                "source_ids": cls._card_source_ids(card, source_refs),
            }
        if isinstance(card, ReviewRubricCard):
            return {
                "title": card.title,
                "confidence": "verified_rubric",
                "contest_profiles": [item.value for item in card.contest_profiles],
                "model_families": card.model_families,
                "problem_signals": [card.failure_condition],
                "required_inputs": card.required_evidence,
                "allowed_uses": [item.value for item in card.allowed_uses],
                "source_ids": cls._card_source_ids(card, source_refs),
            }
        raise TypeError(f"unsupported knowledge card type: {type(card)!r}")

    @classmethod
    def _flatten_strings(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [part for item in value for part in cls._flatten_strings(item)]
        if isinstance(value, dict):
            return [part for item in value.values() for part in cls._flatten_strings(item)]
        return []

    @staticmethod
    def _json_text(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _json_bytes(cls, value: object) -> bytes:
        return (cls._json_text(value) + "\n").encode("utf-8")

    @staticmethod
    def _validate_version(index_version: str) -> None:
        if not _INDEX_VERSION_RE.fullmatch(index_version):
            raise KnowledgeIndexBuildError(f"unsafe index version: {index_version}")
