from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.candidates import CandidateStore, CandidateStoreError
from agent_app.knowledge.contracts import (
    AccessScope,
    ExtractionStatus,
    MethodCard,
    PaperProfile,
    ReviewRubricCard,
    RightsStatus,
    SectionPatternCard,
    SourceMetadata,
    VerificationStatus,
)
from agent_app.knowledge.licensing import LicenseReviewError, LicenseReviewService
from agent_app.knowledge.pilot_contracts import (
    CorpusSnapshot,
    LicenseReviewEvent,
    SourceLifecycleState,
)
from agent_app.knowledge.registry import SourceRegistry, SourceRegistryError


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_MAX_SNAPSHOT_BYTES = 1024 * 1024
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


class SnapshotBuildError(RuntimeError):
    pass


class SnapshotRightsError(SnapshotBuildError):
    pass


def _process_lock_for(path: Path) -> threading.RLock:
    key = str(path.absolute())
    with _PROCESS_LOCKS_GUARD:
        return _PROCESS_LOCKS.setdefault(key, threading.RLock())


class CorpusSnapshotService:
    def __init__(
        self,
        knowledge_root: Path | str,
        *,
        candidates: CandidateStore,
        licenses: LicenseReviewService,
        registry: SourceRegistry,
    ) -> None:
        self.knowledge_root = Path(knowledge_root).absolute()
        self.candidates = candidates
        self.licenses = licenses
        self.registry = registry
        self.snapshots_dir = self.knowledge_root / "registry" / "snapshots"
        for service_name, service in (
            ("candidates", candidates),
            ("licenses", licenses),
            ("registry", registry),
        ):
            service_root_value = getattr(service, "knowledge_root", None)
            if service_root_value is None:
                delegate = getattr(service, "service", None)
                service_root_value = getattr(delegate, "knowledge_root", "")
            service_root = Path(service_root_value).resolve()
            if service_root != self.knowledge_root.resolve():
                raise ValueError(f"{service_name} must use the snapshot knowledge root")

    def create(
        self,
        *,
        snapshot_id: str,
        source_ids: list[str],
        created_by: str,
        purpose: str,
    ) -> CorpusSnapshot:
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(not isinstance(source_id, str) for source_id in source_ids)
            or source_ids != sorted(source_ids)
            or len(source_ids) != len(set(source_ids))
        ):
            raise SnapshotBuildError("source_ids must be unique and sorted")
        with self._snapshot_directory_descriptor() as snapshots_descriptor:
            with self._snapshot_lock(snapshots_descriptor):
                json_name, digest_name = self._snapshot_names(snapshot_id)
                self._recover_orphan_digest(
                    snapshots_descriptor,
                    json_name,
                    digest_name,
                )
                if self._entry_exists(
                    snapshots_descriptor,
                    json_name,
                ) or self._entry_exists(snapshots_descriptor, digest_name):
                    raise SnapshotBuildError(
                        f"snapshot already exists: {snapshot_id}"
                    )

                preliminary = [
                    self._load_source(source_id) for source_id in source_ids
                ]
                with self._approved_reviews(preliminary) as reviews:
                    sources = [
                        self._validate_source(source, reviews[source.candidate_id])
                        for source in preliminary
                    ]
                    try:
                        snapshot = CorpusSnapshot(
                            snapshot_id=snapshot_id,
                            source_ids=source_ids,
                            source_hashes={
                                source.source_id: source.sha256 for source in sources
                            },
                            license_review_ids={
                                source.source_id: source.license_review_id
                                for source in sources
                            },
                            created_by=created_by,
                            created_at=datetime.now()
                            .astimezone()
                            .replace(microsecond=0)
                            .isoformat(),
                            purpose=purpose,
                        )
                    except (TypeError, ValueError) as exc:
                        raise SnapshotBuildError(
                            f"invalid snapshot request: {exc}"
                        ) from exc
                    snapshot_bytes = self._json_bytes(to_json_dict(snapshot))
                    digest = (
                        hashlib.sha256(snapshot_bytes).hexdigest().encode("ascii")
                        + b"\n"
                    )
                    self._revalidate_commit_sources(sources, reviews)
                    self._publish_snapshot_pair(
                        snapshots_descriptor,
                        json_name,
                        digest_name,
                        snapshot_bytes,
                        digest,
                    )
                    return snapshot

    def _revalidate_commit_sources(
        self,
        sources: list[SourceMetadata],
        reviews: dict[str, LicenseReviewEvent],
    ) -> None:
        for source in sources:
            current = self._load_source(source.source_id)
            if to_json_dict(current) != to_json_dict(source):
                raise SnapshotBuildError(
                    f"source {source.source_id} changed before snapshot commit"
                )
            try:
                state = self.candidates.current_state(source.candidate_id)
            except CandidateStoreError as exc:
                raise SnapshotBuildError(str(exc)) from exc
            if state != SourceLifecycleState.APPROVED_FOR_INDEX:
                raise SnapshotBuildError(
                    f"source {source.source_id} is not approved for index"
                )
            self._validate_source_review(source, reviews[source.candidate_id])

    @contextmanager
    def _approved_reviews(
        self,
        sources: list[SourceMetadata],
    ) -> Iterator[dict[str, LicenseReviewEvent]]:
        guard = getattr(self.licenses, "current_approved_review_guard", None)
        if not callable(guard):
            raise SnapshotBuildError(
                "license service must expose current approved review guards"
            )
        try:
            with ExitStack() as review_guards:
                reviews = {
                    candidate_id: review_guards.enter_context(
                        guard(candidate_id)
                    )
                    for candidate_id in sorted(
                        {source.candidate_id for source in sources}
                    )
                }
                yield reviews
        except LicenseReviewError as exc:
            raise SnapshotRightsError(str(exc)) from exc

    def load(
        self,
        snapshot_id: str,
        *,
        expected_sha256: str | None = None,
    ) -> CorpusSnapshot:
        with self._snapshot_directory_descriptor() as snapshots_descriptor:
            with self._snapshot_lock(snapshots_descriptor):
                json_name, digest_name = self._snapshot_names(snapshot_id)
                self._recover_orphan_digest(
                    snapshots_descriptor,
                    json_name,
                    digest_name,
                )
                snapshot, snapshot_bytes = self._read_and_verify(
                    snapshots_descriptor,
                    snapshot_id,
                )
                self._validate_expected_digest(
                    snapshot_id,
                    snapshot_bytes,
                    expected_sha256,
                )
                return snapshot

    @contextmanager
    def load_for_index(
        self,
        snapshot_id: str,
        *,
        expected_sha256: str | None = None,
    ) -> Iterator[CorpusSnapshot]:
        """Load an immutable snapshot and hold current rights guards through its use."""
        with self._snapshot_directory_descriptor() as snapshots_descriptor:
            with self._snapshot_lock(snapshots_descriptor):
                json_name, digest_name = self._snapshot_names(snapshot_id)
                self._recover_orphan_digest(
                    snapshots_descriptor,
                    json_name,
                    digest_name,
                )
                snapshot, snapshot_bytes = self._read_and_verify(
                    snapshots_descriptor,
                    snapshot_id,
                )
                self._validate_expected_digest(
                    snapshot_id,
                    snapshot_bytes,
                    expected_sha256,
                )
                sources = [
                    self._load_source(source_id) for source_id in snapshot.source_ids
                ]
                with self._approved_reviews(sources) as reviews:
                    self._validate_loaded_snapshot(snapshot, sources, reviews)
                    yield snapshot

    @staticmethod
    def _validate_expected_digest(
        snapshot_id: str,
        snapshot_bytes: bytes,
        expected_sha256: str | None,
    ) -> None:
        if expected_sha256 is None:
            return
        if not _SHA256_RE.fullmatch(expected_sha256):
            raise SnapshotBuildError("expected snapshot digest is invalid")
        actual_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()
        if actual_sha256 != expected_sha256:
            raise SnapshotBuildError(
                "snapshot digest does not match expected hash: " f"{snapshot_id}"
            )

    def _validate_loaded_snapshot(
        self,
        snapshot: CorpusSnapshot,
        sources: list[SourceMetadata],
        reviews: dict[str, LicenseReviewEvent],
    ) -> None:
        for source in sources:
            try:
                self.candidates.get(source.candidate_id)
                state = self.candidates.current_state(source.candidate_id)
            except CandidateStoreError as exc:
                raise SnapshotBuildError(str(exc)) from exc
            if state != SourceLifecycleState.APPROVED_FOR_INDEX:
                raise SnapshotBuildError(
                    f"source {source.source_id} is not approved for index"
                )
            if snapshot.source_hashes[source.source_id] != source.sha256:
                raise SnapshotBuildError(
                    f"source {source.source_id} hash does not match snapshot"
                )
            review = reviews[source.candidate_id]
            if snapshot.license_review_ids[source.source_id] != review.review_id:
                raise SnapshotBuildError(
                    f"source {source.source_id} current review does not match snapshot"
                )
            self._validate_source(source, review)


    def _load_source(self, source_id: str) -> SourceMetadata:
        try:
            source = self.registry.get(source_id)
        except SourceRegistryError as exc:
            raise SnapshotBuildError(str(exc)) from exc
        if not source.candidate_id:
            raise SnapshotBuildError(f"source {source_id} has no candidate provenance")
        return source

    def _validate_source(
        self,
        source: SourceMetadata,
        review: LicenseReviewEvent,
    ) -> SourceMetadata:
        source_id = source.source_id
        try:
            state = self.candidates.current_state(source.candidate_id)
        except CandidateStoreError as exc:
            raise SnapshotBuildError(str(exc)) from exc
        if state != SourceLifecycleState.APPROVED_FOR_INDEX:
            raise SnapshotBuildError(f"source {source_id} is not approved for index")
        if (
            source.rights_status != RightsStatus.APPROVED_FULL_TEXT
            or source.access_scope != AccessScope.GLOBAL_READ_ONLY
            or source.extraction_status != ExtractionStatus.VERIFIED
        ):
            raise SnapshotBuildError(
                f"source {source_id} is not an approved global verified source"
            )
        self._validate_source_review(source, review)
        if not self._has_approved_card(source.source_id):
            raise SnapshotBuildError(f"source {source_id} has no approved card artifacts")
        return source

    @staticmethod
    def _validate_source_review(
        source: SourceMetadata,
        review: LicenseReviewEvent,
    ) -> None:
        if (
            source.license_review_id != review.review_id
            or source.license_evidence_sha256 != review.evidence.evidence_text_sha256
        ):
            raise SnapshotBuildError(
                f"source {source.source_id} license provenance does not match current review"
            )

    def _has_approved_card(self, source_id: str) -> bool:
        locations: tuple[tuple[str, type], ...] = (
            ("paper_profiles", PaperProfile),
            ("method_cards", MethodCard),
            ("section_cards", SectionPatternCard),
            ("review_cards", ReviewRubricCard),
        )
        for directory_name, card_type in locations:
            directory = self.knowledge_root / "distilled" / directory_name
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.json")):
                try:
                    payload = json.loads(
                        self._read_regular_path(path).decode("utf-8")
                    )
                    card = from_json_dict(card_type, payload)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    continue
                if card.verification_status != VerificationStatus.APPROVED:
                    continue
                if source_id in self._card_source_ids(card):
                    return True
        return False

    @staticmethod
    def _card_source_ids(
        card: PaperProfile | MethodCard | SectionPatternCard | ReviewRubricCard,
    ) -> set[str]:
        if isinstance(card, PaperProfile):
            return {
                *card.source_ids,
                *(
                    locator.source_id
                    for section in card.section_map
                    for locator in section.source_locators
                ),
            }
        return {locator.source_id for locator in card.source_refs}

    def _read_and_verify(
        self,
        snapshots_descriptor: int,
        snapshot_id: str,
    ) -> tuple[CorpusSnapshot, bytes]:
        json_name, digest_name = self._snapshot_names(snapshot_id)
        try:
            snapshot_bytes, snapshot_identity = self._read_regular_at(
                snapshots_descriptor,
                json_name,
            )
            digest_bytes, digest_identity = self._read_regular_at(
                snapshots_descriptor,
                digest_name,
            )
            stored_digest = digest_bytes.decode("ascii").strip()
            self._require_entry_identity(
                snapshots_descriptor,
                json_name,
                snapshot_identity,
            )
            self._require_entry_identity(
                snapshots_descriptor,
                digest_name,
                digest_identity,
            )
        except (OSError, UnicodeDecodeError) as exc:
            raise SnapshotBuildError(
                f"unable to read immutable snapshot {snapshot_id}: {exc}"
            ) from exc
        actual_digest = hashlib.sha256(snapshot_bytes).hexdigest()
        if not _SHA256_RE.fullmatch(stored_digest) or stored_digest != actual_digest:
            raise SnapshotBuildError(f"snapshot digest mismatch: {snapshot_id}")
        try:
            snapshot = from_json_dict(
                CorpusSnapshot,
                json.loads(snapshot_bytes.decode("utf-8")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise SnapshotBuildError(f"invalid snapshot {snapshot_id}: {exc}") from exc
        if snapshot.snapshot_id != snapshot_id:
            raise SnapshotBuildError("snapshot_id does not match snapshot filename")
        return snapshot, snapshot_bytes

    @staticmethod
    def _snapshot_names(snapshot_id: str) -> tuple[str, str]:
        if not isinstance(snapshot_id, str) or not _SNAPSHOT_ID_RE.fullmatch(snapshot_id):
            raise SnapshotBuildError("snapshot_id must be a non-empty identifier")
        return f"{snapshot_id}.json", f"{snapshot_id}.sha256"

    @contextmanager
    def _snapshot_directory_descriptor(self) -> Iterator[int]:
        if not _SECURE_DIR_FD_SUPPORTED:
            raise SnapshotBuildError(
                "secure snapshot persistence is unavailable on this platform"
            )
        self.knowledge_root.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current = os.open(self.knowledge_root, flags)
            descriptors.append(current)
            for part in ("registry", "snapshots"):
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
            raise SnapshotBuildError(
                "snapshot directory must be a regular directory"
            ) from exc
        try:
            yield descriptors[-1]
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @contextmanager
    def _snapshot_lock(self, snapshots_descriptor: int) -> Iterator[None]:
        lock_name = ".snapshot-publication.lock"
        with _process_lock_for(self.snapshots_dir / lock_name):
            descriptor = os.open(
                lock_name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=snapshots_descriptor,
            )
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise SnapshotBuildError("snapshot lock must be a regular file")
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def _recover_orphan_digest(
        self,
        snapshots_descriptor: int,
        json_name: str,
        digest_name: str,
    ) -> None:
        json_exists = self._entry_exists(snapshots_descriptor, json_name)
        digest_exists = self._entry_exists(snapshots_descriptor, digest_name)
        if digest_exists and not json_exists:
            metadata = os.stat(
                digest_name,
                dir_fd=snapshots_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(metadata.st_mode):
                raise SnapshotBuildError(
                    "orphan snapshot digest is not a regular file"
                )
            os.unlink(digest_name, dir_fd=snapshots_descriptor)
            os.fsync(snapshots_descriptor)

    def _publish_snapshot_pair(
        self,
        snapshots_descriptor: int,
        json_name: str,
        digest_name: str,
        snapshot_bytes: bytes,
        digest_bytes: bytes,
    ) -> None:
        self._write_new_regular_file(
            snapshots_descriptor,
            digest_name,
            digest_bytes,
        )
        try:
            self._write_new_regular_file(
                snapshots_descriptor,
                json_name,
                snapshot_bytes,
            )
        except Exception:
            try:
                os.unlink(digest_name, dir_fd=snapshots_descriptor)
                os.fsync(snapshots_descriptor)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _entry_exists(directory_descriptor: int, name: str) -> bool:
        try:
            os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    @classmethod
    def _read_regular_path(cls, path: Path) -> bytes:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            content, identity = cls._read_bounded_descriptor(descriptor, path.name)
            metadata = os.stat(path, follow_symlinks=False)
            if identity != cls._identity_from_stat(metadata):
                raise SnapshotBuildError(f"{path.name} changed while reading")
            return content
        finally:
            os.close(descriptor)

    @classmethod
    def _read_regular_at(
        cls,
        directory_descriptor: int,
        name: str,
    ) -> tuple[bytes, tuple[int, int, int, int]]:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=directory_descriptor,
        )
        try:
            content, identity = cls._read_bounded_descriptor(descriptor, name)
            cls._require_entry_identity(directory_descriptor, name, identity)
            return content, identity
        finally:
            os.close(descriptor)

    @classmethod
    def _read_bounded_descriptor(
        cls,
        descriptor: int,
        name: str,
    ) -> tuple[bytes, tuple[int, int, int, int]]:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SnapshotBuildError(f"{name} is not a regular file")
        if before.st_size > _MAX_SNAPSHOT_BYTES:
            raise SnapshotBuildError(f"{name} exceeds the bounded byte limit")
        identity = cls._identity_from_stat(before)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(
                descriptor,
                min(64 * 1024, _MAX_SNAPSHOT_BYTES + 1 - total),
            )
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_SNAPSHOT_BYTES:
                raise SnapshotBuildError(
                    f"{name} exceeds the bounded byte limit"
                )
            chunks.append(chunk)
        if identity != cls._identity_from_stat(os.fstat(descriptor)):
            raise SnapshotBuildError(f"{name} changed while reading")
        return b"".join(chunks), identity

    @classmethod
    def _require_entry_identity(
        cls,
        directory_descriptor: int,
        name: str,
        identity: tuple[int, int, int, int],
    ) -> None:
        metadata = os.stat(
            name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
        if not stat.S_ISREG(metadata.st_mode) or identity != cls._identity_from_stat(
            metadata
        ):
            raise SnapshotBuildError(f"{name} changed while reading")

    @staticmethod
    def _identity_from_stat(
        metadata: os.stat_result,
    ) -> tuple[int, int, int, int]:
        return (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        )

    @staticmethod
    def _write_new_regular_file(
        snapshots_descriptor: int,
        name: str,
        content: bytes,
    ) -> None:
        temp_name = f".{name}.{uuid4().hex}.tmp"
        descriptor = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=snapshots_descriptor,
        )
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise SnapshotBuildError(f"{name} is not a regular file")
            offset = 0
            while offset < len(content):
                written = os.write(descriptor, content[offset:])
                if written <= 0:
                    raise SnapshotBuildError(
                        f"failed to write immutable snapshot {name}"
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
                    src_dir_fd=snapshots_descriptor,
                    dst_dir_fd=snapshots_descriptor,
                    follow_symlinks=False,
                )
            except FileExistsError as exc:
                raise SnapshotBuildError(
                    f"immutable snapshot already exists: {name}"
                ) from exc
            os.fsync(snapshots_descriptor)
        finally:
            try:
                os.unlink(temp_name, dir_fd=snapshots_descriptor)
            except FileNotFoundError:
                pass
            os.fsync(snapshots_descriptor)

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
