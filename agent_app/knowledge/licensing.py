from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlsplit
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX platforms
    fcntl = None

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.knowledge.candidates import (
    CandidateStore,
    CandidateTransitionRequest,
)
from agent_app.knowledge.pilot_contracts import (
    LicenseAssessment,
    LicenseDisposition,
    LicenseEvidence,
    LicenseId,
    LicenseReviewEvent,
    OpenSourceCandidate,
    SourceLifecycleState,
)
from agent_app.knowledge.registry import SourceRegistry


GLOBAL_FULL_TEXT_LICENSES = frozenset(
    {
        LicenseId.CC_BY_4_0,
        LicenseId.CC_BY_SA_4_0,
        LicenseId.CC0_1_0,
        LicenseId.PUBLIC_DOMAIN,
        LicenseId.EQUIVALENT_OPEN,
    }
)
METADATA_ONLY_LICENSES = frozenset(
    {
        LicenseId.CC_BY_NC,
        LicenseId.PROPRIETARY,
        LicenseId.UNKNOWN,
    }
)
REJECTED_DERIVATIVE_LICENSES = frozenset(
    {
        LicenseId.CC_BY_ND,
        LicenseId.CC_BY_NC_ND,
    }
)

REQUIRED_GLOBAL_USES = frozenset(
    {
        "download",
        "extract",
        "distill",
        "index",
        "generate_attributed_derivative",
    }
)
ATTRIBUTION_LICENSES = frozenset(
    {LicenseId.CC_BY_4_0, LicenseId.CC_BY_SA_4_0}
)
LICENSE_AUTHORITY_HOSTS = frozenset(
    {
        "creativecommons.org",
        "spdx.org",
        "rightsstatements.org",
        "opensource.org",
    }
)
RESERVED_REVIEWER_PREFIXES = ("model:", "agent:", "worker:", "system:")

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_EVIDENCE_BYTES = 1_000_000
_MAX_REVIEW_LOG_BYTES = 64_000_000
_MAX_REVIEW_LINE_BYTES = 2_000_000
_SECURE_DIR_FD_SUPPORTED = (
    os.name == "posix"
    and fcntl is not None
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "link")
    and os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.link in os.supports_dir_fd
    and os.link in os.supports_follow_symlinks
)

_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


class LicenseReviewError(RuntimeError):
    pass


@dataclass(frozen=True)
class LicenseApprovalRequest:
    candidate_id: str
    license_id: LicenseId
    reviewer_id: str
    evidence: LicenseEvidence
    reason: str
    legal_approval_reference: str = ""


@dataclass(frozen=True)
class _PreparedApproval:
    request: LicenseApprovalRequest
    candidate: OpenSourceCandidate
    state: SourceLifecycleState
    evidence: LicenseEvidence


@dataclass(frozen=True)
class _ReviewLogSnapshot:
    size: int
    existed: bool


def normalize_license_hint(value: str) -> str:
    if type(value) is not str:
        raise ValueError("license hint must be a string")
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    normalized = " ".join(normalized.split())
    return normalized.rstrip("/")


def _aliases() -> dict[str, LicenseId]:
    aliases: dict[str, LicenseId] = {}

    def register(license_id: LicenseId, *values: str) -> None:
        for value in (license_id.value, *values):
            aliases[normalize_license_hint(value)] = license_id

    register(
        LicenseId.CC_BY_4_0,
        "CC-BY-4.0",
        "CC BY 4.0",
        "https://creativecommons.org/licenses/by/4.0/",
    )
    register(
        LicenseId.CC_BY_SA_4_0,
        "CC-BY-SA-4.0",
        "CC BY-SA 4.0",
        "https://creativecommons.org/licenses/by-sa/4.0/",
    )
    register(
        LicenseId.CC0_1_0,
        "CC0-1.0",
        "CC0 1.0",
        "https://creativecommons.org/publicdomain/zero/1.0/",
    )
    register(
        LicenseId.PUBLIC_DOMAIN,
        "public domain",
        "https://creativecommons.org/publicdomain/mark/1.0/",
    )
    register(LicenseId.EQUIVALENT_OPEN, "equivalent open")
    register(
        LicenseId.CC_BY_NC,
        "CC-BY-NC",
        "CC-BY-NC-4.0",
        "CC BY-NC 4.0",
        "https://creativecommons.org/licenses/by-nc/4.0/",
    )
    register(
        LicenseId.CC_BY_ND,
        "CC-BY-ND",
        "CC-BY-ND-4.0",
        "CC BY-ND 4.0",
        "https://creativecommons.org/licenses/by-nd/4.0/",
    )
    register(
        LicenseId.CC_BY_NC_ND,
        "CC-BY-NC-ND",
        "CC-BY-NC-ND-4.0",
        "CC BY-NC-ND 4.0",
        "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    )
    register(LicenseId.PROPRIETARY, "all rights reserved")
    register(LicenseId.UNKNOWN, "noassertion")
    return aliases


LICENSE_ALIASES = _aliases()


class LicensePolicy:
    def detect(self, license_hint: str) -> LicenseId:
        normalized = normalize_license_hint(license_hint)
        return LICENSE_ALIASES.get(normalized, LicenseId.UNKNOWN)

    def assess(self, candidate: OpenSourceCandidate) -> LicenseAssessment:
        if not isinstance(candidate, OpenSourceCandidate):
            raise ValueError("candidate must be an OpenSourceCandidate")
        license_id = self.detect(candidate.license_hint)
        if license_id in GLOBAL_FULL_TEXT_LICENSES:
            disposition = LicenseDisposition.MANUAL_REVIEW_REQUIRED
            reasons = ["machine hint is compatible but cannot approve full text"]
        elif license_id in REJECTED_DERIVATIVE_LICENSES:
            disposition = LicenseDisposition.REJECTED
            reasons = ["no-derivatives terms are incompatible with distilled cards"]
        else:
            disposition = LicenseDisposition.METADATA_ONLY
            reasons = ["license is non-commercial, proprietary, or unknown"]
        return LicenseAssessment(
            candidate_id=candidate.candidate_id,
            detected_license=license_id,
            recommended_disposition=disposition,
            policy_reasons=reasons,
            requires_human_review=True,
        )


class LicenseReviewService:
    def __init__(
        self,
        knowledge_root: Path | str,
        candidate_store: CandidateStore,
        policy: LicensePolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.knowledge_root = Path(knowledge_root).resolve()
        if not isinstance(candidate_store, CandidateStore):
            raise ValueError("candidate_store must be a CandidateStore")
        if policy is not None and not isinstance(policy, LicensePolicy):
            raise ValueError("policy must be a LicensePolicy")
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable")
        self.candidate_store = candidate_store
        self.policy = policy or LicensePolicy()
        self.clock = clock or (lambda: datetime.now().astimezone())
        self.source_registry = SourceRegistry(self.knowledge_root)
        self.licenses_dir = self.knowledge_root / "licenses"
        self.evidence_dir = self.licenses_dir / "evidence"
        self.reviews_path = self.licenses_dir / "reviews.jsonl"
        self._lock_path = self.licenses_dir / ".license-review.lock"
        lock_key = str(self._lock_path)
        with _PROCESS_LOCKS_GUARD:
            self._process_lock = _PROCESS_LOCKS.setdefault(
                lock_key,
                threading.RLock(),
            )

    def record_review(
        self,
        *,
        candidate_id: str,
        decision: LicenseDisposition,
        license_id: LicenseId,
        reviewer_id: str,
        evidence: LicenseEvidence,
        reason: str,
        legal_approval_reference: str = "",
    ) -> LicenseReviewEvent:
        candidate = self._validate_review_request(
            candidate_id=candidate_id,
            decision=decision,
            license_id=license_id,
            reviewer_id=reviewer_id,
            evidence=evidence,
            reason=reason,
            legal_approval_reference=legal_approval_reference,
        )
        validated_evidence = self._revalidate_evidence(evidence)
        self._validate_evidence_authority(candidate, validated_evidence)
        self._validate_decision(
            decision=decision,
            license_id=license_id,
            evidence=validated_evidence,
        )

        with self._license_lock(exclusive=True) as licenses_descriptor:
            events = self._read_events_locked(licenses_descriptor)
            latest = next(
                (
                    event
                    for event in reversed(events)
                    if event.candidate_id == candidate_id
                ),
                None,
            )
            if latest is not None and self._matches_request(
                latest,
                decision=decision,
                license_id=license_id,
                reviewer_id=reviewer_id,
                evidence=validated_evidence,
                reason=reason,
                legal_approval_reference=legal_approval_reference,
            ):
                event = latest
            else:
                self._validate_candidate_state(candidate_id, decision)
                reviewed_at = self._reviewed_at()
                event = self._new_event(
                    candidate_id=candidate_id,
                    decision=decision,
                    license_id=license_id,
                    reviewer_id=reviewer_id,
                    reviewed_at=reviewed_at,
                    evidence=validated_evidence,
                    reason=reason,
                    legal_approval_reference=legal_approval_reference,
                )
                self._write_evidence(licenses_descriptor, validated_evidence)
                self._append_event(licenses_descriptor, event)
            try:
                self._apply_review(event)
            except Exception as exc:
                raise LicenseReviewError(
                    f"license review {event.review_id} was recorded but reconciliation "
                    f"failed: {exc}"
                ) from exc
        return event

    def record_approvals(
        self,
        requests: list[LicenseApprovalRequest],
    ) -> list[LicenseReviewEvent]:
        if not isinstance(requests, list):
            raise LicenseReviewError(
                "requests must be a list of LicenseApprovalRequest values"
            )
        if not requests:
            raise LicenseReviewError("approval batch must not be empty")

        candidate_ids: list[str] = []
        seen_candidate_ids: set[str] = set()
        for index, request in enumerate(requests, start=1):
            if not isinstance(request, LicenseApprovalRequest):
                raise LicenseReviewError(
                    f"requests[{index}] must be a LicenseApprovalRequest"
                )
            self._validate_review_fields(
                candidate_id=request.candidate_id,
                decision=LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
                license_id=request.license_id,
                reviewer_id=request.reviewer_id,
                evidence=request.evidence,
                reason=request.reason,
                legal_approval_reference=request.legal_approval_reference,
            )
            if request.candidate_id in seen_candidate_ids:
                raise LicenseReviewError(
                    "duplicate candidate_id in approval batch: "
                    f"{request.candidate_id}"
                )
            seen_candidate_ids.add(request.candidate_id)
            candidate_ids.append(request.candidate_id)

        try:
            inspections = self.candidate_store.inspect_many(candidate_ids)
        except Exception as exc:
            raise LicenseReviewError(str(exc)) from exc

        prepared: list[_PreparedApproval] = []
        for request, inspection in zip(requests, inspections, strict=True):
            evidence = self._revalidate_evidence(request.evidence)
            self._validate_evidence_authority(inspection.candidate, evidence)
            self._validate_decision(
                decision=LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
                license_id=request.license_id,
                evidence=evidence,
            )
            self._validate_candidate_state_value(
                request.candidate_id,
                inspection.state,
                LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
            )
            prepared.append(
                _PreparedApproval(
                    request=request,
                    candidate=inspection.candidate,
                    state=inspection.state,
                    evidence=evidence,
                )
            )

        with self._license_lock(exclusive=True) as licenses_descriptor:
            existing_events = self._read_events_locked(licenses_descriptor)
            latest_by_candidate = {
                event.candidate_id: event for event in existing_events
            }
            reviewed_at = self._reviewed_at()
            results: list[LicenseReviewEvent] = []
            new_events: list[LicenseReviewEvent] = []
            for item in prepared:
                request = item.request
                latest = latest_by_candidate.get(request.candidate_id)
                if latest is not None:
                    if not self._matches_request(
                        latest,
                        decision=LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
                        license_id=request.license_id,
                        reviewer_id=request.reviewer_id,
                        evidence=item.evidence,
                        reason=request.reason,
                        legal_approval_reference=request.legal_approval_reference,
                    ):
                        raise LicenseReviewError(
                            "conflicting current review for candidate "
                            f"{request.candidate_id}"
                        )
                    event = latest
                else:
                    event = self._new_event(
                        candidate_id=request.candidate_id,
                        decision=LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE,
                        license_id=request.license_id,
                        reviewer_id=request.reviewer_id,
                        reviewed_at=reviewed_at,
                        evidence=item.evidence,
                        reason=request.reason,
                        legal_approval_reference=request.legal_approval_reference,
                    )
                    new_events.append(event)
                    latest_by_candidate[event.candidate_id] = event
                results.append(event)

            review_snapshot = self._snapshot_review_log(licenses_descriptor)
            evidence_existed = {
                event.evidence.evidence_text_sha256: self._evidence_file_exists(
                    licenses_descriptor,
                    event.evidence.evidence_text_sha256,
                )
                for event in new_events
            }
            try:
                written_evidence: set[str] = set()
                for event in new_events:
                    evidence_sha256 = event.evidence.evidence_text_sha256
                    if evidence_sha256 in written_evidence:
                        continue
                    self._write_evidence(licenses_descriptor, event.evidence)
                    written_evidence.add(evidence_sha256)
                for event in new_events:
                    self._append_event(licenses_descriptor, event)

                transitions = [
                    CandidateTransitionRequest(
                        candidate_id=event.candidate_id,
                        state=(
                            SourceLifecycleState.APPROVED_FULL_TEXT_CANDIDATE
                        ),
                        actor=event.reviewer_id,
                        reason=event.reason,
                        input_sha256=hashlib.sha256(
                            self._canonical_json_bytes(to_json_dict(event))
                        ).hexdigest(),
                    )
                    for item, event in zip(prepared, results, strict=True)
                    if item.state == SourceLifecycleState.LICENSE_REVIEW_REQUIRED
                ]
                if transitions:
                    self.candidate_store.transition_many(transitions)
            except Exception as exc:
                rollback_errors = self._rollback_approval_batch(
                    licenses_descriptor,
                    review_snapshot=review_snapshot,
                    evidence_existed=evidence_existed,
                )
                detail = (
                    "; rollback errors: " + "; ".join(rollback_errors)
                    if rollback_errors
                    else ""
                )
                raise LicenseReviewError(
                    f"license approval batch failed: {exc}{detail}"
                ) from exc
            return results

    def history(self, candidate_id: str) -> list[LicenseReviewEvent]:
        self._require_identifier(candidate_id, "candidate_id")
        with self._license_lock(exclusive=False) as licenses_descriptor:
            events = self._read_events_locked(licenses_descriptor)
        return [event for event in events if event.candidate_id == candidate_id]

    def latest_review(self, candidate_id: str) -> LicenseReviewEvent:
        events = self.history(candidate_id)
        if not events:
            raise LicenseReviewError(f"candidate {candidate_id} has no license review")
        return events[-1]

    def latest_approved_review(self, candidate_id: str) -> LicenseReviewEvent:
        self._require_identifier(candidate_id, "candidate_id")
        with self._license_lock(exclusive=False) as licenses_descriptor:
            return self._latest_approved_review_locked(
                candidate_id,
                licenses_descriptor,
            )

    @contextmanager
    def current_approved_review_guard(
        self,
        candidate_id: str,
    ) -> Iterator[LicenseReviewEvent]:
        self._require_identifier(candidate_id, "candidate_id")
        with self._license_lock(exclusive=False) as licenses_descriptor:
            yield self._latest_approved_review_locked(
                candidate_id,
                licenses_descriptor,
            )

    def _latest_approved_review_locked(
        self,
        candidate_id: str,
        licenses_descriptor: int,
    ) -> LicenseReviewEvent:
        events = [
            event
            for event in self._read_events_locked(licenses_descriptor)
            if event.candidate_id == candidate_id
        ]
        if not events or (
            events[-1].decision
            != LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE
        ):
            raise LicenseReviewError(
                f"candidate {candidate_id} has no approved license review"
            )
        event = events[-1]
        candidate = self.candidate_store.get(candidate_id)
        self._validate_evidence_authority(candidate, event.evidence)
        self._validate_decision(
            decision=event.decision,
            license_id=event.license_id,
            evidence=event.evidence,
        )
        state = self.candidate_store.current_state(candidate_id)
        if state in {
            SourceLifecycleState.LICENSE_REVIEW_REQUIRED,
            SourceLifecycleState.METADATA_ONLY,
            SourceLifecycleState.REJECTED,
            SourceLifecycleState.QUARANTINED,
            SourceLifecycleState.REMOVED,
        }:
            raise LicenseReviewError(
                f"candidate {candidate_id} approval is not active in state {state.value}"
            )
        recheck_after = datetime.fromisoformat(event.evidence.recheck_after)
        if recheck_after <= self._now():
            raise LicenseReviewError(
                f"candidate {candidate_id} approved license evidence is expired"
            )
        return event

    def _validate_review_request(
        self,
        *,
        candidate_id: str,
        decision: LicenseDisposition,
        license_id: LicenseId,
        reviewer_id: str,
        evidence: LicenseEvidence,
        reason: str,
        legal_approval_reference: str,
    ) -> OpenSourceCandidate:
        self._validate_review_fields(
            candidate_id=candidate_id,
            decision=decision,
            license_id=license_id,
            reviewer_id=reviewer_id,
            evidence=evidence,
            reason=reason,
            legal_approval_reference=legal_approval_reference,
        )
        try:
            return self.candidate_store.get(candidate_id)
        except Exception as exc:
            raise LicenseReviewError(str(exc)) from exc

    def _validate_review_fields(
        self,
        *,
        candidate_id: str,
        decision: LicenseDisposition,
        license_id: LicenseId,
        reviewer_id: str,
        evidence: LicenseEvidence,
        reason: str,
        legal_approval_reference: str,
    ) -> None:
        self._require_identifier(candidate_id, "candidate_id")
        if not isinstance(decision, LicenseDisposition):
            raise LicenseReviewError("decision must be a LicenseDisposition member")
        if decision == LicenseDisposition.MANUAL_REVIEW_REQUIRED:
            raise LicenseReviewError("manual_review_required is not a final decision")
        if not isinstance(license_id, LicenseId):
            raise LicenseReviewError("license_id must be a LicenseId member")
        self._require_identifier(reviewer_id, "reviewer_id")
        if reviewer_id.casefold().startswith(RESERVED_REVIEWER_PREFIXES):
            raise LicenseReviewError("license review requires a human reviewer id")
        if not isinstance(evidence, LicenseEvidence):
            raise LicenseReviewError("license review requires complete evidence")
        self._require_nonblank(reason, "reason")
        if type(legal_approval_reference) is not str:
            raise LicenseReviewError("legal_approval_reference must be a string")

    @staticmethod
    def _revalidate_evidence(evidence: LicenseEvidence) -> LicenseEvidence:
        try:
            return from_json_dict(LicenseEvidence, to_json_dict(evidence))
        except (TypeError, ValueError) as exc:
            raise LicenseReviewError(f"invalid license evidence: {exc}") from exc

    def _validate_decision(
        self,
        *,
        decision: LicenseDisposition,
        license_id: LicenseId,
        evidence: LicenseEvidence,
    ) -> None:
        if decision != LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE:
            return
        if license_id in METADATA_ONLY_LICENSES:
            raise LicenseReviewError(
                f"{license_id.value} is metadata-only in the global pilot"
            )
        if license_id in REJECTED_DERIVATIVE_LICENSES:
            raise LicenseReviewError(
                f"{license_id.value} is rejected for attributed derivatives"
            )
        if license_id not in GLOBAL_FULL_TEXT_LICENSES:
            raise LicenseReviewError("license is not approved for global full text")
        uses = {value.strip().casefold() for value in evidence.allowed_uses}
        missing = sorted(REQUIRED_GLOBAL_USES - uses)
        if missing:
            raise LicenseReviewError(
                "approval evidence is missing required allowed uses: " + ", ".join(missing)
            )
        if license_id in ATTRIBUTION_LICENSES and (
            evidence.attribution_required is not True
            or not evidence.attribution_text.strip()
        ):
            raise LicenseReviewError(
                "CC BY and CC BY-SA approval requires attribution text"
            )
        if datetime.fromisoformat(evidence.recheck_after) <= self._now():
            raise LicenseReviewError("license evidence is expired")

    @staticmethod
    def _candidate_hosts(candidate: OpenSourceCandidate) -> set[str]:
        hosts = set(candidate.allowed_asset_hosts)
        for value in (
            candidate.canonical_url,
            candidate.landing_page_url,
            candidate.asset_url,
        ):
            if value:
                hostname = urlsplit(value).hostname
                if hostname:
                    hosts.add(hostname.casefold().rstrip("."))
        return hosts

    def _validate_evidence_authority(
        self,
        candidate: OpenSourceCandidate,
        evidence: LicenseEvidence,
    ) -> None:
        hostname = (urlsplit(evidence.evidence_url).hostname or "").casefold().rstrip(".")
        candidate_hosts = self._candidate_hosts(candidate)
        if hostname in candidate_hosts:
            return
        if any(
            hostname == authority or hostname.endswith(f".{authority}")
            for authority in LICENSE_AUTHORITY_HOSTS
        ):
            return
        raise LicenseReviewError(
            "license evidence URL is not an official source or license authority"
        )

    def _validate_candidate_state(
        self,
        candidate_id: str,
        decision: LicenseDisposition,
    ) -> None:
        state = self.candidate_store.current_state(candidate_id)
        self._validate_candidate_state_value(candidate_id, state, decision)

    @staticmethod
    def _validate_candidate_state_value(
        candidate_id: str,
        state: SourceLifecycleState,
        decision: LicenseDisposition,
    ) -> None:
        if state in {
            SourceLifecycleState.METADATA_ONLY,
            SourceLifecycleState.REJECTED,
            SourceLifecycleState.REMOVED,
        }:
            raise LicenseReviewError(
                f"candidate {candidate_id} is terminal in state {state.value}"
            )
        if (
            decision == LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE
            and state == SourceLifecycleState.QUARANTINED
        ):
            raise LicenseReviewError(
                f"candidate {candidate_id} cannot be approved from quarantine"
            )

    def _new_event(
        self,
        *,
        candidate_id: str,
        decision: LicenseDisposition,
        license_id: LicenseId,
        reviewer_id: str,
        reviewed_at: str,
        evidence: LicenseEvidence,
        reason: str,
        legal_approval_reference: str,
    ) -> LicenseReviewEvent:
        payload = {
            "candidate_id": candidate_id,
            "decision": decision.value,
            "license_id": license_id.value,
            "reviewer_id": reviewer_id,
            "reviewed_at": reviewed_at,
            "evidence": to_json_dict(evidence),
            "reason": reason,
            "legal_approval_reference": legal_approval_reference,
            "schema_version": 1,
        }
        review_id = f"review_{hashlib.sha256(self._canonical_json_bytes(payload)).hexdigest()}"
        return LicenseReviewEvent(
            review_id=review_id,
            candidate_id=candidate_id,
            decision=decision,
            license_id=license_id,
            reviewer_id=reviewer_id,
            reviewed_at=reviewed_at,
            evidence=evidence,
            reason=reason,
            legal_approval_reference=legal_approval_reference,
        )

    @staticmethod
    def _matches_request(
        event: LicenseReviewEvent,
        *,
        decision: LicenseDisposition,
        license_id: LicenseId,
        reviewer_id: str,
        evidence: LicenseEvidence,
        reason: str,
        legal_approval_reference: str,
    ) -> bool:
        return (
            event.decision == decision
            and event.license_id == license_id
            and event.reviewer_id == reviewer_id
            and to_json_dict(event.evidence) == to_json_dict(evidence)
            and event.reason == reason
            and event.legal_approval_reference == legal_approval_reference
        )

    def _apply_review(self, event: LicenseReviewEvent) -> None:
        state = self.candidate_store.current_state(event.candidate_id)
        input_sha256 = hashlib.sha256(
            self._canonical_json_bytes(to_json_dict(event))
        ).hexdigest()
        if event.decision == LicenseDisposition.APPROVED_FULL_TEXT_CANDIDATE:
            if state == SourceLifecycleState.LICENSE_REVIEW_REQUIRED:
                self.candidate_store.transition(
                    event.candidate_id,
                    SourceLifecycleState.APPROVED_FULL_TEXT_CANDIDATE,
                    actor=event.reviewer_id,
                    reason=event.reason,
                    input_sha256=input_sha256,
                )
                return
            if state in {
                SourceLifecycleState.METADATA_ONLY,
                SourceLifecycleState.REJECTED,
                SourceLifecycleState.QUARANTINED,
                SourceLifecycleState.REMOVED,
            }:
                raise LicenseReviewError(
                    f"approval cannot be active in candidate state {state.value}"
                )
            return

        if state == SourceLifecycleState.LICENSE_REVIEW_REQUIRED:
            target = (
                SourceLifecycleState.METADATA_ONLY
                if event.decision == LicenseDisposition.METADATA_ONLY
                else SourceLifecycleState.REJECTED
            )
            self.candidate_store.transition(
                event.candidate_id,
                target,
                actor=event.reviewer_id,
                reason=event.reason,
                input_sha256=input_sha256,
            )
            return
        if state != SourceLifecycleState.REMOVED:
            self.candidate_store.transition(
                event.candidate_id,
                SourceLifecycleState.REMOVED,
                actor=event.reviewer_id,
                reason=event.reason,
                input_sha256=input_sha256,
            )
        self._remove_linked_sources(event)

    def _remove_linked_sources(self, event: LicenseReviewEvent) -> None:
        for source in self.source_registry.list_sources(candidate_id=event.candidate_id):
            if source.rights_status.value == "removed":
                continue
            self.source_registry.remove(
                source.source_id,
                f"license review {event.review_id}: {event.reason}",
            )

    def _reviewed_at(self) -> str:
        return self._now().replace(microsecond=0).isoformat()

    def _now(self) -> datetime:
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise LicenseReviewError("clock must return a timezone-aware datetime")
        return value

    @contextmanager
    def _license_lock(self, *, exclusive: bool) -> Iterator[int]:
        if not _SECURE_DIR_FD_SUPPORTED:
            raise LicenseReviewError(
                "secure POSIX license persistence is unavailable on this platform"
            )
        with self._process_lock:
            with self._directory_descriptor(("licenses",), create=True) as licenses_descriptor:
                try:
                    descriptor = os.open(
                        self._lock_path.name,
                        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=licenses_descriptor,
                    )
                except OSError as exc:
                    raise LicenseReviewError(
                        f"unable to open license lock: {exc}"
                    ) from exc
                try:
                    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                        raise LicenseReviewError("license lock is not a regular file")
                    try:
                        fcntl.flock(
                            descriptor,
                            fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH,
                        )
                    except OSError as exc:
                        raise LicenseReviewError(
                            f"unable to lock license store: {exc}"
                        ) from exc
                    try:
                        yield licenses_descriptor
                    finally:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                finally:
                    os.close(descriptor)

    @contextmanager
    def _directory_descriptor(
        self,
        parts: tuple[str, ...],
        *,
        create: bool,
    ) -> Iterator[int]:
        self.knowledge_root.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current = os.open(self.knowledge_root, flags)
            descriptors.append(current)
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=current)
                    except FileExistsError:
                        pass
                current = os.open(part, flags, dir_fd=current)
                descriptors.append(current)
        except OSError as exc:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
            descriptors.clear()
            raise LicenseReviewError(
                f"license storage path is unsafe: {exc}"
            ) from exc
        try:
            yield descriptors[-1]
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @contextmanager
    def _evidence_descriptor(self, licenses_descriptor: int) -> Iterator[int]:
        try:
            os.mkdir("evidence", mode=0o700, dir_fd=licenses_descriptor)
        except FileExistsError:
            pass
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            descriptor = os.open("evidence", flags, dir_fd=licenses_descriptor)
        except OSError as exc:
            raise LicenseReviewError(f"license evidence directory is unsafe: {exc}") from exc
        try:
            yield descriptor
        finally:
            os.close(descriptor)

    def _snapshot_review_log(
        self,
        licenses_descriptor: int,
    ) -> _ReviewLogSnapshot:
        try:
            descriptor = os.open(
                self.reviews_path.name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=licenses_descriptor,
            )
        except FileNotFoundError:
            return _ReviewLogSnapshot(size=0, existed=False)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise LicenseReviewError("license review log is not a regular file")
            if metadata.st_size > _MAX_REVIEW_LOG_BYTES:
                raise LicenseReviewError(
                    "license review log exceeds the bounded byte limit"
                )
            return _ReviewLogSnapshot(size=metadata.st_size, existed=True)
        finally:
            os.close(descriptor)

    def _rollback_approval_batch(
        self,
        licenses_descriptor: int,
        *,
        review_snapshot: _ReviewLogSnapshot,
        evidence_existed: dict[str, bool],
    ) -> list[str]:
        errors: list[str] = []
        try:
            self._rollback_review_log(licenses_descriptor, review_snapshot)
        except Exception as exc:
            errors.append(f"review log: {exc}")
        for evidence_sha256, existed in evidence_existed.items():
            if existed:
                continue
            try:
                self._remove_evidence_file(
                    licenses_descriptor,
                    evidence_sha256,
                )
            except Exception as exc:
                errors.append(f"evidence {evidence_sha256}: {exc}")
        return errors

    def _rollback_review_log(
        self,
        licenses_descriptor: int,
        snapshot: _ReviewLogSnapshot,
    ) -> None:
        if not snapshot.existed:
            try:
                os.unlink(
                    self.reviews_path.name,
                    dir_fd=licenses_descriptor,
                )
            except FileNotFoundError:
                return
            os.fsync(licenses_descriptor)
            return
        descriptor = os.open(
            self.reviews_path.name,
            os.O_RDWR | os.O_NOFOLLOW,
            dir_fd=licenses_descriptor,
        )
        try:
            os.ftruncate(descriptor, snapshot.size)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.fsync(licenses_descriptor)

    def _evidence_file_exists(
        self,
        licenses_descriptor: int,
        evidence_sha256: str,
    ) -> bool:
        with self._evidence_descriptor(licenses_descriptor) as evidence_descriptor:
            return (
                self._read_file_at(
                    evidence_descriptor,
                    f"{evidence_sha256}.txt",
                    max_bytes=_MAX_EVIDENCE_BYTES,
                )
                is not None
            )

    def _remove_evidence_file(
        self,
        licenses_descriptor: int,
        evidence_sha256: str,
    ) -> None:
        with self._evidence_descriptor(licenses_descriptor) as evidence_descriptor:
            try:
                os.unlink(
                    f"{evidence_sha256}.txt",
                    dir_fd=evidence_descriptor,
                )
            except FileNotFoundError:
                return
            os.fsync(evidence_descriptor)

    def _write_evidence(
        self,
        licenses_descriptor: int,
        evidence: LicenseEvidence,
    ) -> None:
        content = self._normalized_license_text(evidence.license_text).encode("utf-8")
        if len(content) > _MAX_EVIDENCE_BYTES:
            raise LicenseReviewError("license evidence exceeds the bounded byte limit")
        if hashlib.sha256(content).hexdigest() != evidence.evidence_text_sha256:
            raise LicenseReviewError("license text hash does not match exact evidence")
        with self._evidence_descriptor(licenses_descriptor) as evidence_descriptor:
            existing = self._read_file_at(
                evidence_descriptor,
                f"{evidence.evidence_text_sha256}.txt",
                max_bytes=_MAX_EVIDENCE_BYTES,
            )
            if existing is not None:
                if existing != content:
                    raise LicenseReviewError(
                        "conflicting evidence already exists for the license text hash"
                    )
                return
            temporary_name = f".{evidence.evidence_text_sha256}.{uuid4().hex}.tmp"
            temporary_created = False
            try:
                descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=evidence_descriptor,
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
                        f"{evidence.evidence_text_sha256}.txt",
                        src_dir_fd=evidence_descriptor,
                        dst_dir_fd=evidence_descriptor,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    existing = self._read_file_at(
                        evidence_descriptor,
                        f"{evidence.evidence_text_sha256}.txt",
                        max_bytes=_MAX_EVIDENCE_BYTES,
                    )
                    if existing != content:
                        raise LicenseReviewError(
                            "conflicting evidence appeared during publication"
                        )
                os.fsync(evidence_descriptor)
            except OSError as exc:
                raise LicenseReviewError(f"unable to persist license evidence: {exc}") from exc
            finally:
                if temporary_created:
                    try:
                        os.unlink(temporary_name, dir_fd=evidence_descriptor)
                    except FileNotFoundError:
                        pass

    def _append_event(
        self,
        licenses_descriptor: int,
        event: LicenseReviewEvent,
    ) -> None:
        payload = self._canonical_json_bytes(to_json_dict(event)) + b"\n"
        if len(payload) > _MAX_REVIEW_LINE_BYTES:
            raise LicenseReviewError("license review event exceeds the bounded line size")
        descriptor = os.open(
            self.reviews_path.name,
            os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
            dir_fd=licenses_descriptor,
        )
        original_size = 0
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise LicenseReviewError("license review log is not a regular file")
            original_size = metadata.st_size
            if original_size > _MAX_REVIEW_LOG_BYTES:
                raise LicenseReviewError("license review log exceeds the bounded byte limit")
            if original_size:
                os.lseek(descriptor, -1, os.SEEK_END)
                if os.read(descriptor, 1) != b"\n":
                    raise LicenseReviewError("license review log has a partial final line")
                os.lseek(descriptor, 0, os.SEEK_END)
            self._write_all(descriptor, payload)
            os.fsync(descriptor)
            os.fsync(licenses_descriptor)
        except Exception:
            try:
                os.ftruncate(descriptor, original_size)
                os.fsync(descriptor)
            except OSError:
                pass
            raise
        finally:
            os.close(descriptor)

    def _read_events_locked(self, licenses_descriptor: int) -> list[LicenseReviewEvent]:
        try:
            content = self._read_file_at(
                licenses_descriptor,
                self.reviews_path.name,
                max_bytes=_MAX_REVIEW_LOG_BYTES,
            )
        except OSError as exc:
            raise LicenseReviewError(
                f"unable to read {self.reviews_path}: {exc}"
            ) from exc
        if content is None:
            return []
        if len(content) > _MAX_REVIEW_LOG_BYTES:
            raise LicenseReviewError(f"{self.reviews_path} exceeds the bounded byte limit")
        if content and not content.endswith(b"\n"):
            raise LicenseReviewError(f"{self.reviews_path} has a partial final line")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LicenseReviewError(f"{self.reviews_path} is not valid UTF-8") from exc

        events: list[LicenseReviewEvent] = []
        seen_ids: dict[str, bytes] = {}
        event_fields = {field.name for field in fields(LicenseReviewEvent)}
        evidence_fields = {field.name for field in fields(LicenseEvidence)}
        for line_number, line in enumerate(text.splitlines(), start=1):
            if len(line.encode("utf-8")) > _MAX_REVIEW_LINE_BYTES:
                raise LicenseReviewError(
                    f"{self.reviews_path} line {line_number} exceeds the bounded size"
                )
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise TypeError("event must be a JSON object")
                unknown = set(payload) - event_fields
                missing = event_fields - set(payload)
                if unknown or missing:
                    raise ValueError(
                        f"event fields mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}"
                    )
                evidence_payload = payload.get("evidence")
                if not isinstance(evidence_payload, dict):
                    raise TypeError("evidence must be a JSON object")
                if set(evidence_payload) != evidence_fields:
                    raise ValueError("evidence fields mismatch")
                event = from_json_dict(LicenseReviewEvent, payload)
                self._validate_event_id(event)
                self._verify_evidence_file(licenses_descriptor, event.evidence)
            except (json.JSONDecodeError, TypeError, ValueError, LicenseReviewError) as exc:
                raise LicenseReviewError(
                    f"invalid license review in {self.reviews_path} line {line_number}: {exc}"
                ) from exc
            canonical = self._canonical_json_bytes(payload)
            previous = seen_ids.get(event.review_id)
            if previous is not None:
                if previous != canonical:
                    raise LicenseReviewError(
                        f"conflicting review_id {event.review_id} in {self.reviews_path}"
                    )
                raise LicenseReviewError(
                    f"duplicate review_id {event.review_id} in {self.reviews_path}"
                )
            seen_ids[event.review_id] = canonical
            events.append(event)
        return events

    def _verify_evidence_file(
        self,
        licenses_descriptor: int,
        evidence: LicenseEvidence,
    ) -> None:
        expected = self._normalized_license_text(evidence.license_text).encode("utf-8")
        with self._evidence_descriptor(licenses_descriptor) as evidence_descriptor:
            actual = self._read_file_at(
                evidence_descriptor,
                f"{evidence.evidence_text_sha256}.txt",
                max_bytes=_MAX_EVIDENCE_BYTES,
            )
        if actual is None:
            raise LicenseReviewError(
                f"license evidence file {evidence.evidence_text_sha256}.txt is missing"
            )
        if actual != expected:
            raise LicenseReviewError(
                f"license evidence file {evidence.evidence_text_sha256}.txt has conflicting content"
            )

    def _validate_event_id(self, event: LicenseReviewEvent) -> None:
        payload = to_json_dict(event)
        payload.pop("review_id")
        expected = f"review_{hashlib.sha256(self._canonical_json_bytes(payload)).hexdigest()}"
        if event.review_id != expected:
            raise LicenseReviewError("review_id does not match canonical event content")

    @staticmethod
    def _read_file_at(
        directory_descriptor: int,
        name: str,
        *,
        max_bytes: int,
    ) -> bytes | None:
        try:
            descriptor = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=directory_descriptor,
            )
        except FileNotFoundError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise LicenseReviewError(f"{name} is not a regular file")
            chunks: list[bytes] = []
            byte_count = 0
            while True:
                chunk = os.read(
                    descriptor,
                    min(64 * 1024, max_bytes + 1 - byte_count),
                )
                if not chunk:
                    return b"".join(chunks)
                byte_count += len(chunk)
                if byte_count > max_bytes:
                    raise LicenseReviewError(
                        f"{name} exceeds the bounded byte limit"
                    )
                chunks.append(chunk)
        finally:
            os.close(descriptor)

    @staticmethod
    def _write_all(descriptor: int, content: bytes) -> None:
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise LicenseReviewError("failed to persist complete license data")
            offset += written

    @staticmethod
    def _canonical_json_bytes(value: object) -> bytes:
        try:
            return json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise LicenseReviewError(f"license data is not strict JSON: {exc}") from exc

    @staticmethod
    def _normalized_license_text(value: str) -> str:
        normalized_newlines = value.replace("\r\n", "\n").replace("\r", "\n")
        return unicodedata.normalize("NFC", normalized_newlines)

    @staticmethod
    def _require_nonblank(value: str, field_name: str) -> None:
        if type(value) is not str or not value.strip() or value != value.strip():
            raise LicenseReviewError(f"{field_name} must be a nonblank trimmed string")

    @classmethod
    def _require_identifier(cls, value: str, field_name: str) -> None:
        cls._require_nonblank(value, field_name)
        if not _IDENTIFIER.fullmatch(value):
            raise LicenseReviewError(f"{field_name} must be a stable identifier")


__all__ = [
    "ATTRIBUTION_LICENSES",
    "GLOBAL_FULL_TEXT_LICENSES",
    "LICENSE_ALIASES",
    "METADATA_ONLY_LICENSES",
    "REJECTED_DERIVATIVE_LICENSES",
    "REQUIRED_GLOBAL_USES",
    "LicenseApprovalRequest",
    "LicensePolicy",
    "LicenseReviewError",
    "LicenseReviewService",
    "normalize_license_hint",
]
