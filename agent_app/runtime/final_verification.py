from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion, NewRunEvent
from agent_app.runtime.database import canonical_json
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidenceLocator,
    EvidenceSource,
    LocatorKind,
)
from agent_app.runtime.evidence_verification import (
    EvidenceVerificationError,
    LocalEvidenceVerifier,
)
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    FactCheckReport,
    FinalVerification,
    Materiality,
    ReviewCase,
    ReviewPanelResult,
    ReviewerVerdict,
    ReviewRound,
    RubricDefinition,
)
from agent_app.runtime.review_ledger import ReviewLedger


REQUIRED_FINAL_CONDITIONS = frozenset(
    {
        "blocking_deterministic_checks_pass",
        "required_reviewer_verdicts_current",
        "material_claims_resolved",
        "material_numbers_traceable",
        "used_symbols_defined",
        "experiment_conclusion_links_complete",
        "review_disagreement_resolved",
        "paper_assembly_current",
        "no_stale_release_dependencies",
        "review_round_within_policy",
        "final_consistency_verdict_current",
    }
)

_RELEASE_KINDS = frozenset(
    {
        "model",
        "model_contract",
        "experiment",
        "experiment_contract",
        "result",
        "frozen_result",
        "claim",
        "symbol_delta",
        "solution_bundle",
        "section",
        "paper_section",
        "paper_markdown",
        "paper_latex",
        "paper_assembly",
    }
)
_VALID_LINK_RELATIONS = frozenset({"supports", "limits", "falsifies"})
_PROJECTION_PATH = Path("review/final_verification.json")
_REVIEW_REPORT_PATH = Path("review_report.md")
_QUALITY_REPORT_PATH = Path("review/quality_report.json")
_COMPATIBILITY_PAPER_PATHS = (
    (Path("paper/paper.md"), Path("paper.md"), "compatibility_paper_markdown"),
    (Path("paper/paper.tex"), Path("paper.tex"), "compatibility_paper_latex"),
)


class FinalVerificationError(RuntimeError):
    pass


@dataclass(frozen=True)
class _ReviewState:
    round_record: ReviewRound
    rubric: RubricDefinition
    panel: ReviewPanelResult
    fact_report: FactCheckReport
    verdicts: dict[str, ReviewerVerdict]
    cases: dict[str, ReviewCase]
    packet_digests: dict[str, str]
    arbitration: ArbitrationVerdict | None


@dataclass(frozen=True)
class _PaperState:
    manifest: dict[str, Any]
    release_artifacts: tuple[ArtifactVersion, ...]
    assembly_artifact: ArtifactVersion | None
    assembly_current: bool
    assembly_message: str


class FinalVerificationService:
    def __init__(
        self,
        *,
        review_ledger: ReviewLedger,
        artifact_graph: ArtifactGraph,
        event_ledger: EventLedger,
    ) -> None:
        database_path = review_ledger.database.path
        if artifact_graph.database.path != database_path:
            raise ValueError("final verification services must share a database")
        if event_ledger.database.path != database_path:
            raise ValueError("final verification services must share a database")
        self.review_ledger = review_ledger
        self.artifact_graph = artifact_graph
        self.event_ledger = event_ledger

    def verify(self, run_id: str) -> FinalVerification:
        run_id = self._require_run_id(run_id)
        review = self._review_state(run_id)
        paper = self._paper_state(run_id)
        if not paper.release_artifacts:
            raise FinalVerificationError(
                "final verification requires current release artifacts"
            )

        conditions, unresolved_claims, required_verdict_ids = self._conditions(
            run_id,
            review,
            paper,
        )
        artifact_versions = {
            artifact.artifact_id: artifact.version
            for artifact in paper.release_artifacts
        }
        artifact_digests = {
            artifact.artifact_id: artifact.digest
            for artifact in paper.release_artifacts
        }
        package_allowed = all(
            result.status == CriterionStatus.PASS.value for result in conditions
        ) and not unresolved_claims
        failed_codes = sorted(
            result.criterion_id
            for result in conditions
            if result.status != CriterionStatus.PASS.value
        )
        failure_signature = ""
        if not package_allowed:
            failure_signature = self._digest(
                {
                    "failed_condition_codes": failed_codes,
                    "unresolved_material_claim_ids": unresolved_claims,
                    "panel_digest": review.panel.digest,
                    "artifact_versions": artifact_versions,
                }
            )
        fingerprint = self._digest(
            {
                "run_id": run_id,
                "round_id": review.round_record.round_id,
                "rubric_digest": review.rubric.digest,
                "panel_digest": review.panel.digest,
                "artifact_versions": artifact_versions,
                "artifact_digests": artifact_digests,
                "required_verdict_ids": required_verdict_ids,
                "conditions": [item.to_json_dict() for item in conditions],
                "unresolved_material_claim_ids": unresolved_claims,
                "package_allowed": package_allowed,
            }
        )
        verification_id = f"final_verification_{fingerprint[:32]}"
        existing = self._verification_by_id(verification_id)
        if existing is not None:
            self._write_projections(existing, review, paper.release_artifacts)
            return existing

        event_id = f"event_final_verification_{fingerprint[:32]}"
        verification = FinalVerification(
            verification_id=verification_id,
            run_id=run_id,
            round_id=review.round_record.round_id,
            rubric_digest=review.rubric.digest,
            panel_digest=review.panel.digest,
            artifact_versions=artifact_versions,
            artifact_digests=artifact_digests,
            required_verdict_ids=required_verdict_ids,
            deterministic_results=conditions,
            unresolved_warning_ids=list(review.panel.warning_ids),
            unresolved_material_claim_ids=unresolved_claims,
            failure_signature=failure_signature,
            package_allowed=package_allowed,
            created_by_event_id=event_id,
            created_at=self._now(),
        )
        saved = self.review_ledger.save_final_verification(verification)
        self.event_ledger.append(
            NewRunEvent(
                event_id=event_id,
                run_id=run_id,
                event_type="verification.final_evaluated",
                actor_id="final_verification_service",
                payload={
                    "verification_id": saved.verification_id,
                    "round_id": saved.round_id,
                    "package_allowed": saved.package_allowed,
                    "digest": saved.digest,
                },
                idempotency_key=f"verification-evaluated:{saved.verification_id}",
            )
        )
        self._write_projections(saved, review, paper.release_artifacts)
        return saved

    def require_current_passing(self, run_id: str) -> FinalVerification:
        run_id = self._require_run_id(run_id)
        verification = self._latest_verification(run_id)
        if verification is None or not verification.package_allowed:
            raise FinalVerificationError(
                "a current passing final verification is required"
            )

        review = self._review_state(run_id)
        if (
            review.round_record.round_id != verification.round_id
            or review.rubric.digest != verification.rubric_digest
            or review.panel.digest != verification.panel_digest
        ):
            raise FinalVerificationError(
                "final verification is not current for the review panel"
            )
        if not set(verification.required_verdict_ids) <= set(review.verdicts):
            raise FinalVerificationError(
                "final verification is not current for reviewer verdicts"
            )

        paper = self._paper_state(run_id)
        current_versions = {
            artifact.artifact_id: artifact.version
            for artifact in paper.release_artifacts
        }
        current_digests = {
            artifact.artifact_id: artifact.digest
            for artifact in paper.release_artifacts
        }
        if (
            not paper.assembly_current
            or current_versions != verification.artifact_versions
            or current_digests != verification.artifact_digests
            or any(
                artifact.state is not ArtifactState.VALID
                for artifact in paper.release_artifacts
            )
        ):
            raise FinalVerificationError(
                "final verification is not current for release artifacts"
            )
        projection = self.artifact_graph.current(run_id, _PROJECTION_PATH)
        if projection is None or projection.state is not ArtifactState.VALID:
            raise FinalVerificationError(
                "final verification public projection is not current"
            )
        try:
            projected = json.loads(
                (self.artifact_graph.run_dir / _PROJECTION_PATH).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise FinalVerificationError(
                "final verification public projection is not current"
            ) from exc
        if (
            projected.get("verification_id") != verification.verification_id
            or projected.get("digest") != verification.digest
        ):
            raise FinalVerificationError(
                "final verification public projection is not current"
            )
        return verification

    def _conditions(
        self,
        run_id: str,
        review: _ReviewState,
        paper: _PaperState,
    ) -> tuple[list[DeterministicCheckResult], list[str], list[str]]:
        results: dict[str, DeterministicCheckResult] = {}

        blocking_checks = [
            item for item in review.round_record.deterministic_results if item.blocking
        ]
        blocking_passed = bool(blocking_checks) and all(
            item.status == CriterionStatus.PASS.value for item in blocking_checks
        )
        results["blocking_deterministic_checks_pass"] = self._condition(
            "blocking_deterministic_checks_pass",
            blocking_passed,
            expected="all blocking deterministic review checks pass",
            observed=(
                "passed"
                if blocking_passed
                else ",".join(
                    item.check_id
                    for item in blocking_checks
                    if item.status != CriterionStatus.PASS.value
                )
                or "missing blocking checks"
            ),
        )

        expected_roles = {
            criterion.reviewer_role
            for criterion in review.rubric.criteria
            if criterion.reviewer_role
            not in {"fact_checker", "review_arbiter", "final_verifier"}
        }
        panel_verdicts = [
            review.verdicts.get(verdict_id)
            for verdict_id in review.panel.verdict_ids
        ]
        reviewer_roles = {
            verdict.reviewer_role
            for verdict in panel_verdicts
            if verdict is not None
        }
        reviewer_current = (
            review.panel.disposition == "passed"
            and all(verdict is not None for verdict in panel_verdicts)
            and expected_roles <= reviewer_roles
            and review.fact_report.report_id == review.panel.fact_report_id
            and all(
                self._verdict_is_current(review, verdict)
                for verdict in panel_verdicts
                if verdict is not None
            )
        )
        results["required_reviewer_verdicts_current"] = self._condition(
            "required_reviewer_verdicts_current",
            reviewer_current,
            expected="all required same-round reviewer outputs are current",
            observed=(
                "passed"
                if reviewer_current
                else "missing or stale roles: "
                + ",".join(sorted(expected_roles - reviewer_roles))
            ),
        )

        claim_ids = self._material_claim_ids(paper)
        fact_statuses = {
            item.claim_id: item.status
            for item in review.fact_report.items
            if item.materiality is Materiality.MATERIAL
        }
        unresolved_claims = {
            claim_id
            for claim_id in claim_ids
            if fact_statuses.get(claim_id)
            not in {CriterionStatus.PASS, CriterionStatus.NOT_APPLICABLE}
        }
        unresolved_claims.update(review.fact_report.blocking_claim_ids)
        for artifact in paper.release_artifacts:
            if artifact.kind != "claim" or artifact.metadata.get("verified") is True:
                continue
            ids = artifact.metadata.get("claim_ids")
            if isinstance(ids, list) and ids:
                unresolved_claims.update(str(item) for item in ids if str(item))
            else:
                unresolved_claims.add(artifact.artifact_id)
        claims_resolved = bool(claim_ids) and not unresolved_claims
        results["material_claims_resolved"] = self._condition(
            "material_claims_resolved",
            claims_resolved,
            expected="every material paper claim is resolved",
            observed=(
                "passed"
                if claims_resolved
                else ",".join(sorted(unresolved_claims)) or "no material claims"
            ),
        )

        number_errors = self._material_number_errors(run_id, paper.release_artifacts)
        numbers_traceable = not number_errors
        results["material_numbers_traceable"] = self._condition(
            "material_numbers_traceable",
            numbers_traceable,
            expected="every frozen material result has a resolvable governed locator",
            observed="passed" if numbers_traceable else "; ".join(number_errors),
        )

        symbol_errors = self._symbol_errors(paper.manifest)
        symbols_defined = not symbol_errors
        results["used_symbols_defined"] = self._condition(
            "used_symbols_defined",
            symbols_defined,
            expected="every used symbol has one definition and first-use locator",
            observed="passed" if symbols_defined else "; ".join(symbol_errors),
        )

        link_errors = self._experiment_link_errors(paper, claim_ids)
        links_complete = not link_errors
        results["experiment_conclusion_links_complete"] = self._condition(
            "experiment_conclusion_links_complete",
            links_complete,
            expected="every material conclusion claim has an experiment relationship",
            observed="passed" if links_complete else "; ".join(link_errors),
        )

        unresolved_disagreements = [
            disagreement.disagreement_id
            for disagreement in review.panel.disagreements
            if disagreement.material and not disagreement.resolved
        ]
        disagreement_resolved = not unresolved_disagreements
        results["review_disagreement_resolved"] = self._condition(
            "review_disagreement_resolved",
            disagreement_resolved,
            expected="all material review disagreements are resolved",
            observed=(
                "passed"
                if disagreement_resolved
                else ",".join(unresolved_disagreements)
            ),
        )

        results["paper_assembly_current"] = self._condition(
            "paper_assembly_current",
            paper.assembly_current,
            expected="paper assembly, sections, Markdown, and LaTeX are current",
            observed=("passed" if paper.assembly_current else paper.assembly_message),
        )

        stale = [
            artifact.logical_path.as_posix()
            for artifact in paper.release_artifacts
            if artifact.state is not ArtifactState.VALID
        ]
        dependency_errors = self._assembly_dependency_errors(paper)
        no_stale_dependencies = not stale and not dependency_errors
        results["no_stale_release_dependencies"] = self._condition(
            "no_stale_release_dependencies",
            no_stale_dependencies,
            expected="all exact release dependencies are current and valid",
            observed=(
                "passed"
                if no_stale_dependencies
                else "; ".join([*stale, *dependency_errors])
            ),
        )

        within_policy = (
            1
            <= review.round_record.round_number
            <= review.rubric.policy.max_rounds
            <= 3
        )
        results["review_round_within_policy"] = self._condition(
            "review_round_within_policy",
            within_policy,
            expected=f"review round is within 1..{review.rubric.policy.max_rounds}",
            observed=str(review.round_record.round_number),
        )

        final_verdicts = [
            verdict
            for verdict in review.verdicts.values()
            if verdict.reviewer_role == "final_verifier"
        ]
        final_current = len(final_verdicts) == 1 and (
            final_verdicts[0].overall_status is CriterionStatus.PASS
            and self._verdict_is_current(review, final_verdicts[0])
        )
        results["final_consistency_verdict_current"] = self._condition(
            "final_consistency_verdict_current",
            final_current,
            expected="one current passing final-consistency verdict",
            observed=(
                final_verdicts[0].overall_status.value
                if len(final_verdicts) == 1
                else f"count={len(final_verdicts)}"
            ),
        )

        if set(results) != REQUIRED_FINAL_CONDITIONS:  # pragma: no cover - invariant
            raise RuntimeError("final verification condition set is incomplete")
        required_ids = list(review.panel.verdict_ids)
        required_ids.extend(verdict.verdict_id for verdict in final_verdicts)
        required_ids = list(dict.fromkeys(required_ids))
        return (
            [results[code] for code in sorted(results)],
            sorted(unresolved_claims),
            required_ids,
        )

    def _review_state(self, run_id: str) -> _ReviewState:
        round_record = self.review_ledger.current_round(run_id)
        if round_record is None:
            raise FinalVerificationError("current review round is missing")
        with self.review_ledger.database.connection() as connection:
            rubric_row = connection.execute(
                "SELECT payload_json FROM review_rubrics WHERE rubric_id = ?",
                (round_record.rubric_id,),
            ).fetchone()
            panel_row = connection.execute(
                "SELECT payload_json FROM review_panel_results WHERE round_id = ?",
                (round_record.round_id,),
            ).fetchone()
            verdict_rows = connection.execute(
                "SELECT payload_json FROM reviewer_verdicts WHERE round_id = ?",
                (round_record.round_id,),
            ).fetchall()
            case_rows = connection.execute(
                "SELECT payload_json FROM review_cases WHERE round_id = ?",
                (round_record.round_id,),
            ).fetchall()
            packet_rows = connection.execute(
                "SELECT review_case_id, digest FROM review_packets WHERE round_id = ?",
                (round_record.round_id,),
            ).fetchall()
        if rubric_row is None or panel_row is None:
            raise FinalVerificationError("current rubric or review panel is missing")
        rubric = RubricDefinition.from_json_dict(json.loads(rubric_row["payload_json"]))
        panel = ReviewPanelResult.from_json_dict(json.loads(panel_row["payload_json"]))
        fact_report = self.review_ledger.fact_report_for_round(round_record.round_id)
        if fact_report is None:
            raise FinalVerificationError("current fact-check report is missing")
        verdicts = {
            verdict.verdict_id: verdict
            for verdict in (
                ReviewerVerdict.from_json_dict(json.loads(row["payload_json"]))
                for row in verdict_rows
            )
        }
        cases = {
            case.case_id: case
            for case in (
                ReviewCase.from_json_dict(json.loads(row["payload_json"]))
                for row in case_rows
            )
        }
        arbitration = self._arbitration(panel.panel_id)
        return _ReviewState(
            round_record=round_record,
            rubric=rubric,
            panel=panel,
            fact_report=fact_report,
            verdicts=verdicts,
            cases=cases,
            packet_digests={
                row["review_case_id"]: row["digest"] for row in packet_rows
            },
            arbitration=arbitration,
        )

    def _paper_state(self, run_id: str) -> _PaperState:
        current = self.artifact_graph.list_current(run_id, include_stale=True)
        by_path = {artifact.logical_path: artifact for artifact in current}
        assembly = by_path.get(Path("paper/paper_assembly.json"))
        manifest: dict[str, Any] = {}
        errors: list[str] = []
        if assembly is None:
            errors.append("paper assembly artifact is missing")
        elif assembly.state is not ArtifactState.VALID:
            errors.append("paper assembly artifact is stale")
        else:
            try:
                loaded = json.loads(
                    (self.artifact_graph.run_dir / assembly.logical_path).read_text(
                        encoding="utf-8"
                    )
                )
                if not isinstance(loaded, dict):
                    raise ValueError("paper assembly must be an object")
                manifest = loaded
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"paper assembly is unreadable: {exc}")
        if manifest and manifest.get("run_id") != run_id:
            errors.append("paper assembly belongs to another run")

        section_paths: set[Path] = set()
        section_digests = manifest.get("section_digests", {})
        sections = manifest.get("sections", [])
        if not isinstance(sections, list) or not sections:
            errors.append("paper assembly has no sections")
            sections = []
        if not isinstance(section_digests, dict):
            errors.append("paper assembly section digests are invalid")
            section_digests = {}
        for section in sections:
            if not isinstance(section, dict):
                errors.append("paper assembly contains a malformed section")
                continue
            try:
                path = Path(section["logical_path"])
                section_id = str(section["section_id"])
                expected_version = int(section["version"])
                expected_digest = str(section["digest"])
            except (KeyError, TypeError, ValueError):
                errors.append("paper assembly section identity is incomplete")
                continue
            section_paths.add(path)
            artifact = by_path.get(path)
            if (
                artifact is None
                or artifact.state is not ArtifactState.VALID
                or artifact.version != expected_version
                or artifact.digest != expected_digest
                or section_digests.get(section_id) != expected_digest
                or section.get("state") != "accepted"
            ):
                errors.append(f"section {section_id} is not current")

        for key in ("markdown_path", "latex_path"):
            raw_path = manifest.get(key)
            path = Path(raw_path) if isinstance(raw_path, str) and raw_path else None
            artifact = by_path.get(path) if path is not None else None
            if artifact is None or artifact.state is not ArtifactState.VALID:
                errors.append(f"paper assembly {key} is not current")

        release_ids: set[str] = {
            artifact.artifact_id
            for artifact in current
            if artifact.kind in _RELEASE_KINDS
        }
        for section in sections:
            if not isinstance(section, dict):
                continue
            source_ids = section.get("source_artifact_ids", [])
            if isinstance(source_ids, list):
                release_ids.update(str(item) for item in source_ids if str(item))
        release = tuple(
            sorted(
                (artifact for artifact in current if artifact.artifact_id in release_ids),
                key=lambda artifact: (
                    artifact.logical_path.as_posix(),
                    artifact.version,
                ),
            )
        )
        return _PaperState(
            manifest=manifest,
            release_artifacts=release,
            assembly_artifact=assembly,
            assembly_current=not errors,
            assembly_message="; ".join(errors) or "passed",
        )

    def _verdict_is_current(
        self,
        review: _ReviewState,
        verdict: ReviewerVerdict,
    ) -> bool:
        case = review.cases.get(verdict.case_id)
        return bool(
            case is not None
            and verdict.run_id == review.round_record.run_id
            and verdict.round_id == review.round_record.round_id
            and verdict.rubric_digest == review.rubric.digest
            and verdict.packet_digest == case.packet_digest
            and review.packet_digests.get(case.case_id) == verdict.packet_digest
            and case.state.value == "submitted"
        )

    def _material_claim_ids(self, paper: _PaperState) -> set[str]:
        claim_ids: set[str] = set()
        for artifact in paper.release_artifacts:
            if artifact.kind != "claim":
                continue
            raw = artifact.metadata.get("claim_ids")
            if isinstance(raw, list):
                claim_ids.update(str(item) for item in raw if str(item))
        sections = paper.manifest.get("sections", [])
        if isinstance(sections, list):
            for section in sections:
                raw = section.get("claim_ids", []) if isinstance(section, dict) else []
                if isinstance(raw, list):
                    claim_ids.update(str(item) for item in raw if str(item))
        return claim_ids

    def _material_number_errors(
        self,
        run_id: str,
        artifacts: Iterable[ArtifactVersion],
    ) -> list[str]:
        verifier = LocalEvidenceVerifier(run_id, self.artifact_graph)
        errors: list[str] = []
        frozen_results = [item for item in artifacts if item.kind == "frozen_result"]
        if not frozen_results:
            return ["no frozen result artifacts"]
        for artifact in frozen_results:
            specs = artifact.metadata.get("locator_specs")
            material_specs = [
                spec
                for spec in specs
                if isinstance(spec, dict)
                and spec.get("evidence_role") == "material_result"
            ] if isinstance(specs, list) else []
            if not material_specs:
                errors.append(f"{artifact.logical_path}: missing material locator")
                continue
            for index, spec in enumerate(material_specs):
                try:
                    locator = EvidenceLocator(
                        locator_id=f"loc_final_{artifact.artifact_id}_{index}",
                        source_type=EvidenceSource.ARTIFACT,
                        locator_kind=LocatorKind(spec["locator_kind"]),
                        selector=spec["selector"],
                        artifact_id=artifact.artifact_id,
                        logical_path=artifact.logical_path,
                        artifact_version=artifact.version,
                        artifact_digest=artifact.digest,
                        source_snapshot_id="",
                        source_digest="",
                        canonical_uri="",
                        unit=spec.get("unit", ""),
                        display_precision=spec.get("display_precision"),
                        evidence_role="material_result",
                    )
                    verifier.resolve(locator)
                except (KeyError, TypeError, ValueError, EvidenceVerificationError) as exc:
                    errors.append(f"{artifact.logical_path}: {exc}")
        return errors

    @staticmethod
    def _symbol_errors(manifest: dict[str, Any]) -> list[str]:
        sections = manifest.get("sections", [])
        symbols = manifest.get("symbols", [])
        if not isinstance(sections, list) or not isinstance(symbols, list):
            return ["assembly symbol data is malformed"]
        used_by: dict[str, set[str]] = {}
        for section in sections:
            if not isinstance(section, dict):
                continue
            section_id = str(section.get("section_id", ""))
            raw_ids = section.get("symbol_ids", [])
            if isinstance(raw_ids, list):
                for symbol_id in raw_ids:
                    used_by.setdefault(str(symbol_id), set()).add(section_id)
        definitions = {
            str(item.get("symbol_id")): item
            for item in symbols
            if isinstance(item, dict) and item.get("symbol_id")
        }
        errors: list[str] = []
        for symbol_id, section_ids in sorted(used_by.items()):
            entry = definitions.get(symbol_id)
            if entry is None:
                errors.append(f"undefined symbol {symbol_id}")
                continue
            if not entry.get("definition_locator_id") or not entry.get("first_use_locator_id"):
                errors.append(f"symbol {symbol_id} has no definition or first use")
            declared = entry.get("used_in_section_ids", [])
            if not isinstance(declared, list) or not section_ids <= set(declared):
                errors.append(f"symbol {symbol_id} usage registry is incomplete")
        return errors

    def _experiment_link_errors(
        self,
        paper: _PaperState,
        claim_ids: set[str],
    ) -> list[str]:
        links: dict[str, str] = {}
        errors: list[str] = []
        bundles = [
            artifact
            for artifact in paper.release_artifacts
            if artifact.kind == "solution_bundle"
        ]
        if not bundles:
            return ["no solution bundles"]
        for artifact in bundles:
            raw_links = artifact.metadata.get("experiment_conclusion_links")
            if not isinstance(raw_links, dict):
                try:
                    payload = json.loads(
                        (self.artifact_graph.run_dir / artifact.logical_path).read_text(
                            encoding="utf-8"
                        )
                    )
                except (OSError, json.JSONDecodeError):
                    payload = {}
                raw_links = payload.get("experiment_conclusion_links", {}) if isinstance(payload, dict) else {}
            if not isinstance(raw_links, dict):
                errors.append(f"{artifact.logical_path}: malformed links")
                continue
            for claim_id, relation in raw_links.items():
                if relation not in _VALID_LINK_RELATIONS:
                    errors.append(f"{claim_id}: invalid relationship {relation}")
                    continue
                links[str(claim_id)] = str(relation)
        missing = sorted(claim_ids - set(links))
        if missing:
            errors.append("missing claim links: " + ",".join(missing))
        return errors

    def _assembly_dependency_errors(self, paper: _PaperState) -> list[str]:
        assembly = paper.assembly_artifact
        if assembly is None:
            return ["assembly dependency target is missing"]
        with self.artifact_graph.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT parent_artifact_id FROM artifact_dependencies
                WHERE child_artifact_id = ?
                """,
                (assembly.artifact_id,),
            ).fetchall()
        parent_ids = {row["parent_artifact_id"] for row in rows}
        section_ids = {
            artifact.artifact_id
            for artifact in paper.release_artifacts
            if artifact.kind == "paper_section"
            and artifact.logical_path
            in {
                Path(section.get("logical_path"))
                for section in paper.manifest.get("sections", [])
                if isinstance(section, dict) and section.get("logical_path")
            }
        }
        missing = sorted(section_ids - parent_ids)
        return (
            ["assembly is missing section dependencies: " + ",".join(missing)]
            if missing
            else []
        )

    def _write_projections(
        self,
        verification: FinalVerification,
        review: _ReviewState,
        dependencies: Iterable[ArtifactVersion],
    ) -> None:
        projection = verification.to_json_dict()
        projection["digest"] = verification.digest
        quality = self._quality_projection(verification, review)
        report = self._review_report(review, quality)
        outputs = (
            (
                _PROJECTION_PATH,
                "final_verification_projection",
                json.dumps(projection, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
            ),
            (_REVIEW_REPORT_PATH, "review_report", report),
            (
                _QUALITY_REPORT_PATH,
                "quality_report",
                json.dumps(quality, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
            ),
        )
        compatibility_outputs = []
        for source_path, target_path, kind in _COMPATIBILITY_PAPER_PATHS:
            source = self.artifact_graph.run_dir / source_path
            if source.is_file():
                compatibility_outputs.append(
                    (target_path, kind, source.read_text(encoding="utf-8"))
                )
        produced: list[ArtifactVersion] = []
        for path, kind, content in (*outputs, *compatibility_outputs):
            produced.append(
                self._write_artifact(
                    verification.run_id,
                    path,
                    kind,
                    content,
                    verification.created_by_event_id,
                    {
                        "verification_id": verification.verification_id,
                        "verification_digest": verification.digest,
                        "panel_digest": verification.panel_digest,
                    },
                )
            )
        for parent in dependencies:
            for child in produced:
                if parent.artifact_id != child.artifact_id:
                    self.artifact_graph.add_dependency(
                        parent.artifact_id,
                        child.artifact_id,
                    )

    def _write_artifact(
        self,
        run_id: str,
        path: Path,
        kind: str,
        content: str,
        event_id: str,
        metadata: dict[str, Any],
    ) -> ArtifactVersion:
        target = self.artifact_graph.run_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, content)
        current = self.artifact_graph.current(run_id, path)
        if current is None:
            return self.artifact_graph.register_file(
                run_id,
                path,
                kind,
                event_id,
                metadata,
            )
        artifact, _ = self.artifact_graph.register_replacement(
            run_id,
            path,
            current.kind,
            event_id,
            "final verification projection was refreshed",
            metadata,
            expected_artifact_id=current.artifact_id,
            expected_version=current.version,
            expected_digest=current.digest,
        )
        return artifact

    @staticmethod
    def _quality_projection(
        verification: FinalVerification,
        review: _ReviewState,
    ) -> dict[str, Any]:
        blocking_fixes = sorted(
            {
                finding.actionable_gap
                for verdict_id in review.panel.verdict_ids
                for finding in review.verdicts[verdict_id].findings
                if finding.status is not CriterionStatus.PASS and finding.actionable_gap
            }
        )
        return {
            "run_id": verification.run_id,
            "round_id": verification.round_id,
            "panel_id": review.panel.panel_id,
            "panel_digest": review.panel.digest,
            "verification_id": verification.verification_id,
            "verification_digest": verification.digest,
            "passed": verification.package_allowed,
            "disposition": review.panel.disposition,
            "original_verdict_ids": list(review.panel.verdict_ids),
            "fact_report_id": review.fact_report.report_id,
            "blocking_fixes": blocking_fixes,
            "warnings": list(review.panel.warning_ids),
            "disagreements": [
                item.to_json_dict() for item in review.panel.disagreements
            ],
            "arbitration": (
                review.arbitration.to_json_dict()
                if review.arbitration is not None
                else {"status": "not_required"}
            ),
            "conditions": [
                item.to_json_dict() for item in verification.deterministic_results
            ],
        }

    @staticmethod
    def _review_report(review: _ReviewState, quality: dict[str, Any]) -> str:
        lines = [
            "# Review Report",
            "",
            f"- Round: `{review.round_record.round_number}`",
            f"- Disposition: `{review.panel.disposition}`",
            f"- Package allowed: `{str(quality['passed']).lower()}`",
            f"- Panel digest: `{review.panel.digest}`",
            "",
            "## Reviewer Verdicts",
            "",
        ]
        for verdict_id in review.panel.verdict_ids:
            verdict = review.verdicts[verdict_id]
            lines.append(
                f"- `{verdict.verdict_id}` ({verdict.reviewer_role}): "
                f"`{verdict.overall_status.value}`"
            )
        lines.extend(["", "## Blocking Fixes", ""])
        fixes = quality["blocking_fixes"]
        lines.extend(f"- {fix}" for fix in fixes)
        if not fixes:
            lines.append("- None")
        lines.extend(["", "## Warnings", ""])
        warnings = quality["warnings"]
        lines.extend(f"- `{warning}`" for warning in warnings)
        if not warnings:
            lines.append("- None")
        lines.extend(["", "## Arbitration", ""])
        if review.arbitration is None:
            lines.append("- Not required")
        else:
            lines.append(f"- `{review.arbitration.arbitration_id}`")
            lines.append(
                "- Unresolved criteria: "
                + (", ".join(review.arbitration.unresolved_criterion_ids) or "None")
            )
        return "\n".join(lines) + "\n"

    def _verification_by_id(self, verification_id: str) -> FinalVerification | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM final_verifications
                WHERE final_verification_id = ?
                """,
                (verification_id,),
            ).fetchone()
        if row is None:
            return None
        return FinalVerification.from_json_dict(json.loads(row["payload_json"]))

    def _latest_verification(self, run_id: str) -> FinalVerification | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM final_verifications
                WHERE run_id = ? ORDER BY rowid DESC LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return FinalVerification.from_json_dict(json.loads(row["payload_json"]))

    def _arbitration(self, panel_id: str) -> ArbitrationVerdict | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM arbitration_verdicts WHERE panel_id = ?
                """,
                (panel_id,),
            ).fetchone()
        if row is None:
            return None
        return ArbitrationVerdict.from_json_dict(json.loads(row["payload_json"]))

    def _require_run_id(self, run_id: str) -> str:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be nonblank")
        run_id = run_id.strip()
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM events WHERE run_id = ? LIMIT 1",
                (run_id,),
            ).fetchone()
        if row is None:
            raise FinalVerificationError("run does not exist")
        return run_id

    @staticmethod
    def _condition(
        code: str,
        passed: bool,
        *,
        expected: str,
        observed: str,
    ) -> DeterministicCheckResult:
        return DeterministicCheckResult(
            check_id=f"check.final.{code}",
            criterion_id=code,
            status=(
                CriterionStatus.PASS.value
                if passed
                else CriterionStatus.FAIL.value
            ),
            blocking=True,
            expected_value=expected,
            observed_value=observed,
            comparison_rule="deterministic_current_state",
            locator_ids=[],
            message=(
                f"{code} passed."
                if passed
                else f"{code} failed: {observed}"
            ),
        )

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _digest(value: Any) -> str:
        return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


__all__ = [
    "REQUIRED_FINAL_CONDITIONS",
    "FinalVerificationError",
    "FinalVerificationService",
]
