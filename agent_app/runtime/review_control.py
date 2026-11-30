from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidenceLocator,
    EvidencePacket,
    EvidenceSource,
    FrozenResultCell,
    LocatorKind,
)
from agent_app.runtime.evidence_verification import (
    EvidenceVerificationError,
    LocalEvidenceVerifier,
)
from agent_app.runtime.goal_graph import GoalGraphStore
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    EvaluationMode,
    FactCheckReport,
    ReviewCase,
    ReviewCaseState,
    ReviewPreparation,
    ReviewPanelResult,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricDefinition,
)
from agent_app.runtime.review_aggregation import (
    ReviewAggregationError,
    ReviewAggregationObservation,
    ReviewAggregator,
)
from agent_app.runtime.review_ledger import ReviewLedger, ReviewLedgerConflict
from agent_app.runtime.review_rubric import RubricService
from agent_app.runtime.revision import RevisionTaskCompiler
from agent_app.runtime.revision_contracts import RevisionTask


_ROLES = (
    "model_reviewer",
    "experiment_reviewer",
    "paper_reviewer",
    "fact_checker",
)
_ROUND_LIMIT_EXHAUSTED = "review_round_limit_exhausted"
_ROUND_LIMIT_SIGNATURE = hashlib.sha256(
    _ROUND_LIMIT_EXHAUSTED.encode("utf-8")
).hexdigest()
_TERMINAL_FAILURE_SIGNATURE = hashlib.sha256(
    b"terminal_reviewer_failure"
).hexdigest()
_ROLE_REQUIREMENTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "model_reviewer": (("problem_contract",), ("model_contract", "model")),
    "experiment_reviewer": (
        ("experiment_contract", "experiment"),
        ("frozen_result", "result"),
    ),
    "paper_reviewer": (
        ("frozen_result", "result"),
        ("claim",),
        ("paper_markdown", "paper_section", "section"),
    ),
    "fact_checker": (("claim",),),
}


class ReviewAccessError(ReviewLedgerConflict):
    pass


@dataclass(frozen=True)
class _PreparedCase:
    case: ReviewCase
    packet: EvidencePacket


@dataclass(frozen=True)
class _CarriedCase:
    prepared: _PreparedCase
    verdict: ReviewerVerdict | None = None
    fact_report: FactCheckReport | None = None


class ReviewControlPlane:
    def __init__(
        self,
        *,
        review_ledger: ReviewLedger,
        rubric_service: RubricService,
        artifact_graph: ArtifactGraph,
        goal_graph_store: GoalGraphStore,
        evidence_verifier: LocalEvidenceVerifier,
    ) -> None:
        database_path = review_ledger.database.path
        if artifact_graph.database.path != database_path:
            raise ValueError("artifact graph and review ledger must share a database")
        if goal_graph_store.database.path != database_path:
            raise ValueError("goal graph store and review ledger must share a database")
        if evidence_verifier.artifact_graph.database.path != database_path:
            raise ValueError("evidence verifier and review ledger must share a database")
        self.review_ledger = review_ledger
        self.rubric_service = rubric_service
        self.artifact_graph = artifact_graph
        self.goal_graph_store = goal_graph_store
        self.evidence_verifier = evidence_verifier

    def prepare_round(self, run_id: str) -> ReviewPreparation:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be nonblank")
        run_id = run_id.strip()
        if self.evidence_verifier.run_id != run_id:
            raise ValueError("evidence verifier is bound to another run")
        current = self.review_ledger.current_round(run_id)
        recovery_roles: tuple[str, ...] | None = None
        failed_recovery = False
        if (
            current is not None
            and current.state is ReviewRoundState.PARTIAL
            and current.blocking_signature == _ROUND_LIMIT_SIGNATURE
        ):
            raise ReviewAccessError(
                f"{_ROUND_LIMIT_EXHAUSTED}: review policy allows no additional rounds"
            )
        if current is not None and current.state in {
            ReviewRoundState.PREPARING,
            ReviewRoundState.REVIEWING,
            ReviewRoundState.AWAITING_ARBITRATION,
        }:
            rubric = self.rubric_service.freeze(run_id, current.round_number)
            cases = self._cases_for_round(current.round_id)
            if any(case.state is ReviewCaseState.FAILED for case in cases):
                if current.round_number >= rubric.policy.max_rounds:
                    self.review_ledger.transition_round(
                        current.round_id,
                        ReviewRoundState.PARTIAL,
                        blocking_signature=_ROUND_LIMIT_SIGNATURE,
                    )
                    raise ReviewAccessError(
                        f"{_ROUND_LIMIT_EXHAUSTED}: review policy allows no additional rounds"
                    )
                recovery_roles = tuple(
                    role
                    for role in _ROLES
                    if any(
                        case.reviewer_role == role
                        and case.state is not ReviewCaseState.SUBMITTED
                        for case in cases
                    )
                )
                for case in cases:
                    if case.state in {
                        ReviewCaseState.PREPARED,
                        ReviewCaseState.ASSIGNED,
                    }:
                        self.review_ledger.supersede_case(
                            case.case_id,
                            "A terminal reviewer failure requires a replacement review round.",
                        )
                current = self.review_ledger.transition_round(
                    current.round_id,
                    ReviewRoundState.SUPERSEDED,
                    blocking_signature=_TERMINAL_FAILURE_SIGNATURE,
                )
                failed_recovery = True
            else:
                return self._reconstruct_preparation(current, rubric)

        if (
            current is not None
            and current.state is ReviewRoundState.REVISION_REQUIRED
        ):
            with self.review_ledger.database.connection() as connection:
                rows = connection.execute(
                    """
                    SELECT payload_json FROM revision_tasks
                    WHERE run_id = ? AND round_id = ?
                    ORDER BY revision_task_id
                    """,
                    (current.run_id, current.round_id),
                ).fetchall()
            revision_tasks = [
                RevisionTask.from_json_dict(json.loads(row["payload_json"]))
                for row in rows
            ]
            unresolved = RevisionTaskCompiler.unresolved_attempt_ids(revision_tasks)
            if not revision_tasks or unresolved:
                detail = ", ".join(unresolved) if unresolved else "not_compiled"
                raise ReviewAccessError(
                    "revision tasks are unresolved: " + detail
                )

        round_number = 1 if current is None else current.round_number + 1
        roles = recovery_roles or self._roles_for_next_round(current)
        rubric = self.rubric_service.freeze(run_id, round_number)
        artifacts = self.artifact_graph.list_current(run_id, include_stale=True)
        by_kind: dict[str, list[ArtifactVersion]] = {}
        for artifact in artifacts:
            by_kind.setdefault(artifact.kind, []).append(artifact)

        deterministic_results: list[DeterministicCheckResult] = []
        blocked_roles: list[str] = []
        revision_codes: list[str] = []
        prepared_cases: list[_PreparedCase] = []
        created_at = self._now()
        round_id = f"review_round_{round_number}_{rubric.digest[:16]}"
        review_arbiter_case_id = f"case_{round_number}_review_arbiter"
        final_verifier_case_id = f"case_{round_number}_final_verifier"

        for role in roles:
            role_results: list[DeterministicCheckResult] = []
            locators: list[EvidenceLocator] = []
            frozen_cells: list[FrozenResultCell] = []
            excerpts: dict[str, str] = {}
            claim_ids: list[str] = []
            blocked = False
            for alternatives in _ROLE_REQUIREMENTS[role]:
                available = [
                    by_kind[kind] for kind in alternatives if by_kind.get(kind)
                ]
                matched = next(
                    (
                        artifacts
                        for artifacts in available
                        if all(
                            isinstance(artifact.metadata.get("locator_specs"), list)
                            and artifact.metadata["locator_specs"]
                            for artifact in artifacts
                        )
                    ),
                    available[0] if available else [],
                )
                expected_kind = alternatives[0]
                if not matched:
                    code = f"missing_artifact:{expected_kind}"
                    role_results.append(
                        self._preflight_failure(
                            role=role,
                            subject=expected_kind,
                            code=code,
                            message=(
                                f"No current {expected_kind} artifact is available for {role}."
                            ),
                        )
                    )
                    revision_codes.append(code)
                    blocked = True
                    continue
                for artifact in matched:
                    if artifact.state is ArtifactState.STALE:
                        code = f"stale_artifact:{artifact.kind}"
                        role_results.append(
                            self._preflight_failure(
                                role=role,
                                subject=artifact.artifact_id,
                                code=code,
                                message=f"Artifact {artifact.artifact_id} is stale.",
                            )
                        )
                        revision_codes.append(code)
                        blocked = True
                        continue
                    artifact_locators, locator_error = self._artifact_locators(
                        role,
                        artifact,
                    )
                    if locator_error is not None:
                        role_results.append(locator_error)
                        revision_codes.append(locator_error.observed_value)
                        blocked = True
                        continue
                    for locator in artifact_locators:
                        check = self.evidence_verifier.verify_locator_current(
                            "evidence.current_artifact",
                            locator,
                        )
                        role_results.append(check)
                        if check.status != CriterionStatus.PASS.value:
                            revision_codes.append(check.observed_value)
                            blocked = True
                            continue
                        try:
                            resolved = self.evidence_verifier.resolve(locator)
                            excerpts[locator.locator_id] = resolved.value[:4000]
                            if locator.locator_kind is LocatorKind.CSV_CELL:
                                frozen_cells.append(
                                    self.evidence_verifier.freeze_result_cell(locator)
                                )
                        except EvidenceVerificationError as exc:
                            revision_codes.append(exc.code)
                            blocked = True
                            continue
                        locators.append(locator)
                    raw_claim_ids = artifact.metadata.get("claim_ids", [])
                    if isinstance(raw_claim_ids, list):
                        claim_ids.extend(
                            item
                            for item in raw_claim_ids
                            if isinstance(item, str) and item.strip()
                        )
            deterministic_results.extend(role_results)
            if blocked:
                blocked_roles.append(role)
                continue
            criterion_ids = [
                criterion.criterion_id
                for criterion in rubric.criteria
                if criterion.reviewer_role == role
                and criterion.evaluation_mode is not EvaluationMode.DETERMINISTIC
            ]
            case_id = f"case_{round_number}_{role}"
            packet = EvidencePacket(
                packet_id=f"packet_{round_number}_{role}",
                run_id=run_id,
                round_id=round_id,
                case_id=case_id,
                reviewer_role=role,
                rubric_digest=rubric.digest,
                criterion_ids=criterion_ids,
                locators=locators,
                frozen_cells=frozen_cells,
                claim_ids=list(dict.fromkeys(claim_ids)),
                excerpts=excerpts,
                token_budget=8000,
                created_by_event_id=f"event_packet_{round_number}_{role}",
                created_at=created_at,
            )
            case = ReviewCase(
                case_id=case_id,
                run_id=run_id,
                round_id=round_id,
                reviewer_role=role,
                criterion_ids=criterion_ids,
                packet_id=packet.packet_id,
                packet_digest=packet.digest,
                state=ReviewCaseState.PREPARED,
                assigned_task_id="",
                attempt_count=0,
                created_at=created_at,
                updated_at=created_at,
            )
            prepared_cases.append(_PreparedCase(case=case, packet=packet))

        carried_cases = self._carry_forward_cases(
            prior_round=current,
            rubric=rubric,
            selected_roles=set(roles),
            round_id=round_id,
            round_number=round_number,
            created_at=created_at,
            failed_recovery=failed_recovery,
        )
        round_record = ReviewRound(
            round_id=round_id,
            run_id=run_id,
            round_number=round_number,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=(
                ReviewRoundState.REVIEWING
                if prepared_cases
                else ReviewRoundState.PREPARING
            ),
            case_ids=[
                *(item.case.case_id for item in prepared_cases),
                *(item.prepared.case.case_id for item in carried_cases),
                review_arbiter_case_id,
                final_verifier_case_id,
            ],
            deterministic_results=deterministic_results,
            blocked_roles=blocked_roles,
            prior_round_id=current.round_id if current is not None else "",
            blocking_signature="",
            created_at=created_at,
            updated_at=created_at,
        )
        round_record = self.review_ledger.start_round(round_record)
        ready_cases: list[ReviewCase] = []
        for prepared in prepared_cases:
            self.review_ledger.save_packet(prepared.packet)
            ready_cases.append(self.review_ledger.create_case(prepared.case))
        for carried in carried_cases:
            prepared = carried.prepared
            self.review_ledger.save_packet(prepared.packet)
            self.review_ledger.create_case(prepared.case)
            task_id = f"carry_forward_{round_number}_{prepared.case.reviewer_role}"
            self.review_ledger.assign_case(
                prepared.case.case_id,
                task_id,
                prepared.case.reviewer_role,
            )
            idempotency_key = (
                f"review:carry-forward:{round_record.round_id}:"
                f"{prepared.case.reviewer_role}"
            )
            if carried.fact_report is not None:
                self.review_ledger.save_fact_report(
                    carried.fact_report,
                    idempotency_key,
                )
            elif carried.verdict is not None:
                self.review_ledger.submit_verdict(
                    carried.verdict,
                    idempotency_key,
                )
            else:  # pragma: no cover - protected by _CarriedCase construction
                raise RuntimeError("carried review case has no persisted output")
        return ReviewPreparation(
            run_id=run_id,
            round_record=round_record,
            rubric=rubric,
            deterministic_results=deterministic_results,
            ready_cases=ready_cases,
            blocked_roles=blocked_roles,
            revision_candidate_codes=list(dict.fromkeys(revision_codes)),
        )

    def assign_case(
        self,
        case_id: str,
        task_id: str,
        reviewer_role: str,
    ) -> ReviewCase:
        return self.review_ledger.assign_case(case_id, task_id, reviewer_role)

    def read_packet(
        self,
        case_id: str,
        task_id: str,
        reviewer_role: str,
        packet_digest: str,
    ) -> EvidencePacket:
        _, packet, _ = self._bound_case_packet(
            case_id,
            task_id,
            reviewer_role,
            packet_digest,
            allowed_states={ReviewCaseState.ASSIGNED},
        )
        return packet

    def submit_verdict(
        self,
        *,
        case_id: str,
        task_id: str,
        reviewer_role: str,
        packet_digest: str,
        verdict: ReviewerVerdict,
        idempotency_key: str,
    ) -> ReviewerVerdict:
        if not isinstance(verdict, ReviewerVerdict):
            raise TypeError("verdict must be a ReviewerVerdict")
        case, packet, round_record = self._bound_case_packet(
            case_id,
            task_id,
            reviewer_role,
            packet_digest,
            allowed_states={ReviewCaseState.ASSIGNED, ReviewCaseState.SUBMITTED},
        )
        verdict = replace(
            verdict,
            attempt=(
                case.attempt_count
                if case.state is ReviewCaseState.SUBMITTED
                else case.attempt_count + 1
            ),
        )
        if not (
            verdict.case_id == case.case_id
            and verdict.run_id == case.run_id
            and verdict.round_id == case.round_id
            and verdict.reviewer_role == reviewer_role
            and verdict.packet_digest == packet.digest
            and verdict.rubric_digest == round_record.rubric_digest
        ):
            raise ReviewAccessError(
                "review verdict does not match its assigned case, packet, or rubric"
            )
        if {finding.criterion_id for finding in verdict.findings} != set(
            case.criterion_ids
        ):
            raise ReviewAccessError(
                "review verdict must cover exactly the assigned criteria"
            )
        allowed_locator_ids = {locator.locator_id for locator in packet.locators}
        submitted_locator_ids = {
            locator_id
            for finding in verdict.findings
            for locator_id in finding.locator_ids
        }
        if not submitted_locator_ids <= allowed_locator_ids:
            raise ReviewAccessError(
                "review verdict references evidence outside its assigned packet"
            )
        self._require_packet_current(packet)
        return self.review_ledger.submit_verdict(verdict, idempotency_key)

    def record_attempt_failure(
        self,
        *,
        case_id: str,
        task_id: str,
        reviewer_role: str,
        packet_digest: str,
        attempt_id: str,
        idempotency_key: str,
        error,
    ) -> ReviewCase:
        _, packet, _ = self._bound_case_packet(
            case_id,
            task_id,
            reviewer_role,
            packet_digest,
            allowed_states={ReviewCaseState.ASSIGNED, ReviewCaseState.FAILED},
        )
        self._require_packet_current(packet)
        return self.review_ledger.record_attempt_failure(
            case_id,
            attempt_id,
            idempotency_key,
            error,
        )

    def submit_fact_report(
        self,
        *,
        case_id: str,
        task_id: str,
        reviewer_role: str,
        packet_digest: str,
        report: FactCheckReport,
        idempotency_key: str,
    ) -> FactCheckReport:
        if not isinstance(report, FactCheckReport):
            raise TypeError("report must be a FactCheckReport")
        case, packet, round_record = self._bound_case_packet(
            case_id,
            task_id,
            reviewer_role,
            packet_digest,
            allowed_states={ReviewCaseState.ASSIGNED, ReviewCaseState.SUBMITTED},
        )
        if reviewer_role != "fact_checker" or not (
            report.case_id == case.case_id
            and report.run_id == case.run_id
            and report.round_id == case.round_id
            and report.packet_digest == packet.digest
            and report.rubric_digest == round_record.rubric_digest
        ):
            raise ReviewAccessError(
                "fact report does not match its assigned case, packet, or rubric"
            )
        packet_claim_ids = set(packet.claim_ids)
        if {item.claim_id for item in report.items} != packet_claim_ids:
            raise ReviewAccessError(
                "fact report must cover exactly the assigned packet claims"
            )
        allowed_locator_ids = {locator.locator_id for locator in packet.locators}
        if any(
            not set(item.locator_ids) <= allowed_locator_ids
            for item in report.items
        ):
            raise ReviewAccessError(
                "fact report references evidence outside its assigned packet"
            )
        self._require_packet_current(packet)
        return self.review_ledger.save_fact_report(report, idempotency_key)

    def aggregate_round(self, round_id: str) -> ReviewAggregationObservation:
        round_record, rubric, cases, packets, verdicts = self._round_inputs(round_id)
        if round_record.blocked_roles:
            failures = list(
                dict.fromkeys(
                    result.observed_value
                    for result in round_record.deterministic_results
                    if result.status != CriterionStatus.PASS.value
                )
            )
            detail = f" ({', '.join(failures)})" if failures else ""
            raise ReviewAccessError(
                "review round has preflight-blocked roles: "
                + ", ".join(round_record.blocked_roles)
                + detail
            )
        incomplete = [
            case.case_id
            for case in cases
            if case.reviewer_role not in {"final_verifier", "review_arbiter"}
            and case.state is not ReviewCaseState.SUBMITTED
        ]
        if incomplete:
            raise ReviewAccessError(
                "review round has unresolved cases: " + ", ".join(incomplete)
            )
        for packet in packets:
            self._require_packet_current(packet)
        fact_report = self.review_ledger.fact_report_for_round(round_id)
        if fact_report is None:
            raise ReviewAccessError("review round has no committed fact report")

        aggregator = ReviewAggregator()
        base_panel = aggregator.aggregate(
            round_record,
            rubric,
            round_record.deterministic_results,
            verdicts,
            fact_report,
        )
        persisted_panel = self._panel_for_round(round_id)
        if persisted_panel is None:
            persisted_panel = self.review_ledger.save_panel_result(base_panel)
        elif persisted_panel.digest != base_panel.digest:
            raise ReviewAccessError(
                "persisted review panel does not match current committed inputs"
            )
        arbitration = self._arbitration_for_panel(persisted_panel.panel_id)
        panel = (
            aggregator.aggregate(
                round_record,
                rubric,
                round_record.deterministic_results,
                verdicts,
                fact_report,
                arbitration,
            )
            if arbitration is not None
            else persisted_panel
        )
        final_case_id = ""
        arbiter_case_id = ""
        if panel.disposition == "arbitration_required":
            arbiter_case_id = self._create_review_arbiter_case(
                round_record,
                rubric,
                panel,
                panel.created_at,
                packets,
            ).case_id
        if panel.disposition == "passed":
            final_case_id = self._create_final_verifier_case(
                round_record,
                rubric,
                panel.created_at,
                packets,
            ).case_id
        self.review_ledger.transition_round(
            round_record.round_id,
            self._round_state_for_disposition(panel.disposition),
            blocking_signature=round_record.blocking_signature,
        )
        return ReviewAggregationObservation(
            panel_result=panel,
            final_verifier_case_id=final_case_id,
            review_arbiter_case_id=arbiter_case_id,
        )

    def _roles_for_next_round(
        self,
        current: ReviewRound | None,
    ) -> tuple[str, ...]:
        if current is None or current.state is not ReviewRoundState.REVISION_REQUIRED:
            return _ROLES
        with self.review_ledger.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT payload_json FROM revision_tasks
                WHERE run_id = ? AND round_id = ?
                ORDER BY revision_task_id
                """,
                (current.run_id, current.round_id),
            ).fetchall()
        tasks = [
            RevisionTask.from_json_dict(json.loads(row["payload_json"]))
            for row in rows
        ]
        roles = RevisionTaskCompiler.affected_reviewer_roles(tasks)
        return roles or _ROLES

    def _carry_forward_cases(
        self,
        *,
        prior_round: ReviewRound | None,
        rubric: RubricDefinition,
        selected_roles: set[str],
        round_id: str,
        round_number: int,
        created_at: str,
        failed_recovery: bool = False,
    ) -> tuple[_CarriedCase, ...]:
        if prior_round is None or (
            prior_round.state is not ReviewRoundState.REVISION_REQUIRED
            and not (
                failed_recovery
                and prior_round.state is ReviewRoundState.SUPERSEDED
            )
        ):
            return ()
        prior_rubric = self._rubric_for_round(prior_round)
        prior_panel = self._panel_for_round(prior_round.round_id)
        if not failed_recovery and (
            prior_panel is None or prior_panel.disposition != "revision_required"
        ):
            return ()
        carried: list[_CarriedCase] = []
        for role in _ROLES:
            if role in selected_roles or not self._role_criteria_unchanged(
                prior_rubric,
                rubric,
                role,
            ):
                continue
            prior = self._submitted_case_packet_output(prior_round.round_id, role)
            if prior is None:
                continue
            prior_case, prior_packet, prior_verdict = prior
            try:
                self._require_packet_current(prior_packet)
            except ReviewAccessError:
                continue
            criterion_ids = [
                criterion.criterion_id
                for criterion in rubric.criteria
                if criterion.reviewer_role == role
                and criterion.evaluation_mode is not EvaluationMode.DETERMINISTIC
            ]
            if set(prior_case.criterion_ids) != set(criterion_ids):
                continue
            case_id = f"case_{round_number}_{role}"
            packet = replace(
                prior_packet,
                packet_id=f"packet_{round_number}_{role}",
                round_id=round_id,
                case_id=case_id,
                rubric_digest=rubric.digest,
                criterion_ids=criterion_ids,
                created_by_event_id=f"event_packet_carry_{round_number}_{role}",
                created_at=created_at,
            )
            case = ReviewCase(
                case_id=case_id,
                run_id=prior_round.run_id,
                round_id=round_id,
                reviewer_role=role,
                criterion_ids=criterion_ids,
                packet_id=packet.packet_id,
                packet_digest=packet.digest,
                state=ReviewCaseState.PREPARED,
                assigned_task_id="",
                attempt_count=0,
                created_at=created_at,
                updated_at=created_at,
            )
            prepared = _PreparedCase(case=case, packet=packet)
            if role == "fact_checker":
                report = self.review_ledger.fact_report_for_round(prior_round.round_id)
                if (
                    report is None
                    or (
                        prior_panel is not None
                        and report.report_id != prior_panel.fact_report_id
                    )
                    or report.case_id != prior_case.case_id
                    or report.packet_digest != prior_packet.digest
                    or report.blocking_claim_ids
                ):
                    continue
                carried.append(
                    _CarriedCase(
                        prepared=prepared,
                        fact_report=replace(
                            report,
                            report_id=f"fact_report_carry_{round_number}",
                            round_id=round_id,
                            case_id=case_id,
                            rubric_digest=rubric.digest,
                            packet_digest=packet.digest,
                            created_at=created_at,
                        ),
                    )
                )
                continue
            if (
                prior_verdict is None
                or (
                    prior_panel is not None
                    and prior_verdict.verdict_id not in prior_panel.verdict_ids
                )
                or prior_verdict.overall_status is not CriterionStatus.PASS
            ):
                continue
            carried.append(
                _CarriedCase(
                    prepared=prepared,
                    verdict=replace(
                        prior_verdict,
                        verdict_id=f"verdict_carry_{round_number}_{role}",
                        round_id=round_id,
                        case_id=case_id,
                        model_route=f"carry-forward:{prior_verdict.verdict_id}",
                        rubric_digest=rubric.digest,
                        packet_digest=packet.digest,
                        attempt=1,
                        rationale=(
                            "Carried forward because the assigned criteria and exact "
                            f"packet inputs are unchanged from {prior_verdict.verdict_id}."
                        ),
                        created_at=created_at,
                    ),
                )
            )
        return tuple(carried)

    def _cases_for_round(self, round_id: str) -> tuple[ReviewCase, ...]:
        with self.review_ledger.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT payload_json FROM review_cases
                WHERE round_id = ? ORDER BY reviewer_role, review_case_id
                """,
                (round_id,),
            ).fetchall()
        return tuple(
            ReviewCase.from_json_dict(json.loads(row["payload_json"]))
            for row in rows
        )

    def _rubric_for_round(self, round_record: ReviewRound) -> RubricDefinition:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                "SELECT payload_json FROM review_rubrics WHERE rubric_id = ?",
                (round_record.rubric_id,),
            ).fetchone()
        if row is None:  # pragma: no cover - protected by foreign key
            raise ReviewAccessError("prior review round rubric is missing")
        return RubricDefinition.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _role_criteria_unchanged(
        prior: RubricDefinition,
        current: RubricDefinition,
        role: str,
    ) -> bool:
        def governed(rubric: RubricDefinition) -> dict[str, dict]:
            return {
                criterion.criterion_id: criterion.to_json_dict()
                for criterion in rubric.criteria
                if criterion.reviewer_role == role
                and criterion.evaluation_mode is not EvaluationMode.DETERMINISTIC
            }

        previous = governed(prior)
        return bool(previous) and (
            prior.problem_contract_digest == current.problem_contract_digest
            and prior.goal_graph_digest == current.goal_graph_digest
            and prior.project_type == current.project_type
            and prior.problem_types == current.problem_types
            and previous == governed(current)
        )

    def _submitted_case_packet_output(
        self,
        round_id: str,
        role: str,
    ) -> tuple[ReviewCase, EvidencePacket, ReviewerVerdict | None] | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT cases.payload_json AS case_payload,
                       packets.payload_json AS packet_payload,
                       verdicts.payload_json AS verdict_payload
                FROM review_cases AS cases
                JOIN review_packets AS packets
                  ON packets.packet_id = cases.packet_id
                LEFT JOIN reviewer_verdicts AS verdicts
                  ON verdicts.review_case_id = cases.review_case_id
                WHERE cases.round_id = ? AND cases.reviewer_role = ?
                ORDER BY cases.review_case_id
                LIMIT 1
                """,
                (round_id, role),
            ).fetchone()
        if row is None:
            return None
        case = ReviewCase.from_json_dict(json.loads(row["case_payload"]))
        if case.state is not ReviewCaseState.SUBMITTED:
            return None
        packet = EvidencePacket.from_json_dict(json.loads(row["packet_payload"]))
        verdict = (
            ReviewerVerdict.from_json_dict(json.loads(row["verdict_payload"]))
            if row["verdict_payload"] is not None
            else None
        )
        return case, packet, verdict

    @staticmethod
    def _round_state_for_disposition(disposition: str) -> ReviewRoundState:
        return {
            "passed": ReviewRoundState.PASSED,
            "revision_required": ReviewRoundState.REVISION_REQUIRED,
            "arbitration_required": ReviewRoundState.AWAITING_ARBITRATION,
            "partial": ReviewRoundState.PARTIAL,
        }[disposition]

    def submit_arbitration(
        self,
        verdict: ArbitrationVerdict,
        *,
        idempotency_key: str,
    ) -> ArbitrationVerdict:
        if not isinstance(verdict, ArbitrationVerdict):
            raise TypeError("verdict must be an ArbitrationVerdict")
        round_record, rubric, _, packets, verdicts = self._round_inputs(
            verdict.round_id
        )
        panel = self._panel_for_round(round_record.round_id)
        if panel is None or panel.panel_id != verdict.panel_id:
            raise ReviewAccessError("arbitration references an unknown review panel")
        if panel.disposition != "arbitration_required":
            raise ReviewAccessError("review panel does not require arbitration")
        packet_by_digest = {packet.digest: packet for packet in packets}
        for digest in verdict.packet_digests:
            packet = packet_by_digest.get(digest)
            if packet is None:
                raise ReviewAccessError(
                    "arbitration references a packet outside the committed panel"
                )
            self._require_packet_current(packet)
        fact_report = self.review_ledger.fact_report_for_round(round_record.round_id)
        if fact_report is None:
            raise ReviewAccessError("review round has no committed fact report")
        try:
            ReviewAggregator().aggregate(
                round_record,
                rubric,
                round_record.deterministic_results,
                verdicts,
                fact_report,
                verdict,
            )
        except ReviewAggregationError as exc:
            raise ReviewLedgerConflict(str(exc)) from exc
        return self.review_ledger.save_arbitration(verdict, idempotency_key)

    def _bound_case_packet(
        self,
        case_id: str,
        task_id: str,
        reviewer_role: str,
        packet_digest: str,
        *,
        allowed_states: set[ReviewCaseState],
    ) -> tuple[ReviewCase, EvidencePacket, ReviewRound]:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT cases.payload_json AS case_json,
                       packets.payload_json AS packet_json,
                       rounds.payload_json AS round_json
                FROM review_cases AS cases
                JOIN review_packets AS packets ON packets.packet_id = cases.packet_id
                JOIN review_rounds AS rounds ON rounds.round_id = cases.round_id
                WHERE cases.review_case_id = ?
                """,
                (case_id,),
            ).fetchone()
        if row is None:
            raise ReviewAccessError("review packet access denied")
        case = ReviewCase.from_json_dict(json.loads(row["case_json"]))
        if (
            case.state not in allowed_states
            or case.assigned_task_id != task_id
            or case.reviewer_role != reviewer_role
            or case.packet_digest != packet_digest
        ):
            raise ReviewAccessError("review packet access denied")
        packet = EvidencePacket.from_json_dict(json.loads(row["packet_json"]))
        if (
            packet.case_id != case.case_id
            or packet.reviewer_role != reviewer_role
            or packet.digest != packet_digest
        ):
            raise ReviewAccessError("review packet access denied")
        round_record = ReviewRound.from_json_dict(json.loads(row["round_json"]))
        if (
            round_record.round_id != case.round_id
            or round_record.run_id != case.run_id
            or round_record.rubric_digest != packet.rubric_digest
        ):
            raise ReviewAccessError("review packet access denied")
        return case, packet, round_record

    def _round_inputs(
        self,
        round_id: str,
    ) -> tuple[
        ReviewRound,
        RubricDefinition,
        list[ReviewCase],
        list[EvidencePacket],
        list[ReviewerVerdict],
    ]:
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError("round_id must be nonblank")
        with self.review_ledger.database.connection() as connection:
            round_row = connection.execute(
                "SELECT payload_json FROM review_rounds WHERE round_id = ?",
                (round_id.strip(),),
            ).fetchone()
            if round_row is None:
                raise ReviewAccessError("unknown review round")
            round_record = ReviewRound.from_json_dict(
                json.loads(round_row["payload_json"])
            )
            rubric_row = connection.execute(
                "SELECT payload_json FROM review_rubrics WHERE rubric_id = ?",
                (round_record.rubric_id,),
            ).fetchone()
            if rubric_row is None:  # pragma: no cover - protected by foreign key
                raise ReviewAccessError("review round rubric is missing")
            rubric = RubricDefinition.from_json_dict(
                json.loads(rubric_row["payload_json"])
            )
            case_rows = connection.execute(
                """
                SELECT payload_json FROM review_cases
                WHERE round_id = ?
                """,
                (round_record.round_id,),
            ).fetchall()
            packet_rows = connection.execute(
                """
                SELECT payload_json FROM review_packets
                WHERE round_id = ?
                """,
                (round_record.round_id,),
            ).fetchall()
            verdict_rows = connection.execute(
                """
                SELECT payload_json, review_case_id FROM reviewer_verdicts
                WHERE round_id = ?
                """,
                (round_record.round_id,),
            ).fetchall()
        case_by_id = {
            case.case_id: case
            for case in (
                ReviewCase.from_json_dict(json.loads(row["payload_json"]))
                for row in case_rows
            )
        }
        packet_by_case = {
            packet.case_id: packet
            for packet in (
                EvidencePacket.from_json_dict(json.loads(row["payload_json"]))
                for row in packet_rows
            )
        }
        verdict_by_case = {
            row["review_case_id"]: ReviewerVerdict.from_json_dict(
                json.loads(row["payload_json"])
            )
            for row in verdict_rows
        }
        ordered_case_ids = [
            case_id for case_id in round_record.case_ids if case_id in case_by_id
        ]
        cases = [case_by_id[case_id] for case_id in ordered_case_ids]
        packets = [
            packet_by_case[case_id]
            for case_id in ordered_case_ids
            if case_id in packet_by_case
            and case_by_id[case_id].reviewer_role != "final_verifier"
        ]
        verdicts = [
            verdict_by_case[case_id]
            for case_id in ordered_case_ids
            if case_id in verdict_by_case
        ]
        return round_record, rubric, cases, packets, verdicts

    def _panel_for_round(self, round_id: str) -> ReviewPanelResult | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM review_panel_results
                WHERE round_id = ?
                """,
                (round_id,),
            ).fetchone()
        if row is None:
            return None
        return ReviewPanelResult.from_json_dict(json.loads(row["payload_json"]))

    def _arbitration_for_panel(
        self,
        panel_id: str,
    ) -> ArbitrationVerdict | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM arbitration_verdicts
                WHERE panel_id = ?
                """,
                (panel_id,),
            ).fetchone()
        if row is None:
            return None
        return ArbitrationVerdict.from_json_dict(json.loads(row["payload_json"]))

    def _create_review_arbiter_case(
        self,
        round_record: ReviewRound,
        rubric: RubricDefinition,
        panel: ReviewPanelResult,
        created_at: str,
        source_packets: list[EvidencePacket],
    ) -> ReviewCase:
        case_id = f"case_{round_record.round_number}_review_arbiter"
        if case_id not in round_record.case_ids:
            raise ReviewAccessError(
                "review arbiter identity was not reserved by the immutable round"
            )
        criterion_ids = list(
            dict.fromkeys(
                disagreement.criterion_id
                for disagreement in panel.disagreements
                if disagreement.material and not disagreement.resolved
            )
        )
        if not criterion_ids:
            raise ReviewAccessError(
                "review arbiter case requires unresolved material disagreements"
            )
        locators, frozen_cells, claim_ids, excerpts = self._merge_packet_evidence(
            source_packets
        )
        packet = EvidencePacket(
            packet_id=f"packet_{round_record.round_number}_review_arbiter",
            run_id=round_record.run_id,
            round_id=round_record.round_id,
            case_id=case_id,
            reviewer_role="review_arbiter",
            rubric_digest=rubric.digest,
            criterion_ids=criterion_ids,
            locators=locators,
            frozen_cells=frozen_cells,
            claim_ids=claim_ids,
            excerpts=excerpts,
            token_budget=8000,
            created_by_event_id=(
                f"event_arbiter_packet_round_{round_record.round_number}"
            ),
            created_at=created_at,
        )
        case = ReviewCase(
            case_id=case_id,
            run_id=round_record.run_id,
            round_id=round_record.round_id,
            reviewer_role="review_arbiter",
            criterion_ids=list(packet.criterion_ids),
            packet_id=packet.packet_id,
            packet_digest=packet.digest,
            state=ReviewCaseState.PREPARED,
            assigned_task_id="",
            attempt_count=0,
            created_at=created_at,
            updated_at=created_at,
        )
        self.review_ledger.save_packet(packet)
        return self.review_ledger.create_case(case)

    def _create_final_verifier_case(
        self,
        round_record: ReviewRound,
        rubric: RubricDefinition,
        created_at: str,
        source_packets: list[EvidencePacket],
    ) -> ReviewCase:
        case_id = f"case_{round_record.round_number}_final_verifier"
        if case_id not in round_record.case_ids:
            raise ReviewAccessError(
                "final verifier identity was not reserved by the immutable round"
            )
        locators, frozen_cells, claim_ids, excerpts = self._merge_packet_evidence(
            source_packets
        )
        packet = EvidencePacket(
            packet_id=f"packet_{round_record.round_number}_final_verifier",
            run_id=round_record.run_id,
            round_id=round_record.round_id,
            case_id=case_id,
            reviewer_role="final_verifier",
            rubric_digest=rubric.digest,
            criterion_ids=[item.criterion_id for item in rubric.criteria],
            locators=locators,
            frozen_cells=frozen_cells,
            claim_ids=claim_ids,
            excerpts=excerpts,
            token_budget=8000,
            created_by_event_id=(
                f"event_final_packet_round_{round_record.round_number}"
            ),
            created_at=created_at,
        )
        case = ReviewCase(
            case_id=case_id,
            run_id=round_record.run_id,
            round_id=round_record.round_id,
            reviewer_role="final_verifier",
            criterion_ids=list(packet.criterion_ids),
            packet_id=packet.packet_id,
            packet_digest=packet.digest,
            state=ReviewCaseState.PREPARED,
            assigned_task_id="",
            attempt_count=0,
            created_at=created_at,
            updated_at=created_at,
        )
        self.review_ledger.save_packet(packet)
        return self.review_ledger.create_case(case)

    @staticmethod
    def _merge_packet_evidence(
        source_packets: list[EvidencePacket],
    ) -> tuple[list, list, list[str], dict[str, str]]:
        locators = []
        locator_ids: set[str] = set()
        frozen_cells = []
        cell_ids: set[str] = set()
        claim_ids: list[str] = []
        excerpts: dict[str, str] = {}
        excerpt_characters = 0
        for packet in source_packets:
            for locator in packet.locators:
                if locator.locator_id not in locator_ids:
                    locator_ids.add(locator.locator_id)
                    locators.append(locator)
            for cell in packet.frozen_cells:
                if cell.cell_id not in cell_ids:
                    cell_ids.add(cell.cell_id)
                    frozen_cells.append(cell)
            for claim_id in packet.claim_ids:
                if claim_id not in claim_ids:
                    claim_ids.append(claim_id)
            for locator_id, excerpt in packet.excerpts.items():
                if locator_id in excerpts or excerpt_characters >= 24_000:
                    continue
                bounded = excerpt[: 24_000 - excerpt_characters]
                if bounded:
                    excerpts[locator_id] = bounded
                    excerpt_characters += len(bounded)
        return locators, frozen_cells, claim_ids, excerpts

    def _require_packet_current(self, packet: EvidencePacket) -> None:
        for locator in packet.locators:
            if locator.source_type is not EvidenceSource.ARTIFACT:
                continue
            result = self.evidence_verifier.verify_locator_current(
                "evidence.current_artifact",
                locator,
            )
            if result.status != CriterionStatus.PASS.value:
                self.review_ledger.supersede_case(
                    packet.case_id,
                    f"packet locator is stale: {result.observed_value}",
                )
                raise ReviewAccessError(
                    f"review packet is stale: {result.observed_value}"
                )

    def _artifact_locators(
        self,
        role: str,
        artifact: ArtifactVersion,
    ) -> tuple[list[EvidenceLocator], DeterministicCheckResult | None]:
        specs = artifact.metadata.get("locator_specs")
        if not isinstance(specs, list) or not specs:
            code = f"missing_locator:{artifact.kind}"
            return [], self._preflight_failure(
                role=role,
                subject=artifact.artifact_id,
                code=code,
                message=f"Artifact {artifact.artifact_id} has no governed locator specs.",
            )
        locators: list[EvidenceLocator] = []
        try:
            for index, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    raise ValueError("locator spec must be an object")
                locators.append(
                    EvidenceLocator(
                        locator_id=f"loc_{role}_{artifact.artifact_id}_{index}",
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
                        evidence_role=spec["evidence_role"],
                    )
                )
        except (KeyError, TypeError, ValueError) as exc:
            code = f"invalid_locator_spec:{artifact.kind}"
            return [], self._preflight_failure(
                role=role,
                subject=artifact.artifact_id,
                code=code,
                message=f"Artifact locator spec is invalid: {exc}",
            )
        return locators, None

    @staticmethod
    def _preflight_failure(
        *,
        role: str,
        subject: str,
        code: str,
        message: str,
    ) -> DeterministicCheckResult:
        return DeterministicCheckResult(
            check_id=f"check:preflight:{role}:{subject}",
            criterion_id="evidence.current_artifact",
            status=CriterionStatus.FAIL,
            blocking=True,
            expected_value="current_governed_evidence",
            observed_value=code,
            comparison_rule="artifact_readiness",
            locator_ids=[],
            message=message,
        )

    def _reconstruct_preparation(
        self,
        round_record: ReviewRound,
        rubric: RubricDefinition,
    ) -> ReviewPreparation:
        with self.review_ledger.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT payload_json FROM review_cases
                WHERE run_id = ? AND round_id = ?
                ORDER BY reviewer_role
                """,
                (round_record.run_id, round_record.round_id),
            ).fetchall()
        cases = [
            case
            for case in (
                ReviewCase.from_json_dict(json.loads(row["payload_json"]))
                for row in rows
            )
            if case.state is not ReviewCaseState.SUBMITTED
        ]
        revision_codes = [
            result.observed_value
            for result in round_record.deterministic_results
            if result.status != CriterionStatus.PASS.value
        ]
        return ReviewPreparation(
            run_id=round_record.run_id,
            round_record=round_record,
            rubric=rubric,
            deterministic_results=list(round_record.deterministic_results),
            ready_cases=cases,
            blocked_roles=list(round_record.blocked_roles),
            revision_candidate_codes=list(dict.fromkeys(revision_codes)),
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


__all__ = ["ReviewAccessError", "ReviewControlPlane"]
