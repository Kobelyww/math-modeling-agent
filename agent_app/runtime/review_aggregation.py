from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Sequence

from agent_app.runtime.evidence_contracts import DeterministicCheckResult
from agent_app.runtime.review_contracts import (
    ArbitrationVerdict,
    CriterionStatus,
    FactCheckReport,
    Materiality,
    ReviewDisagreement,
    ReviewPanelResult,
    ReviewRound,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)


_ADVERSE_STATUSES = frozenset(
    {
        CriterionStatus.FAIL,
        CriterionStatus.LIMITED,
        CriterionStatus.UNVERIFIABLE,
    }
)
_PASSING_STATUSES = frozenset(
    {CriterionStatus.PASS, CriterionStatus.NOT_APPLICABLE}
)


class ReviewAggregationError(ValueError):
    pass


@dataclass(frozen=True)
class ReviewAggregationObservation:
    panel_result: ReviewPanelResult
    final_verifier_case_id: str
    review_arbiter_case_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.panel_result, ReviewPanelResult):
            raise TypeError("panel_result must be a ReviewPanelResult")
        if not isinstance(self.final_verifier_case_id, str):
            raise TypeError("final_verifier_case_id must be a string")
        if not isinstance(self.review_arbiter_case_id, str):
            raise TypeError("review_arbiter_case_id must be a string")

    def to_json_dict(self) -> dict:
        return {
            "panel_result": self.panel_result.to_json_dict(),
            "final_verifier_case_id": self.final_verifier_case_id,
            "review_arbiter_case_id": self.review_arbiter_case_id,
        }


class ReviewAggregator:
    def aggregate(
        self,
        round_record: ReviewRound,
        rubric: RubricDefinition,
        deterministic_results: Sequence[DeterministicCheckResult],
        verdicts: Sequence[ReviewerVerdict],
        fact_report: FactCheckReport,
        arbitration: ArbitrationVerdict | None = None,
    ) -> ReviewPanelResult:
        checks = tuple(deterministic_results)
        submitted = tuple(verdicts)
        self._validate_inputs(
            round_record,
            rubric,
            checks,
            submitted,
            fact_report,
        )

        criteria = {item.criterion_id: item for item in rubric.criteria}
        findings_by_criterion = self._findings_by_criterion(submitted)
        blocking_ids: list[str] = []
        warning_ids: list[str] = []
        deterministic_blocking_ids: set[str] = set()

        for check in checks:
            if check.blocking and check.status not in {
                CriterionStatus.PASS.value,
                CriterionStatus.NOT_APPLICABLE.value,
            }:
                deterministic_blocking_ids.add(check.criterion_id)
                self._append_unique(blocking_ids, check.criterion_id)

        for criterion_id, entries in findings_by_criterion.items():
            criterion = criteria[criterion_id]
            adverse = [finding for _, finding in entries if finding.status in _ADVERSE_STATUSES]
            if not adverse:
                continue
            if criterion.blocking:
                self._append_unique(blocking_ids, criterion_id)
            elif criterion.materiality is Materiality.BACKGROUND:
                for finding in adverse:
                    self._append_unique(warning_ids, finding.finding_id)

        self._apply_fact_report(fact_report, blocking_ids, warning_ids)
        disagreements = self._find_disagreements(
            round_record,
            rubric,
            findings_by_criterion,
        )
        panel_id = f"panel_{round_record.round_id}"

        if arbitration is not None:
            disagreements = self._apply_arbitration(
                arbitration,
                panel_id,
                round_record,
                rubric,
                submitted,
                disagreements,
                blocking_ids,
                deterministic_blocking_ids,
            )

        unresolved_material = any(
            item.material and not item.resolved for item in disagreements
        )
        if unresolved_material:
            disposition = "arbitration_required"
        elif blocking_ids:
            disposition = "revision_required"
        else:
            disposition = "passed"

        return ReviewPanelResult(
            panel_id=panel_id,
            run_id=round_record.run_id,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[item.check_id for item in checks],
            verdict_ids=[item.verdict_id for item in submitted],
            fact_report_id=fact_report.report_id,
            blocking_criterion_ids=blocking_ids,
            warning_ids=warning_ids,
            disagreements=disagreements,
            disposition=disposition,
            created_at=self._created_at(
                round_record,
                submitted,
                fact_report,
                arbitration,
            ),
        )

    @staticmethod
    def _validate_inputs(
        round_record: ReviewRound,
        rubric: RubricDefinition,
        checks: Sequence[DeterministicCheckResult],
        verdicts: Sequence[ReviewerVerdict],
        fact_report: FactCheckReport,
    ) -> None:
        if not isinstance(round_record, ReviewRound):
            raise TypeError("round_record must be a ReviewRound")
        if not isinstance(rubric, RubricDefinition):
            raise TypeError("rubric must be a RubricDefinition")
        if not all(isinstance(item, DeterministicCheckResult) for item in checks):
            raise TypeError("deterministic_results must contain check results")
        if not verdicts or not all(isinstance(item, ReviewerVerdict) for item in verdicts):
            raise TypeError("verdicts must contain reviewer verdicts")
        if not isinstance(fact_report, FactCheckReport):
            raise TypeError("fact_report must be a FactCheckReport")
        if (
            round_record.run_id != rubric.run_id
            or round_record.rubric_id != rubric.rubric_id
            or round_record.rubric_digest != rubric.digest
        ):
            raise ReviewAggregationError("round and rubric identities do not match")

        round_checks = {
            item.check_id: item.digest for item in round_record.deterministic_results
        }
        supplied_checks = {item.check_id: item.digest for item in checks}
        if supplied_checks != round_checks:
            raise ReviewAggregationError(
                "deterministic results do not match the immutable review round"
            )
        criterion_ids = {item.criterion_id for item in rubric.criteria}
        verdict_ids: set[str] = set()
        for verdict in verdicts:
            if verdict.verdict_id in verdict_ids:
                raise ReviewAggregationError("reviewer verdict IDs must be unique")
            verdict_ids.add(verdict.verdict_id)
            if (
                verdict.run_id != round_record.run_id
                or verdict.round_id != round_record.round_id
                or verdict.rubric_digest != rubric.digest
            ):
                raise ReviewAggregationError(
                    "reviewer verdict does not match the review round"
                )
            if any(item.criterion_id not in criterion_ids for item in verdict.findings):
                raise ReviewAggregationError(
                    "reviewer verdict references a criterion outside the rubric"
                )
        if (
            fact_report.run_id != round_record.run_id
            or fact_report.round_id != round_record.round_id
            or fact_report.rubric_digest != rubric.digest
        ):
            raise ReviewAggregationError("fact report does not match the review round")

    @staticmethod
    def _findings_by_criterion(verdicts: Sequence[ReviewerVerdict]):
        by_criterion = {}
        for verdict in verdicts:
            for finding in verdict.findings:
                by_criterion.setdefault(finding.criterion_id, []).append(
                    (verdict, finding)
                )
        return by_criterion

    @classmethod
    def _find_disagreements(
        cls,
        round_record: ReviewRound,
        rubric: RubricDefinition,
        findings_by_criterion,
    ) -> list[ReviewDisagreement]:
        criteria = {item.criterion_id: item for item in rubric.criteria}
        disagreements: list[ReviewDisagreement] = []
        for criterion_id, entries in findings_by_criterion.items():
            criterion = criteria[criterion_id]
            if criterion.materiality is not Materiality.MATERIAL:
                continue
            reasons: list[str] = []
            statuses = {finding.status for _, finding in entries}
            if statuses & _PASSING_STATUSES and statuses & _ADVERSE_STATUSES:
                reasons.append("material_status_conflict")

            scores = [
                Decimal(str(finding.normalized_score))
                for _, finding in entries
                if finding.normalized_score is not None
            ]
            if len(scores) >= 2 and max(scores) - min(scores) >= Decimal(
                str(rubric.policy.arbitration_score_spread)
            ):
                reasons.append("material_score_spread")

            if cls._is_novelty_criterion(criterion) and any(
                Decimal(str(finding.confidence))
                < Decimal(str(rubric.policy.low_confidence_threshold))
                for _, finding in entries
            ):
                reasons.append("low_novelty_confidence")

            if not reasons:
                continue
            disagreements.append(
                ReviewDisagreement(
                    disagreement_id=f"disagreement_{round_record.round_number}_{criterion_id}",
                    criterion_id=criterion_id,
                    verdict_ids=[verdict.verdict_id for verdict, _ in entries],
                    material=True,
                    reason=",".join(reasons),
                    resolved=False,
                    arbitration_id="",
                )
            )
        return disagreements

    @staticmethod
    def _is_novelty_criterion(criterion: RubricCriterion) -> bool:
        return "novelty" in criterion.criterion_id.casefold()

    @classmethod
    def _apply_fact_report(
        cls,
        fact_report: FactCheckReport,
        blocking_ids: list[str],
        warning_ids: list[str],
    ) -> None:
        for item in fact_report.items:
            bibliography_adverse = item.bibliography_status in _ADVERSE_STATUSES
            proposition_adverse = item.proposition_status in _ADVERSE_STATUSES
            if not bibliography_adverse and not proposition_adverse:
                continue
            if item.materiality is Materiality.BACKGROUND:
                cls._append_unique(warning_ids, item.claim_id)
                continue
            if bibliography_adverse:
                cls._append_unique(blocking_ids, "fact.bibliography")
            if proposition_adverse:
                cls._append_unique(blocking_ids, "fact.proposition")

    @classmethod
    def _apply_arbitration(
        cls,
        arbitration: ArbitrationVerdict,
        panel_id: str,
        round_record: ReviewRound,
        rubric: RubricDefinition,
        verdicts: Sequence[ReviewerVerdict],
        disagreements: Sequence[ReviewDisagreement],
        blocking_ids: list[str],
        deterministic_blocking_ids: set[str],
    ) -> list[ReviewDisagreement]:
        if not isinstance(arbitration, ArbitrationVerdict):
            raise TypeError("arbitration must be an ArbitrationVerdict")
        if (
            arbitration.run_id != round_record.run_id
            or arbitration.round_id != round_record.round_id
            or arbitration.panel_id != panel_id
            or arbitration.rubric_digest != rubric.digest
        ):
            raise ReviewAggregationError("arbitration does not match the review panel")
        disagreement_by_id = {
            item.disagreement_id: item for item in disagreements
        }
        if not set(arbitration.disagreement_ids) <= set(disagreement_by_id):
            raise ReviewAggregationError(
                "arbitration references an unknown disagreement"
            )
        verdict_by_id = {item.verdict_id: item for item in verdicts}
        disputed_verdict_ids = {
            verdict_id
            for disagreement_id in arbitration.disagreement_ids
            for verdict_id in disagreement_by_id[disagreement_id].verdict_ids
        }
        expected_verdict_ids = [
            item.verdict_id
            for item in verdicts
            if item.verdict_id in disputed_verdict_ids
        ]
        if arbitration.original_verdict_ids != expected_verdict_ids:
            raise ReviewAggregationError(
                "arbitration must bind exactly the ordered disputed verdict set"
            )
        expected_packet_digests = [
            verdict_by_id[verdict_id].packet_digest
            for verdict_id in arbitration.original_verdict_ids
        ]
        if arbitration.packet_digests != expected_packet_digests:
            raise ReviewAggregationError("arbitration packet digests are stale")

        disputed_criterion_ids = {
            disagreement_by_id[item].criterion_id
            for item in arbitration.disagreement_ids
        }
        if not set(arbitration.criterion_statuses) <= disputed_criterion_ids:
            raise ReviewAggregationError(
                "arbitration may resolve only disputed criteria"
            )
        hard_veto_ids = {
            item.criterion_id for item in rubric.criteria if item.hard_veto
        }
        if set(arbitration.criterion_statuses) & hard_veto_ids:
            raise ReviewAggregationError(
                "arbitration cannot modify deterministic hard gates"
            )

        resolved_disagreements: list[ReviewDisagreement] = []
        for disagreement in disagreements:
            status = arbitration.criterion_statuses.get(disagreement.criterion_id)
            resolved = (
                disagreement.disagreement_id in arbitration.disagreement_ids
                and status is not None
                and disagreement.criterion_id
                not in arbitration.unresolved_criterion_ids
            )
            if resolved:
                if (
                    status in _PASSING_STATUSES
                    and disagreement.criterion_id
                    not in deterministic_blocking_ids
                ):
                    cls._remove(blocking_ids, disagreement.criterion_id)
                elif status in _ADVERSE_STATUSES:
                    cls._append_unique(blocking_ids, disagreement.criterion_id)
            resolved_disagreements.append(
                ReviewDisagreement(
                    disagreement_id=disagreement.disagreement_id,
                    criterion_id=disagreement.criterion_id,
                    verdict_ids=list(disagreement.verdict_ids),
                    material=disagreement.material,
                    reason=disagreement.reason,
                    resolved=resolved,
                    arbitration_id=arbitration.arbitration_id if resolved else "",
                )
            )
        return resolved_disagreements

    @staticmethod
    def _append_unique(values: list[str], value: str) -> None:
        if value not in values:
            values.append(value)

    @staticmethod
    def _remove(values: list[str], value: str) -> None:
        if value in values:
            values.remove(value)

    @staticmethod
    def _created_at(
        round_record: ReviewRound,
        verdicts: Sequence[ReviewerVerdict],
        fact_report: FactCheckReport,
        arbitration: ArbitrationVerdict | None,
    ) -> str:
        candidates = [
            round_record.created_at,
            fact_report.created_at,
            *(item.created_at for item in verdicts),
        ]
        if arbitration is not None:
            candidates.append(arbitration.created_at)
        try:
            return max(candidates, key=datetime.fromisoformat)
        except ValueError:  # pragma: no cover - contracts already validate timestamps
            return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


__all__ = [
    "ReviewAggregationError",
    "ReviewAggregationObservation",
    "ReviewAggregator",
]
