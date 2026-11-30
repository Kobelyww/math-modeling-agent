from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from agent_app.domain.serialization import to_json_dict
from agent_app.knowledge.contracts import (
    Corpus,
    CoverageState,
    KnowledgeQuery,
    RetrievalPurpose,
)
from agent_app.knowledge.index import KnowledgeIndexService
from agent_app.knowledge.registry import SourceRegistry
from agent_app.knowledge.retrieval import CompetitionKnowledgeRetriever


BILINGUAL_FIXTURE_INDEX_VERSION = "kb_bilingual_fixture_v1"


@dataclass(frozen=True)
class BilingualEvaluationCase:
    case_id: str
    direction: str
    query: KnowledgeQuery
    expected_item_id: str = ""
    expected_no_match: bool = False
    required_source_corpus: Corpus | None = None

    def __post_init__(self) -> None:
        if bool(self.expected_item_id) == self.expected_no_match:
            raise ValueError(
                "evaluation case requires exactly one of expected_item_id or expected_no_match"
            )


@dataclass(frozen=True)
class BilingualCaseResult:
    case_id: str
    direction: str
    passed: bool
    selected_item_ids: list[str]
    selected_source_corpora: list[str]
    warnings: list[str]
    contest_filter_violated: bool = False
    failure_reason: str = ""


@dataclass(frozen=True)
class BilingualEvaluationReport:
    index_version: str
    created_at: str
    case_count: int
    passed_count: int
    top1_accuracy: float
    no_match_accuracy: float
    contest_filter_violation_count: int
    direction_accuracy: dict[str, float]
    results: list[BilingualCaseResult] = field(default_factory=list)
    report_path: str = ""
    schema_version: int = 1


class BilingualRetrievalEvaluator:
    def __init__(
        self,
        retriever: CompetitionKnowledgeRetriever,
        *,
        source_registry: SourceRegistry,
    ) -> None:
        self.retriever = retriever
        self.source_registry = source_registry

    def evaluate(
        self,
        cases: list[BilingualEvaluationCase],
        *,
        output_path: Path | str,
    ) -> BilingualEvaluationReport:
        if not cases:
            raise ValueError("bilingual evaluation requires at least one case")
        results = [self._evaluate_case(case) for case in cases]
        top1_cases = [case for case in cases if not case.expected_no_match]
        no_match_cases = [case for case in cases if case.expected_no_match]
        result_by_id = {result.case_id: result for result in results}
        top1_passed = sum(result_by_id[case.case_id].passed for case in top1_cases)
        no_match_passed = sum(
            result_by_id[case.case_id].passed for case in no_match_cases
        )
        direction_totals = Counter(case.direction for case in cases)
        direction_passed = Counter(
            result.direction for result in results if result.passed
        )
        report_path = Path(output_path).resolve()
        report = BilingualEvaluationReport(
            index_version=cases[0].query.index_version,
            created_at=datetime.now().astimezone().replace(microsecond=0).isoformat(),
            case_count=len(cases),
            passed_count=sum(result.passed for result in results),
            top1_accuracy=round(top1_passed / len(top1_cases), 6),
            no_match_accuracy=(
                round(no_match_passed / len(no_match_cases), 6)
                if no_match_cases
                else 1.0
            ),
            contest_filter_violation_count=sum(
                result.contest_filter_violated for result in results
            ),
            direction_accuracy={
                direction: round(
                    direction_passed[direction] / direction_totals[direction],
                    6,
                )
                for direction in sorted(direction_totals)
            },
            results=results,
            report_path=str(report_path),
        )
        self._atomic_write_json(report_path, to_json_dict(report))
        return report

    def _evaluate_case(self, case: BilingualEvaluationCase) -> BilingualCaseResult:
        bundle = self.retriever.retrieve(case.query)
        selected_ids = [item.item_id for item in bundle.items]
        selected_corpora = sorted(
            {
                self.source_registry.get(ref.source_id).corpus.value
                for item in bundle.items
                for ref in item.source_refs
            }
        )
        contest_filter_violated = self._contest_filter_violated(case, bundle.items)
        if case.expected_no_match:
            passed = (
                not selected_ids
                and "no_valid_knowledge_match" in bundle.warnings
                and not contest_filter_violated
            )
            failure_reason = "" if passed else "expected an honest no-match result"
        else:
            top1_matches = bool(selected_ids) and selected_ids[0] == case.expected_item_id
            required_corpus_present = (
                case.required_source_corpus is None
                or case.required_source_corpus.value in selected_corpora
            )
            passed = top1_matches and required_corpus_present and not contest_filter_violated
            failure_reasons = []
            if not top1_matches:
                failure_reasons.append("top1_item_mismatch")
            if not required_corpus_present:
                failure_reasons.append("missing_cross_language_source_corpus")
            if contest_filter_violated:
                failure_reasons.append("contest_filter_violation")
            failure_reason = ",".join(failure_reasons)
        return BilingualCaseResult(
            case_id=case.case_id,
            direction=case.direction,
            passed=passed,
            selected_item_ids=selected_ids,
            selected_source_corpora=selected_corpora,
            warnings=list(bundle.warnings),
            contest_filter_violated=contest_filter_violated,
            failure_reason=failure_reason,
        )

    @staticmethod
    def _contest_filter_violated(case: BilingualEvaluationCase, items: list) -> bool:
        requested = {corpus.value for corpus in case.query.contest_filter}
        if not requested:
            return False
        for item in items:
            profiles = {
                str(profile) for profile in item.content.get("contest_profiles", [])
            }
            if profiles and not profiles & requested:
                return True
        return False

    @staticmethod
    def _atomic_write_json(path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temp_path.write_bytes(content)
            temp_path.replace(path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


def default_bilingual_fixture_cases() -> list[BilingualEvaluationCase]:
    common_prediction = {
        "index_version": BILINGUAL_FIXTURE_INDEX_VERSION,
        "workflow_family": "cumcm",
        "stage": "plan_model",
        "purpose": RetrievalPurpose.METHOD_PLANNING,
        "primary_task_type": "prediction",
        "problem_signals": ["time_ordered_data", "forecast"],
        "available_inputs": ["timestamped_observations", "forecast_horizon"],
        "contest_filter": [Corpus.CUMCM, Corpus.MCM_ICM],
    }
    return [
        BilingualEvaluationCase(
            case_id="zh_prediction_to_en",
            direction="zh_to_en",
            query=KnowledgeQuery(
                query_id="eval_zh_prediction_to_en",
                language="zh-CN",
                text="按时间顺序验证预测模型",
                **common_prediction,
            ),
            expected_item_id="method_rolling_validation_bilingual",
            required_source_corpus=Corpus.MCM_ICM,
        ),
        BilingualEvaluationCase(
            case_id="en_robustness_to_zh",
            direction="en_to_zh",
            query=KnowledgeQuery(
                query_id="eval_en_robustness_to_zh",
                index_version=BILINGUAL_FIXTURE_INDEX_VERSION,
                workflow_family="mcm_icm",
                stage="plan_model",
                purpose=RetrievalPurpose.METHOD_PLANNING,
                primary_task_type="optimization",
                secondary_task_types=["uncertainty_and_robustness"],
                problem_signals=["uncertain_demand", "capacity_constraint"],
                available_inputs=["scenario_parameters", "capacity_limits"],
                language="en",
                contest_filter=[Corpus.CUMCM, Corpus.MCM_ICM],
                text="robust capacity planning under uncertain demand",
            ),
            expected_item_id="method_scenario_robust_bilingual",
            required_source_corpus=Corpus.CUMCM,
        ),
        BilingualEvaluationCase(
            case_id="honest_no_match",
            direction="no_match",
            query=KnowledgeQuery(
                query_id="eval_honest_no_match",
                index_version=BILINGUAL_FIXTURE_INDEX_VERSION,
                workflow_family="cumcm",
                stage="plan_model",
                purpose=RetrievalPurpose.METHOD_PLANNING,
                primary_task_type="differential_or_physical_model",
                problem_signals=["partial_differential_equation"],
                available_inputs=["boundary_conditions"],
                contest_filter=[Corpus.CUMCM, Corpus.MCM_ICM],
            ),
            expected_no_match=True,
        ),
        BilingualEvaluationCase(
            case_id="letter_wording_prediction",
            direction="routing_invariance",
            query=KnowledgeQuery(
                query_id="eval_letter_wording_prediction",
                text="2024 年 B 题",
                **common_prediction,
            ),
            expected_item_id="method_rolling_validation_bilingual",
            required_source_corpus=Corpus.MCM_ICM,
        ),
        BilingualEvaluationCase(
            case_id="neutral_wording_prediction",
            direction="routing_invariance",
            query=KnowledgeQuery(
                query_id="eval_neutral_wording_prediction",
                text="预测任务",
                **common_prediction,
            ),
            expected_item_id="method_rolling_validation_bilingual",
            required_source_corpus=Corpus.MCM_ICM,
        ),
        BilingualEvaluationCase(
            case_id="cumcm_section_pattern_isolation",
            direction="contest_writing_isolation",
            query=KnowledgeQuery(
                query_id="eval_cumcm_section_pattern_isolation",
                index_version=BILINGUAL_FIXTURE_INDEX_VERSION,
                workflow_family="cumcm",
                stage="draft_competition_paper",
                purpose=RetrievalPurpose.SECTION_WRITING,
                primary_task_type="optimization",
                problem_signals=["result_analysis"],
                available_inputs=["claim_map", "result_tables", "limitations"],
                language="zh-CN",
                contest_filter=[Corpus.CUMCM],
            ),
            expected_item_id="section_result_analysis_bilingual",
            required_source_corpus=Corpus.CUMCM,
        ),
    ]


def run_fixture_bilingual_evaluation(
    *,
    fixture_root: Path | str,
    output_root: Path | str,
) -> BilingualEvaluationReport:
    fixture_path = Path(fixture_root).resolve()
    output_path = Path(output_root).resolve()
    with tempfile.TemporaryDirectory(prefix="agent-app-bilingual-eval-") as temp_dir:
        index_service = KnowledgeIndexService(
            fixture_path,
            Path(temp_dir) / "indexes",
        )
        index_service.build_index(
            BILINGUAL_FIXTURE_INDEX_VERSION,
            CoverageState.FIXTURE,
        )
        evaluator = BilingualRetrievalEvaluator(
            CompetitionKnowledgeRetriever(index_service),
            source_registry=SourceRegistry(fixture_path),
        )
        return evaluator.evaluate(
            default_bilingual_fixture_cases(),
            output_path=output_path / "bilingual_fixture_v1.json",
        )
