from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.infra.paths import ensure_within
from agent_app.knowledge.contracts import (
    KnowledgeItemType,
    KnowledgeQuery,
    RejectedKnowledgeItem,
    RetrievalBundle,
    RetrievedKnowledgeItem,
    SourceLocator,
)
from agent_app.knowledge.index import KnowledgeIndex, KnowledgeIndexService


class KnowledgeRetrievalError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Candidate:
    row: dict[str, object]
    base_score: float
    selection_reasons: list[str]
    components: dict[str, float]
    source_refs: list[SourceLocator]
    source_ids: set[str]


class CompetitionKnowledgeRetriever:
    def __init__(
        self,
        index_service: KnowledgeIndexService,
        *,
        trace_root: Path | str | None = None,
    ) -> None:
        self.index_service = index_service
        self.trace_root = Path(trace_root).resolve() if trace_root is not None else None

    def retrieve(self, query: KnowledgeQuery) -> RetrievalBundle:
        index = (
            self.index_service.open_version(query.index_version)
            if query.index_version
            else self.index_service.open_current()
        )
        self._validate_scope(index, query)

        lexical_scores = self._lexical_scores(index, query)
        candidates: list[_Candidate] = []
        rejected: list[RejectedKnowledgeItem] = []
        for row in index.iter_cards():
            rejection = self._filter_reason(row, query)
            if rejection:
                rejected.append(
                    RejectedKnowledgeItem(item_id=str(row["item_id"]), reason=rejection)
                )
                continue
            candidate = self._score_candidate(
                index,
                row,
                query,
                lexical_scores.get(str(row["item_id"]), 0.0),
            )
            if candidate is None:
                rejected.append(
                    RejectedKnowledgeItem(
                        item_id=str(row["item_id"]),
                        reason="unresolved_source_locator",
                    )
                )
                continue
            if candidate.base_score < 0.20:
                rejected.append(
                    RejectedKnowledgeItem(
                        item_id=str(row["item_id"]),
                        reason="insufficient_relevance",
                    )
                )
                continue
            candidates.append(candidate)

        selected_candidates, cutoff = self._select_with_source_diversity(
            candidates,
            query.top_k,
        )
        rejected.extend(
            RejectedKnowledgeItem(
                item_id=str(candidate.row["item_id"]),
                reason="below_top_k_cutoff",
            )
            for candidate in cutoff
        )
        selected_items = [
            self._to_retrieved_item(candidate, query)
            for candidate in selected_candidates
        ]
        warnings = [] if selected_items else ["no_valid_knowledge_match"]
        bundle = RetrievalBundle(
            query_id=query.query_id,
            index_version=index.manifest.index_version,
            items=selected_items,
            rejected=sorted(rejected, key=lambda item: item.item_id),
            warnings=warnings,
        )
        if self.trace_root is None:
            return bundle

        trace_path = self._write_trace(query, bundle, selected_candidates)
        return RetrievalBundle(
            query_id=bundle.query_id,
            index_version=bundle.index_version,
            items=bundle.items,
            rejected=bundle.rejected,
            warnings=bundle.warnings,
            trace_path=str(trace_path),
        )

    @staticmethod
    def _validate_scope(index: KnowledgeIndex, query: KnowledgeQuery) -> None:
        manifest = index.manifest
        if not manifest.owner_id:
            return
        if query.owner_id != manifest.owner_id or query.project_id != manifest.project_id:
            raise KnowledgeRetrievalError(
                "query scope does not match the private knowledge index scope"
            )

    @staticmethod
    def _filter_reason(row: dict[str, object], query: KnowledgeQuery) -> str:
        allowed_uses = {str(item) for item in row["allowed_uses"]}
        if query.purpose.value not in allowed_uses:
            return "purpose_not_allowed"

        contest_profiles = {str(item) for item in row["contest_profiles"]}
        requested_contests = {item.value for item in query.contest_filter}
        if requested_contests and contest_profiles and not requested_contests & contest_profiles:
            return "contest_mismatch"

        if (
            str(row["item_type"]) == KnowledgeItemType.SECTION_PATTERN_CARD.value
            and query.purpose.value == "section_writing"
        ):
            section_types = {str(item) for item in row["problem_signals"]}
            requested_sections = set(query.problem_signals)
            if requested_sections and not requested_sections & section_types:
                return "section_type_mismatch"

        model_families = {str(item) for item in row["model_families"]}
        requested_types = {
            item
            for item in [query.primary_task_type, *query.secondary_task_types]
            if item
        }
        if requested_types and model_families and not requested_types & model_families:
            return "task_type_mismatch"

        required_inputs = {str(item) for item in row["required_inputs"]}
        available_inputs = set(query.available_inputs)
        if required_inputs and not required_inputs.issubset(available_inputs):
            return "missing_required_input"
        return ""

    @classmethod
    def _score_candidate(
        cls,
        index: KnowledgeIndex,
        row: dict[str, object],
        query: KnowledgeQuery,
        lexical_score: float,
    ) -> _Candidate | None:
        components: dict[str, float] = {"purpose": 0.10}
        reasons = ["purpose_allowed"]

        model_families = {str(item) for item in row["model_families"]}
        if query.primary_task_type and query.primary_task_type in model_families:
            components["task"] = 0.30
            reasons.append("primary_task_match")
        elif model_families & set(query.secondary_task_types):
            components["task"] = 0.18
            reasons.append("secondary_task_match")

        card_signals = {str(item) for item in row["problem_signals"]}
        query_signals = set(query.problem_signals)
        signal_overlap = card_signals & query_signals
        if signal_overlap:
            denominator = max(len(query_signals), 1)
            components["signals"] = min(0.25, 0.25 * len(signal_overlap) / denominator)
            reasons.append("signal_match")

        required_inputs = {str(item) for item in row["required_inputs"]}
        if required_inputs:
            components["inputs"] = 0.15
            reasons.append("input_match")
        else:
            components["inputs"] = 0.03

        contest_profiles = {str(item) for item in row["contest_profiles"]}
        requested_contests = {item.value for item in query.contest_filter}
        if contest_profiles & requested_contests:
            components["contest"] = 0.10
            reasons.append("contest_match")
        elif not contest_profiles:
            components["contest"] = 0.03

        if lexical_score > 0:
            components["lexical"] = min(0.15, 0.15 * lexical_score)
            reasons.append("lexical_match")

        confidence = str(row["confidence"])
        if confidence == "multi_source_verified":
            components["confidence"] = 0.05
            reasons.append("multi_source_verified")
        else:
            components["confidence"] = 0.03

        source_refs = [
            from_json_dict(SourceLocator, payload)
            for payload in row["source_refs_json"]
        ]
        if not source_refs or not all(index.source_locator_exists(ref) for ref in source_refs):
            return None
        return _Candidate(
            row=row,
            base_score=min(1.0, sum(components.values())),
            selection_reasons=reasons,
            components=components,
            source_refs=source_refs,
            source_ids={ref.source_id for ref in source_refs},
        )

    @staticmethod
    def _select_with_source_diversity(
        candidates: list[_Candidate],
        top_k: int,
    ) -> tuple[list[_Candidate], list[_Candidate]]:
        remaining = list(candidates)
        selected: list[_Candidate] = []
        seen_sources: set[str] = set()
        while remaining and len(selected) < top_k:
            ranked = sorted(
                remaining,
                key=lambda candidate: (
                    candidate.base_score
                    + (0.04 if candidate.source_ids - seen_sources else 0.0),
                    candidate.base_score,
                    str(candidate.row["item_id"]),
                ),
                reverse=True,
            )
            chosen = ranked[0]
            remaining.remove(chosen)
            if chosen.source_ids - seen_sources and seen_sources:
                chosen = _Candidate(
                    row=chosen.row,
                    base_score=min(1.0, chosen.base_score + 0.04),
                    selection_reasons=[*chosen.selection_reasons, "source_diversity"],
                    components={**chosen.components, "source_diversity": 0.04},
                    source_refs=chosen.source_refs,
                    source_ids=chosen.source_ids,
                )
            selected.append(chosen)
            seen_sources.update(chosen.source_ids)
        return selected, remaining

    @staticmethod
    def _to_retrieved_item(
        candidate: _Candidate,
        query: KnowledgeQuery,
    ) -> RetrievedKnowledgeItem:
        return RetrievedKnowledgeItem(
            item_id=str(candidate.row["item_id"]),
            item_type=KnowledgeItemType(str(candidate.row["item_type"])),
            score=round(candidate.base_score, 6),
            selection_reasons=candidate.selection_reasons,
            allowed_use=query.purpose,
            source_refs=candidate.source_refs,
            content=dict(candidate.row["content_json"]),
        )

    @staticmethod
    def _lexical_scores(
        index: KnowledgeIndex,
        query: KnowledgeQuery,
    ) -> dict[str, float]:
        query_text = " ".join(
            item
            for item in (
                query.text,
                query.primary_task_type,
                *query.secondary_task_types,
                *query.problem_signals,
                *query.available_inputs,
                *query.required_outputs,
            )
            if item
        )
        hits = index.search_cards(query_text, limit=100)
        if not hits:
            return {}
        return {
            str(hit["item_id"]): 1.0 - (rank / max(len(hits), 1))
            for rank, hit in enumerate(hits)
        }

    def _write_trace(
        self,
        query: KnowledgeQuery,
        bundle: RetrievalBundle,
        selected: list[_Candidate],
    ) -> Path:
        assert self.trace_root is not None
        self.trace_root.mkdir(parents=True, exist_ok=True)
        trace_path = ensure_within(
            self.trace_root / f"query_{query.query_id}.json",
            self.trace_root,
        )
        selected_by_id = {
            str(candidate.row["item_id"]): candidate for candidate in selected
        }
        payload = {
            "query": to_json_dict(query),
            "index_version": bundle.index_version,
            "selected": [
                {
                    "item_id": item.item_id,
                    "score": item.score,
                    "selection_reasons": item.selection_reasons,
                    "components": selected_by_id[item.item_id].components,
                    "source_refs": to_json_dict(item.source_refs),
                }
                for item in bundle.items
            ],
            "rejected": to_json_dict(bundle.rejected),
            "warnings": bundle.warnings,
        }
        temp_path = trace_path.with_name(f".{trace_path.name}.{uuid4().hex}.tmp")
        try:
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temp_path.replace(trace_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        return trace_path
