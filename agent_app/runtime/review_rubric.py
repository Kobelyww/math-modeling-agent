from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Sequence

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore
from agent_app.runtime.review_contracts import (
    EvaluationMode,
    Materiality,
    ReviewPolicy,
    RubricCriterion,
    RubricDefinition,
)
from agent_app.runtime.review_ledger import ReviewLedger


class RubricServiceError(RuntimeError):
    pass


class RubricService:
    def __init__(
        self,
        *,
        goal_graph_store: GoalGraphStore,
        artifact_graph: ArtifactGraph,
        review_ledger: ReviewLedger,
        governed_cards: Sequence[RubricCriterion] = (),
    ) -> None:
        database_path = review_ledger.database.path
        if goal_graph_store.database.path != database_path:
            raise ValueError("goal graph store and review ledger must share a database")
        if artifact_graph.database.path != database_path:
            raise ValueError("artifact graph and review ledger must share a database")
        cards = tuple(governed_cards)
        if not all(isinstance(card, RubricCriterion) for card in cards):
            raise TypeError("governed_cards must contain RubricCriterion values")
        self.goal_graph_store = goal_graph_store
        self.artifact_graph = artifact_graph
        self.review_ledger = review_ledger
        self.governed_cards = cards

    def freeze(self, run_id: str, round_number: int) -> RubricDefinition:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be nonblank")
        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or not 1 <= round_number <= 3
        ):
            raise ValueError("round_number must be between 1 and 3")
        run_id = run_id.strip()
        goal_graph = self.goal_graph_store.current(run_id)
        if goal_graph is None:
            raise RubricServiceError("current GoalGraph is required to freeze a rubric")
        problem_artifact = self._current_problem_contract(run_id, goal_graph)
        problem_payload = self._read_problem_contract(problem_artifact)
        project_type, problem_types = self._problem_identity(
            problem_artifact,
            problem_payload,
        )

        existing = self._existing(run_id, round_number)
        if existing is not None:
            if (
                existing.problem_contract_digest == problem_artifact.digest
                and existing.goal_graph_digest == goal_graph.digest
                and existing.project_type == project_type
                and existing.problem_types == problem_types
            ):
                return existing
            raise RubricServiceError(
                "rubric inputs changed; freeze them in a new review round"
            )

        criteria, sources = self._build_criteria(goal_graph, problem_types)
        rubric = RubricDefinition(
            rubric_id=self._rubric_id(run_id, round_number),
            run_id=run_id,
            round_number=round_number,
            version=round_number,
            problem_contract_digest=problem_artifact.digest,
            goal_graph_digest=goal_graph.digest,
            project_type=project_type,
            problem_types=problem_types,
            criteria=criteria,
            policy=ReviewPolicy(),
            sources=sources,
            rationale=(
                "Frozen deterministic invariants, competition criteria, inferred "
                "problem types, and current GoalGraph acceptance conditions."
            ),
            created_by_event_id=f"event_rubric_freeze_round_{round_number}",
            created_at=self._now(),
        )
        return self.review_ledger.save_rubric(rubric)

    def _build_criteria(
        self,
        goal_graph: GoalGraph,
        problem_types: list[str],
    ) -> tuple[list[RubricCriterion], list[str]]:
        criteria = [*self._deterministic_criteria(), *self._competition_criteria()]
        sources = ["fixed:deterministic:v1", "fixed:competition:v1"]
        for problem_type in problem_types:
            token = hashlib.sha256(problem_type.encode("utf-8")).hexdigest()[:16]
            criteria.append(
                RubricCriterion(
                    criterion_id=f"problem_type.{token}.validity",
                    title=f"{problem_type} method validity",
                    requirement=(
                        f"The selected {problem_type} method fits the current problem "
                        "contract and is derived explicitly."
                    ),
                    reviewer_role="model_reviewer",
                    evaluation_mode=EvaluationMode.LLM,
                    weight=0.8,
                    blocking=True,
                    hard_veto=False,
                    materiality=Materiality.MATERIAL,
                    required_evidence_kinds=["formula_id", "markdown_block"],
                    pass_rule="The model choice and derivation fit the inferred problem type.",
                    absolute_tolerance="",
                    relative_tolerance="",
                    revision_route="model",
                    affected_artifact_kinds=[
                        "model",
                        "experiment",
                        "result",
                        "claim",
                        "section",
                    ],
                )
            )
            sources.append(f"problem_type:{problem_type}")
        for node in goal_graph.nodes:
            for index, acceptance in enumerate(node.acceptance_criteria):
                identity = hashlib.sha256(
                    f"{node.goal_id}\0{index}\0{acceptance}".encode("utf-8")
                ).hexdigest()[:20]
                criteria.append(
                    RubricCriterion(
                        criterion_id=f"goal.acceptance.{identity}",
                        title="Goal acceptance condition",
                        requirement=acceptance,
                        reviewer_role="model_reviewer",
                        evaluation_mode=EvaluationMode.HYBRID,
                        weight=0.8,
                        blocking=True,
                        hard_veto=False,
                        materiality=Materiality.MATERIAL,
                        required_evidence_kinds=[],
                        pass_rule=(
                            "Current artifacts and reviewer evidence satisfy this exact "
                            "GoalGraph acceptance condition."
                        ),
                        absolute_tolerance="",
                        relative_tolerance="",
                        revision_route="model",
                        affected_artifact_kinds=[
                            "model",
                            "experiment",
                            "result",
                            "claim",
                            "section",
                        ],
                    )
                )
                sources.append(f"goal:{node.goal_id}:acceptance:{index}")

        fixed_by_id = {criterion.criterion_id: criterion for criterion in criteria}
        for card in self.governed_cards:
            existing = fixed_by_id.get(card.criterion_id)
            if existing is not None:
                if (
                    existing.hard_veto and not card.hard_veto
                    or existing.blocking and not card.blocking
                    or card.weight < existing.weight
                ):
                    raise RubricServiceError(
                        "governed rubric card cannot weaken a fixed criterion"
                    )
                raise RubricServiceError(
                    "governed rubric card duplicates a frozen criterion ID"
                )
            criteria.append(card)
            fixed_by_id[card.criterion_id] = card
            sources.append(f"governed_card:{card.criterion_id}")
        return criteria, sources

    @staticmethod
    def _deterministic_criteria() -> list[RubricCriterion]:
        return [
            RubricCriterion(
                criterion_id="evidence.current_artifact",
                title="Current artifact evidence",
                requirement=(
                    "Every material locator resolves to the exact current artifact bytes."
                ),
                reviewer_role="fact_checker",
                evaluation_mode=EvaluationMode.DETERMINISTIC,
                weight=1.0,
                blocking=True,
                hard_veto=True,
                materiality=Materiality.MATERIAL,
                required_evidence_kinds=[
                    "csv_cell",
                    "json_pointer",
                    "formula_id",
                    "table_id",
                    "figure_id",
                    "markdown_block",
                ],
                pass_rule="All material locators are current and exact.",
                absolute_tolerance="",
                relative_tolerance="",
                revision_route="paper_value",
                affected_artifact_kinds=["claim", "section", "review", "package"],
            ),
            RubricCriterion(
                criterion_id="numeric.current",
                title="Current numeric evidence",
                requirement="Every material number matches a frozen current result cell.",
                reviewer_role="fact_checker",
                evaluation_mode=EvaluationMode.DETERMINISTIC,
                weight=1.0,
                blocking=True,
                hard_veto=True,
                materiality=Materiality.MATERIAL,
                required_evidence_kinds=["csv_cell"],
                pass_rule="Material numbers match their frozen comparison policy.",
                absolute_tolerance="",
                relative_tolerance="",
                revision_route="paper_value",
                affected_artifact_kinds=["claim", "section", "review", "package"],
            ),
        ]

    @staticmethod
    def _competition_criteria() -> list[RubricCriterion]:
        definitions = (
            (
                "model.formulation",
                "Mathematical formulation",
                "The formulation, assumptions, variables, and derivation answer the goals.",
                "model_reviewer",
                "model",
                ["formula_id", "markdown_block"],
                ["model", "experiment", "result", "claim", "section"],
            ),
            (
                "experiment.reproducible",
                "Experiment reproducibility",
                "The declared algorithm and experiment reproduce the frozen result.",
                "experiment_reviewer",
                "experiment",
                ["json_pointer", "csv_cell", "code_span"],
                ["experiment", "result", "claim", "section"],
            ),
            (
                "paper.explanation",
                "Paper explanation",
                "The section derives, interprets, and limits each material result.",
                "paper_reviewer",
                "section",
                ["markdown_block", "csv_cell"],
                ["claim", "section"],
            ),
            (
                "fact.proposition",
                "External proposition support",
                "Every material external proposition is supported by a source snapshot.",
                "fact_checker",
                "claim",
                ["source_span", "json_pointer"],
                ["claim", "section", "reference"],
            ),
        )
        return [
            RubricCriterion(
                criterion_id=criterion_id,
                title=title,
                requirement=requirement,
                reviewer_role=role,
                evaluation_mode=EvaluationMode.HYBRID,
                weight=0.9,
                blocking=True,
                hard_veto=False,
                materiality=Materiality.MATERIAL,
                required_evidence_kinds=evidence_kinds,
                pass_rule=requirement,
                absolute_tolerance="",
                relative_tolerance="",
                revision_route=route,
                affected_artifact_kinds=affected,
            )
            for (
                criterion_id,
                title,
                requirement,
                role,
                route,
                evidence_kinds,
                affected,
            ) in definitions
        ]

    def _current_problem_contract(
        self,
        run_id: str,
        goal_graph: GoalGraph,
    ) -> ArtifactVersion:
        artifacts = self.artifact_graph.list_current(run_id, include_stale=True)
        matching = [
            artifact
            for artifact in artifacts
            if artifact.artifact_id == goal_graph.source_artifact_id
        ]
        if len(matching) != 1:
            raise RubricServiceError(
                "GoalGraph source artifact is not the current problem contract"
            )
        artifact = matching[0]
        if artifact.kind != "problem_contract" or artifact.state is not ArtifactState.VALID:
            raise RubricServiceError("current problem contract is missing or stale")
        if artifact.digest != goal_graph.source_digest:
            raise RubricServiceError(
                "GoalGraph source digest does not match the current problem contract"
            )
        return artifact

    def _read_problem_contract(self, artifact: ArtifactVersion) -> dict:
        path = self.artifact_graph.run_dir / artifact.logical_path
        if path.is_symlink():
            raise RubricServiceError("problem contract path must not be a symlink")
        try:
            content = path.read_bytes()
        except FileNotFoundError as exc:
            raise RubricServiceError("problem contract bytes are missing") from exc
        if hashlib.sha256(content).hexdigest() != artifact.digest:
            raise RubricServiceError("problem contract bytes changed after registration")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RubricServiceError("problem contract must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise RubricServiceError("problem contract must be a JSON object")
        return payload

    @staticmethod
    def _problem_identity(
        artifact: ArtifactVersion,
        payload: dict,
    ) -> tuple[str, list[str]]:
        project_type = artifact.metadata.get(
            "project_type",
            payload.get("project_type", "cumcm"),
        )
        if not isinstance(project_type, str) or not project_type.strip():
            raise RubricServiceError("project_type must be nonblank")
        raw_problem_types = artifact.metadata.get("problem_types")
        if raw_problem_types is None:
            raw_problem_types = payload.get("problem_types")
        if raw_problem_types is None:
            raw_problem_types = []
            for item in payload.get("subproblems", []):
                if not isinstance(item, dict):
                    continue
                primary = item.get("problem_type") or item.get("primary_type")
                if primary:
                    raw_problem_types.append(primary)
                secondary = item.get("secondary_types", [])
                if isinstance(secondary, list):
                    raw_problem_types.extend(secondary)
        if not isinstance(raw_problem_types, list):
            raise RubricServiceError("problem_types must be a list")
        problem_types = [
            str(item).strip() for item in raw_problem_types if str(item).strip()
        ]
        problem_types = list(dict.fromkeys(problem_types))
        if not problem_types:
            problem_types = ["general_modeling"]
        return project_type.strip(), problem_types

    def _existing(self, run_id: str, round_number: int) -> RubricDefinition | None:
        with self.review_ledger.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM review_rubrics
                WHERE run_id = ? AND round_number = ?
                """,
                (run_id, round_number),
            ).fetchone()
        if row is None:
            return None
        return RubricDefinition.from_json_dict(json.loads(row["payload_json"]))

    @staticmethod
    def _rubric_id(run_id: str, round_number: int) -> str:
        token = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:24]
        return f"rubric_{token}_round_{round_number}"

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


__all__ = ["RubricService", "RubricServiceError"]
