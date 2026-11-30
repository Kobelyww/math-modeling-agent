from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion, RuntimeStatus
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphCodec
from agent_app.runtime.review_contracts import (
    CriterionStatus,
    FactCheckReport,
    Materiality,
    ReviewFinding,
    ReviewPanelResult,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)
from agent_app.runtime.revision_contracts import (
    RevisionRound,
    RevisionRoute,
    RevisionTask,
    RevisionTaskState,
)


_ROUTE_INVALIDATIONS: dict[RevisionRoute, tuple[str, ...]] = {
    RevisionRoute.MODEL: (
        "experiment",
        "result",
        "claim",
        "section",
        "review",
        "package",
    ),
    RevisionRoute.EXPERIMENT: (
        "result",
        "claim",
        "section",
        "review",
        "package",
    ),
    RevisionRoute.PAPER_VALUE: ("claim", "section", "review", "package"),
    RevisionRoute.SECTION: ("section", "review", "package"),
    RevisionRoute.CLAIM: (
        "claim",
        "section",
        "reference",
        "review",
        "package",
    ),
    RevisionRoute.PRESENTATION: ("section", "review", "package"),
}
_ROUTE_TARGET_KINDS: dict[RevisionRoute, frozenset[str]] = {
    RevisionRoute.MODEL: frozenset({"model", "model_contract"}),
    RevisionRoute.EXPERIMENT: frozenset({"experiment", "experiment_contract"}),
    RevisionRoute.PAPER_VALUE: frozenset({"claim", "paper_section", "section"}),
    RevisionRoute.SECTION: frozenset({"paper_section", "section"}),
    RevisionRoute.CLAIM: frozenset({"claim"}),
    RevisionRoute.PRESENTATION: frozenset({"paper_section", "section", "asset"}),
}
_ROUTE_SPECIALISTS: dict[RevisionRoute, str] = {
    RevisionRoute.MODEL: "model_strategist",
    RevisionRoute.EXPERIMENT: "experiment_optimizer",
    RevisionRoute.PAPER_VALUE: "section_writer",
    RevisionRoute.SECTION: "section_writer",
    RevisionRoute.CLAIM: "research_scout",
    RevisionRoute.PRESENTATION: "section_writer",
}
_ROUTE_ORDER = {
    RevisionRoute.MODEL: 0,
    RevisionRoute.EXPERIMENT: 1,
    RevisionRoute.CLAIM: 2,
    RevisionRoute.PAPER_VALUE: 3,
    RevisionRoute.SECTION: 4,
    RevisionRoute.PRESENTATION: 5,
}
_ROUTE_REVIEWERS: dict[RevisionRoute, tuple[str, ...]] = {
    RevisionRoute.MODEL: (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    ),
    RevisionRoute.EXPERIMENT: (
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
    ),
    RevisionRoute.PAPER_VALUE: ("paper_reviewer", "fact_checker"),
    RevisionRoute.SECTION: ("paper_reviewer",),
    RevisionRoute.CLAIM: ("paper_reviewer", "fact_checker"),
    RevisionRoute.PRESENTATION: ("paper_reviewer",),
}
_REVIEWER_ORDER = (
    "model_reviewer",
    "experiment_reviewer",
    "paper_reviewer",
    "fact_checker",
)
_ADVERSE_STATUSES = frozenset(
    {
        CriterionStatus.FAIL,
        CriterionStatus.LIMITED,
        CriterionStatus.UNVERIFIABLE,
    }
)


class RevisionCompilationError(ValueError):
    pass


@dataclass(frozen=True)
class _RevisionCandidate:
    finding_id: str
    criterion_id: str
    status: CriterionStatus
    actionable_gap: str
    revision_route: str
    affected_artifact_ids: list[str]
    affected_versions: dict[str, int]


@dataclass(frozen=True)
class RevisionRoundDecision:
    stop: bool
    runtime_status: RuntimeStatus
    reason_codes: list[str]
    pending_task_ids: list[str]
    blocking_signature: str

    def __post_init__(self) -> None:
        if type(self.stop) is not bool:
            raise TypeError("stop must be a boolean")
        object.__setattr__(self, "runtime_status", RuntimeStatus(self.runtime_status))
        if not isinstance(self.reason_codes, list) or not all(
            isinstance(item, str) and item for item in self.reason_codes
        ):
            raise TypeError("reason_codes must contain nonblank strings")
        if not isinstance(self.pending_task_ids, list) or not all(
            isinstance(item, str) and item for item in self.pending_task_ids
        ):
            raise TypeError("pending_task_ids must contain nonblank strings")
        if not isinstance(self.blocking_signature, str):
            raise TypeError("blocking_signature must be a string")

    def to_json_dict(self) -> dict:
        return {
            "stop": self.stop,
            "runtime_status": self.runtime_status.value,
            "reason_codes": list(self.reason_codes),
            "pending_task_ids": list(self.pending_task_ids),
            "blocking_signature": self.blocking_signature,
        }


class RevisionTaskCompiler:
    @classmethod
    def unresolved_attempt_ids(
        cls,
        tasks: Sequence[RevisionTask],
    ) -> tuple[str, ...]:
        values = tuple(tasks)
        if not all(isinstance(task, RevisionTask) for task in values):
            raise TypeError("revision attempts must contain RevisionTask values")
        groups: dict[str, list[RevisionTask]] = {}
        for task in values:
            groups.setdefault(cls._attempt_signature(task), []).append(task)
        unresolved: list[str] = []
        for attempts in groups.values():
            if any(
                task.state is RevisionTaskState.COMPLETED
                for task in attempts
            ):
                continue
            live = [
                task
                for task in attempts
                if task.state
                in {RevisionTaskState.PENDING, RevisionTaskState.CLAIMED}
            ]
            selected = live or attempts
            unresolved.append(sorted(selected, key=lambda task: task.task_id)[-1].task_id)
        return tuple(sorted(unresolved))

    @staticmethod
    def affected_reviewer_roles(
        tasks: Sequence[RevisionTask],
    ) -> tuple[str, ...]:
        values = tuple(tasks)
        if not all(isinstance(task, RevisionTask) for task in values):
            raise TypeError("tasks must contain only RevisionTask values")
        affected = {
            role
            for task in values
            for role in _ROUTE_REVIEWERS[task.route]
        }
        return tuple(role for role in _REVIEWER_ORDER if role in affected)

    def reconcile_attempts(
        self,
        compiled_tasks: Sequence[RevisionTask],
        persisted_tasks: Sequence[RevisionTask],
    ) -> tuple[
        tuple[RevisionTask, ...],
        tuple[RevisionTask, ...],
        dict[str, str],
    ]:
        compiled = tuple(compiled_tasks)
        persisted = tuple(persisted_tasks)
        if not all(isinstance(task, RevisionTask) for task in (*compiled, *persisted)):
            raise TypeError("revision attempts must contain RevisionTask values")
        if not compiled:
            return (), (), {}
        run_rounds = {(task.run_id, task.round_id) for task in compiled}
        if len(run_rounds) != 1:
            raise RevisionCompilationError(
                "compiled revision tasks must share one run and round"
            )
        run_round = next(iter(run_rounds))
        if any((task.run_id, task.round_id) != run_round for task in persisted):
            raise RevisionCompilationError(
                "persisted revision attempts must share the compiled run and round"
            )

        selected_by_base: dict[str, RevisionTask] = {}
        created_by_base: dict[str, RevisionTask] = {}
        retry_origins: dict[str, str] = {}
        for baseline in compiled:
            candidates = sorted(
                (
                    task
                    for task in persisted
                    if self._attempt_signature(task)
                    == self._attempt_signature(baseline)
                ),
                key=lambda task: task.task_id,
            )
            active = [
                task
                for task in candidates
                if task.state
                in {
                    RevisionTaskState.PENDING,
                    RevisionTaskState.CLAIMED,
                    RevisionTaskState.COMPLETED,
                }
            ]
            if len(active) > 1:
                raise RevisionCompilationError(
                    "revision finding has multiple active attempts"
                )
            if active:
                selected_by_base[baseline.task_id] = active[0]
                continue
            if not candidates:
                selected_by_base[baseline.task_id] = baseline
                created_by_base[baseline.task_id] = baseline
                continue

            retry_of = candidates[-1]
            attempt_number = len(candidates) + 1
            token = hashlib.sha256(
                f"{baseline.task_id}:attempt:{attempt_number}".encode("utf-8")
            ).hexdigest()[:24]
            retry = replace(
                baseline,
                task_id=f"revision_{token}",
                prerequisite_task_ids=[],
                state=RevisionTaskState.PENDING,
                idempotency_key=(
                    f"revision:{baseline.round_id}:retry:{attempt_number}:{token}"
                ),
            )
            selected_by_base[baseline.task_id] = retry
            created_by_base[baseline.task_id] = retry
            retry_origins[retry.task_id] = retry_of.task_id

        remapped: dict[str, RevisionTask] = {}
        for baseline in compiled:
            selected = selected_by_base[baseline.task_id]
            if baseline.task_id in created_by_base:
                selected = replace(
                    selected,
                    prerequisite_task_ids=[
                        selected_by_base.get(prerequisite_id, baseline).task_id
                        if prerequisite_id in selected_by_base
                        else prerequisite_id
                        for prerequisite_id in baseline.prerequisite_task_ids
                    ],
                )
            remapped[baseline.task_id] = selected

        active_tasks = tuple(
            sorted(remapped.values(), key=lambda task: task.task_id)
        )
        created_tasks = tuple(
            sorted(
                (
                    remapped[base_id]
                    for base_id in created_by_base
                ),
                key=lambda task: task.task_id,
            )
        )
        return active_tasks, created_tasks, retry_origins

    @staticmethod
    def _attempt_signature(task: RevisionTask) -> str:
        payload = {
            "run_id": task.run_id,
            "round_id": task.round_id,
            "goal_id": task.goal_id,
            "finding_ids": task.finding_ids,
            "route": task.route.value,
            "target_artifact_ids": task.target_artifact_ids,
            "target_versions": task.target_versions,
            "target_digests": task.target_digests,
            "read_scopes": task.read_scopes,
            "write_scopes": task.write_scopes,
            "acceptance_conditions": task.acceptance_conditions,
        }
        return hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def compile(
        self,
        panel_result: ReviewPanelResult,
        rubric: RubricDefinition,
        artifact_graph: ArtifactGraph,
    ) -> Sequence[RevisionTask]:
        if not isinstance(panel_result, ReviewPanelResult):
            raise TypeError("panel_result must be a ReviewPanelResult")
        if not isinstance(rubric, RubricDefinition):
            raise TypeError("rubric must be a RubricDefinition")
        if not isinstance(artifact_graph, ArtifactGraph):
            raise TypeError("artifact_graph must be an ArtifactGraph")
        if (
            panel_result.run_id != rubric.run_id
            or panel_result.rubric_digest != rubric.digest
        ):
            raise RevisionCompilationError("panel and rubric identities do not match")
        if not panel_result.blocking_criterion_ids:
            return ()

        criteria = {item.criterion_id: item for item in rubric.criteria}
        unknown = set(panel_result.blocking_criterion_ids) - set(criteria)
        if unknown:
            raise RevisionCompilationError(
                "panel contains blocking criteria outside the frozen rubric"
            )
        findings = self._load_findings(panel_result, artifact_graph)
        findings.extend(
            self._load_fact_findings(
                panel_result,
                criteria,
                artifact_graph,
            )
        )
        findings_by_criterion: dict[str, list[_RevisionCandidate]] = {}
        for finding in findings:
            if finding.status in _ADVERSE_STATUSES:
                findings_by_criterion.setdefault(finding.criterion_id, []).append(
                    finding
                )

        goal_graph = self._load_goal_graph(panel_result.run_id, artifact_graph)
        tasks: list[RevisionTask] = []
        target_paths: dict[str, tuple[Path, ...]] = {}
        for criterion_id in panel_result.blocking_criterion_ids:
            criterion = criteria[criterion_id]
            criterion_findings = findings_by_criterion.get(criterion_id, [])
            if not criterion_findings:
                raise RevisionCompilationError(
                    f"blocking criterion {criterion_id} has no persisted adverse finding"
                )
            for finding in criterion_findings:
                task, paths = self._compile_finding(
                    panel_result,
                    criterion,
                    finding,
                    artifact_graph,
                    goal_graph,
                )
                tasks.append(task)
                target_paths[task.task_id] = paths

        tasks = self._attach_task_dependencies(
            tasks,
            target_paths,
            goal_graph,
            artifact_graph,
        )
        return tuple(sorted(tasks, key=lambda item: item.task_id))

    def ready(
        self,
        tasks: Sequence[RevisionTask],
        completed_task_ids: set[str],
        current_artifact_ids: set[str],
    ) -> Sequence[RevisionTask]:
        values = tuple(tasks)
        if not all(isinstance(task, RevisionTask) for task in values):
            raise TypeError("tasks must contain RevisionTask values")
        known_ids = {task.task_id for task in values}
        unknown = set(completed_task_ids) - known_ids
        if unknown:
            raise RevisionCompilationError(
                "completed_task_ids contains unknown revision tasks"
            )
        current_ids = set(current_artifact_ids)
        return tuple(
            task
            for task in values
            if task.state is RevisionTaskState.PENDING
            and task.task_id not in completed_task_ids
            and set(task.prerequisite_task_ids) <= completed_task_ids
            and set(task.prerequisite_artifact_ids) <= current_ids
            and set(task.target_artifact_ids) <= current_ids
        )

    def verify(
        self,
        task: RevisionTask,
        observed_artifacts: Sequence[ArtifactVersion],
    ) -> RevisionTask:
        if not isinstance(task, RevisionTask):
            raise TypeError("task must be a RevisionTask")
        if task.state is not RevisionTaskState.CLAIMED:
            raise RevisionCompilationError("only a claimed revision task can be verified")
        observed = tuple(observed_artifacts)
        if not all(isinstance(item, ArtifactVersion) for item in observed):
            raise TypeError("observed_artifacts must contain ArtifactVersion values")
        by_scope = {
            self._workspace_scope(item.logical_path): item for item in observed
        }
        accepted = True
        for artifact_id, scope in zip(task.target_artifact_ids, task.write_scopes):
            replacement = by_scope.get(scope)
            if replacement is None or not (
                replacement.run_id == task.run_id
                and replacement.state is ArtifactState.VALID
                and replacement.version > task.target_versions[artifact_id]
                and replacement.digest != task.target_digests[artifact_id]
            ):
                accepted = False
                break
        return replace(
            task,
            state=(
                RevisionTaskState.COMPLETED
                if accepted
                else RevisionTaskState.FAILED
            ),
        )

    def _compile_finding(
        self,
        panel: ReviewPanelResult,
        criterion: RubricCriterion,
        finding: _RevisionCandidate,
        artifact_graph: ArtifactGraph,
        goal_graph: GoalGraph | None,
    ) -> tuple[RevisionTask, tuple[Path, ...]]:
        try:
            route = RevisionRoute(criterion.revision_route)
        except ValueError as exc:
            raise RevisionCompilationError(
                f"criterion {criterion.criterion_id} has an unsupported revision route"
            ) from exc
        if finding.revision_route != route.value:
            try:
                RevisionRoute(finding.revision_route)
            except ValueError:
                pass
            else:
                raise RevisionCompilationError(
                    "reviewer suggested route does not match the frozen revision route"
                )
        affected = self._load_artifacts(
            artifact_graph,
            panel.run_id,
            finding.affected_artifact_ids,
        )
        if not affected:
            raise RevisionCompilationError("adverse finding has no affected artifacts")
        for artifact in affected:
            expected_version = finding.affected_versions.get(artifact.artifact_id)
            current = artifact_graph.current(panel.run_id, artifact.logical_path)
            if (
                expected_version != artifact.version
                or current is None
                or current.artifact_id != artifact.artifact_id
                or current.state is not ArtifactState.VALID
            ):
                raise RevisionCompilationError(
                    "finding references a stale or non-current artifact version"
                )
        target_kinds = _ROUTE_TARGET_KINDS[route]
        targets = sorted(
            (artifact for artifact in affected if artifact.kind in target_kinds),
            key=lambda item: item.logical_path.as_posix(),
        )
        if not targets:
            raise RevisionCompilationError(
                "finding does not identify a current artifact for its frozen route"
            )
        goal_ids = {
            self._goal_id_for_artifact(artifact, goal_graph) for artifact in targets
        }
        if len(goal_ids) != 1:
            raise RevisionCompilationError(
                "one revision finding cannot expand across unrelated goal branches"
            )
        goal_id = next(iter(goal_ids))
        target_ids = [item.artifact_id for item in targets]
        prerequisites = self._parent_artifacts(
            artifact_graph.database.path,
            panel.run_id,
            target_ids,
        )
        read_paths = sorted(
            {item.logical_path for item in [*prerequisites, *targets]},
            key=lambda path: path.as_posix(),
        )
        write_paths = [item.logical_path for item in targets]
        token = hashlib.sha256(
            "\0".join(
                [
                    panel.round_id,
                    criterion.criterion_id,
                    finding.finding_id,
                    goal_id,
                    *(item.digest for item in targets),
                ]
            ).encode("utf-8")
        ).hexdigest()[:24]
        task = RevisionTask(
            task_id=f"revision_{token}",
            run_id=panel.run_id,
            round_id=panel.round_id,
            goal_id=goal_id,
            finding_ids=[finding.finding_id],
            route=route,
            specialist_role=_ROUTE_SPECIALISTS[route],
            target_artifact_ids=target_ids,
            target_versions={item.artifact_id: item.version for item in targets},
            target_digests={item.artifact_id: item.digest for item in targets},
            read_scopes=[self._workspace_scope(path) for path in read_paths],
            write_scopes=[self._workspace_scope(path) for path in write_paths],
            prerequisite_task_ids=[],
            prerequisite_artifact_ids=[item.artifact_id for item in prerequisites],
            acceptance_conditions=list(
                dict.fromkeys([criterion.pass_rule, finding.actionable_gap])
            ),
            invalidation_kinds=list(_ROUTE_INVALIDATIONS[route]),
            blocking=criterion.blocking,
            budget_account="tokens",
            budget_amount=8000,
            state=RevisionTaskState.PENDING,
            idempotency_key=f"revision:{panel.round_id}:{token}",
        )
        return task, tuple(write_paths)

    def _attach_task_dependencies(
        self,
        tasks: Sequence[RevisionTask],
        target_paths: dict[str, tuple[Path, ...]],
        goal_graph: GoalGraph | None,
        artifact_graph: ArtifactGraph,
    ) -> list[RevisionTask]:
        ancestors = self._artifact_ancestors(artifact_graph.database.path)
        goal_dependencies = (
            {node.goal_id: set(node.dependencies) for node in goal_graph.nodes}
            if goal_graph is not None
            else {}
        )
        result: list[RevisionTask] = []
        for task in tasks:
            prerequisite_ids: list[str] = []
            for candidate in tasks:
                if candidate.task_id == task.task_id:
                    continue
                goal_dependency = candidate.goal_id in goal_dependencies.get(
                    task.goal_id,
                    set(),
                )
                artifact_dependency = any(
                    candidate_id in ancestors.get(target_id, set())
                    for target_id in task.target_artifact_ids
                    for candidate_id in candidate.target_artifact_ids
                )
                same_goal_upstream = (
                    candidate.goal_id == task.goal_id
                    and _ROUTE_ORDER[candidate.route] < _ROUTE_ORDER[task.route]
                )
                if goal_dependency or artifact_dependency or same_goal_upstream:
                    prerequisite_ids.append(candidate.task_id)
            result.append(
                replace(
                    task,
                    prerequisite_task_ids=sorted(set(prerequisite_ids)),
                )
            )
        return result

    @staticmethod
    def _load_findings(
        panel: ReviewPanelResult,
        artifact_graph: ArtifactGraph,
    ) -> list[_RevisionCandidate]:
        if not panel.verdict_ids:
            return []
        placeholders = ",".join("?" for _ in panel.verdict_ids)
        with artifact_graph.database.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT verdict_id, payload_json FROM reviewer_verdicts
                WHERE verdict_id IN ({placeholders})
                """,
                tuple(panel.verdict_ids),
            ).fetchall()
        by_id = {
            row["verdict_id"]: ReviewerVerdict.from_json_dict(
                json.loads(row["payload_json"])
            )
            for row in rows
        }
        if set(by_id) != set(panel.verdict_ids):
            raise RevisionCompilationError(
                "panel references reviewer verdicts that are not persisted"
            )
        return [
            RevisionTaskCompiler._candidate_from_finding(finding)
            for verdict_id in panel.verdict_ids
            for finding in by_id[verdict_id].findings
        ]

    @staticmethod
    def _candidate_from_finding(finding: ReviewFinding) -> _RevisionCandidate:
        return _RevisionCandidate(
            finding_id=finding.finding_id,
            criterion_id=finding.criterion_id,
            status=finding.status,
            actionable_gap=finding.actionable_gap,
            revision_route=finding.revision_route,
            affected_artifact_ids=list(finding.affected_artifact_ids),
            affected_versions=dict(finding.affected_versions),
        )

    @staticmethod
    def _load_fact_findings(
        panel: ReviewPanelResult,
        criteria: dict[str, RubricCriterion],
        artifact_graph: ArtifactGraph,
    ) -> list[_RevisionCandidate]:
        fact_criterion_ids = [
            criterion_id
            for criterion_id in panel.blocking_criterion_ids
            if criterion_id.startswith("fact.")
        ]
        if not fact_criterion_ids:
            return []
        with artifact_graph.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'review.fact_report_saved'
                ORDER BY sequence_id DESC
                """,
                (panel.run_id,),
            ).fetchall()
        report = None
        for row in rows:
            payload = json.loads(row["payload_json"])
            report_payload = payload.get("report")
            if not isinstance(report_payload, dict):
                continue
            if report_payload.get("report_id") == panel.fact_report_id:
                report = FactCheckReport.from_json_dict(report_payload)
                break
        if report is None:
            return []
        if report.run_id != panel.run_id or report.round_id != panel.round_id:
            raise RevisionCompilationError(
                "fact report and panel identities do not match"
            )
        claim_artifacts = [
            artifact
            for artifact in artifact_graph.list_current(panel.run_id)
            if artifact.kind == "claim"
        ]
        candidates: list[_RevisionCandidate] = []
        for criterion_id in fact_criterion_ids:
            criterion = criteria[criterion_id]
            for item in report.items:
                if item.materiality is not Materiality.MATERIAL:
                    continue
                if criterion_id == "fact.proposition":
                    status = item.proposition_status
                elif criterion_id == "fact.bibliography":
                    status = item.bibliography_status
                else:
                    status = item.status
                if status not in _ADVERSE_STATUSES:
                    continue
                targets = [
                    artifact
                    for artifact in claim_artifacts
                    if item.claim_id in artifact.metadata.get("claim_ids", [])
                ]
                token = hashlib.sha256(
                    f"{report.report_id}\0{item.claim_id}\0{criterion_id}".encode(
                        "utf-8"
                    )
                ).hexdigest()[:24]
                candidates.append(
                    _RevisionCandidate(
                        finding_id=f"fact_{token}",
                        criterion_id=criterion_id,
                        status=status,
                        actionable_gap=item.message,
                        revision_route=criterion.revision_route,
                        affected_artifact_ids=[
                            artifact.artifact_id for artifact in targets
                        ],
                        affected_versions={
                            artifact.artifact_id: artifact.version
                            for artifact in targets
                        },
                    )
                )
        return candidates

    @staticmethod
    def _load_artifacts(
        graph: ArtifactGraph,
        run_id: str,
        artifact_ids: Sequence[str],
    ) -> list[ArtifactVersion]:
        if not artifact_ids:
            return []
        placeholders = ",".join("?" for _ in artifact_ids)
        with graph.database.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM artifacts
                WHERE run_id = ? AND artifact_id IN ({placeholders})
                """,
                (run_id, *artifact_ids),
            ).fetchall()
        by_id = {row["artifact_id"]: ArtifactGraph._from_row(row) for row in rows}
        if set(by_id) != set(artifact_ids):
            raise RevisionCompilationError(
                "finding references an unknown or cross-run artifact"
            )
        return [by_id[artifact_id] for artifact_id in artifact_ids]

    @staticmethod
    def _load_goal_graph(
        run_id: str,
        artifact_graph: ArtifactGraph,
    ) -> GoalGraph | None:
        with artifact_graph.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM goal_graph_versions
                WHERE run_id = ? ORDER BY revision DESC LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return GoalGraphCodec.loads(row["payload_json"]) if row is not None else None

    @staticmethod
    def _goal_id_for_artifact(
        artifact: ArtifactVersion,
        goal_graph: GoalGraph | None,
    ) -> str:
        goal_id = artifact.metadata.get("goal_id")
        if isinstance(goal_id, str) and goal_id.strip():
            return goal_id.strip()
        if goal_graph is not None:
            matches = [
                node.goal_id
                for node in goal_graph.nodes
                if artifact.logical_path in node.expected_artifacts
            ]
            if len(matches) == 1:
                return matches[0]
            if len(goal_graph.nodes) == 1:
                return goal_graph.nodes[0].goal_id
        raise RevisionCompilationError(
            f"artifact {artifact.artifact_id} has no unambiguous goal ownership"
        )

    @staticmethod
    def _parent_artifacts(
        database_path: Path,
        run_id: str,
        target_ids: Sequence[str],
    ) -> list[ArtifactVersion]:
        if not target_ids:
            return []
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        try:
            placeholders = ",".join("?" for _ in target_ids)
            rows = connection.execute(
                f"""
                SELECT DISTINCT artifacts.*
                FROM artifact_dependencies AS dependencies
                JOIN artifacts
                  ON artifacts.artifact_id = dependencies.parent_artifact_id
                WHERE dependencies.child_artifact_id IN ({placeholders})
                  AND artifacts.run_id = ?
                  AND artifacts.state = ?
                ORDER BY artifacts.logical_path
                """,
                (*target_ids, run_id, ArtifactState.VALID.value),
            ).fetchall()
        finally:
            connection.close()
        return [ArtifactGraph._from_row(row) for row in rows]

    @staticmethod
    def _artifact_ancestors(database_path: Path) -> dict[str, set[str]]:
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        try:
            rows = connection.execute(
                """
                WITH RECURSIVE ancestry(child_id, ancestor_id) AS (
                    SELECT child_artifact_id, parent_artifact_id
                    FROM artifact_dependencies
                    UNION
                    SELECT ancestry.child_id, dependencies.parent_artifact_id
                    FROM ancestry
                    JOIN artifact_dependencies AS dependencies
                      ON dependencies.child_artifact_id = ancestry.ancestor_id
                )
                SELECT child_id, ancestor_id FROM ancestry
                """
            ).fetchall()
        finally:
            connection.close()
        result: dict[str, set[str]] = {}
        for row in rows:
            result.setdefault(row["child_id"], set()).add(row["ancestor_id"])
        return result

    @staticmethod
    def _workspace_scope(path: Path) -> str:
        return f"/workspace/{path.as_posix()}"


class RevisionRoundController:
    def evaluate(
        self,
        current: RevisionRound,
        history: Sequence[RevisionRound],
        *,
        evidence_available: bool,
        budget_available: bool,
    ) -> RevisionRoundDecision:
        if not isinstance(current, RevisionRound):
            raise TypeError("current must be a RevisionRound")
        previous = tuple(history)
        if not all(isinstance(item, RevisionRound) for item in previous):
            raise TypeError("history must contain RevisionRound values")
        if type(evidence_available) is not bool or type(budget_available) is not bool:
            raise TypeError("availability flags must be booleans")
        pending_ids = [
            task.task_id
            for task in current.tasks
            if task.state
            not in {RevisionTaskState.COMPLETED, RevisionTaskState.SUPERSEDED}
        ]
        if not current.blocking_after:
            return RevisionRoundDecision(
                stop=False,
                runtime_status=RuntimeStatus.RUNNING,
                reason_codes=[],
                pending_task_ids=pending_ids,
                blocking_signature=current.blocking_signature,
            )

        reasons: list[str] = []
        if current.round_number >= 3:
            reasons.append("round_limit")
        if any(
            item.blocking_signature == current.blocking_signature
            for item in previous
        ):
            reasons.append("repeated_blocking_signature")
        if not evidence_available:
            reasons.append("evidence_unavailable")
        if not budget_available:
            reasons.append("budget_exhausted")
        if self._attempt_finished(current) and not self._blocking_narrowed(current):
            reasons.append("no_supported_progress")
        if reasons:
            return RevisionRoundDecision(
                stop=True,
                runtime_status=RuntimeStatus.PARTIAL,
                reason_codes=list(dict.fromkeys(reasons)),
                pending_task_ids=pending_ids,
                blocking_signature=current.blocking_signature,
            )
        return RevisionRoundDecision(
            stop=False,
            runtime_status=RuntimeStatus.REVISION_REQUIRED,
            reason_codes=[],
            pending_task_ids=pending_ids,
            blocking_signature=current.blocking_signature,
        )

    @staticmethod
    def _attempt_finished(round_record: RevisionRound) -> bool:
        return all(
            task.state
            in {
                RevisionTaskState.COMPLETED,
                RevisionTaskState.FAILED,
                RevisionTaskState.SUPERSEDED,
            }
            for task in round_record.tasks
        )

    @staticmethod
    def _blocking_narrowed(round_record: RevisionRound) -> bool:
        before = round_record.blocking_before
        after = round_record.blocking_after
        if set(after) < set(before):
            return True
        if set(after) != set(before):
            return False
        ranks = {
            "fail": 4,
            "unverifiable": 3,
            "limited": 2,
            "pass": 1,
            "not_applicable": 0,
        }
        return all(ranks[after[key]] <= ranks[before[key]] for key in before) and any(
            ranks[after[key]] < ranks[before[key]] for key in before
        )


__all__ = [
    "RevisionCompilationError",
    "RevisionRoundController",
    "RevisionRoundDecision",
    "RevisionTaskCompiler",
]
