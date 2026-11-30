from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion
from agent_app.runtime.database import canonical_json
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore


_REQUIREMENT_MODES = frozenset({"all", "any", "each_goal"})


def _require_nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank")
    return value.strip()


def _safe_pattern(pattern: str) -> str:
    pattern = _require_nonblank("artifact pattern", pattern).replace("\\", "/")
    path = PurePosixPath(pattern.replace("{goal_id}", "goal"))
    if pattern.startswith("/") or ".." in path.parts or ".runtime" in path.parts:
        raise ValueError("artifact patterns must be relative and avoid private runtime")
    return pattern


@dataclass(frozen=True)
class ArtifactRequirement:
    code: str
    description: str
    patterns: list[str]
    mode: str = "all"
    require_version_pins: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _require_nonblank("code", self.code))
        object.__setattr__(
            self,
            "description",
            _require_nonblank("description", self.description),
        )
        if not isinstance(self.patterns, list) or not self.patterns:
            raise ValueError("patterns must be a nonempty list")
        patterns = [_safe_pattern(pattern) for pattern in self.patterns]
        if len(set(patterns)) != len(patterns):
            raise ValueError("patterns must be unique")
        object.__setattr__(self, "patterns", patterns)
        if self.mode not in _REQUIREMENT_MODES:
            raise ValueError("mode must be all, any, or each_goal")
        if type(self.require_version_pins) is not bool:
            raise ValueError("require_version_pins must be a boolean")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "description": self.description,
            "patterns": list(self.patterns),
            "mode": self.mode,
            "require_version_pins": self.require_version_pins,
        }


@dataclass(frozen=True)
class ToolReadinessContract:
    tool_name: str
    requirements: list[ArtifactRequirement]
    goal_scoped_dependencies: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tool_name",
            _require_nonblank("tool_name", self.tool_name),
        )
        if not isinstance(self.requirements, list):
            raise ValueError("requirements must be a list")
        requirements = [
            item if isinstance(item, ArtifactRequirement) else ArtifactRequirement(**item)
            for item in self.requirements
        ]
        codes = [item.code for item in requirements]
        if len(set(codes)) != len(codes):
            raise ValueError("requirement codes must be unique")
        object.__setattr__(self, "requirements", requirements)
        if type(self.goal_scoped_dependencies) is not bool:
            raise ValueError("goal_scoped_dependencies must be a boolean")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "requirements": [item.to_json_dict() for item in self.requirements],
            "goal_scoped_dependencies": self.goal_scoped_dependencies,
        }


@dataclass(frozen=True)
class ArtifactReadinessCondition:
    code: str
    passed: bool
    message: str
    matched_artifact_ids: list[str]
    missing_paths: list[str]
    stale_artifact_ids: list[str]
    version_conflicts: list[str]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "passed": self.passed,
            "message": self.message,
            "matched_artifact_ids": list(self.matched_artifact_ids),
            "missing_paths": list(self.missing_paths),
            "stale_artifact_ids": list(self.stale_artifact_ids),
            "version_conflicts": list(self.version_conflicts),
        }


@dataclass(frozen=True)
class ArtifactPreconditionReport:
    tool_name: str
    eligible: bool
    code: str
    conditions: list[ArtifactReadinessCondition]
    missing_conditions: list[str]
    stale_artifact_ids: list[str]
    version_conflicts: list[str]
    blocked_dependency_ids: list[str]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "eligible": self.eligible,
            "code": self.code,
            "conditions": [condition.to_json_dict() for condition in self.conditions],
            "missing_conditions": list(self.missing_conditions),
            "stale_artifact_ids": list(self.stale_artifact_ids),
            "version_conflicts": list(self.version_conflicts),
            "blocked_dependency_ids": list(self.blocked_dependency_ids),
        }

    def canonical_json(self) -> str:
        return canonical_json(self.to_json_dict())


class ToolReadinessRegistry:
    def __init__(
        self,
        contracts: Mapping[str, ToolReadinessContract] | None = None,
    ) -> None:
        self._contracts = MappingProxyType(dict(contracts or {}))

    def register(self, contract: ToolReadinessContract) -> ToolReadinessRegistry:
        if not isinstance(contract, ToolReadinessContract):
            raise TypeError("contract must be a ToolReadinessContract")
        if contract.tool_name in self._contracts:
            raise ValueError(f"duplicate readiness contract: {contract.tool_name}")
        contracts = dict(self._contracts)
        contracts[contract.tool_name] = contract
        return ToolReadinessRegistry(contracts)

    def get(self, tool_name: str) -> ToolReadinessContract | None:
        return self._contracts.get(tool_name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._contracts))

    def contracts(self) -> tuple[ToolReadinessContract, ...]:
        return tuple(self._contracts[name] for name in self.names())

    @classmethod
    def default(cls) -> ToolReadinessRegistry:
        registry = cls()
        for contract in _default_contracts():
            registry = registry.register(contract)
        return registry


class ArtifactReadinessEvaluator:
    def __init__(
        self,
        *,
        registry: ToolReadinessRegistry,
        artifact_graph: ArtifactGraph,
        goal_graph_store: GoalGraphStore,
    ) -> None:
        self.registry = registry
        self.artifact_graph = artifact_graph
        self.goal_graph_store = goal_graph_store

    def evaluate(
        self,
        run_id: str,
        tool_name: str,
        *,
        artifact_versions: Mapping[str, int] | None = None,
        goal_id: str | None = None,
    ) -> ArtifactPreconditionReport:
        contract = self.registry.get(tool_name)
        if contract is None:
            return self._report(
                tool_name,
                conditions=[],
                missing_conditions=[f"tool_contract:{tool_name}"],
            )
        versions = dict(artifact_versions or {})
        artifacts = self.artifact_graph.list_current(run_id, include_stale=True)
        by_path = {artifact.logical_path.as_posix(): artifact for artifact in artifacts}
        graph = self.goal_graph_store.current(run_id)

        conditions: list[ArtifactReadinessCondition] = []
        missing_conditions: list[str] = []
        stale_ids: list[str] = []
        version_conflicts: list[str] = []
        blocked_dependencies: list[str] = []

        for requirement in contract.requirements:
            if requirement.mode == "each_goal" and graph is None:
                missing_conditions.append("goal_graph:current")
                conditions.append(
                    ArtifactReadinessCondition(
                        code=requirement.code,
                        passed=False,
                        message="current GoalGraph is required",
                        matched_artifact_ids=[],
                        missing_paths=[],
                        stale_artifact_ids=[],
                        version_conflicts=[],
                    )
                )
                continue
            patterns = self._expand_patterns(
                requirement,
                graph=graph,
                goal_id=goal_id,
            )
            condition = self._evaluate_requirement(
                requirement,
                patterns,
                by_path,
                versions,
            )
            conditions.append(condition)
            stale_ids.extend(condition.stale_artifact_ids)
            version_conflicts.extend(condition.version_conflicts)
            if not condition.passed:
                if condition.version_conflicts:
                    pass
                elif requirement.require_version_pins and condition.matched_artifact_ids:
                    matched_paths = [
                        path
                        for path, artifact in by_path.items()
                        if artifact.artifact_id in condition.matched_artifact_ids
                        and path not in versions
                    ]
                    missing_conditions.extend(
                        f"artifact_version:{path}" for path in matched_paths
                    )
                elif not condition.stale_artifact_ids:
                    missing_conditions.append(requirement.code)

        if contract.goal_scoped_dependencies:
            dependency_missing, dependency_stale = self._dependency_blockers(
                graph,
                goal_id,
                by_path,
            )
            blocked_dependencies.extend(dependency_missing)
            stale_ids.extend(dependency_stale)
            if graph is None and "goal_graph:current" not in missing_conditions:
                missing_conditions.append("goal_graph:current")
            elif graph is not None and not goal_id:
                missing_conditions.append("goal_id:required")

        return self._report(
            tool_name,
            conditions=conditions,
            missing_conditions=_unique(missing_conditions),
            stale_artifact_ids=_unique(stale_ids),
            version_conflicts=_unique(version_conflicts),
            blocked_dependency_ids=_unique(blocked_dependencies),
        )

    @staticmethod
    def _expand_patterns(
        requirement: ArtifactRequirement,
        *,
        graph: GoalGraph | None,
        goal_id: str | None,
    ) -> list[str]:
        if requirement.mode == "each_goal":
            if graph is None:
                return []
            return [
                pattern.replace("{goal_id}", node.goal_id)
                for node in graph.nodes
                for pattern in requirement.patterns
            ]
        if any("{goal_id}" in pattern for pattern in requirement.patterns):
            if not goal_id:
                return list(requirement.patterns)
            return [
                pattern.replace("{goal_id}", goal_id)
                for pattern in requirement.patterns
            ]
        return list(requirement.patterns)

    @classmethod
    def _evaluate_requirement(
        cls,
        requirement: ArtifactRequirement,
        patterns: list[str],
        by_path: dict[str, ArtifactVersion],
        versions: dict[str, int],
    ) -> ArtifactReadinessCondition:
        matches_by_pattern = {
            pattern: cls._matches(pattern, by_path)
            for pattern in patterns
        }
        valid_by_pattern = {
            pattern: [
                artifact
                for artifact in matches
                if artifact.state == ArtifactState.VALID
            ]
            for pattern, matches in matches_by_pattern.items()
        }
        stale = _unique(
            [
                artifact.artifact_id
                for matches in matches_by_pattern.values()
                for artifact in matches
                if artifact.state == ArtifactState.STALE
            ]
        )
        if requirement.mode == "any":
            path_satisfied = any(valid_by_pattern.values())
            missing_paths = [] if path_satisfied else list(patterns)
            selected = next(
                (matches for matches in valid_by_pattern.values() if matches),
                [],
            )
        else:
            path_satisfied = all(valid_by_pattern.values())
            missing_paths = [
                pattern
                for pattern, matches in valid_by_pattern.items()
                if not matches
            ]
            selected = [
                artifact
                for matches in valid_by_pattern.values()
                for artifact in matches
            ]
        selected = _unique_artifacts(selected)
        conflicts = [
            artifact.logical_path.as_posix()
            for artifact in selected
            if artifact.logical_path.as_posix() in versions
            and versions[artifact.logical_path.as_posix()] != artifact.version
        ]
        missing_pins = [
            artifact.logical_path.as_posix()
            for artifact in selected
            if requirement.require_version_pins
            and artifact.logical_path.as_posix() not in versions
        ]
        passed = path_satisfied and not stale and not conflicts and not missing_pins
        return ArtifactReadinessCondition(
            code=requirement.code,
            passed=passed,
            message=(
                "artifact requirement is satisfied"
                if passed
                else requirement.description + " is not satisfied"
            ),
            matched_artifact_ids=[artifact.artifact_id for artifact in selected],
            missing_paths=missing_paths,
            stale_artifact_ids=stale,
            version_conflicts=conflicts,
        )

    @staticmethod
    def _matches(
        pattern: str,
        by_path: dict[str, ArtifactVersion],
    ) -> list[ArtifactVersion]:
        if any(marker in pattern for marker in "*?["):
            return [
                artifact
                for path, artifact in sorted(by_path.items())
                if fnmatch.fnmatchcase(path, pattern)
            ]
        artifact = by_path.get(pattern)
        return [artifact] if artifact is not None else []

    @staticmethod
    def _dependency_blockers(
        graph: GoalGraph | None,
        goal_id: str | None,
        by_path: dict[str, ArtifactVersion],
    ) -> tuple[list[str], list[str]]:
        if graph is None or not goal_id:
            return [], []
        nodes = {node.goal_id: node for node in graph.nodes}
        if goal_id not in nodes:
            return [goal_id], []
        blocked: list[str] = []
        stale: list[str] = []
        for dependency_id in nodes[goal_id].dependencies:
            dependency = nodes[dependency_id]
            ready = True
            for path in dependency.expected_artifacts:
                artifact = by_path.get(path.as_posix())
                if artifact is None:
                    ready = False
                elif artifact.state == ArtifactState.STALE:
                    ready = False
                    stale.append(artifact.artifact_id)
            if not ready:
                blocked.append(dependency_id)
        return blocked, stale

    @staticmethod
    def _report(
        tool_name: str,
        *,
        conditions: list[ArtifactReadinessCondition],
        missing_conditions: list[str] | None = None,
        stale_artifact_ids: list[str] | None = None,
        version_conflicts: list[str] | None = None,
        blocked_dependency_ids: list[str] | None = None,
    ) -> ArtifactPreconditionReport:
        missing = list(missing_conditions or [])
        stale = list(stale_artifact_ids or [])
        conflicts = list(version_conflicts or [])
        blocked = list(blocked_dependency_ids or [])
        eligible = not missing and not stale and not conflicts and not blocked and all(
            condition.passed for condition in conditions
        )
        if eligible:
            code = "eligible"
        elif blocked:
            code = "goal_dependency_blocked"
        elif stale:
            code = "stale_artifact"
        elif conflicts:
            code = "version_conflict"
        else:
            code = "precondition_missing"
        return ArtifactPreconditionReport(
            tool_name=tool_name,
            eligible=eligible,
            code=code,
            conditions=conditions,
            missing_conditions=missing,
            stale_artifact_ids=stale,
            version_conflicts=conflicts,
            blocked_dependency_ids=blocked,
        )


def _requirement(
    code: str,
    description: str,
    patterns: list[str],
    *,
    mode: str = "all",
) -> ArtifactRequirement:
    return ArtifactRequirement(
        code=code,
        description=description,
        patterns=patterns,
        mode=mode,
    )


def _default_contracts() -> list[ToolReadinessContract]:
    problem_input = _requirement(
        "problem_input",
        "ingested problem input",
        ["question.md", "problem.md", "problem_package/question.md"],
        mode="any",
    )
    problem_contract = _requirement(
        "problem_contract",
        "current problem contract",
        ["contracts/problem_contract.json"],
    )
    goal_model = _requirement(
        "goal_model_contract",
        "model contract for the selected goal",
        ["contracts/models/{goal_id}.json"],
    )
    goal_experiment = _requirement(
        "goal_experiment_contract",
        "experiment contract for the selected goal",
        ["contracts/experiments/{goal_id}.json"],
    )
    final_verification = _requirement(
        "final_verification",
        "current passing final verification projection",
        ["review/final_verification.json"],
    )
    return [
        ToolReadinessContract("ingest_inputs", []),
        ToolReadinessContract("analyze_problem", [problem_input]),
        ToolReadinessContract("audit_data", [problem_input]),
        ToolReadinessContract("retrieve_evidence", [problem_contract]),
        ToolReadinessContract(
            "plan_model",
            [
                problem_contract,
                _requirement("data_audit", "current data audit", ["data_audit.md"]),
                _requirement(
                    "evidence_notes",
                    "current evidence notes",
                    ["evidence_notes.md"],
                ),
            ],
        ),
        ToolReadinessContract(
            "run_experiment",
            [
                problem_contract,
                _requirement("model_plan", "current model plan", ["model_plan.json"]),
                _requirement(
                    "model_contracts",
                    "model contract for every goal",
                    ["contracts/models/{goal_id}.json"],
                    mode="each_goal",
                ),
                _requirement(
                    "experiment_contracts",
                    "experiment contract for every goal",
                    ["contracts/experiments/{goal_id}.json"],
                    mode="each_goal",
                ),
            ],
        ),
        ToolReadinessContract(
            "draft_competition_paper",
            [
                _requirement(
                    "modeling_report",
                    "current modeling report",
                    ["modeling_report.md"],
                ),
                _requirement(
                    "goal_solutions",
                    "solution package for every goal",
                    ["subproblems/{goal_id}/solution_contract.json"],
                    mode="each_goal",
                ),
            ],
        ),
        ToolReadinessContract(
            "review_submission",
            [
                _requirement("paper", "current paper", ["paper.md", "paper.tex"]),
                _requirement(
                    "goal_solutions",
                    "solution package for every goal",
                    ["subproblems/{goal_id}/solution_contract.json"],
                    mode="each_goal",
                ),
            ],
        ),
        ToolReadinessContract(
            "package_submission",
            [
                _requirement("paper", "current paper", ["paper.md", "paper.tex"]),
                _requirement(
                    "review_report",
                    "current review report",
                    ["review_report.md"],
                ),
                final_verification,
            ],
        ),
        ToolReadinessContract(
            "run_final_verification",
            [
                _requirement(
                    "paper_assembly",
                    "current deterministic paper assembly",
                    [
                        "paper/paper_assembly.json",
                        "paper/paper.md",
                        "paper/paper.tex",
                    ],
                ),
            ],
        ),
        ToolReadinessContract(
            "register_experiment_objective",
            [goal_model, goal_experiment],
            goal_scoped_dependencies=True,
        ),
        ToolReadinessContract(
            "register_candidate_idea",
            [goal_model, goal_experiment],
            goal_scoped_dependencies=True,
        ),
        ToolReadinessContract(
            "run_experiment_trial",
            [goal_model, goal_experiment],
            goal_scoped_dependencies=True,
        ),
    ]


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _unique_artifacts(values: list[ArtifactVersion]) -> list[ArtifactVersion]:
    return list({artifact.artifact_id: artifact for artifact in values}.values())
