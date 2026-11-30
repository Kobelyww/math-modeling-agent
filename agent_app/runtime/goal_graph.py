from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class GoalGraphValidationError(ValueError):
    pass


class GoalGraphStoreConflict(RuntimeError):
    pass


def _require_nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GoalGraphValidationError(f"{name} must be nonblank")
    return value.strip()


def _require_safe_id(name: str, value: str) -> str:
    value = _require_nonblank(name, value)
    if _SAFE_ID.fullmatch(value) is None:
        raise GoalGraphValidationError(
            f"{name} must use only letters, numbers, dot, underscore, or hyphen"
        )
    return value


def _require_unique_strings(
    name: str,
    values: list[str],
    *,
    allow_empty: bool = True,
) -> list[str]:
    if not isinstance(values, list):
        raise GoalGraphValidationError(f"{name} must be a list")
    normalized = [_require_nonblank(name, value) for value in values]
    if not allow_empty and not normalized:
        raise GoalGraphValidationError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise GoalGraphValidationError(f"{name} must contain unique values")
    return normalized


def _require_relative_paths(
    name: str,
    values: list[Path],
    *,
    allow_empty: bool = True,
) -> list[Path]:
    if not isinstance(values, list):
        raise GoalGraphValidationError(f"{name} must be a list")
    normalized: list[Path] = []
    for raw_path in values:
        if not isinstance(raw_path, (str, Path)):
            raise GoalGraphValidationError(f"{name} must contain relative paths")
        path = Path(raw_path)
        if path.is_absolute() or path == Path(".") or ".." in path.parts:
            raise GoalGraphValidationError(
                f"{name} paths must be relative and stay within the run"
            )
        if ".runtime" in path.parts:
            raise GoalGraphValidationError(f"{name} paths must not target private runtime")
        normalized.append(path)
    if not allow_empty and not normalized:
        raise GoalGraphValidationError(f"{name} must not be empty")
    if len({path.as_posix() for path in normalized}) != len(normalized):
        raise GoalGraphValidationError(f"{name} must contain unique paths")
    return normalized


@dataclass(frozen=True)
class GoalNode:
    goal_id: str
    title: str
    objective: str
    dependencies: list[str]
    required_data: list[Path]
    acceptance_criteria: list[str]
    expected_artifacts: list[Path]

    def __post_init__(self) -> None:
        goal_id = _require_safe_id("goal_id", self.goal_id)
        object.__setattr__(self, "goal_id", goal_id)
        object.__setattr__(self, "title", _require_nonblank("title", self.title))
        object.__setattr__(
            self,
            "objective",
            _require_nonblank("objective", self.objective),
        )
        dependencies = _require_unique_strings("dependencies", self.dependencies)
        for dependency in dependencies:
            _require_safe_id("dependency", dependency)
        if goal_id in dependencies:
            raise GoalGraphValidationError(f"goal {goal_id} cannot depend on itself")
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(
            self,
            "required_data",
            _require_relative_paths("required_data", self.required_data),
        )
        object.__setattr__(
            self,
            "acceptance_criteria",
            _require_unique_strings(
                "acceptance_criteria",
                self.acceptance_criteria,
                allow_empty=False,
            ),
        )
        object.__setattr__(
            self,
            "expected_artifacts",
            _require_relative_paths(
                "expected_artifacts",
                self.expected_artifacts,
                allow_empty=False,
            ),
        )


@dataclass(frozen=True)
class GoalGraph:
    run_id: str
    revision: int
    nodes: list[GoalNode]
    source_artifact_id: str
    source_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_nonblank("run_id", self.run_id))
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 1
        ):
            raise GoalGraphValidationError("revision must be a positive integer")
        if not isinstance(self.nodes, list) or not self.nodes:
            raise GoalGraphValidationError("nodes must be a nonempty list")
        nodes = [
            node if isinstance(node, GoalNode) else GoalNode(**node)
            for node in self.nodes
        ]
        node_ids = [node.goal_id for node in nodes]
        if len(set(node_ids)) != len(node_ids):
            raise GoalGraphValidationError("goal node IDs must be unique")
        known_ids = set(node_ids)
        for node in nodes:
            for dependency in node.dependencies:
                if dependency not in known_ids:
                    raise GoalGraphValidationError(
                        f"goal {node.goal_id} has missing dependency {dependency}"
                    )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(
            self,
            "source_artifact_id",
            _require_nonblank("source_artifact_id", self.source_artifact_id),
        )
        if not isinstance(self.source_digest, str) or _SHA256.fullmatch(
            self.source_digest
        ) is None:
            raise GoalGraphValidationError(
                "source_digest must be a lowercase SHA-256 digest"
            )
        self._assert_acyclic()

    @property
    def digest(self) -> str:
        return hashlib.sha256(GoalGraphCodec.dumps(self).encode("utf-8")).hexdigest()

    def topological_order(self) -> tuple[str, ...]:
        positions = {node.goal_id: index for index, node in enumerate(self.nodes)}
        indegree = {node.goal_id: len(node.dependencies) for node in self.nodes}
        children = {node.goal_id: [] for node in self.nodes}
        for node in self.nodes:
            for dependency in node.dependencies:
                children[dependency].append(node.goal_id)
        ready = [node.goal_id for node in self.nodes if indegree[node.goal_id] == 0]
        ordered: list[str] = []
        while ready:
            ready.sort(key=positions.__getitem__)
            goal_id = ready.pop(0)
            ordered.append(goal_id)
            for child_id in children[goal_id]:
                indegree[child_id] -= 1
                if indegree[child_id] == 0:
                    ready.append(child_id)
        return tuple(ordered)

    def ready_goal_ids(self, completed_goal_ids: set[str]) -> tuple[str, ...]:
        completed = set(completed_goal_ids)
        known = {node.goal_id for node in self.nodes}
        unknown = sorted(completed - known)
        if unknown:
            raise GoalGraphValidationError(
                "unknown completed goal IDs: " + ", ".join(unknown)
            )
        by_id = {node.goal_id: node for node in self.nodes}
        return tuple(
            goal_id
            for goal_id in self.topological_order()
            if goal_id not in completed
            and set(by_id[goal_id].dependencies).issubset(completed)
        )

    def blocked_dependency_ids(
        self,
        goal_id: str,
        completed_goal_ids: set[str],
    ) -> tuple[str, ...]:
        node = self._require_node(goal_id)
        completed = set(completed_goal_ids)
        return tuple(
            dependency
            for dependency in node.dependencies
            if dependency not in completed
        )

    def descendant_goal_ids(self, goal_id: str) -> tuple[str, ...]:
        self._require_node(goal_id)
        descendants: set[str] = set()
        frontier = [goal_id]
        while frontier:
            parent = frontier.pop(0)
            for node in self.nodes:
                if parent in node.dependencies and node.goal_id not in descendants:
                    descendants.add(node.goal_id)
                    frontier.append(node.goal_id)
        return tuple(
            node_id
            for node_id in self.topological_order()
            if node_id in descendants
        )

    def _require_node(self, goal_id: str) -> GoalNode:
        for node in self.nodes:
            if node.goal_id == goal_id:
                return node
        raise GoalGraphValidationError(f"unknown goal_id: {goal_id}")

    def _assert_acyclic(self) -> None:
        dependencies = {node.goal_id: list(node.dependencies) for node in self.nodes}
        state: dict[str, int] = {goal_id: 0 for goal_id in dependencies}
        stack: list[str] = []

        def visit(goal_id: str) -> None:
            state[goal_id] = 1
            stack.append(goal_id)
            for dependency in dependencies[goal_id]:
                if state[dependency] == 0:
                    visit(dependency)
                elif state[dependency] == 1:
                    start = stack.index(dependency)
                    cycle = [*stack[start:], dependency]
                    cycle.reverse()
                    raise GoalGraphValidationError(
                        "goal graph cycle: " + " -> ".join(cycle)
                    )
            stack.pop()
            state[goal_id] = 2

        for node in self.nodes:
            if state[node.goal_id] == 0:
                visit(node.goal_id)


class GoalGraphCodec:
    @staticmethod
    def dumps(graph: GoalGraph) -> str:
        payload = {
            "run_id": graph.run_id,
            "revision": graph.revision,
            "nodes": [
                {
                    "goal_id": node.goal_id,
                    "title": node.title,
                    "objective": node.objective,
                    "dependencies": list(node.dependencies),
                    "required_data": [path.as_posix() for path in node.required_data],
                    "acceptance_criteria": list(node.acceptance_criteria),
                    "expected_artifacts": [
                        path.as_posix() for path in node.expected_artifacts
                    ],
                }
                for node in graph.nodes
            ],
            "source_artifact_id": graph.source_artifact_id,
            "source_digest": graph.source_digest,
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def loads(cls, encoded: str) -> GoalGraph:
        try:
            payload = json.loads(encoded)
        except (TypeError, json.JSONDecodeError) as exc:
            raise GoalGraphValidationError("goal graph must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise GoalGraphValidationError("goal graph must be a JSON object")
        cls._validate_exact_fields(GoalGraph, payload, "goal graph")
        nodes_payload = payload.get("nodes")
        if not isinstance(nodes_payload, list):
            raise GoalGraphValidationError("nodes must be a list")
        nodes: list[GoalNode] = []
        for index, node_payload in enumerate(nodes_payload):
            if not isinstance(node_payload, dict):
                raise GoalGraphValidationError(f"nodes[{index}] must be an object")
            cls._validate_exact_fields(GoalNode, node_payload, f"nodes[{index}]")
            nodes.append(
                GoalNode(
                    goal_id=node_payload["goal_id"],
                    title=node_payload["title"],
                    objective=node_payload["objective"],
                    dependencies=node_payload["dependencies"],
                    required_data=[Path(path) for path in node_payload["required_data"]],
                    acceptance_criteria=node_payload["acceptance_criteria"],
                    expected_artifacts=[
                        Path(path) for path in node_payload["expected_artifacts"]
                    ],
                )
            )
        return GoalGraph(
            run_id=payload["run_id"],
            revision=payload["revision"],
            nodes=nodes,
            source_artifact_id=payload["source_artifact_id"],
            source_digest=payload["source_digest"],
        )

    @staticmethod
    def _validate_exact_fields(
        contract_type: type,
        payload: dict[str, Any],
        label: str,
    ) -> None:
        expected = {field.name for field in fields(contract_type)}
        actual = set(payload)
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        if missing:
            raise GoalGraphValidationError(
                f"{label} is missing fields: {', '.join(missing)}"
            )
        if unknown:
            raise GoalGraphValidationError(
                f"{label} contains unknown fields: {', '.join(unknown)}"
            )


class GoalGraphProjector:
    @classmethod
    def project(
        cls,
        *,
        run_id: str,
        revision: int,
        source_artifact_id: str,
        source_digest: str,
        problem_contract: dict[str, Any],
    ) -> GoalGraph:
        if not isinstance(problem_contract, dict):
            raise GoalGraphValidationError("problem contract must be an object")
        raw_subproblems = problem_contract.get("subproblems")
        if not isinstance(raw_subproblems, list) or not raw_subproblems:
            raise GoalGraphValidationError(
                "problem contract must contain nonempty subproblems"
            )

        nodes: list[GoalNode] = []
        for index, raw_subproblem in enumerate(raw_subproblems):
            if not isinstance(raw_subproblem, dict):
                raise GoalGraphValidationError(
                    f"subproblems[{index}] must be an object"
                )
            goal_id = cls._first_text(raw_subproblem, "subproblem_id", "id")
            objective = cls._first_text(
                raw_subproblem,
                "question_text",
                "objective",
                "title",
            )
            if not objective:
                objective = f"Solve {goal_id}"
            title = cls._first_text(raw_subproblem, "title") or objective[:160]
            dependencies = cls._string_list(raw_subproblem.get("dependencies"))
            required_data = cls._data_paths(raw_subproblem)
            expected_artifacts = cls._expected_artifacts(raw_subproblem, goal_id)
            acceptance = cls._string_list(
                raw_subproblem.get("acceptance_criteria")
            )
            if not acceptance:
                if raw_subproblem.get("expected_outputs"):
                    acceptance = [
                        f"Produce verified artifact: {path.as_posix()}"
                        for path in expected_artifacts
                    ]
                else:
                    acceptance = [f"Provide a verified answer to: {objective}"]
            nodes.append(
                GoalNode(
                    goal_id=goal_id,
                    title=title,
                    objective=objective,
                    dependencies=dependencies,
                    required_data=required_data,
                    acceptance_criteria=acceptance,
                    expected_artifacts=expected_artifacts,
                )
            )
        return GoalGraph(
            run_id=run_id,
            revision=revision,
            nodes=nodes,
            source_artifact_id=source_artifact_id,
            source_digest=source_digest,
        )

    @staticmethod
    def _first_text(value: dict[str, Any], *keys: str) -> str:
        for key in keys:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return ""

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise GoalGraphValidationError("projected collection must be a list")
        if any(not isinstance(item, str) for item in value):
            raise GoalGraphValidationError(
                "projected collection must contain strings"
            )
        return [item.strip() for item in value if item.strip()]

    @classmethod
    def _data_paths(cls, value: dict[str, Any]) -> list[Path]:
        paths = [
            cls._run_relative_input_path(path)
            for path in cls._string_list(value.get("required_data_files"))
        ]
        required_tables = cls._string_list(value.get("required_tables"))
        if required_tables and Path("tables.json") not in paths:
            paths.append(Path("tables.json"))
        return paths

    @staticmethod
    def _run_relative_input_path(raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return Path("inputs") / path.name
        return path

    @classmethod
    def _expected_artifacts(
        cls,
        value: dict[str, Any],
        goal_id: str,
    ) -> list[Path]:
        outputs = cls._string_list(value.get("expected_outputs"))
        if not outputs:
            outputs = [f"results/{goal_id}.json"]
        return [Path(path) for path in outputs]


class GoalGraphStore:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
    ) -> None:
        if event_ledger.database.path != database.path:
            raise ValueError("goal graph store and event ledger must share a database")
        self.database = database
        self.event_ledger = event_ledger

    def save(self, graph: GoalGraph) -> GoalGraph:
        with self.database.transaction() as connection:
            return self._save_in_transaction(connection, graph)

    def _save_in_transaction(
        self,
        connection: sqlite3.Connection,
        graph: GoalGraph,
    ) -> GoalGraph:
        encoded = GoalGraphCodec.dumps(graph)
        existing = connection.execute(
            """
            SELECT payload_json, digest FROM goal_graph_versions
            WHERE run_id = ? AND revision = ?
            """,
            (graph.run_id, graph.revision),
        ).fetchone()
        if existing is not None:
            if existing["digest"] != graph.digest or existing["payload_json"] != encoded:
                raise GoalGraphStoreConflict(
                    f"goal graph revision {graph.revision} already exists with different content"
                )
            return GoalGraphCodec.loads(existing["payload_json"])

        latest = connection.execute(
            """
            SELECT revision FROM goal_graph_versions
            WHERE run_id = ? ORDER BY revision DESC LIMIT 1
            """,
            (graph.run_id,),
        ).fetchone()
        if latest is None:
            if graph.revision != 1:
                raise GoalGraphStoreConflict("first revision must be 1")
        else:
            expected_revision = int(latest["revision"]) + 1
            if graph.revision != expected_revision:
                raise GoalGraphStoreConflict(
                    f"next revision must be {expected_revision}"
                )

        now = self._now()
        connection.execute(
            """
            INSERT INTO goal_graph_versions(
                run_id, revision, digest, payload_json, source_artifact_id,
                source_digest, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                graph.run_id,
                graph.revision,
                graph.digest,
                encoded,
                graph.source_artifact_id,
                graph.source_digest,
                now,
            ),
        )
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=graph.run_id,
                event_type="goal_graph.versioned",
                actor_id="goal_graph_store",
                payload={
                    "revision": graph.revision,
                    "digest": graph.digest,
                    "node_count": len(graph.nodes),
                    "source_artifact_id": graph.source_artifact_id,
                    "source_digest": graph.source_digest,
                },
                idempotency_key=(
                    f"goal-graph:{graph.run_id}:revision:{graph.revision}"
                ),
            ),
        )
        return graph

    def current(self, run_id: str) -> GoalGraph | None:
        _require_nonblank("run_id", run_id)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM goal_graph_versions
                WHERE run_id = ? ORDER BY revision DESC LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return GoalGraphCodec.loads(row["payload_json"]) if row is not None else None

    def get(self, run_id: str, revision: int) -> GoalGraph | None:
        _require_nonblank("run_id", run_id)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("revision must be a positive integer")
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM goal_graph_versions
                WHERE run_id = ? AND revision = ?
                """,
                (run_id, revision),
            ).fetchone()
        return GoalGraphCodec.loads(row["payload_json"]) if row is not None else None

    def versions(self, run_id: str) -> tuple[int, ...]:
        _require_nonblank("run_id", run_id)
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT revision FROM goal_graph_versions
                WHERE run_id = ? ORDER BY revision
                """,
                (run_id,),
            ).fetchall()
        return tuple(int(row["revision"]) for row in rows)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
