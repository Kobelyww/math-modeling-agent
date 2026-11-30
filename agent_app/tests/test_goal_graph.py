from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_app.runtime.goal_graph import (
    GoalGraph,
    GoalGraphCodec,
    GoalGraphProjector,
    GoalGraphValidationError,
    GoalNode,
)


DIGEST = "a" * 64
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "goal_graph"


def _node(node_id: str, **overrides) -> GoalNode:
    values = {
        "goal_id": node_id,
        "title": f"Goal {node_id}",
        "objective": f"Solve {node_id}",
        "dependencies": [],
        "required_data": [Path(f"inputs/{node_id}.csv")],
        "acceptance_criteria": [f"{node_id} result is reproducible"],
        "expected_artifacts": [Path(f"results/{node_id}.csv")],
    }
    values.update(overrides)
    return GoalNode(**values)


def _graph(nodes: list[GoalNode], **overrides) -> GoalGraph:
    values = {
        "run_id": "run_goal_graph",
        "revision": 1,
        "nodes": nodes,
        "source_artifact_id": "artifact_problem_contract",
        "source_digest": DIGEST,
    }
    values.update(overrides)
    return GoalGraph(**values)


def test_goal_node_accepts_opaque_problem_neutral_id_and_paths():
    node = _node(
        "forecast-demand.v2",
        dependencies=["clean-source"],
        required_data=[Path("tables/demand.csv"), Path("inputs/calendar.json")],
    )

    assert node.goal_id == "forecast-demand.v2"
    assert node.dependencies == ["clean-source"]
    assert node.required_data == [
        Path("tables/demand.csv"),
        Path("inputs/calendar.json"),
    ]


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("goal_id", "", "goal_id"),
        ("goal_id", "bad/id", "goal_id"),
        ("title", " ", "title"),
        ("objective", "", "objective"),
        ("dependencies", ["parent", "parent"], "unique"),
        ("required_data", [Path("../outside.csv")], "relative"),
        ("required_data", [Path("/tmp/input.csv")], "relative"),
        ("expected_artifacts", [Path(".runtime/private.json")], "private"),
        ("acceptance_criteria", [], "acceptance"),
    ],
)
def test_goal_node_rejects_invalid_identity_collections_and_paths(field, value, match):
    with pytest.raises((ValueError, GoalGraphValidationError), match=match):
        _node("valid-goal", **{field: value})


def test_goal_node_rejects_self_dependency():
    with pytest.raises(GoalGraphValidationError, match="depend on itself"):
        _node("self", dependencies=["self"])


def test_goal_graph_validates_dependencies_and_reports_cycle_path():
    with pytest.raises(GoalGraphValidationError, match="missing dependency unknown"):
        _graph([_node("child", dependencies=["unknown"])])

    with pytest.raises(
        GoalGraphValidationError,
        match=r"cycle: first -> second -> third -> first",
    ):
        _graph(
            [
                _node("first", dependencies=["third"]),
                _node("second", dependencies=["first"]),
                _node("third", dependencies=["second"]),
            ]
        )


def test_goal_graph_rejects_duplicate_nodes_and_invalid_provenance():
    with pytest.raises(GoalGraphValidationError, match="unique"):
        _graph([_node("same"), _node("same")])
    with pytest.raises(ValueError, match="revision"):
        _graph([_node("only")], revision=0)
    with pytest.raises(ValueError, match="source_digest"):
        _graph([_node("only")], source_digest="not-a-digest")


def test_goal_graph_topology_ready_and_blocker_queries_are_deterministic():
    graph = _graph(
        [
            _node("prepare-data"),
            _node("fit-model", dependencies=["prepare-data"]),
            _node("audit-bias", dependencies=["prepare-data"]),
            _node("synthesize", dependencies=["fit-model", "audit-bias"]),
        ]
    )

    assert graph.topological_order() == (
        "prepare-data",
        "fit-model",
        "audit-bias",
        "synthesize",
    )
    assert graph.ready_goal_ids(set()) == ("prepare-data",)
    assert graph.ready_goal_ids({"prepare-data"}) == ("fit-model", "audit-bias")
    assert graph.blocked_dependency_ids("synthesize", {"fit-model"}) == ("audit-bias",)
    assert graph.descendant_goal_ids("prepare-data") == (
        "fit-model",
        "audit-bias",
        "synthesize",
    )
    with pytest.raises(GoalGraphValidationError, match="unknown completed goal"):
        graph.ready_goal_ids({"not-in-graph"})


def test_goal_graph_codec_is_exact_canonical_and_digest_stable():
    graph = _graph(
        [
            _node("baseline"),
            _node("robustness", dependencies=["baseline"]),
        ]
    )

    encoded = GoalGraphCodec.dumps(graph)
    decoded = GoalGraphCodec.loads(encoded)

    assert GoalGraphCodec.dumps(decoded) == encoded
    assert decoded.digest == graph.digest
    payload = json.loads(encoded)
    payload["unknown"] = True
    with pytest.raises(GoalGraphValidationError, match="unknown fields"):
        GoalGraphCodec.loads(json.dumps(payload))


@pytest.mark.parametrize(
    "fixture_name,expected_count",
    [
        ("single-analysis.json", 1),
        ("two-dependent.json", 2),
        ("three-mixed.json", 3),
        ("five-domain-neutral.json", 5),
    ],
)
def test_problem_neutral_goal_graph_fixtures_support_arbitrary_counts(
    fixture_name,
    expected_count,
):
    encoded = (FIXTURE_ROOT / fixture_name).read_text(encoding="utf-8")
    graph = GoalGraphCodec.loads(encoded)

    assert len(graph.nodes) == expected_count
    assert len(graph.topological_order()) == expected_count
    assert all(not node.goal_id.startswith("q") for node in graph.nodes)
    assert all("2024" not in node.goal_id.lower() for node in graph.nodes)


def test_problem_contract_projector_preserves_arbitrary_dependencies_and_data():
    graph = GoalGraphProjector.project(
        run_id="run_projection",
        revision=1,
        source_artifact_id="artifact_problem",
        source_digest=DIGEST,
        problem_contract={
            "title": "Resource planning",
            "year": "",
            "subproblems": [
                {
                    "subproblem_id": "audit-inputs",
                    "question_text": "Audit all supplied input tables",
                    "dependencies": [],
                    "required_tables": ["capacity"],
                    "required_data_files": ["inputs/capacity.csv"],
                    "expected_outputs": ["results/input-audit.json"],
                },
                {
                    "subproblem_id": "allocate-resources",
                    "question_text": "Find a feasible resource allocation",
                    "dependencies": ["audit-inputs"],
                    "required_tables": [],
                    "required_data_files": ["inputs/capacity.csv"],
                    "expected_outputs": ["results/allocation.csv"],
                },
            ],
        },
    )

    assert [node.goal_id for node in graph.nodes] == [
        "audit-inputs",
        "allocate-resources",
    ]
    assert graph.nodes[0].required_data == [
        Path("inputs/capacity.csv"),
        Path("tables.json"),
    ]
    assert graph.nodes[1].dependencies == ["audit-inputs"]
    assert graph.nodes[1].acceptance_criteria == [
        "Produce verified artifact: results/allocation.csv"
    ]


def test_problem_contract_projector_fills_missing_optional_goal_fields_without_fixed_count():
    graph = GoalGraphProjector.project(
        run_id="run_projection_defaults",
        revision=1,
        source_artifact_id="artifact_problem",
        source_digest=DIGEST,
        problem_contract={
            "subproblems": [
                {
                    "id": "explain-pattern",
                    "objective": "Explain the observed pattern",
                }
            ]
        },
    )

    node = graph.nodes[0]
    assert node.title == "Explain the observed pattern"
    assert node.acceptance_criteria == [
        "Provide a verified answer to: Explain the observed pattern"
    ]
    assert node.expected_artifacts == [Path("results/explain-pattern.json")]


def test_problem_contract_projector_rejects_empty_or_non_object_subproblems():
    values = {
        "run_id": "run_invalid_projection",
        "revision": 1,
        "source_artifact_id": "artifact_problem",
        "source_digest": DIGEST,
    }
    with pytest.raises(GoalGraphValidationError, match="nonempty subproblems"):
        GoalGraphProjector.project(problem_contract={"subproblems": []}, **values)
    with pytest.raises(GoalGraphValidationError, match=r"subproblems\[0\]"):
        GoalGraphProjector.project(problem_contract={"subproblems": ["bad"]}, **values)
