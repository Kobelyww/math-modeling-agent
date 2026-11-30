from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_app.runtime import GoalEnvelope, bootstrap_runtime
from agent_app.runtime.artifact_readiness import (
    ArtifactReadinessEvaluator,
    ArtifactRequirement,
    ToolReadinessContract,
    ToolReadinessRegistry,
)
from agent_app.runtime.goal_graph import GoalGraph, GoalNode


RUN_ID = "run_readiness"


def _services(tmp_path):
    return bootstrap_runtime(
        RUN_ID,
        tmp_path / RUN_ID,
        GoalEnvelope(
            run_id=RUN_ID,
            objective="Solve a neutral goal graph",
            acceptance_criteria=["Every goal has current evidence"],
        ),
    )


def _register(services, relative_path: str, content: str = "{}"):
    path = services.run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return services.artifact_graph.register_file(
        RUN_ID,
        Path(relative_path),
        "test",
        f"event_{relative_path.replace('/', '_')}",
    )


def _evaluator(services, *requirements: ArtifactRequirement):
    registry = ToolReadinessRegistry().register(
        ToolReadinessContract(
            tool_name="test_tool",
            requirements=list(requirements),
        )
    )
    return ArtifactReadinessEvaluator(
        registry=registry,
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
    )


def _goal_graph() -> GoalGraph:
    def node(goal_id, dependencies=()):
        return GoalNode(
            goal_id=goal_id,
            title=goal_id,
            objective=f"Solve {goal_id}",
            dependencies=list(dependencies),
            required_data=[],
            acceptance_criteria=[f"Verify {goal_id}"],
            expected_artifacts=[Path(f"results/{goal_id}.csv")],
        )

    return GoalGraph(
        run_id=RUN_ID,
        revision=1,
        source_artifact_id="artifact_problem",
        source_digest="a" * 64,
        nodes=[
            node("forecast-demand"),
            node("audit-risk"),
            node("policy-synthesis", ("forecast-demand", "audit-risk")),
        ],
    )


def test_exact_and_any_of_requirements_report_machine_readable_gaps(tmp_path):
    services = _services(tmp_path)
    evaluator = _evaluator(
        services,
        ArtifactRequirement(
            code="problem_contract",
            description="current problem contract",
            patterns=["contracts/problem_contract.json"],
            mode="all",
        ),
        ArtifactRequirement(
            code="evidence_source",
            description="local or governed evidence",
            patterns=["evidence_notes.md", "knowledge/retrieval_manifest.json"],
            mode="any",
        ),
    )
    _register(services, "contracts/problem_contract.json")

    report = evaluator.evaluate(RUN_ID, "test_tool")

    assert report.eligible is False
    assert report.code == "precondition_missing"
    assert report.missing_conditions == ["evidence_source"]
    assert report.conditions[0].passed is True
    assert report.conditions[1].missing_paths == [
        "evidence_notes.md",
        "knowledge/retrieval_manifest.json",
    ]
    assert not hasattr(report, "next_tool")
    assert not hasattr(report, "stage_index")


def test_glob_and_each_goal_requirements_expand_without_fixed_question_count(tmp_path):
    services = _services(tmp_path)
    services.goal_graph_store.save(_goal_graph())
    evaluator = _evaluator(
        services,
        ArtifactRequirement(
            code="model_contracts",
            description="one model contract for every goal",
            patterns=["contracts/models/{goal_id}.json"],
            mode="each_goal",
        ),
        ArtifactRequirement(
            code="diagnostics",
            description="at least one diagnostic",
            patterns=["results/diagnostics/*.json"],
            mode="any",
        ),
    )
    for goal_id in ("forecast-demand", "audit-risk", "policy-synthesis"):
        _register(services, f"contracts/models/{goal_id}.json")
    _register(services, "results/diagnostics/residuals.json")

    report = evaluator.evaluate(RUN_ID, "test_tool")

    assert report.eligible is True
    assert report.code == "eligible"
    assert report.missing_conditions == []
    assert len(report.conditions[0].matched_artifact_ids) == 3


def test_each_goal_requirement_reports_missing_goal_graph(tmp_path):
    services = _services(tmp_path)
    evaluator = _evaluator(
        services,
        ArtifactRequirement(
            code="goal_results",
            description="result for every goal",
            patterns=["results/{goal_id}.csv"],
            mode="each_goal",
        ),
    )

    report = evaluator.evaluate(RUN_ID, "test_tool")

    assert report.eligible is False
    assert report.code == "precondition_missing"
    assert report.missing_conditions == ["goal_graph:current"]


def test_stale_artifact_and_version_conflict_are_distinct(tmp_path):
    services = _services(tmp_path)
    parent = _register(services, "inputs/source.csv", "x\n1\n")
    child = _register(services, "results/derived.csv", "y\n2\n")
    services.artifact_graph.add_dependency(parent.artifact_id, child.artifact_id)
    services.artifact_graph.invalidate_descendants(parent.artifact_id, "source changed")
    evaluator = _evaluator(
        services,
        ArtifactRequirement(
            code="derived_result",
            description="current derived result",
            patterns=["results/derived.csv"],
            mode="all",
            require_version_pins=True,
        ),
    )

    stale = evaluator.evaluate(
        RUN_ID,
        "test_tool",
        artifact_versions={"results/derived.csv": child.version},
    )
    assert stale.code == "stale_artifact"
    assert stale.stale_artifact_ids == [child.artifact_id]

    fresh = _register(services, "results/derived.csv", "y\n3\n")
    conflict = evaluator.evaluate(
        RUN_ID,
        "test_tool",
        artifact_versions={"results/derived.csv": fresh.version + 1},
    )
    assert conflict.code == "version_conflict"
    assert conflict.version_conflicts == ["results/derived.csv"]

    missing_pin = evaluator.evaluate(RUN_ID, "test_tool")
    assert missing_pin.code == "precondition_missing"
    assert missing_pin.missing_conditions == [
        "artifact_version:results/derived.csv"
    ]


def test_default_registry_uses_goal_dependencies_for_scoped_trials(tmp_path):
    services = _services(tmp_path)
    graph = _goal_graph()
    services.goal_graph_store.save(graph)
    registry = ToolReadinessRegistry.default()
    evaluator = ArtifactReadinessEvaluator(
        registry=registry,
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
    )
    for goal_id in ("forecast-demand", "audit-risk", "policy-synthesis"):
        _register(services, f"contracts/models/{goal_id}.json")
        _register(services, f"contracts/experiments/{goal_id}.json")

    first = evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id="forecast-demand",
    )
    second = evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id="audit-risk",
    )
    dependent = evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id="policy-synthesis",
    )

    assert first.eligible is True
    assert second.eligible is True
    assert dependent.code == "goal_dependency_blocked"
    assert dependent.blocked_dependency_ids == ["forecast-demand", "audit-risk"]

    _register(services, "results/forecast-demand.csv", "metric\n1\n")
    still_blocked = evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id="policy-synthesis",
    )
    assert still_blocked.blocked_dependency_ids == ["audit-risk"]

    _register(services, "results/audit-risk.csv", "metric\n1\n")
    ready = evaluator.evaluate(
        RUN_ID,
        "run_experiment_trial",
        goal_id="policy-synthesis",
    )
    assert ready.eligible is True


def test_readiness_report_canonical_json_is_stable_and_bounded_to_conditions(tmp_path):
    services = _services(tmp_path)
    evaluator = _evaluator(
        services,
        ArtifactRequirement(
            code="problem",
            description="problem",
            patterns=["contracts/problem_contract.json"],
            mode="all",
        ),
    )

    report = evaluator.evaluate(RUN_ID, "test_tool")
    encoded = report.canonical_json()

    assert json.loads(encoded)["tool_name"] == "test_tool"
    assert report.canonical_json() == encoded
    assert "next_tool" not in encoded
    assert "stage" not in encoded


def test_package_readiness_requires_current_final_verification_projection(tmp_path):
    services = _services(tmp_path)
    evaluator = ArtifactReadinessEvaluator(
        registry=ToolReadinessRegistry.default(),
        artifact_graph=services.artifact_graph,
        goal_graph_store=services.goal_graph_store,
    )
    source = _register(services, "claims/material.json", '{"verified":true}')
    _register(services, "paper.md", "# Paper\n")
    _register(services, "paper.tex", "\\documentclass{article}\n")
    _register(services, "review_report.md", "# Review\n")

    missing = evaluator.evaluate(RUN_ID, "package_submission")

    assert missing.eligible is False
    assert "final_verification" in missing.missing_conditions

    projection = _register(
        services,
        "review/final_verification.json",
        '{"package_allowed":true}',
    )
    services.artifact_graph.add_dependency(source.artifact_id, projection.artifact_id)
    assert evaluator.evaluate(RUN_ID, "package_submission").eligible is True

    services.artifact_graph.invalidate_descendants(
        source.artifact_id,
        "material claim changed",
    )
    stale = evaluator.evaluate(RUN_ID, "package_submission")
    assert stale.eligible is False
    assert projection.artifact_id in stale.stale_artifact_ids


def test_default_registry_is_problem_neutral_and_immutable():
    registry = ToolReadinessRegistry.default()
    names = registry.names()
    serialized = json.dumps(
        [contract.to_json_dict() for contract in registry.contracts()],
        ensure_ascii=False,
    ).lower()

    assert set(
        {
            "ingest_inputs",
            "analyze_problem",
            "audit_data",
            "retrieve_evidence",
            "plan_model",
            "run_experiment",
            "draft_competition_paper",
            "review_submission",
            "package_submission",
            "run_final_verification",
            "register_experiment_objective",
            "register_candidate_idea",
            "run_experiment_trial",
        }
    ).issubset(names)
    assert "2024" not in serialized
    assert "b_problem" not in serialized
    assert "q1" not in serialized
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(registry.get("plan_model"))
