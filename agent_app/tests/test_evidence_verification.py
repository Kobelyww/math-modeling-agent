from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.evidence_contracts import (
    EvidenceLocator,
    EvidenceSource,
    FrozenResultCell,
    LocatorKind,
)
from agent_app.runtime.evidence_verification import (
    EvidenceVerificationError,
    LocalEvidenceVerifier,
)
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.review_contracts import (
    CriterionStatus,
    EvaluationMode,
    Materiality,
    RubricCriterion,
)


RUN_ID = "run_evidence"
DIGEST_B = "b" * 64


def _graph(tmp_path) -> tuple[ArtifactGraph, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    return ArtifactGraph(database, events, run_dir), run_dir


def _write(run_dir: Path, relative_path: str, content: str) -> Path:
    path = run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _register(
    graph: ArtifactGraph,
    relative_path: str,
    *,
    kind: str = "frozen_result",
    metadata: dict | None = None,
):
    return graph.register_file(
        RUN_ID,
        Path(relative_path),
        kind,
        "event_test_artifact",
        metadata or {},
    )


def _locator(artifact, *, kind=LocatorKind.CSV_CELL, selector=None, **changes):
    selector = selector or {
        "row_key_column": "case",
        "row_key": "base",
        "column": "objective_value",
    }
    values = {
        "locator_id": f"loc_{kind.value}",
        "source_type": EvidenceSource.ARTIFACT,
        "locator_kind": kind,
        "selector": selector,
        "artifact_id": artifact.artifact_id,
        "logical_path": artifact.logical_path,
        "artifact_version": artifact.version,
        "artifact_digest": artifact.digest,
        "source_snapshot_id": "",
        "source_digest": "",
        "canonical_uri": "",
        "unit": "yuan",
        "display_precision": 2,
        "evidence_role": "material_result",
    }
    values.update(changes)
    return EvidenceLocator(**values)


def _criterion(**changes) -> RubricCriterion:
    values = {
        "criterion_id": "numeric.current",
        "title": "Current numeric evidence",
        "requirement": "The paper value matches the current result cell.",
        "reviewer_role": "fact_checker",
        "evaluation_mode": EvaluationMode.DETERMINISTIC,
        "weight": 1.0,
        "blocking": True,
        "hard_veto": True,
        "materiality": Materiality.MATERIAL,
        "required_evidence_kinds": ["csv_cell"],
        "pass_rule": "The material number matches under its frozen comparison policy.",
        "absolute_tolerance": "",
        "relative_tolerance": "",
        "revision_route": "paper_value",
        "affected_artifact_kinds": ["claim", "section"],
    }
    values.update(changes)
    return RubricCriterion(**values)


def _cell(**changes) -> FrozenResultCell:
    values = {
        "cell_id": "cell_loc_result_profit",
        "result_set_id": "result_set_goal_x",
        "artifact_id": "artifact_result_v1",
        "artifact_version": 1,
        "artifact_digest": "a" * 64,
        "table_id": "table_goal_x_results",
        "row_key": "base",
        "column": "objective_value",
        "canonical_value": "123.456",
        "data_type": "decimal",
        "unit": "yuan",
        "display_precision": 2,
        "comparison_rule": "display_rounding",
    }
    values.update(changes)
    return FrozenResultCell(**values)


def test_csv_cell_resolves_current_artifact_and_freezes_exact_value(tmp_path):
    graph, run_dir = _graph(tmp_path)
    _write(
        run_dir,
        "results/goal_x.csv",
        "case,objective_value,decision\nbase,123.456,accept\nstress,130.0,reject\n",
    )
    artifact = _register(
        graph,
        "results/goal_x.csv",
        metadata={
            "result_set_id": "result_set_goal_x",
            "table_id": "table_goal_x_results",
            "column_types": {"objective_value": "decimal"},
        },
    )
    verifier = LocalEvidenceVerifier(RUN_ID, graph)

    cell = verifier.freeze_result_cell(_locator(artifact))

    assert cell.canonical_value == "123.456"
    assert cell.row_key == "base"
    assert cell.column == "objective_value"
    assert cell.artifact_id == artifact.artifact_id
    assert cell.artifact_version == 1
    assert cell.table_id == "table_goal_x_results"


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("rewrite", "artifact_bytes_changed"),
        ("symlink", "artifact_path_symlink"),
    ],
)
def test_resolution_rejects_unregistered_file_changes(tmp_path, mutation, expected_code):
    graph, run_dir = _graph(tmp_path)
    path = _write(run_dir, "results/goal_x.csv", "case,objective_value\nbase,1.0\n")
    artifact = _register(graph, "results/goal_x.csv")
    locator = _locator(artifact)
    if mutation == "rewrite":
        path.write_text("case,objective_value\nbase,2.0\n", encoding="utf-8")
    else:
        outside = tmp_path / "outside.csv"
        outside.write_text("case,objective_value\nbase,2.0\n", encoding="utf-8")
        path.unlink()
        path.symlink_to(outside)

    with pytest.raises(EvidenceVerificationError) as exc_info:
        LocalEvidenceVerifier(RUN_ID, graph).resolve(locator)

    assert exc_info.value.code == expected_code


def test_resolution_rejects_wrong_digest_and_stale_artifact(tmp_path):
    graph, run_dir = _graph(tmp_path)
    _write(run_dir, "inputs/problem.json", "{}")
    _write(run_dir, "results/goal_x.csv", "case,objective_value\nbase,1.0\n")
    parent = _register(graph, "inputs/problem.json", kind="problem_contract")
    artifact = _register(graph, "results/goal_x.csv")
    graph.add_dependency(parent.artifact_id, artifact.artifact_id)
    verifier = LocalEvidenceVerifier(RUN_ID, graph)

    with pytest.raises(EvidenceVerificationError) as wrong_digest:
        verifier.resolve(replace(_locator(artifact), artifact_digest=DIGEST_B))
    assert wrong_digest.value.code == "artifact_identity_mismatch"

    graph.invalidate_descendants(parent.artifact_id, "problem contract changed")
    with pytest.raises(EvidenceVerificationError) as stale:
        verifier.resolve(_locator(artifact))
    assert stale.value.code == "artifact_stale"


def test_json_pointer_and_markdown_block_use_parser_backed_exact_resolution(tmp_path):
    graph, run_dir = _graph(tmp_path)
    _write(run_dir, "results/metrics.json", '{"metrics":{"score":0.873,"labels":["a","b"]}}')
    json_artifact = _register(graph, "results/metrics.json", kind="result")
    _write(
        run_dir,
        "paper/analysis.md",
        "# Analysis\n\nFirst exact paragraph.\n\nSecond exact paragraph.\n\n# Other\n\nIgnored.\n",
    )
    markdown_artifact = _register(graph, "paper/analysis.md", kind="section")
    verifier = LocalEvidenceVerifier(RUN_ID, graph)

    json_evidence = verifier.resolve(
        _locator(
            json_artifact,
            kind=LocatorKind.JSON_POINTER,
            selector={"pointer": "/metrics/labels/1"},
            unit="",
            display_precision=None,
        )
    )
    markdown_evidence = verifier.resolve(
        _locator(
            markdown_artifact,
            kind=LocatorKind.MARKDOWN_BLOCK,
            selector={"heading": "Analysis", "paragraph_index": 1},
            unit="",
            display_precision=None,
        )
    )

    assert json_evidence.value == "b"
    assert markdown_evidence.value == "Second exact paragraph."

    with pytest.raises(EvidenceVerificationError) as missing:
        verifier.resolve(
            _locator(
                json_artifact,
                kind=LocatorKind.JSON_POINTER,
                selector={"pointer": "/metrics/missing"},
                unit="",
                display_precision=None,
            )
        )
    assert missing.value.code == "json_pointer_missing"


@pytest.mark.parametrize(
    ("kind", "identity"),
    [
        (LocatorKind.FORMULA_ID, "formula_objective"),
        (LocatorKind.TABLE_ID, "table_results"),
        (LocatorKind.FIGURE_ID, "figure_sensitivity"),
    ],
)
def test_formula_table_and_figure_require_explicit_exact_ids(tmp_path, kind, identity):
    graph, run_dir = _graph(tmp_path)
    _write(
        run_dir,
        "paper/evidence.md",
        "Equation: $z = x + y$ {#formula_objective}\n\n"
        "| case | value |\n|---|---|\n| base | 1 |\n{#table_results}\n\n"
        "![Sensitivity](sensitivity.png){#figure_sensitivity}\n",
    )
    artifact = _register(graph, "paper/evidence.md", kind="section")
    verifier = LocalEvidenceVerifier(RUN_ID, graph)

    resolved = verifier.resolve(
        _locator(
            artifact,
            kind=kind,
            selector={"id": identity},
            unit="",
            display_precision=None,
        )
    )

    assert resolved.identity == identity
    assert resolved.identity_verified is True
    assert resolved.correctness_assessed is False

    with pytest.raises(EvidenceVerificationError) as missing:
        verifier.resolve(
            _locator(
                artifact,
                kind=kind,
                selector={"id": f"{identity}_missing"},
                unit="",
                display_precision=None,
            )
        )
    assert missing.value.code == "explicit_id_missing"


def test_code_span_uses_exact_one_based_lines(tmp_path):
    graph, run_dir = _graph(tmp_path)
    _write(run_dir, "src/solve.py", "def solve():\n    value = 3\n    return value\n")
    artifact = _register(graph, "src/solve.py", kind="code")

    resolved = LocalEvidenceVerifier(RUN_ID, graph).resolve(
        _locator(
            artifact,
            kind=LocatorKind.CODE_SPAN,
            selector={"start_line": 2, "end_line": 3},
            unit="",
            display_precision=None,
        )
    )

    assert resolved.value == "    value = 3\n    return value"


@pytest.mark.parametrize(
    ("criterion", "cell", "claimed", "expected_status"),
    [
        (_criterion(), _cell(), "123.46", CriterionStatus.PASS),
        (_criterion(), _cell(), "123.45", CriterionStatus.FAIL),
        (
            _criterion(absolute_tolerance="0.01"),
            _cell(display_precision=None, comparison_rule="absolute_tolerance"),
            "123.465",
            CriterionStatus.PASS,
        ),
        (
            _criterion(relative_tolerance="0.001"),
            _cell(display_precision=None, comparison_rule="relative_tolerance"),
            "123.50",
            CriterionStatus.PASS,
        ),
        (
            _criterion(),
            _cell(
                canonical_value="7",
                data_type="integer",
                display_precision=None,
                comparison_rule="exact",
            ),
            "7.0",
            CriterionStatus.FAIL,
        ),
        (
            _criterion(),
            _cell(
                canonical_value="accept",
                data_type="category",
                unit="",
                display_precision=None,
                comparison_rule="exact",
            ),
            "accept",
            CriterionStatus.PASS,
        ),
    ],
)
def test_typed_cell_comparison_uses_only_frozen_policy(
    tmp_path,
    criterion,
    cell,
    claimed,
    expected_status,
):
    graph, _ = _graph(tmp_path)
    result = LocalEvidenceVerifier(RUN_ID, graph).compare_cell(
        criterion=criterion,
        cell=cell,
        claimed_value=claimed,
    )

    assert result.status == expected_status.value
    assert result.locator_ids == ["loc_result_profit"]


@pytest.mark.parametrize(
    "claimed",
    ["123.46 seconds", "NaN", "Infinity", "not-a-number"],
)
def test_numeric_comparison_rejects_units_nonfinite_and_text(tmp_path, claimed):
    graph, _ = _graph(tmp_path)

    result = LocalEvidenceVerifier(RUN_ID, graph).compare_cell(
        criterion=_criterion(),
        cell=_cell(),
        claimed_value=claimed,
    )

    assert result.status == CriterionStatus.FAIL.value
    assert result.blocking is True


@pytest.mark.parametrize(
    ("value", "expected_code"),
    [
        ("", "empty_cell"),
        ("NaN", "non_finite_cell"),
        ("Infinity", "non_finite_cell"),
    ],
)
def test_freezing_rejects_empty_and_nonfinite_cells(tmp_path, value, expected_code):
    graph, run_dir = _graph(tmp_path)
    _write(run_dir, "results/goal_x.csv", f"case,objective_value\nbase,{value}\n")
    artifact = _register(
        graph,
        "results/goal_x.csv",
        metadata={"column_types": {"objective_value": "decimal"}},
    )

    with pytest.raises(EvidenceVerificationError) as exc_info:
        LocalEvidenceVerifier(RUN_ID, graph).freeze_result_cell(_locator(artifact))

    assert exc_info.value.code == expected_code


def test_verify_locator_current_reports_identity_without_claiming_correctness(tmp_path):
    graph, run_dir = _graph(tmp_path)
    _write(run_dir, "paper/model.md", "Objective {#formula_objective}\n")
    artifact = _register(graph, "paper/model.md", kind="model")
    locator = _locator(
        artifact,
        kind=LocatorKind.FORMULA_ID,
        selector={"id": "formula_objective"},
        unit="",
        display_precision=None,
    )

    result = LocalEvidenceVerifier(RUN_ID, graph).verify_locator_current(
        "model.formula_identity",
        locator,
    )

    assert result.status == CriterionStatus.PASS.value
    assert "identity" in result.message
    assert "correctness" in result.message
