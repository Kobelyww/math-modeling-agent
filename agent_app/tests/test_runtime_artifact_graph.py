from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph, ArtifactVersionConflict
from agent_app.runtime.contracts import ArtifactState
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger


def _graph(tmp_path) -> tuple[ArtifactGraph, EventLedger, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    ledger = EventLedger(database)
    return ArtifactGraph(database, ledger, run_dir), ledger, run_dir


def _write(run_dir: Path, relative_path: str, content: str) -> Path:
    path = run_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _register(
    graph: ArtifactGraph,
    relative_path: str,
    *,
    kind: str = "report",
    produced_by_event_id: str = "evt_tool",
):
    return graph.register_file(
        "run_artifacts",
        Path(relative_path),
        kind,
        produced_by_event_id,
        {"source": "test"},
    )


def test_artifact_graph_registers_first_version_and_emits_event(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    _write(run_dir, "results/model.json", '{"score": 1}')

    artifact = _register(graph, "results/model.json", kind="result")

    assert artifact.run_id == "run_artifacts"
    assert artifact.logical_path == Path("results/model.json")
    assert artifact.version == 1
    assert artifact.state == ArtifactState.VALID
    assert graph.current("run_artifacts", Path("results/model.json")) == artifact
    event = ledger.list_after("run_artifacts")[0]
    assert event.event_type == "artifact.versioned"
    assert event.payload["artifact_id"] == artifact.artifact_id
    assert event.payload["version"] == 1


def test_artifact_graph_replays_unchanged_content_without_new_version(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    _write(run_dir, "paper/section.md", "same content")
    first = _register(graph, "paper/section.md", kind="section")

    replay = _register(graph, "paper/section.md", kind="section")

    assert replay == first
    assert len(ledger.list_after("run_artifacts")) == 1


def test_artifact_graph_creates_next_version_for_changed_content(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    path = _write(run_dir, "paper/section.md", "version one")
    first = _register(graph, "paper/section.md", kind="section")
    path.write_text("version two", encoding="utf-8")

    second = _register(graph, "paper/section.md", kind="section")

    assert second.artifact_id != first.artifact_id
    assert second.version == 2
    assert second.digest != first.digest
    assert graph.current("run_artifacts", Path("paper/section.md")) == second
    assert [event.event_type for event in ledger.list_after("run_artifacts")] == [
        "artifact.versioned",
        "artifact.versioned",
    ]


@pytest.mark.parametrize(
    "relative_path",
    [Path("../outside.txt"), Path("/tmp/outside.txt")],
)
def test_artifact_graph_rejects_paths_outside_run_root(tmp_path, relative_path):
    graph, _, _ = _graph(tmp_path)

    with pytest.raises(ValueError, match="run root"):
        graph.register_file(
            "run_artifacts",
            relative_path,
            "result",
            "evt_tool",
        )


def test_artifact_graph_rejects_symlinked_files(tmp_path):
    graph, _, run_dir = _graph(tmp_path)
    target = _write(run_dir, "private/target.txt", "content")
    link = run_dir / "results" / "linked.txt"
    link.parent.mkdir()
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        _register(graph, "results/linked.txt", kind="result")


def test_artifact_graph_adds_dependency_idempotently(tmp_path):
    graph, _, run_dir = _graph(tmp_path)
    _write(run_dir, "result.json", "result")
    _write(run_dir, "claim.md", "claim")
    parent = _register(graph, "result.json", kind="result")
    child = _register(graph, "claim.md", kind="claim")

    graph.add_dependency(parent.artifact_id, child.artifact_id)
    graph.add_dependency(parent.artifact_id, child.artifact_id)

    with graph.database.connection() as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM artifact_dependencies"
        ).fetchone()[0]
    assert count == 1


def test_artifact_graph_invalidates_all_transitive_descendants(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    paths_and_kinds = [
        ("results/result.json", "result"),
        ("claims/claim.md", "claim"),
        ("paper/section.md", "section"),
        ("submission/package.zip", "package"),
    ]
    artifacts = []
    for relative_path, kind in paths_and_kinds:
        _write(run_dir, relative_path, kind)
        artifacts.append(_register(graph, relative_path, kind=kind))
    for parent, child in zip(artifacts, artifacts[1:]):
        graph.add_dependency(parent.artifact_id, child.artifact_id)

    invalidated = graph.invalidate_descendants(
        artifacts[0].artifact_id,
        "upstream result changed",
    )

    assert [artifact.artifact_id for artifact in invalidated] == [
        artifact.artifact_id for artifact in artifacts[1:]
    ]
    assert all(artifact.state == ArtifactState.STALE for artifact in invalidated)
    assert graph.current("run_artifacts", Path("results/result.json")).state == ArtifactState.VALID
    assert graph.list_current("run_artifacts") == [artifacts[0]]
    assert len(graph.list_current("run_artifacts", include_stale=True)) == 4
    event = ledger.list_after("run_artifacts")[-1]
    assert event.event_type == "artifact.invalidated"
    assert event.payload["artifact_ids"] == [
        artifact.artifact_id for artifact in artifacts[1:]
    ]
    assert event.payload["reason"] == "upstream result changed"


def test_artifact_graph_transaction_helper_rolls_back_artifact_and_event(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    _write(run_dir, "result.json", "result")

    with pytest.raises(RuntimeError, match="rollback"):
        with graph.database.transaction() as connection:
            graph._register_file_in_transaction(
                connection,
                "run_artifacts",
                Path("result.json"),
                "result",
                "evt_tool",
            )
            raise RuntimeError("rollback")

    assert graph.current("run_artifacts", Path("result.json")) is None
    assert ledger.list_after("run_artifacts") == []


def test_artifact_graph_creates_new_valid_version_when_stale_content_is_reverified(tmp_path):
    graph, _, run_dir = _graph(tmp_path)
    _write(run_dir, "input.json", "input")
    _write(run_dir, "paper/section.md", "unchanged section")
    parent = _register(graph, "input.json", kind="input")
    section = _register(graph, "paper/section.md", kind="section")
    graph.add_dependency(parent.artifact_id, section.artifact_id)
    graph.invalidate_descendants(parent.artifact_id, "input was revised")

    reverified = graph.register_file(
        "run_artifacts",
        Path("paper/section.md"),
        "section",
        "evt_rewrite",
    )

    assert reverified.version == 2
    assert reverified.digest == section.digest
    assert reverified.state == ArtifactState.VALID


def test_register_replacement_versions_and_invalidates_only_old_descendants_atomically(
    tmp_path,
):
    graph, ledger, run_dir = _graph(tmp_path)
    artifacts = {}
    for relative_path, kind in (
        ("results/goal-x.csv", "frozen_result"),
        ("claims/goal-x.json", "claim"),
        ("paper/goal-x.md", "section"),
        ("paper/unrelated.md", "section"),
    ):
        _write(run_dir, relative_path, f"version-one:{kind}")
        artifacts[kind if kind != "section" else relative_path] = _register(
            graph,
            relative_path,
            kind=kind,
        )
    original = artifacts["frozen_result"]
    claim = artifacts["claim"]
    section = artifacts["paper/goal-x.md"]
    unrelated = artifacts["paper/unrelated.md"]
    graph.add_dependency(original.artifact_id, claim.artifact_id)
    graph.add_dependency(claim.artifact_id, section.artifact_id)
    result_path = run_dir / original.logical_path
    result_path.write_text("case,value\nbase,42\n", encoding="utf-8")

    replacement, invalidated = graph.register_replacement(
        run_id="run_artifacts",
        relative_path=original.logical_path,
        kind="frozen_result",
        produced_by_event_id="event_rerun",
        reason="revision task revision_experiment_x replaced current result",
        expected_artifact_id=original.artifact_id,
        expected_version=original.version,
    )

    assert replacement.version == 2
    assert replacement.state is ArtifactState.VALID
    assert {item.artifact_id for item in invalidated} == {
        claim.artifact_id,
        section.artifact_id,
    }
    assert unrelated.state is ArtifactState.VALID
    assert graph.current("run_artifacts", original.logical_path) == replacement
    with graph.database.connection() as connection:
        old_row = connection.execute(
            "SELECT state FROM artifacts WHERE artifact_id = ?",
            (original.artifact_id,),
        ).fetchone()
    assert old_row is not None
    assert old_row["state"] == ArtifactState.VALID.value
    assert [
        event.event_type for event in ledger.list_after("run_artifacts")[-3:]
    ] == ["artifact.versioned", "artifact.invalidated", "artifact.replaced"]


def test_register_replacement_replays_unchanged_bytes_without_invalidation(tmp_path):
    graph, ledger, run_dir = _graph(tmp_path)
    _write(run_dir, "models/goal-x.md", "same model")
    current = _register(graph, "models/goal-x.md", kind="model")
    event_count = len(ledger.list_after("run_artifacts"))

    replay, invalidated = graph.register_replacement(
        run_id="run_artifacts",
        relative_path=current.logical_path,
        kind=current.kind,
        produced_by_event_id="event_revision",
        reason="revision output was byte-identical",
        expected_artifact_id=current.artifact_id,
        expected_version=current.version,
    )

    assert replay == current
    assert invalidated == []
    assert len(ledger.list_after("run_artifacts")) == event_count


def test_register_replacement_rejects_stale_writer_and_restores_accepted_bytes(tmp_path):
    graph, _, run_dir = _graph(tmp_path)
    path = _write(run_dir, "models/goal-x.md", "version one")
    original = _register(graph, "models/goal-x.md", kind="model")
    path.write_text("accepted version two", encoding="utf-8")
    accepted, _ = graph.register_replacement(
        run_id="run_artifacts",
        relative_path=original.logical_path,
        kind=original.kind,
        produced_by_event_id="event_revision_one",
        reason="first revision won",
        expected_artifact_id=original.artifact_id,
        expected_version=original.version,
    )
    path.write_text("conflicting version three", encoding="utf-8")

    with pytest.raises(ArtifactVersionConflict) as exc_info:
        graph.register_replacement(
            run_id="run_artifacts",
            relative_path=original.logical_path,
            kind=original.kind,
            produced_by_event_id="event_revision_two",
            reason="stale concurrent writer",
            expected_artifact_id=original.artifact_id,
            expected_version=original.version,
        )

    assert exc_info.value.code == "version_conflict"
    assert graph.current("run_artifacts", original.logical_path) == accepted
    assert hashlib.sha256(path.read_bytes()).hexdigest() == accepted.digest
