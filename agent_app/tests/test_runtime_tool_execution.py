from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.tool_execution import (
    ExpectedArtifactWrite,
    ToolExecutionConflict,
    ToolExecutionStore,
    ToolOutputVerificationError,
)


RUN_ID = "run_execution"


def _services(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    artifacts = ArtifactGraph(database, events, run_dir)
    budgets = BudgetLedger(database)
    budgets.configure(RUN_ID, "trials", 10, "trial")
    store = ToolExecutionStore(database, events, artifacts, budgets, run_dir)
    return run_dir, database, events, artifacts, budgets, store


def _digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _input_digest(value: dict) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _expected(
    relative_path: str = "results/solution.json",
    content: bytes = b'{"objective": 12.5}',
) -> ExpectedArtifactWrite:
    return ExpectedArtifactWrite(
        relative_path=Path(relative_path),
        kind="result",
        digest=_digest_bytes(content),
        metadata={"verified": True},
    )


def _prepare(
    store: ToolExecutionStore,
    expected: ExpectedArtifactWrite,
    *,
    execution_id: str = "execution_1",
    idempotency_key: str = "solve:subproblem:1",
    input_digest: str | None = None,
    reservation_id: str = "reservation_execution_1",
):
    return store.prepare(
        execution_id=execution_id,
        run_id=RUN_ID,
        tool_name="solve_subproblem",
        role="modeler",
        idempotency_key=idempotency_key,
        input_digest=input_digest or _input_digest({"subproblem": 1}),
        expected_writes=(expected,),
        budget_reservation_id=reservation_id,
        budget_account="trials",
        budget_amount=2,
    )


def _write(run_dir: Path, expected: ExpectedArtifactWrite, content: bytes) -> Path:
    path = run_dir / expected.relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_tool_execution_moves_prepared_to_committed_atomically(tmp_path):
    run_dir, _, events, artifacts, budgets, store = _services(tmp_path)
    content = b'{"objective": 12.5}'
    expected = _expected(content=content)
    prepared = _prepare(store, expected)
    _write(run_dir, expected, content)

    committed = store.commit(
        prepared.execution_id,
        result={"status": "ok", "objective": 12.5},
        consumed_budget=1,
    )

    assert prepared.state == "prepared"
    assert committed.state == "committed"
    assert committed.result["objective"] == 12.5
    artifact = artifacts.current(RUN_ID, expected.relative_path)
    assert artifact is not None
    assert artifact.digest == expected.digest
    assert artifact.produced_by_event_id == f"tool_execution:{prepared.execution_id}:committed"
    assert budgets.snapshot(RUN_ID, "trials").reserved == 0
    assert budgets.snapshot(RUN_ID, "trials").consumed == 1
    assert [event.event_type for event in events.list_after(RUN_ID)] == [
        "tool.completed",
        "artifact.versioned",
    ]


def test_tool_execution_replays_committed_request_without_side_effects(tmp_path):
    run_dir, _, events, _, _, store = _services(tmp_path)
    content = b'{"objective": 12.5}'
    expected = _expected(content=content)
    prepared = _prepare(store, expected)
    _write(run_dir, expected, content)
    committed = store.commit(prepared.execution_id, result={"ok": True}, consumed_budget=1)

    prepare_replay = _prepare(
        store,
        expected,
        execution_id="execution_retry",
    )
    commit_replay = store.commit(
        prepared.execution_id,
        result={"ok": True},
        consumed_budget=1,
    )

    assert prepare_replay == committed
    assert commit_replay == committed
    assert len(events.list_after(RUN_ID)) == 2


def test_tool_execution_rejects_conflicting_input_digest(tmp_path):
    _, _, _, _, _, store = _services(tmp_path)
    expected = _expected()
    _prepare(store, expected)

    with pytest.raises(ToolExecutionConflict, match="input digest"):
        _prepare(
            store,
            expected,
            execution_id="execution_conflict",
            input_digest=_input_digest({"subproblem": 2}),
        )


def test_tool_execution_rejects_changed_idempotency_key_for_same_execution_id(tmp_path):
    _, _, _, _, _, store = _services(tmp_path)
    expected = _expected()
    _prepare(store, expected)

    with pytest.raises(ToolExecutionConflict, match="conflicts with replay"):
        _prepare(
            store,
            expected,
            idempotency_key="solve:subproblem:different",
        )


def test_tool_execution_records_failure_and_settles_budget(tmp_path):
    _, _, events, _, budgets, store = _services(tmp_path)
    expected = _expected()
    prepared = _prepare(store, expected)

    failed = store.fail(
        prepared.execution_id,
        error={"code": "execution_failed", "message": "solver exited 2"},
        consumed_budget=1,
    )

    assert failed.state == "failed"
    assert failed.error["code"] == "execution_failed"
    assert budgets.snapshot(RUN_ID, "trials").reserved == 0
    assert budgets.snapshot(RUN_ID, "trials").consumed == 1
    assert events.list_after(RUN_ID)[0].event_type == "tool.failed"


def test_reconcile_commits_prepared_execution_when_every_file_matches(tmp_path):
    run_dir, _, _, artifacts, budgets, store = _services(tmp_path)
    content = b'{"objective": 12.5}'
    expected = _expected(content=content)
    prepared = _prepare(store, expected)
    _write(run_dir, expected, content)

    outcome = store.reconcile(prepared.execution_id)

    assert outcome.code == "committed"
    assert outcome.record.state == "committed"
    assert artifacts.current(RUN_ID, expected.relative_path) is not None
    assert budgets.snapshot(RUN_ID, "trials").consumed == 2


@pytest.mark.parametrize(
    "write_file,content,expected_code",
    [
        (False, b"", "missing_output"),
        (True, b"different", "digest_mismatch"),
    ],
)
def test_reconcile_marks_missing_or_mismatched_output_for_repair(
    tmp_path,
    write_file,
    content,
    expected_code,
):
    run_dir, _, events, artifacts, budgets, store = _services(tmp_path)
    expected = _expected(content=b"expected")
    prepared = _prepare(store, expected)
    if write_file:
        _write(run_dir, expected, content)

    outcome = store.reconcile(prepared.execution_id)

    assert outcome.code == expected_code
    assert outcome.record.state == "needs_repair"
    assert outcome.record.error["code"] == expected_code
    assert artifacts.current(RUN_ID, expected.relative_path) is None
    assert budgets.snapshot(RUN_ID, "trials").reserved == 2
    assert events.list_after(RUN_ID) == []


def test_commit_failure_after_rename_rolls_back_and_reconcile_recovers(tmp_path):
    run_dir, _, events, artifacts, budgets, store = _services(tmp_path)
    content = b'{"objective": 12.5}'
    expected = _expected(content=content)
    prepared = _prepare(store, expected)
    final_path = _write(run_dir, expected, content)

    def interrupt() -> None:
        raise RuntimeError("simulated ledger outage")

    with pytest.raises(RuntimeError, match="ledger outage"):
        store.commit(
            prepared.execution_id,
            result={"ok": True},
            consumed_budget=1,
            failure_injector=interrupt,
        )

    assert final_path.exists()
    assert store.get(prepared.execution_id).state == "prepared"
    assert artifacts.current(RUN_ID, expected.relative_path) is None
    assert events.list_after(RUN_ID) == []
    assert budgets.snapshot(RUN_ID, "trials").reserved == 2

    recovered = store.reconcile(prepared.execution_id)
    assert recovered.code == "committed"
    assert recovered.record.state == "committed"


def test_commit_rechecks_digest_before_accepting_artifact_rows(tmp_path):
    run_dir, _, events, artifacts, budgets, store = _services(tmp_path)
    content = b"expected"
    expected = _expected(content=content)
    prepared = _prepare(store, expected)
    final_path = _write(run_dir, expected, content)

    def mutate_after_initial_verification() -> None:
        final_path.write_bytes(b"changed during commit")

    with pytest.raises(ToolOutputVerificationError, match="digest"):
        store.commit(
            prepared.execution_id,
            result={"ok": True},
            consumed_budget=1,
            failure_injector=mutate_after_initial_verification,
        )

    assert store.get(prepared.execution_id).state == "prepared"
    assert artifacts.current(RUN_ID, expected.relative_path) is None
    assert events.list_after(RUN_ID) == []
    assert budgets.snapshot(RUN_ID, "trials").reserved == 2


def test_tool_execution_rejects_expected_paths_outside_run_root(tmp_path):
    _, _, _, _, _, store = _services(tmp_path)
    expected = _expected(relative_path="../outside.json")

    with pytest.raises(ValueError, match="run root"):
        _prepare(store, expected)
