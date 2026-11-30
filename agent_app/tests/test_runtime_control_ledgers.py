from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import (
    BudgetExceeded,
    BudgetLedger,
    BudgetReservationConflict,
)
from agent_app.runtime.context import ContextManifestBuilder
from agent_app.runtime.contracts import NewRunEvent, SteeringCommand, SteeringKind
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.steering import SteeringConflict, SteeringInbox


RUN_ID = "run_controls"


def _services(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    artifacts = ArtifactGraph(database, events, run_dir)
    budgets = BudgetLedger(database)
    steering = SteeringInbox(database)
    return run_dir, database, events, artifacts, budgets, steering


def _event(event_id: str, event_type: str, payload: dict) -> NewRunEvent:
    return NewRunEvent(
        event_id=event_id,
        run_id=RUN_ID,
        event_type=event_type,
        actor_id="test",
        payload=payload,
    )


def _command(command_id: str, kind: SteeringKind, payload: dict) -> SteeringCommand:
    return SteeringCommand(
        command_id=command_id,
        run_id=RUN_ID,
        kind=kind,
        payload=payload,
    )


def test_budget_reservation_is_atomic_and_rejects_over_budget(tmp_path):
    _, _, _, _, budgets, _ = _services(tmp_path)
    budgets.configure(RUN_ID, "tokens", 100, "token")

    reservation = budgets.reserve(RUN_ID, "tokens", 60, "reservation_1")

    assert reservation.amount == 60
    with pytest.raises(BudgetExceeded, match="tokens"):
        budgets.reserve(RUN_ID, "tokens", 41, "reservation_2")
    assert budgets.snapshot(RUN_ID, "tokens").reserved == 60


def test_budget_settlement_releases_unused_amount_and_can_expand_within_limit(tmp_path):
    _, _, _, _, budgets, _ = _services(tmp_path)
    budgets.configure(RUN_ID, "compute_ms", 100, "millisecond")
    budgets.reserve(RUN_ID, "compute_ms", 60, "reservation_low")

    settled_low = budgets.settle("reservation_low", 40)

    assert settled_low.state == "settled"
    assert budgets.snapshot(RUN_ID, "compute_ms").consumed == 40
    assert budgets.snapshot(RUN_ID, "compute_ms").reserved == 0

    budgets.reserve(RUN_ID, "compute_ms", 30, "reservation_high")
    settled_high = budgets.settle("reservation_high", 50)

    assert settled_high.amount == 50
    assert settled_high.consumed == 50
    snapshot = budgets.snapshot(RUN_ID, "compute_ms")
    assert (snapshot.reserved, snapshot.consumed) == (0, 90)


def test_budget_release_is_idempotent(tmp_path):
    _, _, _, _, budgets, _ = _services(tmp_path)
    budgets.configure(RUN_ID, "trials", 3, "trial")
    budgets.reserve(RUN_ID, "trials", 2, "reservation_release")

    released = budgets.release("reservation_release")
    replay = budgets.release("reservation_release")

    assert released == replay
    assert released.state == "released"
    assert budgets.snapshot(RUN_ID, "trials").reserved == 0


def test_budget_duplicate_reservation_id_replays_only_matching_request(tmp_path):
    _, _, _, _, budgets, _ = _services(tmp_path)
    budgets.configure(RUN_ID, "tokens", 100, "token")
    first = budgets.reserve(
        RUN_ID,
        "tokens",
        25,
        "reservation_duplicate",
        idempotency_key="tool:one",
    )

    replay = budgets.reserve(
        RUN_ID,
        "tokens",
        25,
        "reservation_duplicate",
        idempotency_key="tool:one",
    )

    assert replay == first
    with pytest.raises(BudgetReservationConflict, match="reservation_duplicate"):
        budgets.reserve(
            RUN_ID,
            "tokens",
            26,
            "reservation_duplicate",
            idempotency_key="tool:one",
        )


def test_concurrent_budget_reservations_cannot_oversubscribe(tmp_path):
    _, database, _, _, budgets, _ = _services(tmp_path)
    budgets.configure(RUN_ID, "trials", 10, "trial")

    def reserve(reservation_id: str) -> str:
        ledger = BudgetLedger(database)
        try:
            ledger.reserve(RUN_ID, "trials", 7, reservation_id)
        except BudgetExceeded:
            return "rejected"
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(reserve, ["reservation_a", "reservation_b"]))

    assert sorted(outcomes) == ["rejected", "reserved"]
    assert budgets.snapshot(RUN_ID, "trials").reserved == 7


def test_steering_inbox_is_fifo_and_command_ids_are_idempotent(tmp_path):
    _, _, _, _, _, steering = _services(tmp_path)
    first = steering.enqueue(
        _command("command_1", SteeringKind.ANSWER, {"answer": "use table 2"})
    )
    steering.enqueue(_command("command_2", SteeringKind.PAUSE, {}))

    assert [item.command_id for item in steering.pending(RUN_ID)] == [
        "command_1",
        "command_2",
    ]
    assert steering.enqueue(
        _command("command_1", SteeringKind.ANSWER, {"answer": "use table 2"})
    ) == first
    with pytest.raises(SteeringConflict, match="command_1"):
        steering.enqueue(
            _command("command_1", SteeringKind.ANSWER, {"answer": "different"})
        )


def test_steering_consumption_is_idempotent_and_leaves_later_correction_pending(tmp_path):
    _, _, _, _, _, steering = _services(tmp_path)
    steering.enqueue(_command("command_pause", SteeringKind.PAUSE, {}))
    steering.enqueue(
        _command(
            "command_correction",
            SteeringKind.CORRECT,
            {"instruction": "recheck units"},
        )
    )

    consumed = steering.consume("command_pause")
    replay = steering.consume("command_pause")

    assert consumed == replay
    assert consumed.status == "consumed"
    pending = steering.pending(RUN_ID)
    assert [item.command_id for item in pending] == ["command_correction"]


def test_context_manifest_collects_durable_control_state(tmp_path):
    run_dir, database, events, artifacts, budgets, steering = _services(tmp_path)
    goal = {"objective": "solve every detected subproblem", "revision": 1}
    events.append(_event("event_goal", "run.created", {"goal": goal}))
    result_path = run_dir / "results" / "frozen.json"
    result_path.parent.mkdir()
    result_path.write_text('{"objective": 12.5}', encoding="utf-8")
    artifact = artifacts.register_file(
        RUN_ID,
        Path("results/frozen.json"),
        "frozen_result",
        "event_solver",
    )
    budgets.configure(RUN_ID, "trials", 5, "trial")
    budgets.reserve(RUN_ID, "trials", 1, "reservation_context")
    steering.enqueue(
        _command("command_answer", SteeringKind.ANSWER, {"value": "confirmed"})
    )
    events.append(
        _event(
            "event_completion",
            "completion.evaluated",
            {
                "conditions": [
                    {"code": "results_frozen", "passed": True, "blocking": True},
                    {"code": "paper_complete", "passed": False, "blocking": True},
                    {"code": "style_note", "passed": False, "blocking": False},
                ]
            },
        )
    )
    events.append(
        _event(
            "event_failed",
            "approach.failed",
            {"summary": "linear fit violated residual assumptions"},
        )
    )
    events.append(_event("event_task_done", "task.started", {"task_id": "task_done"}))
    events.append(_event("event_task_end", "task.completed", {"task_id": "task_done"}))
    events.append(_event("event_task_active", "task.started", {"task_id": "task_active"}))
    builder = ContextManifestBuilder(
        database,
        events,
        artifacts,
        budgets,
        steering,
    )

    manifest = builder.build(RUN_ID)

    assert manifest.goal_digest == hashlib.sha256(
        canonical_json(goal).encode("utf-8")
    ).hexdigest()
    assert manifest.artifact_digests == {artifact.artifact_id: artifact.digest}
    assert manifest.unresolved_condition_codes == ["paper_complete"]
    assert manifest.failed_approaches == ["linear fit violated residual assumptions"]
    assert manifest.budgets[0].reserved == 1
    assert manifest.pending_steering_ids == ["command_answer"]
    assert manifest.active_task_ids == ["task_active"]
    with database.connection() as connection:
        persisted = connection.execute(
            "SELECT payload_json, digest FROM context_manifests WHERE run_id = ?",
            (RUN_ID,),
        ).fetchone()
    assert json.loads(persisted["payload_json"])["goal_digest"] == manifest.goal_digest
    assert persisted["digest"] == hashlib.sha256(
        persisted["payload_json"].encode("utf-8")
    ).hexdigest()


def test_context_manifest_enforces_item_and_character_caps(tmp_path):
    _, database, events, artifacts, budgets, steering = _services(tmp_path)
    events.append(
        _event(
            "event_goal",
            "run.created",
            {"goal": {"objective": "bounded context"}},
        )
    )
    for index in range(5):
        events.append(
            _event(
                f"event_failed_{index}",
                "approach.failed",
                {"summary": f"failed approach {index}: " + "x" * 180},
            )
        )
        events.append(
            _event(
                f"event_task_{index}",
                "task.started",
                {"task_id": f"task_{index}"},
            )
        )
    builder = ContextManifestBuilder(
        database,
        events,
        artifacts,
        budgets,
        steering,
        max_items=2,
        max_characters=700,
    )

    manifest = builder.build(RUN_ID)

    assert len(manifest.failed_approaches) <= 2
    assert len(manifest.active_task_ids) <= 2
    with database.connection() as connection:
        payload_json = connection.execute(
            "SELECT payload_json FROM context_manifests WHERE run_id = ?",
            (RUN_ID,),
        ).fetchone()["payload_json"]
    assert len(payload_json) <= 700


def test_context_manifest_rejects_invalid_goal_digest_before_persisting(tmp_path):
    _, database, events, artifacts, budgets, steering = _services(tmp_path)
    events.append(
        _event(
            "event_goal",
            "run.created",
            {"goal_digest": "x" * 64},
        )
    )
    builder = ContextManifestBuilder(
        database,
        events,
        artifacts,
        budgets,
        steering,
    )

    with pytest.raises(ValueError, match="SHA-256"):
        builder.build(RUN_ID)

    with database.connection() as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM context_manifests WHERE run_id = ?",
            (RUN_ID,),
        ).fetchone()[0]
    assert count == 0
