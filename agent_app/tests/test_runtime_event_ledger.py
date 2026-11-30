from __future__ import annotations

import pytest

from agent_app.runtime.contracts import NewRunEvent, RuntimeStatus
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger, IdempotencyConflict


def _ledger(tmp_path) -> EventLedger:
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    return EventLedger(database)


def _event(
    event_id: str,
    event_type: str,
    payload: dict,
    *,
    idempotency_key: str = "",
) -> NewRunEvent:
    return NewRunEvent(
        event_id=event_id,
        run_id="run_events",
        event_type=event_type,
        actor_id="coordinator",
        payload=payload,
        correlation_id="corr_1",
        causation_id="cause_1",
        idempotency_key=idempotency_key,
    )


def test_event_ledger_appends_monotonic_events_and_lists_after_cursor(tmp_path):
    ledger = _ledger(tmp_path)

    first = ledger.append(_event("evt_1", "run.created", {"status": "pending"}))
    second = ledger.append(_event("evt_2", "tool.completed", {"tool": "analyze"}))
    third = ledger.append(_event("evt_3", "artifact.created", {"path": "brief.json"}))

    assert [first.sequence_id, second.sequence_id, third.sequence_id] == [1, 2, 3]
    assert [event.event_id for event in ledger.list_after("run_events", 1)] == ["evt_2", "evt_3"]
    assert ledger.get("run_events", "evt_2") == second
    assert ledger.latest_sequence("run_events") == 3


@pytest.mark.parametrize("limit", [0, 1001])
def test_event_ledger_rejects_unbounded_page_limits(tmp_path, limit):
    ledger = _ledger(tmp_path)

    with pytest.raises(ValueError, match="limit"):
        ledger.list_after("run_events", limit=limit)


def test_event_ledger_replays_matching_idempotency_key_without_new_event(tmp_path):
    ledger = _ledger(tmp_path)
    first = ledger.append(
        _event(
            "evt_first",
            "tool.completed",
            {"tool": "audit_data", "result": "ok"},
            idempotency_key="audit:1",
        )
    )

    replay = ledger.append(
        _event(
            "evt_replay",
            "tool.completed",
            {"result": "ok", "tool": "audit_data"},
            idempotency_key="audit:1",
        )
    )

    assert replay == first
    assert ledger.latest_sequence("run_events") == 1


def test_event_ledger_rejects_conflicting_idempotency_payload(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.append(
        _event(
            "evt_first",
            "tool.completed",
            {"result": "ok"},
            idempotency_key="tool:1",
        )
    )

    with pytest.raises(IdempotencyConflict, match="tool:1"):
        ledger.append(
            _event(
                "evt_conflict",
                "tool.completed",
                {"result": "different"},
                idempotency_key="tool:1",
            )
        )


def test_event_ledger_status_projection_uses_status_events_only(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.append(_event("evt_tool", "tool.completed", {"status": "completed"}))
    ledger.append(_event("evt_web", "web.acknowledged", {"status": "completed"}))

    assert ledger.project_status("run_events") == RuntimeStatus.PENDING

    ledger.append(_event("evt_running", "run.status_changed", {"status": "running"}))
    ledger.append(_event("evt_artifact", "artifact.created", {"status": "completed"}))
    assert ledger.project_status("run_events") == RuntimeStatus.RUNNING

    ledger.append(_event("evt_wait", "run.status_changed", {"status": "waiting_user"}))
    assert ledger.project_status("run_events") == RuntimeStatus.WAITING_USER


def test_event_ledger_redacts_secret_keys_and_secret_text(tmp_path):
    ledger = _ledger(tmp_path)

    event = ledger.append(
        _event(
            "evt_secret",
            "tool.completed",
            {
                "api_key": "sk-raw-secret",
                "message": "Authorization: Bearer private-token",
                "nested": {"password": "value", "visible": "ok"},
            },
        )
    )

    assert event.payload == {
        "api_key": "[REDACTED]",
        "message": "Authorization: [REDACTED]",
        "nested": {"password": "[REDACTED]", "visible": "ok"},
    }


def test_event_ledger_transaction_helper_rolls_back_with_caller(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    ledger = EventLedger(database)

    with pytest.raises(RuntimeError, match="rollback"):
        with database.transaction() as connection:
            ledger._append_in_transaction(
                connection,
                _event("evt_rollback", "tool.started", {"tool": "solve"}),
            )
            raise RuntimeError("rollback")

    assert ledger.list_after("run_events") == []
