from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.runtime.contracts import (
    ArtifactState,
    ArtifactVersion,
    BudgetSnapshot,
    CompletionCondition,
    CompletionVerdict,
    ContextManifest,
    ContinuationDirective,
    GoalEnvelope,
    NewRunEvent,
    RunEvent,
    RuntimeStatus,
    SteeringCommand,
    SteeringKind,
)


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _round_trip(value):
    payload = json.loads(json.dumps(to_json_dict(value), ensure_ascii=False))
    return from_json_dict(type(value), payload)


def test_runtime_status_covers_native_wait_and_revision_states():
    assert {status.value for status in RuntimeStatus} == {
        "pending",
        "running",
        "completed",
        "failed",
        "partial",
        "waiting_user",
        "waiting_external",
        "revision_required",
        "cancelled",
    }


def test_runtime_contracts_round_trip_through_existing_serialization_helpers():
    budget = BudgetSnapshot(
        account="tokens",
        limit=10_000,
        reserved=1_000,
        consumed=2_000,
        unit="token",
    )
    condition = CompletionCondition(
        code="frozen_results",
        passed=False,
        blocking=True,
        message="Frozen results are missing.",
        artifact_ids=("artifact_result",),
        resolution="agent",
    )
    values = [
        RuntimeStatus.WAITING_USER,
        GoalEnvelope(
            run_id="run_contract",
            objective="Solve every recognized subproblem.",
            constraints=["Do not fabricate results."],
            acceptance_criteria=["All blocking checks pass."],
        ),
        NewRunEvent(
            event_id="evt_new",
            run_id="run_contract",
            event_type="run.created",
            actor_id="system",
            payload={"status": "pending"},
            idempotency_key="run_contract:created",
        ),
        RunEvent(
            sequence_id=1,
            event_id="evt_1",
            run_id="run_contract",
            event_type="run.created",
            actor_id="system",
            payload={"status": "pending"},
            created_at="2026-07-21T00:00:00+00:00",
        ),
        ArtifactVersion(
            artifact_id="artifact_result",
            run_id="run_contract",
            logical_path=Path("results/q1.json"),
            kind="json",
            version=1,
            digest=DIGEST_A,
            state=ArtifactState.VALID,
            produced_by_event_id="evt_1",
            metadata={"subproblem_id": "q1"},
        ),
        budget,
        SteeringCommand(
            command_id="cmd_1",
            run_id="run_contract",
            kind=SteeringKind.CORRECT,
            payload={"instruction": "Use the corrected unit."},
            created_at="2026-07-21T00:00:01+00:00",
        ),
        ContextManifest(
            run_id="run_contract",
            goal_digest=DIGEST_B,
            artifact_digests={"artifact_result": DIGEST_A},
            unresolved_condition_codes=["frozen_results"],
            failed_approaches=["linear baseline violated a guardrail"],
            budgets=[budget],
            pending_steering_ids=["cmd_1"],
            active_task_ids=["task_q1"],
            created_at="2026-07-21T00:00:02+00:00",
        ),
        condition,
        CompletionVerdict(
            passed=False,
            conditions=[condition],
            failure_signature=DIGEST_A,
        ),
        ContinuationDirective(
            unsatisfied_codes=("frozen_results",),
            messages=("Frozen results are missing.",),
            stale_artifact_ids=("artifact_old",),
            available_capabilities=("run_experiment",),
            remaining_budgets=[budget],
        ),
    ]

    for value in values:
        assert _round_trip(value) == value


@pytest.mark.parametrize(
    "factory, message",
    [
        (lambda: GoalEnvelope(run_id="", objective="objective"), "run_id"),
        (lambda: GoalEnvelope(run_id="run_1", objective="  "), "objective"),
        (
            lambda: ArtifactVersion(
                artifact_id="artifact_1",
                run_id="run_1",
                logical_path=Path("/absolute.json"),
                kind="json",
                version=1,
                digest=DIGEST_A,
                state=ArtifactState.VALID,
                produced_by_event_id="evt_1",
            ),
            "relative",
        ),
        (
            lambda: ArtifactVersion(
                artifact_id="artifact_1",
                run_id="run_1",
                logical_path=Path("result.json"),
                kind="json",
                version=0,
                digest=DIGEST_A,
                state=ArtifactState.VALID,
                produced_by_event_id="evt_1",
            ),
            "version",
        ),
        (
            lambda: ArtifactVersion(
                artifact_id="artifact_1",
                run_id="run_1",
                logical_path=Path("result.json"),
                kind="json",
                version=1,
                digest="not-a-digest",
                state=ArtifactState.VALID,
                produced_by_event_id="evt_1",
            ),
            "digest",
        ),
        (
            lambda: BudgetSnapshot(
                account="tokens", limit=10, reserved=-1, consumed=0, unit="token"
            ),
            "nonnegative",
        ),
        (
            lambda: CompletionCondition(
                code=" ", passed=False, blocking=True, message="missing"
            ),
            "code",
        ),
    ],
)
def test_runtime_contracts_reject_invalid_invariants(factory, message):
    with pytest.raises(ValueError, match=message):
        factory()


def test_completion_locator_tuple_is_normalized_after_json_restore():
    condition = CompletionCondition(
        code="claim_evidence",
        passed=False,
        blocking=True,
        message="Claim evidence is missing.",
        artifact_ids=("claim_1",),
    )
    verdict = CompletionVerdict(
        passed=False,
        conditions=[condition],
        failure_signature=DIGEST_B,
    )

    restored = _round_trip(verdict)

    assert isinstance(restored.conditions, list)
    assert isinstance(restored.conditions[0].artifact_ids, tuple)
