from __future__ import annotations

from dataclasses import replace

import pytest

from agent_app.runtime.revision_contracts import (
    RevisionContractError,
    RevisionRound,
    RevisionRoute,
    RevisionTask,
    RevisionTaskState,
)


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _task(**changes) -> RevisionTask:
    values = {
        "task_id": "revision_model_qx_r1",
        "run_id": "run_phase4",
        "round_id": "round_1",
        "goal_id": "goal_qx",
        "finding_ids": ["finding_model_fit"],
        "route": RevisionRoute.MODEL,
        "specialist_role": "model_strategist",
        "target_artifact_ids": ["artifact_model_v1"],
        "target_versions": {"artifact_model_v1": 1},
        "read_scopes": ["/workspace/contracts/", "/workspace/results/"],
        "write_scopes": ["/workspace/contracts/model_qx.json"],
        "prerequisite_task_ids": [],
        "acceptance_conditions": ["model.formulation_fit passes"],
        "invalidation_kinds": [
            "experiment",
            "result",
            "claim",
            "section",
            "review",
            "package",
        ],
        "blocking": True,
        "budget_account": "revision:model",
        "budget_amount": 1,
        "state": RevisionTaskState.PENDING,
        "idempotency_key": "revision:run_phase4:round_1:model_qx",
        "prerequisite_artifact_ids": [],
        "target_digests": {"artifact_model_v1": DIGEST_A},
    }
    values.update(changes)
    return RevisionTask(**values)


def _round(*, tasks: list[RevisionTask] | None = None, **changes) -> RevisionRound:
    values = {
        "revision_round_id": "revision_round_1",
        "run_id": "run_phase4",
        "round_id": "round_1",
        "round_number": 1,
        "starting_versions": {"artifact_model_v1": 1},
        "rubric_digest": DIGEST_B,
        "review_case_ids": ["case_model_round_1"],
        "tasks": tasks if tasks is not None else [_task()],
        "blocking_before": {"model.formulation": "fail"},
        "blocking_after": {},
        "score_trajectory": [0.35],
        "disposition": "in_progress",
        "blocking_signature": "",
    }
    values.update(changes)
    return RevisionRound(**values)


def test_revision_task_requires_exact_scope_and_acceptance():
    task = _task()

    assert RevisionTask.from_json_dict(task.to_json_dict()) == task
    assert task.digest == RevisionTask.from_json_dict(task.to_json_dict()).digest
    with pytest.raises(RevisionContractError, match="unknown fields"):
        RevisionTask.from_json_dict(task.to_json_dict() | {"extra": True})


def test_revision_task_rejects_unknown_route_duplicate_scope_and_missing_acceptance():
    with pytest.raises(RevisionContractError, match="revision route"):
        _task(route="rewrite_everything")
    with pytest.raises(RevisionContractError, match="read_scopes.*unique"):
        _task(read_scopes=["/workspace/results/", "/workspace/results/"])
    with pytest.raises(RevisionContractError, match="acceptance_conditions.*empty"):
        _task(acceptance_conditions=[])


@pytest.mark.parametrize(
    "scope",
    ["results/", "/etc/passwd", "/workspace/../secrets", "/workspace//results"],
)
def test_revision_task_rejects_noncanonical_workspace_scopes(scope: str):
    with pytest.raises(RevisionContractError, match="workspace scope"):
        _task(write_scopes=[scope])


def test_revision_task_requires_exact_target_versions_and_digests():
    with pytest.raises(RevisionContractError, match="target_versions.*exactly cover"):
        _task(target_versions={})
    with pytest.raises(RevisionContractError, match="target_digests.*exactly cover"):
        _task(target_digests={})
    with pytest.raises(RevisionContractError, match="lowercase SHA-256"):
        _task(target_digests={"artifact_model_v1": "A" * 64})


def test_revision_round_rejects_rounds_above_frozen_policy():
    with pytest.raises(RevisionContractError, match="round_number.*between 1 and 3"):
        _round(round_number=4)


def test_revision_round_rejects_cross_round_and_missing_prerequisites():
    other_round = _task(
        task_id="revision_model_qx_r2",
        round_id="round_2",
        idempotency_key="revision:run_phase4:round_2:model_qx",
    )
    with pytest.raises(RevisionContractError, match="same revision round"):
        _round(tasks=[other_round])

    missing = _task(prerequisite_task_ids=["revision_missing_r1"])
    with pytest.raises(RevisionContractError, match="prerequisite.*same revision round"):
        _round(tasks=[missing])


def test_revision_round_detects_dependency_cycle_with_path():
    first = _task(
        task_id="revision_model_a_r1",
        prerequisite_task_ids=["revision_model_b_r1"],
        idempotency_key="revision:run_phase4:round_1:model_a",
    )
    second = _task(
        task_id="revision_model_b_r1",
        prerequisite_task_ids=["revision_model_a_r1"],
        idempotency_key="revision:run_phase4:round_1:model_b",
    )

    with pytest.raises(
        RevisionContractError,
        match=(
            r"dependency cycle: revision_model_a_r1 -> revision_model_b_r1 "
            r"-> revision_model_a_r1"
        ),
    ):
        _round(tasks=[first, second])


def test_revision_round_returns_deterministic_topological_order():
    upstream = _task(
        task_id="revision_model_a_r1",
        idempotency_key="revision:run_phase4:round_1:model_a",
    )
    downstream = _task(
        task_id="revision_paper_a_r1",
        route=RevisionRoute.SECTION,
        prerequisite_task_ids=[upstream.task_id],
        idempotency_key="revision:run_phase4:round_1:paper_a",
    )
    round_record = _round(tasks=[downstream, upstream])

    assert round_record.validate_dag() == (
        "revision_model_a_r1",
        "revision_paper_a_r1",
    )
    assert RevisionRound.from_json_dict(round_record.to_json_dict()) == round_record


def test_blocking_signature_ignores_scores_but_changes_with_target_digest():
    round_record = _round()
    rescored = replace(round_record, score_trajectory=[0.35, 0.9])
    changed_target = _round(
        tasks=[_task(target_digests={"artifact_model_v1": DIGEST_C})]
    )

    assert rescored.blocking_signature == round_record.blocking_signature
    assert changed_target.blocking_signature != round_record.blocking_signature


def test_terminal_revision_disposition_matches_remaining_blockers():
    with pytest.raises(RevisionContractError, match="completed.*blocking_after"):
        _round(disposition="completed", blocking_after={"model.formulation": "fail"})
    with pytest.raises(RevisionContractError, match="partial.*blocking_after"):
        _round(disposition="partial", blocking_after={})
