from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import pytest

from agent_app.deepagent.native_contracts import (
    Capability,
    CoordinatorResult,
    SubagentResult,
    TaskArtifactRef,
    TaskEnvelope,
    TaskEnvelopeCodec,
    TaskEnvelopeValidationError,
)
from agent_app.domain.serialization import from_json_dict, to_json_dict


DIGEST = hashlib.sha256(b"artifact").hexdigest()
INPUT_DIGEST = hashlib.sha256(b"input versions").hexdigest()


def _artifact() -> TaskArtifactRef:
    return TaskArtifactRef(
        artifact_id="artifact_problem",
        logical_path=Path("contracts/problem.json"),
        version=2,
        digest=DIGEST,
    )


def _envelope(**overrides) -> TaskEnvelope:
    values = {
        "task_id": "task_q1",
        "parent_run_id": "run_native",
        "subagent_type": "model_strategist",
        "objective": "derive and compare candidate models for subproblem q1",
        "input_artifacts": [_artifact()],
        "input_version_digest": INPUT_DIGEST,
        "expected_output_schema": "SubagentResult",
        "acceptance_checks": ["equations are dimensionally consistent"],
        "allowed_tools": ["plan_model"],
        "read_scopes": ["/workspace/contracts/**"],
        "write_scopes": ["/workspace/candidates/q1/**"],
        "budget_account": "tokens",
        "budget_amount": 1000,
        "deadline_at": "2026-07-21T18:00:00+08:00",
    }
    values.update(overrides)
    return TaskEnvelope(**values)


@pytest.mark.parametrize(
    "value",
    [
        _artifact(),
        _envelope(),
        SubagentResult(
            task_id="task_q1",
            status="completed",
            summary="two candidates evaluated",
            artifact_ids=["artifact_candidate_set"],
            verification_evidence=["dimension check passed"],
            unresolved_issues=[],
            confidence=0.8,
            input_version_digest=INPUT_DIGEST,
        ),
        CoordinatorResult(
            completion_claimed=False,
            summary="more experiments are required",
            referenced_artifact_ids=["artifact_candidate_set"],
            unresolved_issues=["frozen results are missing"],
        ),
    ],
)
def test_native_delegation_contracts_round_trip(value):
    payload = to_json_dict(value)

    restored = from_json_dict(type(value), payload)

    assert restored == value


def test_capability_enum_covers_approved_model_routes():
    assert {item.value for item in Capability} == {
        "vision_reconstruction",
        "online_retrieval",
        "orchestration",
        "mathematical_reasoning",
        "experiment_execution",
        "paper_writing",
        "review",
    }


def test_task_envelope_codec_uses_canonical_json_and_round_trips():
    envelope = _envelope()

    encoded = TaskEnvelopeCodec.dumps(envelope)
    decoded = TaskEnvelopeCodec.loads(
        encoded,
        expected_subagent_type="model_strategist",
    )

    assert decoded == envelope
    assert encoded == json.dumps(
        to_json_dict(envelope),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def test_task_envelope_serializes_explicit_empty_phase4_references():
    payload = json.loads(TaskEnvelopeCodec.dumps(_envelope()))

    assert payload["review_case_id"] == ""
    assert payload["revision_task_id"] == ""
    assert payload["section_assignment_id"] == ""
    assert payload["rubric_digest"] == ""
    assert payload["packet_digest"] == ""
    assert payload["expected_output_type"] == ""


def test_task_envelope_requires_bound_phase4_references_by_role():
    reviewer = _envelope(
        subagent_type="model_reviewer",
        review_case_id="case_model_round_1",
        rubric_digest=DIGEST,
        packet_digest=INPUT_DIGEST,
        expected_output_type="ReviewerVerdict",
    )
    revision = _envelope(
        subagent_type="revision_integrator",
        revision_task_id="revision_model_q1",
    )
    writer = _envelope(
        subagent_type="section_writer",
        section_assignment_id="assignment_section_q1",
    )

    assert TaskEnvelopeCodec.loads(TaskEnvelopeCodec.dumps(reviewer)) == reviewer
    assert TaskEnvelopeCodec.loads(TaskEnvelopeCodec.dumps(revision)) == revision
    assert TaskEnvelopeCodec.loads(TaskEnvelopeCodec.dumps(writer)) == writer
    with pytest.raises(ValueError, match="review fields"):
        _envelope(subagent_type="model_reviewer")
    with pytest.raises(ValueError, match="revision_task_id"):
        _envelope(subagent_type="revision_integrator")
    with pytest.raises(ValueError, match="section_assignment_id"):
        _envelope(subagent_type="section_writer")


@pytest.mark.parametrize(
    "mutate,error",
    [
        (lambda payload: payload.update({"unknown": True}), "unknown"),
        (lambda payload: payload.pop("task_id"), "missing"),
        (
            lambda payload: payload["input_artifacts"][0].update({"unknown": True}),
            "unknown",
        ),
        (lambda payload: payload.update({"input_artifacts": "not-a-list"}), "list"),
    ],
)
def test_task_envelope_codec_rejects_malformed_or_unknown_fields(mutate, error):
    payload = to_json_dict(_envelope())
    mutate(payload)

    with pytest.raises(TaskEnvelopeValidationError, match=error):
        TaskEnvelopeCodec.loads(json.dumps(payload))


def test_task_envelope_codec_rejects_non_object_and_subagent_mismatch():
    with pytest.raises(TaskEnvelopeValidationError, match="object"):
        TaskEnvelopeCodec.loads("[]")

    with pytest.raises(TaskEnvelopeValidationError, match="subagent_type"):
        TaskEnvelopeCodec.loads(
            TaskEnvelopeCodec.dumps(_envelope()),
            expected_subagent_type="research_scout",
        )


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"task_id": ""}, "task_id"),
        ({"input_version_digest": "A" * 64}, "SHA-256"),
        ({"budget_amount": -1}, "budget_amount"),
        ({"allowed_tools": ["plan_model", "plan_model"]}, "unique"),
        ({"read_scopes": ["workspace/**"]}, "absolute"),
        ({"deadline_at": "not-a-time"}, "deadline_at"),
    ],
)
def test_task_envelope_validates_security_and_budget_fields(overrides, error):
    with pytest.raises(ValueError, match=error):
        _envelope(**overrides)


def test_task_artifact_ref_rejects_unsafe_path_and_invalid_version():
    with pytest.raises(ValueError, match="relative"):
        TaskArtifactRef("artifact", Path("../secret"), 1, DIGEST)
    with pytest.raises(ValueError, match="positive"):
        TaskArtifactRef("artifact", Path("result.json"), 0, DIGEST)


@pytest.mark.parametrize("status", ["unknown", "running", "cancelled"])
def test_subagent_result_rejects_nonterminal_status(status):
    with pytest.raises(ValueError, match="status"):
        SubagentResult(
            task_id="task",
            status=status,
            summary="summary",
            artifact_ids=[],
            verification_evidence=[],
            unresolved_issues=[],
            confidence=0.5,
            input_version_digest=INPUT_DIGEST,
        )


def test_contract_field_sets_remain_explicit_for_strict_codec():
    assert {item.name for item in fields(TaskEnvelope)} == {
        "task_id",
        "parent_run_id",
        "subagent_type",
        "objective",
        "input_artifacts",
        "input_version_digest",
        "expected_output_schema",
        "acceptance_checks",
        "allowed_tools",
        "read_scopes",
        "write_scopes",
        "budget_account",
        "budget_amount",
        "deadline_at",
        "goal_id",
        "review_case_id",
        "revision_task_id",
        "section_assignment_id",
        "rubric_digest",
        "packet_digest",
        "expected_output_type",
    }
