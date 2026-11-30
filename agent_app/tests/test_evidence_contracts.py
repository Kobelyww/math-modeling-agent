from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidenceContractError,
    EvidenceLocator,
    EvidencePacket,
    EvidenceSource,
    FrozenResultCell,
    LocatorKind,
    SourceSnapshot,
)


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _artifact_locator(**changes) -> EvidenceLocator:
    values = {
        "locator_id": "loc_result_profit",
        "source_type": EvidenceSource.ARTIFACT,
        "locator_kind": LocatorKind.CSV_CELL,
        "selector": {
            "row_key_column": "case",
            "row_key": "base",
            "column": "objective_value",
        },
        "artifact_id": "artifact_result_v1",
        "logical_path": Path("results/qx.csv"),
        "artifact_version": 1,
        "artifact_digest": DIGEST_A,
        "source_snapshot_id": "",
        "source_digest": "",
        "canonical_uri": "",
        "unit": "yuan",
        "display_precision": 2,
        "evidence_role": "material_result",
    }
    values.update(changes)
    return EvidenceLocator(**values)


def _source_locator(**changes) -> EvidenceLocator:
    values = {
        "locator_id": "loc_source_claim",
        "source_type": EvidenceSource.SOURCE_SNAPSHOT,
        "locator_kind": LocatorKind.SOURCE_SPAN,
        "selector": {"start": 4, "end": 42},
        "artifact_id": "",
        "logical_path": None,
        "artifact_version": None,
        "artifact_digest": "",
        "source_snapshot_id": "snapshot_method_v1",
        "source_digest": DIGEST_B,
        "canonical_uri": "https://doi.org/10.1000/example",
        "unit": "",
        "display_precision": None,
        "evidence_role": "method_support",
    }
    values.update(changes)
    return EvidenceLocator(**values)


def _cell(**changes) -> FrozenResultCell:
    values = {
        "cell_id": "cell_result_profit",
        "result_set_id": "result_set_goal_x",
        "artifact_id": "artifact_result_v1",
        "artifact_version": 1,
        "artifact_digest": DIGEST_A,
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


def test_artifact_locator_round_trips_and_rejects_unknown_fields():
    locator = _artifact_locator()

    assert EvidenceLocator.from_json_dict(locator.to_json_dict()) == locator
    with pytest.raises(EvidenceContractError, match="unknown fields"):
        EvidenceLocator.from_json_dict(locator.to_json_dict() | {"extra": True})


def test_source_locator_round_trips_with_no_artifact_identity():
    locator = _source_locator()

    assert EvidenceLocator.from_json_dict(locator.to_json_dict()) == locator
    assert locator.logical_path is None
    assert locator.artifact_version is None


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"artifact_id": ""}, "artifact identity"),
        ({"source_snapshot_id": "unexpected"}, "source identity"),
        ({"logical_path": Path("../outside.csv")}, "within the run"),
        ({"logical_path": Path(".runtime/private.csv")}, "public run artifact"),
        ({"artifact_version": 0}, "positive integer"),
        ({"artifact_digest": "A" * 64}, "lowercase SHA-256"),
        ({"display_precision": -1}, "nonnegative integer"),
    ],
)
def test_artifact_locator_rejects_invalid_identity_and_paths(changes, message):
    with pytest.raises(EvidenceContractError, match=message):
        _artifact_locator(**changes)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"source_snapshot_id": ""}, "source identity"),
        ({"artifact_id": "unexpected"}, "artifact identity"),
        ({"canonical_uri": "http://example.test/source"}, "HTTPS or DOI"),
        ({"source_digest": "bad"}, "lowercase SHA-256"),
    ],
)
def test_source_locator_rejects_invalid_union_identity(changes, message):
    with pytest.raises(EvidenceContractError, match=message):
        _source_locator(**changes)


@pytest.mark.parametrize(
    "kind, selector",
    [
        (LocatorKind.CSV_CELL, {"row_key_column": "case", "row_key": "base"}),
        (LocatorKind.JSON_POINTER, {"pointer": "/score", "extra": "bad"}),
        (LocatorKind.MARKDOWN_BLOCK, {"heading": "Results", "paragraph_index": -1}),
        (LocatorKind.FORMULA_ID, {"id": ""}),
        (LocatorKind.CODE_SPAN, {"start_line": 10, "end_line": 9}),
        (LocatorKind.SOURCE_SPAN, {"start": 8, "end": 8}),
    ],
)
def test_locator_selector_schema_is_exact_for_each_kind(kind, selector):
    factory = _source_locator if kind is LocatorKind.SOURCE_SPAN else _artifact_locator

    with pytest.raises(EvidenceContractError, match="selector"):
        factory(locator_kind=kind, selector=selector)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "not-a-number"])
def test_frozen_numeric_cell_rejects_nonfinite_or_nonnumeric_values(value):
    with pytest.raises(EvidenceContractError, match="finite decimal"):
        _cell(canonical_value=value)


def test_frozen_cell_round_trips_with_canonical_decimal_string():
    cell = _cell()

    assert FrozenResultCell.from_json_dict(cell.to_json_dict()) == cell
    assert cell.canonical_value == "123.456"


def test_source_snapshot_contains_metadata_and_digest_not_source_body():
    snapshot = SourceSnapshot(
        snapshot_id="snapshot_method_v1",
        run_id="run_phase4",
        source_id="doi_10_1000_example",
        canonical_uri="https://doi.org/10.1000/example",
        title="Verified method title",
        authors=["A. Author", "B. Author"],
        year=2025,
        content_digest=DIGEST_B,
        retrieved_at="2026-07-21T00:00:00+00:00",
    )

    payload = snapshot.to_json_dict()
    assert SourceSnapshot.from_json_dict(payload) == snapshot
    assert "content" not in payload


def test_evidence_packet_digest_is_stable_and_collections_are_unique():
    packet = EvidencePacket(
        packet_id="packet_model_round_1",
        run_id="run_phase4",
        round_id="round_1",
        case_id="case_model_round_1",
        reviewer_role="model_reviewer",
        rubric_digest=DIGEST_A,
        criterion_ids=["model.formulation", "model.derivation"],
        locators=[_artifact_locator()],
        frozen_cells=[_cell()],
        claim_ids=["claim_goal_x"],
        excerpts={"loc_result_profit": "objective_value=123.456"},
        token_budget=4096,
        created_by_event_id="event_packet_created",
        created_at="2026-07-21T00:00:00+00:00",
    )

    replay = EvidencePacket.from_json_dict(packet.to_json_dict())
    assert replay == packet
    assert replay.digest == packet.digest
    with pytest.raises(EvidenceContractError, match="criterion_ids.*unique"):
        replace(packet, criterion_ids=["model.formulation", "model.formulation"])
    with pytest.raises(EvidenceContractError, match="locator IDs.*unique"):
        replace(packet, locators=[_artifact_locator(), _artifact_locator()])


def test_deterministic_check_requires_bounded_message_and_known_status():
    result = DeterministicCheckResult(
        check_id="check_numeric_current",
        criterion_id="numeric.current",
        status="pass",
        blocking=True,
        expected_value="123.46",
        observed_value="123.456",
        comparison_rule="display_rounding:2",
        locator_ids=["loc_result_profit"],
        message="The displayed value matches the frozen cell.",
    )

    assert DeterministicCheckResult.from_json_dict(result.to_json_dict()) == result
    with pytest.raises(EvidenceContractError, match="status"):
        replace(result, status="approved-by-reviewer")
