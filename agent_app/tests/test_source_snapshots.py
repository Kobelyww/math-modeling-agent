from __future__ import annotations

import json
from hashlib import sha256

import pytest

from agent_app.runtime.contracts import RuntimeStatus
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.review_contracts import CriterionStatus, Materiality
from agent_app.runtime.review_ledger import ReviewLedger
from agent_app.runtime.source_snapshots import (
    SourceSnapshotError,
    SourceSnapshotStore,
)


RUN_ID = "run_sources"


def _store(tmp_path, *, max_content_bytes: int = 2_000_000):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    ledger = ReviewLedger(database, events)
    return (
        SourceSnapshotStore(
            run_dir,
            ledger,
            max_content_bytes=max_content_bytes,
        ),
        ledger,
        events,
        run_dir,
    )


def _capture(store: SourceSnapshotStore, **changes):
    values = {
        "run_id": RUN_ID,
        "source_id": "doi_10_1000_example",
        "canonical_uri": "https://doi.org/10.1000/example",
        "title": "Verified title",
        "authors": ["A. Author"],
        "year": 2025,
        "content": "The method reduces the measured error under condition C.",
        "retrieved_at": "2026-07-21T00:00:00+00:00",
    }
    values.update(changes)
    return store.capture(**values)


def test_capture_hashes_actual_content_replays_exactly_and_hides_content_from_events(tmp_path):
    store, ledger, events, run_dir = _store(tmp_path)
    source_content = "The method reduces the measured error under condition C."

    snapshot = _capture(store, content=source_content)
    replay = _capture(store, content=source_content)

    assert replay == snapshot
    assert snapshot.content_digest == sha256(source_content.encode("utf-8")).hexdigest()
    content_path = run_dir / ".runtime" / "sources" / f"{snapshot.content_digest}.txt"
    assert content_path.read_text(encoding="utf-8") == source_content
    assert ledger.recovery_counts(RUN_ID).source_snapshots == 1
    source_events = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type == "review.source_snapshot_saved"
    ]
    assert len(source_events) == 1
    assert source_content not in json.dumps(source_events[0].payload, ensure_ascii=False)


def test_capture_rejects_conflicting_source_identity_and_oversized_content(tmp_path):
    store, _, _, _ = _store(tmp_path, max_content_bytes=64)
    _capture(store, content="short source content")

    with pytest.raises(SourceSnapshotError) as conflict:
        _capture(store, content="different source content")
    assert conflict.value.code == "source_identity_conflict"

    with pytest.raises(SourceSnapshotError) as oversized:
        _capture(
            store,
            source_id="source_large",
            content="x" * 65,
        )
    assert oversized.value.code == "source_content_too_large"


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("doi:10.1000/Example", "https://doi.org/10.1000/example"),
        (
            "https://EXAMPLE.org/research/paper#generated-summary",
            "https://example.org/research/paper",
        ),
    ],
)
def test_capture_normalizes_https_and_doi_identity(tmp_path, uri, expected):
    store, _, _, _ = _store(tmp_path)

    snapshot = _capture(
        store,
        source_id=f"source_{sha256(uri.encode()).hexdigest()[:12]}",
        canonical_uri=uri,
    )

    assert snapshot.canonical_uri == expected


def test_capture_rejects_insecure_uri_and_symlinked_private_storage(tmp_path):
    store, _, _, run_dir = _store(tmp_path)
    with pytest.raises(SourceSnapshotError) as insecure:
        _capture(store, canonical_uri="http://example.org/paper")
    assert insecure.value.code == "source_uri_insecure"

    outside = tmp_path / "outside"
    outside.mkdir()
    sources_dir = run_dir / ".runtime" / "sources"
    sources_dir.parent.mkdir(parents=True, exist_ok=True)
    sources_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(SourceSnapshotError) as symlinked:
        _capture(store)
    assert symlinked.value.code == "source_storage_symlink"
    assert list(outside.iterdir()) == []


def test_get_and_excerpt_verify_digest_bounds_and_restart(tmp_path):
    store, ledger, events, run_dir = _store(tmp_path)
    content = "Prefix. The measured error decreases under condition C. Suffix."
    snapshot = _capture(store, content=content)
    start = content.index("The measured")
    end = content.index(" Suffix")

    assert store.get(snapshot.snapshot_id) == snapshot
    assert store.read_excerpt(
        snapshot.snapshot_id,
        start,
        end,
        snapshot.content_digest,
    ) == "The measured error decreases under condition C."

    reopened = SourceSnapshotStore(run_dir, ReviewLedger(ledger.database, events))
    assert reopened.get(snapshot.snapshot_id) == snapshot
    assert reopened.read_excerpt(
        snapshot.snapshot_id,
        start,
        end,
        snapshot.content_digest,
    ) == "The measured error decreases under condition C."

    with pytest.raises(SourceSnapshotError) as digest_mismatch:
        reopened.read_excerpt(snapshot.snapshot_id, start, end, "b" * 64)
    assert digest_mismatch.value.code == "source_digest_mismatch"
    with pytest.raises(SourceSnapshotError) as bad_span:
        reopened.read_excerpt(snapshot.snapshot_id, end, start, snapshot.content_digest)
    assert bad_span.value.code == "source_span_invalid"


def test_bibliography_and_proposition_support_are_separate_results(tmp_path):
    store, _, _, _ = _store(tmp_path)
    content = "The method reduces the measured error under condition C."
    snapshot = _capture(store, content=content)
    correct_metadata = {
        "title": "Verified title",
        "authors": ["A. Author"],
        "year": 2025,
        "canonical_uri": "https://doi.org/10.1000/example",
    }

    bibliography = store.verify_bibliography(snapshot, correct_metadata)
    proposition = store.verify_proposition(
        snapshot.snapshot_id,
        "reduces the measured error under condition C",
        0,
        len(content),
        snapshot.content_digest,
    )
    unsupported = store.verify_proposition(
        snapshot.snapshot_id,
        "eliminates all error under every condition",
        0,
        len(content),
        snapshot.content_digest,
    )
    wrong_bibliography = store.verify_bibliography(
        snapshot,
        correct_metadata | {"year": 2024},
    )

    assert bibliography.status == CriterionStatus.PASS.value
    assert proposition.status == CriterionStatus.PASS.value
    assert unsupported.status == CriterionStatus.UNVERIFIABLE.value
    assert wrong_bibliography.status == CriterionStatus.FAIL.value
    assert proposition.status != wrong_bibliography.status


def test_unavailable_source_materiality_is_blocking_only_for_material_claims(tmp_path):
    store, ledger, events, _ = _store(tmp_path)

    assert store.materiality_disposition(
        Materiality.MATERIAL,
        source_available=False,
    ) is CriterionStatus.UNVERIFIABLE
    assert store.materiality_disposition(
        Materiality.BACKGROUND,
        source_available=False,
    ) is CriterionStatus.LIMITED
    assert store.materiality_disposition(
        Materiality.MATERIAL,
        source_available=True,
    ) is CriterionStatus.PASS

    status = store.record_unavailable(
        run_id=RUN_ID,
        source_id="source_timeout",
        canonical_uri="https://example.org/unavailable",
        reason_code="provider_timeout",
    )
    assert status is RuntimeStatus.WAITING_EXTERNAL
    assert ledger.recovery_counts(RUN_ID).source_snapshots == 0
    waiting_events = [
        event
        for event in events.list_after(RUN_ID)
        if event.event_type == "review.source_waiting_external"
    ]
    assert len(waiting_events) == 1
    assert waiting_events[0].payload["reason_code"] == "provider_timeout"
    assert "verified" not in waiting_events[0].payload
