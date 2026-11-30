from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest

from agent_app.runtime.completion import (
    CompletionCheck,
    CompletionSupervisor,
    ContinuationTracker,
)
from agent_app.runtime.contracts import (
    BudgetSnapshot,
    CompletionCondition,
    ContinuationDirective,
    RuntimeStatus,
)
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger


RUN_ID = "run_completion"


@dataclass(frozen=True)
class FixedCheck:
    condition: CompletionCondition

    def evaluate(self, run_id: str) -> CompletionCondition:
        assert run_id == RUN_ID
        return self.condition


def _services(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    return events, CompletionSupervisor(events), ContinuationTracker(events)


def _condition(
    code: str,
    passed: bool,
    *,
    blocking: bool = True,
    message: str | None = None,
    artifact_ids: tuple[str, ...] = (),
    resolution: str = "agent",
) -> CompletionCondition:
    return CompletionCondition(
        code=code,
        passed=passed,
        blocking=blocking,
        message=message or code.replace("_", " "),
        artifact_ids=artifact_ids,
        resolution=resolution,
    )


@pytest.mark.parametrize(
    "condition",
    [
        _condition("goal_recorded", False, message="goal is missing"),
        _condition(
            "stale_artifacts",
            False,
            message="section depends on stale results",
            artifact_ids=("artifact_section",),
        ),
        _condition("deterministic_validators", False, message="validator failed"),
        _condition(
            "blocking_reviews_resolved",
            False,
            message="review remains unresolved",
            resolution="user",
        ),
        _condition(
            "package_versions_current",
            False,
            message="package references an old section",
            artifact_ids=("artifact_package",),
        ),
        _condition(
            "frozen_results_present",
            False,
            message="frozen results are absent",
        ),
    ],
)
def test_completion_supervisor_rejects_each_blocking_failure(tmp_path, condition):
    events, supervisor, _ = _services(tmp_path)

    verdict = supervisor.evaluate(
        RUN_ID,
        [FixedCheck(_condition("quality_score", True, blocking=False)), FixedCheck(condition)],
    )

    assert verdict.passed is False
    assert len(verdict.failure_signature) == 64
    assert verdict.conditions[-1] == condition
    event = events.list_after(RUN_ID)[0]
    assert event.event_type == "completion.evaluated"
    assert event.payload["passed"] is False


def test_completion_supervisor_requires_all_blocking_conditions_but_not_praise(tmp_path):
    _, supervisor, _ = _services(tmp_path)

    failed = supervisor.evaluate(
        RUN_ID,
        [
            FixedCheck(_condition("review_score", True, blocking=False)),
            FixedCheck(_condition("results_frozen", False)),
        ],
    )
    passed = supervisor.evaluate(
        RUN_ID,
        [
            FixedCheck(_condition("goal_recorded", True)),
            FixedCheck(_condition("results_frozen", True)),
            FixedCheck(_condition("style_praise", False, blocking=False)),
        ],
    )

    assert failed.passed is False
    assert passed.passed is True
    assert passed.failure_signature == ""


def test_completion_supervisor_rejects_empty_check_set(tmp_path):
    _, supervisor, _ = _services(tmp_path)

    verdict = supervisor.evaluate(RUN_ID, [])

    assert verdict.passed is False
    assert verdict.conditions[0].code == "completion_checks_present"


def test_completion_failure_signature_is_order_independent(tmp_path):
    _, supervisor, _ = _services(tmp_path)
    first = FixedCheck(_condition("goal_recorded", False))
    second = FixedCheck(_condition("results_frozen", False))

    verdict_a = supervisor.evaluate(RUN_ID, [first, second])
    verdict_b = supervisor.evaluate(RUN_ID, [second, first])

    assert verdict_a.failure_signature == verdict_b.failure_signature


def test_continuation_directive_contains_gaps_not_a_prescribed_action(tmp_path):
    _, supervisor, _ = _services(tmp_path)
    verdict = supervisor.evaluate(
        RUN_ID,
        [
            FixedCheck(
                _condition(
                    "stale_artifacts",
                    False,
                    artifact_ids=("artifact_claim", "artifact_section"),
                )
            ),
            FixedCheck(_condition("package_current", False)),
        ],
    )
    remaining = [BudgetSnapshot("trials", 5, 1, 2, "trial")]

    directive = ContinuationDirective.from_verdict(
        verdict,
        remaining,
        available_capabilities=("experiment", "paper_revision"),
    )

    assert directive.unsatisfied_codes == ("stale_artifacts", "package_current")
    assert directive.stale_artifact_ids == ("artifact_claim", "artifact_section")
    assert directive.available_capabilities == ("experiment", "paper_revision")
    assert directive.remaining_budgets == remaining
    assert not hasattr(directive, "tool_name")
    assert not hasattr(directive, "stage_name")


@pytest.mark.parametrize(
    "resolution,expected_status",
    [
        ("agent", RuntimeStatus.REVISION_REQUIRED),
        ("user", RuntimeStatus.WAITING_USER),
        ("external", RuntimeStatus.PARTIAL),
        ("budget", RuntimeStatus.PARTIAL),
    ],
)
def test_continuation_tracker_waits_for_three_identical_no_progress_failures(
    tmp_path,
    resolution,
    expected_status,
):
    _, supervisor, tracker = _services(tmp_path)
    verdict = supervisor.evaluate(
        RUN_ID,
        [FixedCheck(_condition("blocked", False, resolution=resolution))],
    )
    progress_digest = hashlib.sha256(b"same progress").hexdigest()

    assert tracker.record(RUN_ID, verdict, progress_digest) is None
    assert tracker.record(RUN_ID, verdict, progress_digest) is None
    assert tracker.record(RUN_ID, verdict, progress_digest) == expected_status


def test_continuation_tracker_resets_when_progress_changes(tmp_path):
    _, supervisor, tracker = _services(tmp_path)
    verdict = supervisor.evaluate(
        RUN_ID,
        [FixedCheck(_condition("results_missing", False))],
    )
    old_progress = hashlib.sha256(b"old").hexdigest()
    new_progress = hashlib.sha256(b"new").hexdigest()

    tracker.record(RUN_ID, verdict, old_progress)
    tracker.record(RUN_ID, verdict, old_progress)
    assert tracker.record(RUN_ID, verdict, new_progress) is None
    assert tracker.record(RUN_ID, verdict, new_progress) is None
    assert tracker.record(RUN_ID, verdict, new_progress) == RuntimeStatus.REVISION_REQUIRED


def test_modeling_report_alone_cannot_complete_run_or_select_repair_tool(tmp_path):
    _, supervisor, _ = _services(tmp_path)
    checks: list[CompletionCheck] = [
        FixedCheck(_condition("modeling_report_present", True)),
        FixedCheck(_condition("frozen_results_present", False)),
        FixedCheck(_condition("paper_sections_complete", False)),
        FixedCheck(_condition("submission_package_current", False)),
    ]

    verdict = supervisor.evaluate(RUN_ID, checks)

    assert verdict.passed is False
    assert [condition.code for condition in verdict.conditions if not condition.passed] == [
        "frozen_results_present",
        "paper_sections_complete",
        "submission_package_current",
    ]
    assert not hasattr(verdict, "next_tool")
