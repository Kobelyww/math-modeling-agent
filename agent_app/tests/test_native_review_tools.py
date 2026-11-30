from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from agent_app.deepagent.native_review_tools import build_native_phase4_tools
from agent_app.runtime import GoalEnvelope, bootstrap_runtime
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.goal_graph import GoalGraph, GoalNode
from agent_app.runtime.paper_contracts import (
    SectionAssignment,
    SectionKind,
    SectionSubmission,
)
from agent_app.runtime.paper_composition import PaperCompositionError


def _legacy_tool(name: str):
    return StructuredTool.from_function(
        name=name,
        description=f"Legacy test tool {name}",
        func=lambda run_id: run_id,
    )


class FakeReviewControl:
    def __init__(self) -> None:
        self.reads = []

    def read_packet(self, case_id, task_id, reviewer_role, packet_digest):
        self.reads.append((case_id, task_id, reviewer_role, packet_digest))
        return SimpleNamespace(
            rubric_digest="b" * 64,
            criterion_ids=["model.formulation"],
            to_json_dict=lambda: {
                "case_id": case_id,
                "task_id": task_id,
                "reviewer_role": reviewer_role,
                "packet_digest": packet_digest,
            }
        )


class FakePaperComposition:
    def __init__(self) -> None:
        self.submissions = []
        self.accepted_section_ids = []

    def submit_section(self, submission):
        self.submissions.append(submission)
        return SimpleNamespace(
            section_id=submission.section_id,
            to_json_dict=lambda: {
                "section_id": submission.section_id,
                "assignment_id": submission.assignment_id,
                "state": "draft",
            }
        )

    def accept_section(self, section_id):
        self.accepted_section_ids.append(section_id)
        return SimpleNamespace(
            to_json_dict=lambda: {
                "section_id": section_id,
                "state": "accepted",
            }
        )


def _services(tmp_path):
    run_id = "run_native_phase4_tools"
    return bootstrap_runtime(
        run_id,
        tmp_path / run_id,
        GoalEnvelope(run_id=run_id, objective="produce an evidence-first paper"),
    )


def _bundle(tmp_path):
    services = _services(tmp_path)
    review_control = FakeReviewControl()
    paper_composition = FakePaperComposition()
    legacy_tools = [
        _legacy_tool(name)
        for name in (
            "ingest_inputs",
            "plan_model",
            "draft_competition_paper",
            "review_submission",
            "package_submission",
        )
    ]
    bundle = build_native_phase4_tools(
        services,
        legacy_tools=legacy_tools,
        review_control=review_control,
        paper_composition=paper_composition,
    )
    return services, review_control, paper_composition, bundle


def test_phase4_tool_bundle_filters_monoliths_and_binds_role_tools(tmp_path):
    _, _, _, bundle = _bundle(tmp_path)

    coordinator_names = {tool.name for tool in bundle.coordinator_tools}
    assert coordinator_names >= {
        "ingest_inputs",
        "prepare_paper_sections",
        "prepare_review_round",
        "aggregate_review_round",
        "compile_revision_tasks",
        "verify_revision_task",
        "assemble_paper",
        "run_final_verification",
        "package_submission",
    }
    assert not {
        "plan_model",
        "draft_competition_paper",
        "review_submission",
        "read_review_packet",
        "submit_review_verdict",
    } & coordinator_names
    guarded_package = next(
        tool for tool in bundle.coordinator_tools if tool.name == "package_submission"
    )
    assert "deterministic final verification" in guarded_package.description
    assert "Legacy test tool" not in guarded_package.description
    for role in (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    ):
        assert {tool.name for tool in bundle.role_tools[role]} == {
            "read_review_packet",
            "submit_review_verdict",
        }
    assert {tool.name for tool in bundle.role_tools["section_writer"]} == {
        "draft_paper_section"
    }


def test_assemble_paper_returns_repairable_not_ready_result(tmp_path):
    services, review_control, _, _ = _bundle(tmp_path)

    class NotReadyPaper(FakePaperComposition):
        def assemble(self, run_id):
            raise PaperCompositionError(
                "paper assembly requires accepted subproblem sections for: q1, q2"
            )

    bundle = build_native_phase4_tools(
        services,
        review_control=review_control,
        paper_composition=NotReadyPaper(),
    )
    assemble = next(
        tool for tool in bundle.coordinator_tools if tool.name == "assemble_paper"
    )

    result = assemble.invoke({"run_id": services.run_id})

    assert result == {
        "ok": False,
        "code": "paper_not_ready",
        "message": (
            "paper assembly requires accepted subproblem sections for: q1, q2"
        ),
        "repairable": True,
        "required_action": (
            "Call prepare_paper_sections, complete every returned assignment, "
            "then call assemble_paper again."
        ),
    }


def test_aggregate_review_round_returns_repairable_not_ready_result(tmp_path):
    services, _, paper_composition, _ = _bundle(tmp_path)

    class IncompleteReview(FakeReviewControl):
        def aggregate_round(self, round_id):
            from agent_app.runtime.review_control import ReviewAccessError

            raise ReviewAccessError(
                "review round has unresolved cases: case_1_fact_checker"
            )

    bundle = build_native_phase4_tools(
        services,
        review_control=IncompleteReview(),
        paper_composition=paper_composition,
    )
    aggregate = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "aggregate_review_round"
    )

    result = aggregate.invoke(
        {"run_id": services.run_id, "round_id": "review_round_1"}
    )

    assert result["ok"] is False
    assert result["code"] == "review_round_not_ready"
    assert result["repairable"] is True
    assert "case_1_fact_checker" in result["message"]


def test_compile_revision_tasks_returns_not_ready_when_no_review_round_exists(tmp_path):
    services, _, _, bundle = _bundle(tmp_path)
    compile_tasks = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "compile_revision_tasks"
    )

    result = compile_tasks.invoke(
        {"run_id": services.run_id, "round_id": "latest"}
    )

    assert result == {
        "ok": False,
        "code": "review_round_not_ready",
        "message": "no review round exists for the active run",
        "repairable": True,
        "required_action": (
            "Complete all research goals, assemble the paper, and prepare a review "
            "round before compiling revision tasks."
        ),
    }


def test_prepare_review_round_returns_terminal_round_limit_result(tmp_path):
    services, _, paper_composition, _ = _bundle(tmp_path)

    class ExhaustedReview(FakeReviewControl):
        def prepare_round(self, run_id):
            from agent_app.runtime.review_control import ReviewAccessError

            raise ReviewAccessError(
                "review_round_limit_exhausted: review policy allows no additional rounds"
            )

    bundle = build_native_phase4_tools(
        services,
        review_control=ExhaustedReview(),
        paper_composition=paper_composition,
    )
    prepare = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "prepare_review_round"
    )

    result = prepare.invoke({"run_id": services.run_id})

    assert result["ok"] is False
    assert result["code"] == "review_round_limit_exhausted"
    assert result["repairable"] is False
    assert result["required_action"] == (
        "Stop automatic reviewer retries and surface the partial review state."
    )


def test_prepare_review_round_blocks_until_every_goal_is_research_accepted(tmp_path):
    services, _, paper_composition, _ = _bundle(tmp_path)
    services.goal_graph_store.save(
        GoalGraph(
            run_id=services.run_id,
            revision=1,
            nodes=[
                GoalNode(
                    goal_id="q1",
                    title="Solve q1",
                    objective="Produce a verified q1 solution",
                    dependencies=[],
                    required_data=[],
                    acceptance_criteria=["The q1 result is reproducible"],
                    expected_artifacts=[Path("subproblems/q1/result.csv")],
                )
            ],
            source_artifact_id="artifact_problem_spec",
            source_digest="a" * 64,
        )
    )

    class MustNotPrepareReview(FakeReviewControl):
        def prepare_round(self, run_id):
            raise AssertionError("review control must not run before research acceptance")

    bundle = build_native_phase4_tools(
        services,
        review_control=MustNotPrepareReview(),
        paper_composition=paper_composition,
    )
    prepare = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "prepare_review_round"
    )

    result = prepare.invoke({"run_id": services.run_id})

    assert result == {
        "ok": False,
        "code": "research_not_ready",
        "message": "review preparation requires accepted goal solutions for: q1",
        "repairable": True,
        "unaccepted_goal_ids": ["q1"],
        "required_action": (
            "Repair or complete every listed goal solution and obtain a current "
            "research.accepted verdict before preparing reviewers."
        ),
    }


def test_prepare_paper_sections_blocks_before_persisting_assignments(tmp_path):
    services, review_control, _, _ = _bundle(tmp_path)
    services.goal_graph_store.save(
        GoalGraph(
            run_id=services.run_id,
            revision=1,
            nodes=[
                GoalNode(
                    goal_id=goal_id,
                    title=f"Solve {goal_id}",
                    objective=f"Produce a verified {goal_id} solution",
                    dependencies=[] if goal_id == "q1" else ["q1"],
                    required_data=[],
                    acceptance_criteria=[f"The {goal_id} result is reproducible"],
                    expected_artifacts=[Path(f"subproblems/{goal_id}/result.csv")],
                )
                for goal_id in ("q1", "q2")
            ],
            source_artifact_id="artifact_problem_spec",
            source_digest="a" * 64,
        )
    )

    class MustNotPersistAssignments(FakePaperComposition):
        def __init__(self):
            super().__init__()
            self.prepare_calls = 0

        def prepare_early_assignments(self, run_id):
            self.prepare_calls += 1
            raise AssertionError("paper assignments must not be prepared early")

    paper_composition = MustNotPersistAssignments()
    bundle = build_native_phase4_tools(
        services,
        review_control=review_control,
        paper_composition=paper_composition,
    )
    prepare = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "prepare_paper_sections"
    )

    result = prepare.invoke({"run_id": services.run_id})

    assert result == {
        "ok": False,
        "code": "research_not_ready",
        "message": (
            "paper section preparation requires accepted goal solutions for: q1, q2"
        ),
        "repairable": True,
        "unaccepted_goal_ids": ["q1", "q2"],
        "required_action": (
            "Repair or complete every listed goal solution and obtain a current "
            "research.accepted verdict before preparing paper sections."
        ),
    }
    assert paper_composition.prepare_calls == 0


def test_final_verification_returns_repairable_not_ready_result(tmp_path):
    services, review_control, paper_composition, _ = _bundle(tmp_path)

    class NotReadyVerification:
        def verify(self, run_id):
            from agent_app.runtime.final_verification import FinalVerificationError

            raise FinalVerificationError("current rubric or review panel is missing")

    bundle = build_native_phase4_tools(
        services,
        review_control=review_control,
        paper_composition=paper_composition,
        final_verification_service=NotReadyVerification(),
    )
    verify = next(
        tool
        for tool in bundle.coordinator_tools
        if tool.name == "run_final_verification"
    )

    result = verify.invoke({"run_id": services.run_id})

    assert result["ok"] is False
    assert result["code"] == "final_verification_not_ready"
    assert result["repairable"] is True
    assert "review panel" in result["message"]


def test_reviewer_tool_closure_binds_role_and_forbids_role_override(tmp_path):
    services, review_control, _, bundle = _bundle(tmp_path)
    model_read = next(
        tool
        for tool in bundle.role_tools["model_reviewer"]
        if tool.name == "read_review_packet"
    )
    fact_read = next(
        tool
        for tool in bundle.role_tools["fact_checker"]
        if tool.name == "read_review_packet"
    )
    arguments = {
        "case_id": "case_round_1",
        "task_id": "task_model_review_1",
        "packet_digest": "a" * 64,
    }

    services.event_ledger.append(
        NewRunEvent(
            event_id="event_model_review_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="task_envelope_middleware",
            payload={
                "task_id": "task_model_review_1",
                "subagent_type": "model_reviewer",
                "review_case_id": "case_round_1",
                "packet_digest": "a" * 64,
                "rubric_digest": "b" * 64,
                "expected_output_type": "ReviewerVerdict",
            },
        )
    )
    model_packet = model_read.invoke(arguments)
    assert model_packet["reviewer_role"] == "model_reviewer"
    assert model_packet["expected_output_schema"]["type"] == "ReviewerVerdict"
    assert model_packet["expected_output_schema"]["finding"][
        "materiality_values"
    ] == ["material", "background"]
    assert model_packet["expected_output_schema"]["finding"][
        "severity_values"
    ] == ["info", "warning", "error", "critical"]
    assert model_packet["expected_output_schema"]["finding"][
        "affected_versions_type"
    ] == "object<string, positive integer>"
    assert model_packet["assigned_criteria"] == []
    assert any(
        "copy revision_route exactly" in rule
        for rule in model_packet["expected_output_schema"]["rules"]
    )
    fact_arguments = {**arguments, "task_id": "task_fact_review_1"}
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_fact_review_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="task_envelope_middleware",
            payload={
                "task_id": "task_fact_review_1",
                "subagent_type": "fact_checker",
                "review_case_id": "case_round_1",
                "packet_digest": "a" * 64,
                "rubric_digest": "b" * 64,
                "expected_output_type": "FactCheckReport",
            },
        )
    )
    fact_packet = fact_read.invoke(fact_arguments)
    assert fact_packet["reviewer_role"] == "fact_checker"
    assert fact_packet["expected_output_schema"]["type"] == "FactCheckReport"
    assert fact_packet["expected_output_schema"]["materiality_values"] == [
        "material",
        "background",
    ]
    assert review_control.reads == [
        ("case_round_1", "task_model_review_1", "model_reviewer", "a" * 64),
        ("case_round_1", "task_fact_review_1", "fact_checker", "a" * 64),
    ]
    assert "reviewer_role" not in model_read.args_schema.model_fields
    fact_submit = next(
        tool
        for tool in bundle.role_tools["fact_checker"]
        if tool.name == "submit_review_verdict"
    )
    invalid = fact_submit.invoke(
        {
            **fact_arguments,
            "output": {},
            "idempotency_key": "fact-invalid-1",
        }
    )
    assert invalid["success"] is False
    assert invalid["code"] == "invalid_review_submission"
    assert invalid["repairable"] is True
    assert "missing fields" in invalid["message"]
    review_control.submit_fact_report = lambda **_kwargs: (_ for _ in ()).throw(
        TypeError("unhashable type: list")
    )
    malformed = fact_submit.invoke(
        {
            **fact_arguments,
            "output": {
                "report_id": "fact_report_round_1",
                "run_id": services.run_id,
                "round_id": "round_1",
                "case_id": "case_round_1",
                "rubric_digest": "b" * 64,
                "packet_digest": "a" * 64,
                "items": [
                    {
                        "claim_id": "claim_1",
                        "materiality": "material",
                        "status": "pass",
                        "bibliography_status": "pass",
                        "proposition_status": "pass",
                        "locator_ids": [],
                        "message": "The bounded claim is supported.",
                    }
                ],
                "created_at": "2026-07-24T00:00:00+00:00",
            },
            "idempotency_key": "fact-malformed-boundary-1",
        }
    )
    assert malformed["code"] == "invalid_review_submission"
    assert "unhashable type" in malformed["message"]
    with pytest.raises(ValidationError):
        model_read.invoke({**arguments, "reviewer_role": "paper_reviewer"})


def test_section_writer_tool_requires_bound_task_assignment(tmp_path):
    services, _, paper_composition, bundle = _bundle(tmp_path)
    assignment = SectionAssignment(
        assignment_id="assignment_section_goal_a",
        run_id=services.run_id,
        section_id="section_goal_a",
        kind=SectionKind.SUBPROBLEM,
        subproblem_id="goal_a",
        logical_path=Path("paper/sections/60_goal_a.md"),
        source_artifact_ids=["artifact_result"],
        source_versions={"artifact_result": 1},
        required_inputs=["frozen_result", "model_contract"],
        writer_role="section_writer",
        created_by_event_id="event_section_goal_a_assigned",
    )
    services.event_ledger.append(
        NewRunEvent(
            event_id=assignment.created_by_event_id,
            run_id=services.run_id,
            event_type="paper.section_assigned",
            actor_id="paper_composition",
            payload={"assignment": assignment.to_json_dict()},
        )
    )
    services.event_ledger.append(
        NewRunEvent(
            event_id="event_writer_task_started",
            run_id=services.run_id,
            event_type="subagent.started",
            actor_id="task_envelope_middleware",
            payload={
                "task_id": "task_writer_1",
                "subagent_type": "section_writer",
                "section_assignment_id": "assignment_section_goal_a",
            },
        )
    )
    draft = bundle.role_tools["section_writer"][0]
    markdown = "# Goal A\n\nVerified result 1.25."
    target = services.run_dir / assignment.logical_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown, encoding="utf-8")
    submission = SectionSubmission(
        assignment_id=assignment.assignment_id,
        section_id=assignment.section_id,
        writer_role=assignment.writer_role,
        source_versions=assignment.source_versions,
        markdown=markdown,
        claim_ids=[],
        symbol_ids=[],
        citation_ids=[],
        formula_ids=[],
        table_ids=[],
        figure_ids=[],
        locked_tokens=["1.25"],
    )

    result = draft.invoke(
        {
            "task_id": "task_writer_1",
            "claim_ids": [],
            "symbol_ids": [],
            "citation_ids": [],
            "formula_ids": [],
            "table_ids": [],
            "figure_ids": [],
            "locked_tokens": ["1.25"],
        }
    )

    assert result["section_id"] == "section_goal_a"
    assert result["state"] == "accepted"
    assert paper_composition.submissions == [submission]
    assert paper_composition.accepted_section_ids == ["section_goal_a"]

    invalid = draft.invoke(
        {
            "task_id": "task_writer_1",
            "claim_ids": [],
            "symbol_ids": [],
            "citation_ids": [],
            "formula_ids": [],
            "table_ids": [],
            "figure_ids": [],
            "locked_tokens": ["9.99"],
        }
    )
    assert invalid == {
        "success": False,
        "code": "invalid_section_submission",
        "message": "locked token '9.99' is missing from markdown",
        "repairable": True,
        "required_action": (
            "Repair the bound Markdown or submit only governed IDs and locked "
            "tokens that already appear in it, then call draft_paper_section again."
        ),
    }
    assert paper_composition.submissions == [submission]
    assert paper_composition.accepted_section_ids == ["section_goal_a"]
    assert set(draft.args_schema.model_fields) == {
        "task_id",
        "claim_ids",
        "symbol_ids",
        "citation_ids",
        "formula_ids",
        "table_ids",
        "figure_ids",
        "locked_tokens",
    }
    with pytest.raises(ValidationError):
        draft.invoke(
            {
                "task_id": "task_writer_1",
                "claim_ids": [],
                "symbol_ids": [],
                "citation_ids": [],
                "formula_ids": [],
                "table_ids": [],
                "figure_ids": [],
                "locked_tokens": [],
                "assignment_id": "assignment_other",
            }
        )
