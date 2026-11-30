from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, NewRunEvent
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.goal_graph import GoalGraph, GoalGraphStore, GoalNode
from agent_app.runtime.paper_composition import (
    PaperCompositionError,
    PaperCompositionService,
)
from agent_app.runtime.paper_contracts import (
    SectionKind,
    SectionState,
    SectionSubmission,
)


RUN_ID = "run_paper_composition"


def _runtime(tmp_path, *, goal_ids=("goal-a",)):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    graph = ArtifactGraph(database, events, run_dir)
    goals = GoalGraphStore(database, events)
    problem_path = run_dir / "contracts" / "problem_contract.json"
    problem_path.parent.mkdir(parents=True)
    problem_path.write_text(
        json.dumps(
            {
                "project_type": "cumcm",
                "subproblems": [
                    {"id": goal_id, "objective": f"Solve {goal_id}."}
                    for goal_id in goal_ids
                ],
            }
        ),
        encoding="utf-8",
    )
    problem = graph.register_file(
        RUN_ID,
        Path("contracts/problem_contract.json"),
        "problem_contract",
        "event_problem_contract",
        {"project_type": "cumcm"},
    )
    goals.save(
        GoalGraph(
            run_id=RUN_ID,
            revision=1,
            nodes=[
                GoalNode(
                    goal_id=goal_id,
                    title=goal_id,
                    objective=f"Solve {goal_id}.",
                    dependencies=[] if index == 0 else [goal_ids[index - 1]],
                    required_data=[],
                    acceptance_criteria=[f"{goal_id} is solved."],
                    expected_artifacts=[Path(f"results/{goal_id}.csv")],
                )
                for index, goal_id in enumerate(goal_ids)
            ],
            source_artifact_id=problem.artifact_id,
            source_digest=problem.digest,
        )
    )
    service = PaperCompositionService(
        artifact_graph=graph,
        goal_graph_store=goals,
        event_ledger=events,
    )
    return service, graph, goals, events, run_dir, problem


def _register(
    graph: ArtifactGraph,
    run_dir: Path,
    *,
    path: str,
    kind: str,
    goal_id: str,
    content: str,
    metadata: dict | None = None,
):
    target = run_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return graph.register_file(
        RUN_ID,
        Path(path),
        kind,
        f"event_{kind}_{goal_id}",
        {"goal_id": goal_id, **(metadata or {})},
    )


def _register_solution_inputs(graph, run_dir, goal_id="goal-a"):
    model = _register(
        graph,
        run_dir,
        path=f"models/{goal_id}.md",
        kind="model",
        goal_id=goal_id,
        content=f"# Model {goal_id}\n\nFormula formula_{goal_id}.\n",
    )
    result = _register(
        graph,
        run_dir,
        path=f"results/{goal_id}.csv",
        kind="frozen_result",
        goal_id=goal_id,
        content="case,objective\nbase,123.46\n",
    )
    claim = _register(
        graph,
        run_dir,
        path=f"claims/{goal_id}.json",
        kind="claim",
        goal_id=goal_id,
        content=json.dumps({"claim_id": f"claim_{goal_id}_objective"}),
        metadata={
            "claim_ids": [f"claim_{goal_id}_objective"],
            "verified": True,
        },
    )
    return model, result, claim


def _submission(
    assignment,
    *,
    markdown: str,
    claim_ids=None,
    symbol_ids=None,
    formula_ids=None,
    table_ids=None,
    locked_tokens=None,
    writer_role="section_writer",
):
    return SectionSubmission(
        assignment_id=assignment.assignment_id,
        section_id=assignment.section_id,
        writer_role=writer_role,
        source_versions=dict(assignment.source_versions),
        markdown=markdown,
        claim_ids=list(claim_ids or []),
        symbol_ids=list(symbol_ids or []),
        citation_ids=[],
        formula_ids=list(formula_ids or []),
        table_ids=list(table_ids or []),
        figure_ids=[],
        locked_tokens=list(locked_tokens or []),
    )


def _accepted_subproblem(service, graph, run_dir, goal_id="goal-a", *, symbol_ids=None):
    _register_solution_inputs(graph, run_dir, goal_id)
    assignment = service.prepare_subproblem_assignment(RUN_ID, goal_id)
    section = service.submit_section(
        _submission(
            assignment,
            markdown=(
                f"# {goal_id}\n\nThe verified objective is 123.46 yuan.\n\n"
                f"Formula formula_{goal_id} is reported in table_{goal_id}."
            ),
            claim_ids=[f"claim_{goal_id}_objective"],
            symbol_ids=symbol_ids or [],
            formula_ids=[f"formula_{goal_id}"],
            table_ids=[f"table_{goal_id}"],
            locked_tokens=["123.46", f"formula_{goal_id}", f"table_{goal_id}"],
        )
    )
    return service.accept_section(section.section_id)


def _accepted_final_sections(service):
    conclusion_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.CONCLUSION
    )
    conclusion = service.submit_section(
        _submission(
            conclusion_assignment,
            markdown="# Conclusion\n\nThe verified objective is 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    service.accept_section(conclusion.section_id)
    abstract_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.ABSTRACT
    )
    abstract = service.submit_section(
        _submission(
            abstract_assignment,
            markdown="# Abstract\n\nThe verified objective is 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    service.accept_section(abstract.section_id)


def _symbol_delta(graph, run_dir, goal_id, symbols):
    return _register(
        graph,
        run_dir,
        path=f"symbols/{goal_id}.json",
        kind="symbol_delta",
        goal_id=goal_id,
        content=json.dumps({"symbols": symbols}),
        metadata={"symbols": symbols},
    )


def _symbol(
    symbol_id="symbol_x",
    symbol="x_i",
    meaning="decision value for item i",
    unit="yuan",
    *,
    source="goal-a",
    definition_order=1,
    first_use_order=2,
):
    return {
        "symbol_id": symbol_id,
        "symbol": symbol,
        "meaning": meaning,
        "unit": unit,
        "source_subproblem_id": source,
        "definition_locator_id": f"loc_{symbol_id}_definition",
        "first_use_locator_id": f"loc_{symbol_id}_first_use",
        "used_in_section_ids": [],
        "definition_order": definition_order,
        "first_use_order": first_use_order,
    }


def test_generation_readiness_is_artifact_driven_and_not_question_count_driven(tmp_path):
    service, graph, _, _, run_dir, problem = _runtime(
        tmp_path,
        goal_ids=("forecast", "allocate", "evaluate"),
    )

    early = service.prepare_early_assignments(RUN_ID)

    assert {item.kind for item in early} == {
        SectionKind.TITLE,
        SectionKind.BACKGROUND,
        SectionKind.PROBLEM_RESTATEMENT,
        SectionKind.GLOBAL_ANALYSIS,
        SectionKind.ASSUMPTIONS,
    }
    assert all(item.source_artifact_ids == [problem.artifact_id] for item in early)
    with pytest.raises(PaperCompositionError, match="early section"):
        service.submit_section(
            _submission(
                early[0],
                markdown="# Title\n\nResult claim.",
                claim_ids=["claim_result"],
            )
        )
    with pytest.raises(PaperCompositionError, match="model.*frozen result"):
        service.prepare_subproblem_assignment(RUN_ID, "forecast")
    _register_solution_inputs(graph, run_dir, "forecast")
    assignment = service.prepare_subproblem_assignment(RUN_ID, "forecast")
    assert assignment.subproblem_id == "forecast"
    assert set(assignment.required_inputs) == {"model_contract", "frozen_result"}

    assert service.prepare_final_assignments(RUN_ID) == ()
    _symbol_delta(graph, run_dir, "forecast", [])
    _symbol_delta(graph, run_dir, "allocate", [])
    assert service.prepare_final_assignments(RUN_ID) == ()
    _symbol_delta(graph, run_dir, "evaluate", [])
    assert SectionKind.SYMBOLS in {
        item.kind for item in service.prepare_final_assignments(RUN_ID)
    }


def test_subproblem_assignment_includes_symbol_and_solution_bundle_context(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    model, result, claim = _register_solution_inputs(graph, run_dir)
    symbol = _symbol_delta(graph, run_dir, "goal-a", [_symbol()])
    bundle = _register(
        graph,
        run_dir,
        path="subproblems/goal-a/solution_contract.json",
        kind="solution_bundle",
        goal_id="goal-a",
        content=json.dumps({"subproblem_id": "goal-a", "status": "complete"}),
        metadata={
            "claim_ids": ["claim_goal-a_objective"],
            "experiment_conclusion_links": {
                "claim_goal-a_objective": "supports"
            },
        },
    )

    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")

    assert set(assignment.source_artifact_ids) == {
        model.artifact_id,
        result.artifact_id,
        claim.artifact_id,
        symbol.artifact_id,
        bundle.artifact_id,
    }


@pytest.mark.parametrize(
    ("kind", "first_path", "second_path", "message"),
    [
        (
            "symbol_delta",
            "subproblems/goal-a/symbol_delta.json",
            "subproblems/goal-a/extra_symbol_delta.json",
            "multiple current symbol deltas",
        ),
        (
            "solution_bundle",
            "subproblems/goal-a/solution_contract.json",
            "subproblems/goal-a/extra_solution_contract.json",
            "multiple current solution bundles",
        ),
    ],
)
def test_subproblem_assignment_rejects_duplicate_context_artifacts(
    tmp_path,
    kind,
    first_path,
    second_path,
    message,
):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _register_solution_inputs(graph, run_dir)
    for index, path in enumerate((first_path, second_path), start=1):
        _register(
            graph,
            run_dir,
            path=path,
            kind=kind,
            goal_id="goal-a",
            content=json.dumps({"sequence": index}),
        )

    with pytest.raises(PaperCompositionError, match=message):
        service.prepare_subproblem_assignment(RUN_ID, "goal-a")


def test_submit_section_enforces_assignment_sources_claims_role_and_locked_ids(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _, result, _ = _register_solution_inputs(graph, run_dir)
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    valid = _submission(
        assignment,
        markdown=(
            "# Goal A\n\nThe verified objective is 123.46 yuan.\n\n"
            "Formula formula_goal_a is summarized in table_goal_a."
        ),
        claim_ids=["claim_goal-a_objective"],
        symbol_ids=["symbol_x"],
        formula_ids=["formula_goal_a"],
        table_ids=["table_goal_a"],
        locked_tokens=["123.46", "formula_goal_a", "table_goal_a"],
    )

    section = service.submit_section(valid)

    assert section.state is SectionState.DRAFT
    assert section.logical_path == assignment.logical_path
    assert (run_dir / assignment.logical_path).read_text(encoding="utf-8") == valid.markdown
    assert not (run_dir / "paper" / "outside.md").exists()
    with pytest.raises(PaperCompositionError, match="source versions"):
        service.submit_section(
            replace(valid, source_versions={**valid.source_versions, result.artifact_id: 99})
        )
    with pytest.raises(PaperCompositionError, match="writer role"):
        service.submit_section(replace(valid, writer_role="model_strategist"))
    with pytest.raises(PaperCompositionError, match="unsupported claim"):
        service.submit_section(replace(valid, claim_ids=["claim_unknown"]))
    with pytest.raises(PaperCompositionError, match="locked IDs"):
        service.submit_section(
            replace(
                valid,
                locked_tokens=["123.46", "table_goal_a"],
            )
        )


@pytest.mark.parametrize(
    ("deltas", "section_symbols", "message"),
    [
        (
            [
                _symbol(source="goal-a"),
                _symbol(
                    symbol_id="symbol_y",
                    symbol="y_i",
                    source="goal-b",
                ),
            ],
            ["symbol_x", "symbol_y"],
            "duplicate meaning",
        ),
        ([_symbol()], ["symbol_missing"], "undefined symbol"),
        (
            [_symbol(definition_order=3, first_use_order=1)],
            ["symbol_x"],
            "use before definition",
        ),
    ],
)
def test_symbol_backfill_rejects_conflicts_and_incomplete_coverage(
    tmp_path,
    deltas,
    section_symbols,
    message,
):
    goal_ids = tuple(dict.fromkeys(item["source_subproblem_id"] for item in deltas))
    service, graph, _, _, run_dir, _ = _runtime(tmp_path, goal_ids=goal_ids)
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        goal_ids[0],
        symbol_ids=section_symbols,
    )
    by_goal = {}
    for item in deltas:
        by_goal.setdefault(item["source_subproblem_id"], []).append(item)
    for goal_id, symbols in by_goal.items():
        _symbol_delta(graph, run_dir, goal_id, symbols)

    with pytest.raises(PaperCompositionError, match=message):
        service.merge_symbols(RUN_ID)


def test_accept_section_reuses_equivalent_concurrent_winner(tmp_path, monkeypatch):
    service, graph, _, events, run_dir, _ = _runtime(tmp_path)
    _register_solution_inputs(graph, run_dir, "goal-a")
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    drafted = service.submit_section(
        _submission(
            assignment,
            markdown="# Goal A\n\nThe verified objective is 123.46 yuan.",
            symbol_ids=["symbol_x"],
            locked_tokens=["123.46"],
        )
    )
    original_append = events.append
    injected = False

    def append_with_concurrent_winner(event):
        nonlocal injected
        if event.event_type == "paper.section_accepted" and not injected:
            injected = True
            winner_payload = json.loads(json.dumps(event.payload))
            winner_payload["section"]["symbol_ids"].append("symbol_parallel")
            original_append(replace(event, payload=winner_payload))
        return original_append(event)

    monkeypatch.setattr(events, "append", append_with_concurrent_winner)

    accepted = service.accept_section(drafted.section_id)

    assert accepted.state is SectionState.ACCEPTED
    assert accepted.digest == drafted.digest
    assert accepted.symbol_ids == ["symbol_x", "symbol_parallel"]


def test_resubmitting_accepted_unchanged_markdown_keeps_terminal_section(tmp_path):
    service, graph, _, events, run_dir, _ = _runtime(tmp_path)
    _register_solution_inputs(graph, run_dir, "goal-a")
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    markdown = (
        "# Goal A\n\nThe verified objective is 123.46 yuan.\n\n"
        "Formula formula_goal-a is reported in table_goal-a."
    )
    initial = _submission(
        assignment,
        markdown=markdown,
        claim_ids=["claim_goal-a_objective"],
        formula_ids=["formula_goal-a"],
        table_ids=["table_goal-a"],
        locked_tokens=["123.46", "formula_goal-a", "table_goal-a"],
    )
    drafted = service.submit_section(initial)
    accepted = service.accept_section(drafted.section_id)
    latest_sequence = events.latest_sequence(RUN_ID)

    replayed = service.submit_section(
        _submission(
            assignment,
            markdown=markdown,
            claim_ids=["claim_goal-a_objective"],
            formula_ids=["formula_goal-a"],
            table_ids=["table_goal-a"],
            locked_tokens=["table_goal-a", "formula_goal-a", "123.46"],
        )
    )

    assert replayed == accepted
    assert replayed.state is SectionState.ACCEPTED
    assert events.latest_sequence(RUN_ID) == latest_sequence


def test_same_version_draft_after_acceptance_does_not_regress_terminal_state(tmp_path):
    service, graph, _, events, run_dir, _ = _runtime(tmp_path)
    _register_solution_inputs(graph, run_dir, "goal-a")
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    drafted = service.submit_section(
        _submission(
            assignment,
            markdown=(
                "# Goal A\n\nThe verified objective is 123.46 yuan at alpha 0.05."
            ),
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46", "0.05"],
        )
    )
    accepted = service.accept_section(drafted.section_id)
    late_draft_payload = service._section_event_payload(drafted)
    late_draft_payload["locked_values"] = list(
        reversed(late_draft_payload["locked_values"])
    )
    events.append(
        NewRunEvent(
            event_id="event_late_duplicate_draft",
            run_id=RUN_ID,
            event_type="paper.section_drafted",
            actor_id="test",
            payload={"section": late_draft_payload},
            idempotency_key="late-duplicate-draft",
        )
    )

    recovered = service.accept_section(drafted.section_id)

    assert recovered == accepted
    assert recovered.state is SectionState.ACCEPTED


def test_symbol_backfill_reaches_complete_used_symbol_coverage(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        symbol_ids=["symbol_x"],
    )
    _symbol_delta(graph, run_dir, "goal-a", [_symbol()])

    symbols = service.merge_symbols(RUN_ID)

    assert len(symbols) == 1
    assert symbols[0].symbol_id == "symbol_x"
    assert symbols[0].used_in_section_ids == ["section_goal-a"]


def test_symbol_backfill_excludes_model_symbols_not_used_in_paper(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _accepted_subproblem(service, graph, run_dir, symbol_ids=["symbol_x"])
    _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [
            _symbol(),
            _symbol(
                symbol_id="symbol_unused",
                symbol="z_i",
                meaning="unused reserve value",
            ),
        ],
    )

    symbols = service.merge_symbols(RUN_ID)

    assert [symbol.symbol_id for symbol in symbols] == ["symbol_x"]


def test_symbol_backfill_detects_complex_symbol_literal_in_markdown(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _register_solution_inputs(graph, run_dir, "goal-a")
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    section = service.submit_section(
        _submission(
            assignment,
            markdown=(
                "# Goal A\n\nThe policy score $S(p_j)$ is governed, while "
                "$\\text{BottleneckScore}_r$ identifies regional risk."
            ),
            claim_ids=["claim_goal-a_objective"],
            symbol_ids=[],
            formula_ids=[],
            table_ids=[],
            locked_tokens=[],
        )
    )
    service.accept_section(section.section_id)
    _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [
            _symbol(symbol_id="symbol_policy", symbol="S(p_j)"),
            _symbol(
                symbol_id="symbol_bottleneck",
                symbol="BottleneckScore_r",
                meaning="regional bottleneck risk score",
            ),
        ],
    )

    symbols = service.merge_symbols(RUN_ID)

    assert [symbol.symbol_id for symbol in symbols] == [
        "symbol_policy",
        "symbol_bottleneck",
    ]


def test_symbol_backfill_resolves_governed_symbol_literal_to_runtime_id(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        symbol_ids=["x_i"],
    )
    _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [_symbol(symbol_id="symbol_goal_a_hash", symbol="x_i")],
    )

    symbols = service.merge_symbols(RUN_ID)

    assert len(symbols) == 1
    assert symbols[0].symbol_id == "symbol_goal_a_hash"
    assert symbols[0].used_in_section_ids == ["section_goal-a"]


def test_symbol_backfill_reconciles_equivalent_cross_goal_unit_aliases(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(
        tmp_path,
        goal_ids=("goal-a", "goal-b"),
    )
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        "goal-a",
        symbol_ids=["symbol_demand_a"],
    )
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        "goal-b",
        symbol_ids=["symbol_demand_b"],
    )
    _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [
            _symbol(
                symbol_id="symbol_demand_a",
                symbol="D_obs_rw",
                meaning="Observed demand in region r during week w",
                unit="units",
                source="goal-a",
            )
        ],
    )
    _symbol_delta(
        graph,
        run_dir,
        "goal-b",
        [
            _symbol(
                symbol_id="symbol_demand_b",
                symbol="D_obs_rw",
                meaning="Observed demand in region r during week w",
                unit="resource units",
                source="goal-b",
            )
        ],
    )

    symbols = service.merge_symbols(RUN_ID)

    assert len(symbols) == 1
    assert symbols[0].symbol_id == "symbol_demand_a"
    assert symbols[0].used_in_section_ids == ["section_goal-a", "section_goal-b"]


def test_symbol_backfill_namespaces_cross_goal_literal_conflicts(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(
        tmp_path,
        goal_ids=("goal-a", "goal-b"),
    )
    _accepted_subproblem(
        service,
        graph,
        run_dir,
        "goal-a",
        symbol_ids=["symbol_x_a", "symbol_x_b"],
    )
    _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [_symbol(symbol_id="symbol_x_a", unit="yuan", source="goal-a")],
    )
    _symbol_delta(
        graph,
        run_dir,
        "goal-b",
        [_symbol(symbol_id="symbol_x_b", unit="seconds", source="goal-b")],
    )

    symbols = service.merge_symbols(RUN_ID)

    assert [entry.symbol for entry in symbols] == [
        "x_i^{(goal-a)}",
        "x_i^{(goal-b)}",
    ]
    assert [entry.unit for entry in symbols] == ["yuan", "seconds"]


def test_assembly_renders_namespaced_symbols_without_mutating_source_deltas(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(
        tmp_path,
        goal_ids=("goal-a", "goal-b"),
    )
    first = _accepted_subproblem(
        service,
        graph,
        run_dir,
        "goal-a",
        symbol_ids=["symbol_x_a"],
    )
    second = _accepted_subproblem(
        service,
        graph,
        run_dir,
        "goal-b",
        symbol_ids=["symbol_x_b"],
    )
    (run_dir / first.logical_path).write_text("# A\nUse x_i for cost.\n", encoding="utf-8")
    (run_dir / second.logical_path).write_text("# B\nUse x_i for time.\n", encoding="utf-8")
    delta_a = _symbol_delta(
        graph,
        run_dir,
        "goal-a",
        [_symbol(symbol_id="symbol_x_a", unit="yuan", source="goal-a")],
    )
    delta_b = _symbol_delta(
        graph,
        run_dir,
        "goal-b",
        [_symbol(symbol_id="symbol_x_b", unit="seconds", source="goal-b")],
    )
    source_a = (run_dir / delta_a.logical_path).read_text(encoding="utf-8")
    source_b = (run_dir / delta_b.logical_path).read_text(encoding="utf-8")

    conclusion_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.CONCLUSION
    )
    conclusion = service.submit_section(
        _submission(
            conclusion_assignment,
            markdown="# Conclusion\n\nVerified conclusion.",
            claim_ids=["claim_goal-a_objective"],
        )
    )
    service.accept_section(conclusion.section_id)
    abstract_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.ABSTRACT
    )
    abstract = service.submit_section(
        _submission(
            abstract_assignment,
            markdown="# Abstract\n\nVerified abstract.",
            claim_ids=["claim_goal-a_objective"],
        )
    )
    service.accept_section(abstract.section_id)

    assembly = service.assemble(RUN_ID)
    markdown = (run_dir / assembly.markdown_path).read_text(encoding="utf-8")

    assert "x_i^{(goal-a)} for cost" in markdown
    assert "x_i^{(goal-b)} for time" in markdown
    assert (run_dir / delta_a.logical_path).read_text(encoding="utf-8") == source_a
    assert (run_dir / delta_b.logical_path).read_text(encoding="utf-8") == source_b


def test_final_assignments_wait_for_verified_claims_and_accepted_conclusion(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    subproblem = _accepted_subproblem(service, graph, run_dir)
    _symbol_delta(graph, run_dir, "goal-a", [])

    final = service.prepare_final_assignments(RUN_ID)

    conclusion_assignment = next(
        item for item in final if item.kind is SectionKind.CONCLUSION
    )
    subproblem_artifact = graph.current(RUN_ID, subproblem.logical_path)
    assert subproblem_artifact is not None
    assert subproblem_artifact.artifact_id in conclusion_assignment.source_artifact_ids
    assert subproblem.section_id not in conclusion_assignment.source_artifact_ids
    assert SectionKind.ABSTRACT not in {item.kind for item in final}
    conclusion = service.submit_section(
        _submission(
            conclusion_assignment,
            markdown="# Conclusion\n\nThe verified objective is 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    service.accept_section(conclusion.section_id)

    final_after_conclusion = service.prepare_final_assignments(RUN_ID)
    abstract_assignment = next(
        item for item in final_after_conclusion if item.kind is SectionKind.ABSTRACT
    )
    conclusion_artifact = graph.current(RUN_ID, conclusion.logical_path)
    assert conclusion_artifact is not None
    assert abstract_assignment.source_versions == {
        conclusion_artifact.artifact_id: conclusion.version
    }
    assert subproblem.state is SectionState.ACCEPTED


def test_abstract_submission_requires_current_accepted_conclusion_artifact(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _accepted_subproblem(service, graph, run_dir)
    result = next(
        artifact
        for artifact in graph.list_current(RUN_ID)
        if artifact.kind == "frozen_result"
    )
    bad_assignment = service._assignment(
        run_id=RUN_ID,
        kind=SectionKind.ABSTRACT,
        source_ids=[result.artifact_id],
        source_versions={result.artifact_id: result.version},
        required_inputs=["accepted_conclusion"],
    )

    with pytest.raises(PaperCompositionError, match="accepted conclusion"):
        service.submit_section(
            _submission(
                bad_assignment,
                markdown="# Abstract\n\nThe verified objective is 123.46 yuan.",
                claim_ids=["claim_goal-a_objective"],
                locked_tokens=["123.46"],
            )
        )


def test_assembly_requires_every_goal_section_to_be_accepted(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(
        tmp_path,
        goal_ids=("goal-a", "goal-b"),
    )
    _accepted_subproblem(service, graph, run_dir, "goal-a")
    _symbol_delta(graph, run_dir, "goal-a", [])
    _symbol_delta(graph, run_dir, "goal-b", [])

    with pytest.raises(
        PaperCompositionError,
        match=r"accepted subproblem sections.*goal-b",
    ):
        service.assemble(RUN_ID)


def test_assembly_requires_current_conclusion_and_abstract(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    _accepted_subproblem(service, graph, run_dir)
    _symbol_delta(graph, run_dir, "goal-a", [])

    with pytest.raises(PaperCompositionError, match="accepted conclusion"):
        service.assemble(RUN_ID)


def test_assembly_rejects_section_that_contradicts_binary_result_flag(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    subproblem = _accepted_subproblem(service, graph, run_dir)
    result_path = run_dir / "results" / "goal-a.csv"
    result_path.write_text(
        "region,week,anomaly_flag,z_score\nnorth,3,1,-2.36075\n",
        encoding="utf-8",
    )
    current_result = graph.current(RUN_ID, Path("results/goal-a.csv"))
    assert current_result is not None
    graph.register_replacement(
        RUN_ID,
        Path("results/goal-a.csv"),
        current_result.kind,
        "event_result_corrected",
        "correct result fixture",
        current_result.metadata,
        expected_artifact_id=current_result.artifact_id,
        expected_version=current_result.version,
    )
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    contradicted = service.submit_section(
        _submission(
            assignment,
            markdown="# goal-a\n\n分析表明所有区域均无异常。",
            claim_ids=["claim_goal-a_objective"],
        )
    )
    service.accept_section(contradicted.section_id)
    _symbol_delta(graph, run_dir, "goal-a", [])
    _accepted_final_sections(service)

    with pytest.raises(
        PaperCompositionError,
        match=r"fact consistency.*goal-a.*north.*anomaly_flag",
    ):
        service.assemble(RUN_ID)


def test_assembly_rejects_manual_heading_numbering_for_assembler_owned_structure(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    subproblem = _accepted_subproblem(service, graph, run_dir)
    assignment = service.prepare_subproblem_assignment(RUN_ID, "goal-a")
    numbered = service.submit_section(
        _submission(
            assignment,
            markdown="# 4.1 goal-a\n\nThe verified objective is 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    service.accept_section(numbered.section_id)
    _symbol_delta(graph, run_dir, "goal-a", [])
    _accepted_final_sections(service)

    with pytest.raises(PaperCompositionError, match="manual heading numbering"):
        service.assemble(RUN_ID)


def test_assembly_is_deterministic_preserves_tokens_and_registers_dependencies(tmp_path):
    service, graph, _, _, run_dir, _ = _runtime(tmp_path)
    title_assignment = next(
        item
        for item in service.prepare_early_assignments(RUN_ID)
        if item.kind is SectionKind.TITLE
    )
    title = service.submit_section(
        _submission(title_assignment, markdown="# Evidence-First Paper")
    )
    service.accept_section(title.section_id)
    subproblem = _accepted_subproblem(
        service,
        graph,
        run_dir,
        symbol_ids=["symbol_x"],
    )
    _symbol_delta(graph, run_dir, "goal-a", [_symbol()])
    conclusion_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.CONCLUSION
    )
    conclusion = service.submit_section(
        _submission(
            conclusion_assignment,
            markdown="# Conclusion\n\nThe objective remains 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    conclusion = service.accept_section(conclusion.section_id)
    abstract_assignment = next(
        item
        for item in service.prepare_final_assignments(RUN_ID)
        if item.kind is SectionKind.ABSTRACT
    )
    abstract = service.submit_section(
        _submission(
            abstract_assignment,
            markdown="# Abstract\n\nThe verified objective is 123.46 yuan.",
            claim_ids=["claim_goal-a_objective"],
            locked_tokens=["123.46"],
        )
    )
    abstract = service.accept_section(abstract.section_id)

    assembly = service.assemble(RUN_ID)

    markdown = (run_dir / assembly.markdown_path).read_text(encoding="utf-8")
    latex = (run_dir / assembly.latex_path).read_text(encoding="utf-8")
    manifest = json.loads(
        (run_dir / "paper" / "paper_assembly.json").read_text(encoding="utf-8")
    )
    assert manifest["section_digests"] == assembly.section_digests
    for section_id, digest in assembly.section_digests.items():
        assert f"section: {section_id} digest: {digest}" in markdown
        assert f"section: {section_id} digest: {digest}" in latex
    for token in ("123.46", "formula_goal-a", "table_goal-a"):
        assert token in markdown
        assert token in latex
    assert assembly.display_order == [
        title.section_id,
        abstract.section_id,
        subproblem.section_id,
        conclusion.section_id,
    ]
    assert assembly.generation_order.index(conclusion.section_id) < (
        assembly.generation_order.index(abstract.section_id)
    )
    with graph.database.connection() as connection:
        assembly_artifact = graph.current(
            RUN_ID,
            Path("paper/paper_assembly.json"),
        )
        dependencies = connection.execute(
            """
            SELECT parent_artifact_id FROM artifact_dependencies
            WHERE child_artifact_id = ?
            """,
            (assembly_artifact.artifact_id,),
        ).fetchall()
    assert len(dependencies) == len(assembly.sections)
    assert all(section.state is SectionState.ACCEPTED for section in assembly.sections)
    assert graph.current(RUN_ID, assembly.markdown_path).state is ArtifactState.VALID
