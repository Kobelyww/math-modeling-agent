from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.runtime.paper_contracts import (
    GENERATION_DEPENDENCIES,
    PaperAssembly,
    PaperContractError,
    SectionArtifact,
    SectionAssignment,
    SectionKind,
    SectionState,
    SectionSubmission,
    SubproblemSolutionBundle,
    SymbolEntry,
)


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _section(**changes) -> SectionArtifact:
    values = {
        "section_id": "section_goal_x",
        "kind": SectionKind.SUBPROBLEM,
        "subproblem_id": "goal_x",
        "logical_path": Path("paper/sections/20_goal_x.md"),
        "version": 1,
        "digest": DIGEST_A,
        "source_artifact_ids": ["artifact_model_x", "artifact_result_x"],
        "source_versions": {"artifact_model_x": 1, "artifact_result_x": 2},
        "claim_ids": ["claim_goal_x_objective"],
        "symbol_ids": ["symbol_x"],
        "citation_ids": [],
        "formula_ids": ["formula_goal_x_objective"],
        "table_ids": ["table_goal_x_results"],
        "figure_ids": [],
        "locked_tokens": ["123.46", "formula_goal_x_objective", "table_goal_x_results"],
        "writer_role": "section_writer",
        "created_by_event_id": "event_section_goal_x",
        "state": SectionState.ACCEPTED,
        "model_route": "deepseek-v4-pro",
        "review_finding_ids": [],
    }
    values.update(changes)
    return SectionArtifact(**values)


def _assignment(**changes) -> SectionAssignment:
    values = {
        "assignment_id": "assignment_goal_x",
        "run_id": "run_phase4",
        "section_id": "section_goal_x",
        "kind": SectionKind.SUBPROBLEM,
        "subproblem_id": "goal_x",
        "logical_path": Path("paper/sections/20_goal_x.md"),
        "source_artifact_ids": ["artifact_model_x", "artifact_result_x"],
        "source_versions": {"artifact_model_x": 1, "artifact_result_x": 2},
        "required_inputs": ["frozen_result", "model_contract"],
        "writer_role": "section_writer",
        "created_by_event_id": "event_assignment_goal_x",
    }
    values.update(changes)
    return SectionAssignment(**values)


def _submission(**changes) -> SectionSubmission:
    values = {
        "assignment_id": "assignment_goal_x",
        "section_id": "section_goal_x",
        "writer_role": "section_writer",
        "source_versions": {"artifact_model_x": 1, "artifact_result_x": 2},
        "markdown": (
            "# Goal X\n\nThe verified objective is 123.46 yuan.\n\n"
            "Formula formula_goal_x_objective is summarized in table_goal_x_results."
        ),
        "claim_ids": ["claim_goal_x_objective"],
        "symbol_ids": ["symbol_x"],
        "citation_ids": [],
        "formula_ids": ["formula_goal_x_objective"],
        "table_ids": ["table_goal_x_results"],
        "figure_ids": [],
        "locked_tokens": ["123.46", "formula_goal_x_objective", "table_goal_x_results"],
    }
    values.update(changes)
    return SectionSubmission(**values)


def _symbol(**changes) -> SymbolEntry:
    values = {
        "symbol_id": "symbol_x",
        "symbol": "x_i",
        "meaning": "decision value for item i",
        "unit": "yuan",
        "source_subproblem_id": "goal_x",
        "definition_locator_id": "loc_symbol_x_definition",
        "first_use_locator_id": "loc_symbol_x_first_use",
        "used_in_section_ids": ["section_goal_x"],
    }
    values.update(changes)
    return SymbolEntry(**values)


def _bundle(**changes) -> SubproblemSolutionBundle:
    values = {
        "bundle_id": "bundle_goal_x",
        "run_id": "run_phase4",
        "subproblem_id": "goal_x",
        "objective": "Minimize total verified cost under the stated constraints.",
        "analysis_artifact_id": "artifact_analysis_x",
        "assumptions_artifact_id": "artifact_assumptions_x",
        "model_artifact_id": "artifact_model_x",
        "derivation_artifact_id": "artifact_derivation_x",
        "algorithm_artifact_id": "artifact_algorithm_x",
        "implementation_entrypoint": "src/solve_goal_x.py:solve",
        "experiment_contract_id": "experiment_goal_x",
        "frozen_result_ids": ["artifact_result_x"],
        "result_interpretation_artifact_id": "artifact_interpretation_x",
        "limitation_artifact_id": "artifact_limitation_x",
        "experiment_conclusion_links": {"claim_goal_x_objective": "supports"},
        "table_ids": ["table_goal_x_results"],
        "figure_ids": [],
        "diagnostic_artifact_ids": ["artifact_diagnostic_x"],
        "symbol_ids": ["symbol_x"],
        "claim_ids": ["claim_goal_x_objective"],
        "citation_ids": [],
    }
    values.update(changes)
    return SubproblemSolutionBundle(**values)


def _early_section(kind: SectionKind, section_id: str, path: str) -> SectionArtifact:
    return _section(
        section_id=section_id,
        kind=kind,
        subproblem_id="",
        logical_path=Path(path),
        source_artifact_ids=["artifact_problem_contract"],
        source_versions={"artifact_problem_contract": 1},
        claim_ids=[],
        symbol_ids=[],
        formula_ids=[],
        table_ids=[],
        locked_tokens=[],
    )


def test_abstract_accepts_opaque_artifact_ids_and_requires_current_claims():
    abstract = SectionArtifact(
        section_id="section_abstract",
        kind=SectionKind.ABSTRACT,
        subproblem_id="",
        logical_path=Path("paper/sections/01_abstract.md"),
        version=1,
        digest=DIGEST_B,
        source_artifact_ids=["artifact_a1b2c3"],
        source_versions={"artifact_a1b2c3": 1},
        claim_ids=["claim_main"],
        symbol_ids=[],
        citation_ids=[],
        formula_ids=[],
        table_ids=[],
        figure_ids=[],
        locked_tokens=["0.873"],
        writer_role="section_writer",
        created_by_event_id="event_abstract",
        state=SectionState.ACCEPTED,
        model_route="deepseek-v4-pro",
        review_finding_ids=[],
    )

    assert abstract.kind is SectionKind.ABSTRACT
    assert SectionArtifact.from_json_dict(abstract.to_json_dict()) == abstract
    with pytest.raises(PaperContractError, match="current verified claims"):
        replace(abstract, claim_ids=[])


@pytest.mark.parametrize(
    "kind",
    [
        SectionKind.TITLE,
        SectionKind.BACKGROUND,
        SectionKind.PROBLEM_RESTATEMENT,
        SectionKind.GLOBAL_ANALYSIS,
        SectionKind.ASSUMPTIONS,
    ],
)
def test_early_sections_cannot_contain_result_claims(kind: SectionKind):
    with pytest.raises(PaperContractError, match="early sections.*result claims"):
        replace(
            _early_section(
                kind,
                f"section_{kind.value}",
                f"paper/sections/05_{kind.value}.md",
            ),
            claim_ids=["claim_result"],
        )


def test_subproblem_identity_and_section_path_are_strict():
    with pytest.raises(PaperContractError, match="subproblem_id"):
        _section(subproblem_id="")
    with pytest.raises(PaperContractError, match="only valid for subproblem"):
        replace(
            _early_section(
                SectionKind.BACKGROUND,
                "section_background",
                "paper/sections/05_background.md",
            ),
            subproblem_id="goal_x",
        )
    with pytest.raises(PaperContractError, match="paper/sections"):
        _section(logical_path=Path("../outside.md"))


def test_section_sources_and_locked_tokens_are_exact_and_unique():
    with pytest.raises(PaperContractError, match="source_versions.*exactly cover"):
        _section(source_versions={"artifact_model_x": 1})
    with pytest.raises(PaperContractError, match="locked_tokens.*unique"):
        _section(locked_tokens=["123.46", "123.46"])
    with pytest.raises(PaperContractError, match="unknown fields"):
        SectionArtifact.from_json_dict(_section().to_json_dict() | {"extra": True})


def test_assignment_locks_generation_dependencies():
    assignment = _assignment()

    assert GENERATION_DEPENDENCIES[SectionKind.SUBPROBLEM] == (
        "frozen_result",
        "model_contract",
    )
    assert SectionAssignment.from_json_dict(assignment.to_json_dict()) == assignment
    with pytest.raises(PaperContractError, match="required_inputs.*generation dependencies"):
        replace(assignment, required_inputs=["model_contract"])


def test_section_submission_requires_every_locked_token_in_markdown():
    submission = _submission()

    assert SectionSubmission.from_json_dict(submission.to_json_dict()) == submission
    with pytest.raises(PaperContractError, match="locked token.*missing"):
        replace(submission, markdown="# Goal X\n\nNo numeric evidence here.")


def test_section_submission_accepts_equivalent_numeric_range_dashes():
    submission = _submission(
        markdown="# Goal X\n\nThe observed demand range is 82–161 units.",
        formula_ids=[],
        table_ids=[],
        locked_tokens=["82--161"],
    )

    assert submission.locked_tokens == ["82--161"]


def test_section_submission_accepts_equivalent_numeric_minus_signs():
    submission = _submission(
        markdown="# Goal X\n\nThe estimated slope is −0.0049 per week.",
        formula_ids=[],
        table_ids=[],
        locked_tokens=["-0.0049"],
    )

    assert submission.locked_tokens == ["-0.0049"]


def test_subproblem_bundle_is_complete_and_links_experiments_to_conclusions():
    bundle = _bundle()

    assert SubproblemSolutionBundle.from_json_dict(bundle.to_json_dict()) == bundle
    with pytest.raises(PaperContractError, match="frozen_result_ids.*empty"):
        replace(bundle, frozen_result_ids=[])
    with pytest.raises(PaperContractError, match="experiment_conclusion_links.*claim_ids"):
        replace(bundle, experiment_conclusion_links={"claim_unknown": "supports"})
    with pytest.raises(PaperContractError, match="supports, limits, or falsifies"):
        replace(bundle, experiment_conclusion_links={"claim_goal_x_objective": "mentions"})


def test_symbol_round_trip_and_assembly_rejects_same_symbol_with_conflicting_units():
    symbol = _symbol()
    conflicting = replace(
        symbol,
        symbol_id="symbol_x_seconds",
        unit="seconds",
        definition_locator_id="loc_symbol_x_seconds_definition",
        first_use_locator_id="loc_symbol_x_seconds_first_use",
    )

    assert SymbolEntry.from_json_dict(symbol.to_json_dict()) == symbol
    with pytest.raises(PaperContractError, match="conflicting meanings or units"):
        _assembly(symbols=[symbol, conflicting])


def _assembly(**changes) -> PaperAssembly:
    title = _early_section(
        SectionKind.TITLE,
        "section_title",
        "paper/sections/00_title.md",
    )
    conclusion = _section(
        section_id="section_conclusion",
        kind=SectionKind.CONCLUSION,
        subproblem_id="",
        logical_path=Path("paper/sections/90_conclusion.md"),
        source_artifact_ids=["section_goal_x"],
        source_versions={"section_goal_x": 1},
        symbol_ids=[],
        formula_ids=[],
        table_ids=[],
        locked_tokens=["123.46"],
        digest=DIGEST_B,
    )
    abstract = _section(
        section_id="section_abstract",
        kind=SectionKind.ABSTRACT,
        subproblem_id="",
        logical_path=Path("paper/sections/01_abstract.md"),
        source_artifact_ids=["section_conclusion"],
        source_versions={"section_conclusion": 1},
        symbol_ids=[],
        formula_ids=[],
        table_ids=[],
        locked_tokens=["0.873"],
        digest=DIGEST_C,
    )
    sections = [title, abstract, _section(), conclusion]
    values = {
        "assembly_id": "paper_assembly_v1",
        "run_id": "run_phase4",
        "sections": sections,
        "symbols": [_symbol()],
        "display_order": [
            "section_title",
            "section_abstract",
            "section_goal_x",
            "section_conclusion",
        ],
        "generation_order": [
            "section_title",
            "section_goal_x",
            "section_conclusion",
            "section_abstract",
        ],
        "markdown_path": Path("paper/paper.md"),
        "latex_path": Path("paper/paper.tex"),
        "created_by_event_id": "event_paper_assembly",
        "created_at": "2026-07-21T00:10:00+00:00",
    }
    values.update(changes)
    return PaperAssembly(**values)


def test_paper_assembly_has_distinct_valid_generation_and_display_order():
    assembly = _assembly()

    assert PaperAssembly.from_json_dict(assembly.to_json_dict()) == assembly
    assert assembly.section_digests == {
        section.section_id: section.digest for section in assembly.sections
    }
    assert assembly.digest == PaperAssembly.from_json_dict(assembly.to_json_dict()).digest
    with pytest.raises(PaperContractError, match="conclusion before abstract"):
        replace(
            assembly,
            generation_order=[
                "section_title",
                "section_abstract",
                "section_goal_x",
                "section_conclusion",
            ],
        )
    with pytest.raises(PaperContractError, match="display order"):
        replace(
            assembly,
            display_order=[
                "section_title",
                "section_goal_x",
                "section_abstract",
                "section_conclusion",
            ],
        )
