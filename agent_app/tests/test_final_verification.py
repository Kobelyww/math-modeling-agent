from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.tools import StructuredTool

from agent_app.deepagent.native_package import build_verified_package_tool
from agent_app.runtime import ArtifactState, GoalEnvelope, bootstrap_runtime
from agent_app.runtime.evidence_contracts import DeterministicCheckResult, EvidencePacket
from agent_app.runtime.final_verification import (
    REQUIRED_FINAL_CONDITIONS,
    FinalVerificationError,
    FinalVerificationService,
)
from agent_app.runtime.paper_contracts import (
    PaperAssembly,
    SectionArtifact,
    SectionKind,
    SectionState,
    SymbolEntry,
)
from agent_app.runtime.review_contracts import (
    CriterionStatus,
    EvaluationMode,
    FactCheckItem,
    FactCheckReport,
    Materiality,
    ReviewCase,
    ReviewCaseState,
    ReviewFinding,
    ReviewPanelResult,
    ReviewPolicy,
    ReviewRound,
    ReviewRoundState,
    ReviewerVerdict,
    RubricCriterion,
    RubricDefinition,
)


RUN_ID = "run_final_verification"
NOW = "2026-07-22T00:00:00+00:00"


def _register(services, path, kind, content, metadata=None):
    target = services.run_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return services.artifact_graph.register_file(
        RUN_ID,
        Path(path),
        kind,
        f"event_{path.replace('/', '_').replace('.', '_')}",
        metadata or {},
    )


def _artifacts(services, *, links_complete=True):
    model = _register(
        services,
        "models/goal-a.md",
        "model",
        "# Model\n\nformula_goal_a\n",
        {"goal_id": "goal-a"},
    )
    experiment = _register(
        services,
        "experiments/goal-a.json",
        "experiment",
        '{"seed":7}',
        {"goal_id": "goal-a"},
    )
    result = _register(
        services,
        "results/goal-a.csv",
        "frozen_result",
        "case,objective\nbase,123.46\n",
        {
            "goal_id": "goal-a",
            "locator_specs": [
                {
                    "locator_kind": "csv_cell",
                    "selector": {
                        "row_key_column": "case",
                        "row_key": "base",
                        "column": "objective",
                    },
                    "evidence_role": "material_result",
                    "unit": "yuan",
                }
            ],
        },
    )
    claim = _register(
        services,
        "claims/goal-a.json",
        "claim",
        '{"claim_id":"claim_goal_a"}',
        {
            "goal_id": "goal-a",
            "claim_ids": ["claim_goal_a"],
            "verified": True,
        },
    )
    symbols = [
        {
            "symbol_id": "symbol_x",
            "symbol": "x",
            "meaning": "verified decision value",
            "unit": "yuan",
            "source_subproblem_id": "goal-a",
            "definition_locator_id": "loc_symbol_x_definition",
            "first_use_locator_id": "loc_symbol_x_use",
            "used_in_section_ids": ["section_goal-a"],
        }
    ]
    symbol_delta = _register(
        services,
        "symbols/goal-a.json",
        "symbol_delta",
        json.dumps({"symbols": symbols}),
        {"goal_id": "goal-a", "symbols": symbols},
    )
    links = {"claim_goal_a": "supports"} if links_complete else {}
    bundle = _register(
        services,
        "subproblems/goal-a/solution_bundle.json",
        "solution_bundle",
        json.dumps(
            {
                "goal_id": "goal-a",
                "claim_ids": ["claim_goal_a"],
                "experiment_conclusion_links": links,
            }
        ),
        {
            "goal_id": "goal-a",
            "claim_ids": ["claim_goal_a"],
            "experiment_conclusion_links": links,
        },
    )
    section_path = Path("paper/sections/60_goal-a.md")
    section_artifact = _register(
        services,
        section_path.as_posix(),
        "paper_section",
        "# Goal A\n\nThe verified objective is 123.46 yuan.\n",
        {
            "goal_id": "goal-a",
            "claim_ids": ["claim_goal_a"],
            "symbol_ids": ["symbol_x"],
        },
    )
    section = SectionArtifact(
        section_id="section_goal-a",
        kind=SectionKind.SUBPROBLEM,
        subproblem_id="goal-a",
        logical_path=section_path,
        version=section_artifact.version,
        digest=section_artifact.digest,
        source_artifact_ids=[claim.artifact_id, result.artifact_id],
        source_versions={
            claim.artifact_id: claim.version,
            result.artifact_id: result.version,
        },
        claim_ids=["claim_goal_a"],
        symbol_ids=["symbol_x"],
        citation_ids=[],
        formula_ids=["formula_goal_a"],
        table_ids=["table_goal_a"],
        figure_ids=[],
        locked_tokens=["123.46", "formula_goal_a", "table_goal_a"],
        writer_role="section_writer",
        created_by_event_id="event_section_accepted",
        state=SectionState.ACCEPTED,
        model_route="section_writer:evidence_first",
        review_finding_ids=[],
    )
    symbol = SymbolEntry(**symbols[0])
    assembly = PaperAssembly(
        assembly_id="assembly_goal_a",
        run_id=RUN_ID,
        sections=[section],
        symbols=[symbol],
        display_order=[section.section_id],
        generation_order=[section.section_id],
        markdown_path=Path("paper/paper.md"),
        latex_path=Path("paper/paper.tex"),
        created_by_event_id="event_paper_assembled",
        created_at=NOW,
    )
    markdown = _register(
        services,
        "paper/paper.md",
        "paper_markdown",
        "# Goal A\n\nThe verified objective is 123.46 yuan.\n",
    )
    latex = _register(
        services,
        "paper/paper.tex",
        "paper_latex",
        "\\documentclass{article}\n\\begin{document}123.46\\end{document}\n",
    )
    manifest = assembly.to_json_dict()
    manifest["section_digests"] = assembly.section_digests
    assembly_artifact = _register(
        services,
        "paper/paper_assembly.json",
        "paper_assembly",
        json.dumps(manifest, sort_keys=True),
    )
    for parent in (section_artifact, symbol_delta, bundle):
        services.artifact_graph.add_dependency(
            parent.artifact_id,
            assembly_artifact.artifact_id,
        )
    return {
        "model": model,
        "experiment": experiment,
        "result": result,
        "claim": claim,
        "symbol_delta": symbol_delta,
        "bundle": bundle,
        "section": section_artifact,
        "paper_markdown": markdown,
        "paper_latex": latex,
        "assembly": assembly_artifact,
    }


def _criterion():
    return RubricCriterion(
        criterion_id="model.formulation",
        title="Model formulation",
        requirement="The model and evidence answer the goal.",
        reviewer_role="model_reviewer",
        evaluation_mode=EvaluationMode.HYBRID,
        weight=1.0,
        blocking=True,
        hard_veto=False,
        materiality=Materiality.MATERIAL,
        required_evidence_kinds=[],
        pass_rule="All current evidence supports the formulation.",
        absolute_tolerance="",
        relative_tolerance="",
        revision_route="model",
        affected_artifact_kinds=["model", "result", "claim", "section"],
    )


def _packet(round_record, rubric, case_id, role, claim_ids=None):
    return EvidencePacket(
        packet_id=f"packet_{case_id}",
        run_id=RUN_ID,
        round_id=round_record.round_id,
        case_id=case_id,
        reviewer_role=role,
        rubric_digest=rubric.digest,
        criterion_ids=["model.formulation"],
        locators=[],
        frozen_cells=[],
        claim_ids=list(claim_ids or []),
        excerpts={},
        token_budget=2000,
        created_by_event_id=f"event_packet_{case_id}",
        created_at=NOW,
    )


def _case(packet):
    return ReviewCase(
        case_id=packet.case_id,
        run_id=RUN_ID,
        round_id=packet.round_id,
        reviewer_role=packet.reviewer_role,
        criterion_ids=list(packet.criterion_ids),
        packet_id=packet.packet_id,
        packet_digest=packet.digest,
        state=ReviewCaseState.PREPARED,
        assigned_task_id="",
        attempt_count=0,
        created_at=NOW,
        updated_at=NOW,
    )


def _finding(finding_id="finding_pass"):
    return ReviewFinding(
        finding_id=finding_id,
        criterion_id="model.formulation",
        status=CriterionStatus.PASS,
        normalized_score=1.0,
        severity="info",
        materiality=Materiality.MATERIAL,
        confidence=0.95,
        locator_ids=[],
        actionable_gap="",
        revision_route="",
        affected_artifact_ids=[],
        affected_versions={},
    )


def _verdict(packet, verdict_id):
    return ReviewerVerdict(
        verdict_id=verdict_id,
        run_id=RUN_ID,
        round_id=packet.round_id,
        case_id=packet.case_id,
        reviewer_role=packet.reviewer_role,
        model_route="deepseek-v4-pro",
        rubric_digest=packet.rubric_digest,
        packet_digest=packet.digest,
        attempt=1,
        findings=[_finding(f"finding_{verdict_id}")],
        overall_status=CriterionStatus.PASS,
        confidence=0.95,
        rationale="The current evidence passes the frozen criterion.",
        created_at=NOW,
    )


def _review_state(services):
    criterion = _criterion()
    rubric = services.review_ledger.save_rubric(
        RubricDefinition(
            rubric_id="rubric_final_round_1",
            run_id=RUN_ID,
            round_number=1,
            version=1,
            problem_contract_digest="a" * 64,
            goal_graph_digest="b" * 64,
            project_type="cumcm",
            problem_types=["optimization"],
            criteria=[criterion],
            policy=ReviewPolicy(),
            sources=["fixed:competition"],
            rationale="Frozen final verification rubric.",
            created_by_event_id="event_rubric_final",
            created_at=NOW,
        )
    )
    check = DeterministicCheckResult(
        check_id="check_review_preflight",
        criterion_id="model.formulation",
        status="pass",
        blocking=True,
        expected_value="current evidence",
        observed_value="current evidence",
        comparison_rule="exact",
        locator_ids=[],
        message="Review preflight passed.",
    )
    round_record = services.review_ledger.start_round(
        ReviewRound(
            round_id="review_round_final_1",
            run_id=RUN_ID,
            round_number=1,
            rubric_id=rubric.rubric_id,
            rubric_digest=rubric.digest,
            state=ReviewRoundState.REVIEWING,
            case_ids=["case_model", "case_fact", "case_final"],
            deterministic_results=[check],
            blocked_roles=[],
            prior_round_id="",
            blocking_signature="",
            created_at=NOW,
            updated_at=NOW,
        )
    )
    model_packet = services.review_ledger.save_packet(
        _packet(round_record, rubric, "case_model", "model_reviewer")
    )
    model_case = services.review_ledger.create_case(_case(model_packet))
    services.review_ledger.assign_case(
        model_case.case_id,
        "task_model",
        "model_reviewer",
    )
    model_verdict = services.review_ledger.submit_verdict(
        _verdict(model_packet, "verdict_model"),
        "verdict:model",
    )
    fact_packet = services.review_ledger.save_packet(
        _packet(
            round_record,
            rubric,
            "case_fact",
            "fact_checker",
            ["claim_goal_a"],
        )
    )
    fact_case = services.review_ledger.create_case(_case(fact_packet))
    services.review_ledger.assign_case(
        fact_case.case_id,
        "task_fact",
        "fact_checker",
    )
    fact_report = services.review_ledger.save_fact_report(
        FactCheckReport(
            report_id="fact_report_final",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            case_id=fact_case.case_id,
            rubric_digest=rubric.digest,
            packet_digest=fact_packet.digest,
            items=[
                FactCheckItem(
                    claim_id="claim_goal_a",
                    materiality=Materiality.MATERIAL,
                    status=CriterionStatus.PASS,
                    bibliography_status=CriterionStatus.PASS,
                    proposition_status=CriterionStatus.PASS,
                    locator_ids=[],
                    message="The material claim is verified.",
                )
            ],
            created_at=NOW,
        ),
        "fact:final",
    )
    panel = services.review_ledger.save_panel_result(
        ReviewPanelResult(
            panel_id="panel_final",
            run_id=RUN_ID,
            round_id=round_record.round_id,
            rubric_digest=rubric.digest,
            deterministic_check_ids=[check.check_id],
            verdict_ids=[model_verdict.verdict_id],
            fact_report_id=fact_report.report_id,
            blocking_criterion_ids=[],
            warning_ids=[],
            disagreements=[],
            disposition="passed",
            created_at=NOW,
        )
    )
    final_packet = services.review_ledger.save_packet(
        _packet(round_record, rubric, "case_final", "final_verifier")
    )
    final_case = services.review_ledger.create_case(_case(final_packet))
    services.review_ledger.assign_case(
        final_case.case_id,
        "task_final",
        "final_verifier",
    )
    final_verdict = services.review_ledger.submit_verdict(
        _verdict(final_packet, "verdict_final_consistency"),
        "verdict:final",
    )
    return round_record, panel, model_verdict, final_verdict


def _environment(tmp_path, *, links_complete=True):
    services = bootstrap_runtime(
        RUN_ID,
        tmp_path / RUN_ID,
        GoalEnvelope(run_id=RUN_ID, objective="produce a verified paper"),
    )
    artifacts = _artifacts(services, links_complete=links_complete)
    review = _review_state(services)
    service = FinalVerificationService(
        review_ledger=services.review_ledger,
        artifact_graph=services.artifact_graph,
        event_ledger=services.event_ledger,
    )
    return services, artifacts, review, service


def test_final_verification_has_all_conditions_and_hard_failure_cannot_be_overridden(
    tmp_path,
):
    _, _, _, service = _environment(tmp_path, links_complete=False)

    verification = service.verify(RUN_ID)

    by_code = {
        result.criterion_id: result for result in verification.deterministic_results
    }
    assert set(by_code) == REQUIRED_FINAL_CONDITIONS
    assert by_code["final_consistency_verdict_current"].status == "pass"
    assert by_code["experiment_conclusion_links_complete"].status == "fail"
    assert verification.package_allowed is False


def test_passing_verification_is_projected_and_becomes_stale_after_claim_change(tmp_path):
    services, artifacts, _, service = _environment(tmp_path)

    verification = service.verify(RUN_ID)

    assert verification.package_allowed is True
    assert service.require_current_passing(RUN_ID) == verification
    projection = services.run_dir / "review" / "final_verification.json"
    assert json.loads(projection.read_text(encoding="utf-8"))["verification_id"] == (
        verification.verification_id
    )
    assert (services.run_dir / "review_report.md").is_file()
    assert (services.run_dir / "review" / "quality_report.json").is_file()
    assert (services.run_dir / "paper.md").read_text(encoding="utf-8") == (
        services.run_dir / "paper" / "paper.md"
    ).read_text(encoding="utf-8")
    assert (services.run_dir / "paper.tex").read_text(encoding="utf-8") == (
        services.run_dir / "paper" / "paper.tex"
    ).read_text(encoding="utf-8")

    claim_path = services.run_dir / artifacts["claim"].logical_path
    claim_path.write_text('{"claim_id":"claim_goal_a","value":124}', encoding="utf-8")
    services.artifact_graph.register_replacement(
        RUN_ID,
        artifacts["claim"].logical_path,
        artifacts["claim"].kind,
        "event_claim_revised",
        "claim changed after final verification",
        expected_artifact_id=artifacts["claim"].artifact_id,
        expected_version=artifacts["claim"].version,
        expected_digest=artifacts["claim"].digest,
    )

    assert services.artifact_graph.current(
        RUN_ID,
        Path("paper.md"),
    ).state is ArtifactState.STALE
    assert services.artifact_graph.current(
        RUN_ID,
        Path("paper.tex"),
    ).state is ArtifactState.STALE

    with pytest.raises(FinalVerificationError, match="current"):
        service.require_current_passing(RUN_ID)


def test_verified_package_wrapper_blocks_raw_tool_then_augments_exact_audit(tmp_path):
    services, _, review, service = _environment(tmp_path)
    calls = []

    def raw_package(run_id: str):
        calls.append(run_id)
        assert (services.run_dir / "paper.md").is_file()
        assert (services.run_dir / "paper.tex").is_file()
        (services.run_dir / "final_synthesis.md").write_text(
            "# Final\n",
            encoding="utf-8",
        )
        (services.run_dir / "run.json").write_text("{}", encoding="utf-8")
        (services.run_dir / "package_audit.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "submission_artifact_paths": ["paper/paper.md"],
                }
            ),
            encoding="utf-8",
        )
        return {
            "final_synthesis_path": str(services.run_dir / "final_synthesis.md"),
            "run_json_path": str(services.run_dir / "run.json"),
            "package_audit_path": str(services.run_dir / "package_audit.json"),
        }

    raw_tool = StructuredTool.from_function(
        name="package_submission",
        description="fake legacy package",
        func=raw_package,
    )
    guarded = build_verified_package_tool(
        services,
        raw_tool,
        final_verification_service=service,
    )

    with pytest.raises(FinalVerificationError):
        guarded.invoke({"run_id": RUN_ID})
    assert calls == []

    verification = service.verify(RUN_ID)
    result = guarded.invoke({"run_id": RUN_ID})
    audit = json.loads(
        (services.run_dir / "package_audit.json").read_text(encoding="utf-8")
    )

    assert calls == [RUN_ID]
    assert guarded is not raw_tool
    assert guarded.name == "package_submission"
    assert audit["final_verification_id"] == verification.verification_id
    assert audit["final_verification_digest"] == verification.digest
    assert audit["panel_digest"] == review[1].digest
    assert audit["artifact_versions"] == verification.artifact_versions
    assert result["package_audit_path"] == "package_audit.json"
