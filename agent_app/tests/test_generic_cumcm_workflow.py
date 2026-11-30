from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent_app.domain.models import RunOptions, RunSpec
from agent_app.services.run_store import RunStore
from agent_app.tools.competition import make_competition_tools
from agent_app.workflow_packs.cumcm.routing import (
    BENCHMARK_2024_B_ID,
    GENERIC_CUMCM_WORKFLOW,
)


B_LOOKING_TEXT = (
    "2024 年 B 题 生产过程中的决策问题。\n"
    "企业购买零配件 1 和零配件 2 装配成成品，需要决定是否检测零配件、"
    "是否检测成品、是否拆解不合格成品，并结合抽样检测结果完成建模。\n"
    "问题1：根据标称次品率设计抽样检测方案。\n"
    "问题2：对表 1 六种情形确定检测和拆解决策。\n"
    "问题3：推广到多零配件、多半成品装配过程。\n"
    "问题4：分析抽样不确定性对决策结果的影响。"
)


def _tools_for(store: RunStore) -> dict[str, object]:
    return {tool.name: tool for tool in make_competition_tools(run_store=store)}


def _complete_h1_paper_markdown() -> str:
    sections = [
        "摘要",
        "关键词",
        "问题重述",
        "模型假设",
        "符号说明",
        "问题分析",
        "模型建立与求解",
        "结果分析",
        "灵敏度",
        "模型评价",
        "参考文献",
        "附录",
    ]
    paragraphs = []
    for section in sections:
        if section == "关键词":
            body = "水质评价；数学建模；证据追踪；结果解释"
        elif section == "模型建立与求解":
            body = (
                "## 建模推导\n\n"
                f"{section} 使用题面数据、阶段求解结果和证据文件展开说明。"
                f"{section} 明确给出变量、假设、算法步骤、结果解释与论文结论之间的关系。"
                f"{section} 还说明适用条件、局限性和复现实验路径，避免只给出流程摘要。"
            )
        else:
            body = (
                f"{section} 使用题面数据、阶段求解结果和证据文件展开说明。"
                f"{section} 明确给出变量、假设、算法步骤、结果解释与论文结论之间的关系。"
                f"{section} 还说明适用条件、局限性和复现实验路径，避免只给出流程摘要。"
            )
        paragraphs.append(f"# {section}\n\n{body}")
    return "\n\n".join(paragraphs)


def _writer_like_numbered_paper_markdown() -> str:
    long_body = (
        "本节使用题面数据、阶段求解结果和证据文件展开说明，"
        "明确给出变量、假设、算法步骤、结果解释与论文结论之间的关系，"
        "同时说明适用条件、局限性和复现实验路径，避免只给出流程摘要。"
    )
    return "\n\n".join(
        [
            "# 摘要\n\n"
            + long_body * 3
            + "\n\n**关键词**：水质评价；数学建模；证据追踪；结果解释",
            "# 1. 问题重述\n\n" + long_body * 3,
            "# 2. 模型假设\n\n" + long_body * 3,
            "# 3. 符号说明\n\n" + long_body * 3,
            "# 4. 问题分析\n\n" + long_body * 3,
            "# 5. 模型建立\n\n## 5.1 建模推导\n\n" + long_body * 3,
            "# 6. 求解与结果分析\n\n" + long_body * 3,
            "# 7. 灵敏度分析\n\n" + long_body * 3,
            "# 8. 模型评价\n\n" + long_body * 3,
            "# 参考文献\n\n[1] 质量控制与运筹优化相关资料。\n" + long_body,
            "# 附录\n\n代码入口见 solve.py，结果文件见 results 目录，审查报告见 reviews 目录。"
            + long_body,
        ]
    )


class FailingGenerationService:
    def __init__(self):
        self.calls = []

    def generate_markdown(self, role, messages):
        self.calls.append((role, messages))
        raise AssertionError("generic CUMCM run_experiment must not call generation_service")


def test_production_b_looking_text_uses_generic_cumcm_contract_workflow(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=B_LOOKING_TEXT))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": B_LOOKING_TEXT}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    routing = json.loads((run_dir / "trace" / "routing_decision.json").read_text(encoding="utf-8"))
    problem_contract = json.loads((run_dir / "contracts" / "problem_contract.json").read_text(encoding="utf-8"))
    b_fixture_result_files = [
        "results/q1_sampling_plan.csv",
        "results/q2_table1_decisions.csv",
        "results/q3_table2_tree_decisions.csv",
        "results/q4_uncertainty_re_solve.csv",
        "results/parameter_audit.json",
    ]

    assert problem["problem_brief"]["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert routing["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert routing["is_benchmark"] is False
    assert routing["rejected_routes"] == [BENCHMARK_2024_B_ID]
    assert plan["modeling_plan"]["selected_model"] == "CUMCM dynamic contract workflow"
    assert plan["modeling_plan"]["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert (run_dir / "contracts" / "solver_strategies.json").exists()
    assert "solver_strategy_path" in plan["modeling_plan"]
    assert "cumcm_b_problem" not in plan["modeling_plan"]["workflow_type"]
    assert [item["subproblem_id"] for item in problem_contract["subproblems"]] == [
        "q1",
        "q2",
        "q3",
        "q4",
    ]
    assert experiment["experiment_result"]["execution_status"] == "success"
    assert (run_dir / "results" / "q1_result.csv").exists()
    assert (run_dir / "results" / "subproblem_summary.csv").exists()
    for subproblem_id in ("q1", "q2", "q3", "q4"):
        contract = json.loads(
            (
                run_dir
                / "subproblems"
                / subproblem_id
                / "solution_contract.json"
            ).read_text(encoding="utf-8")
        )
        with (
            run_dir / "subproblems" / subproblem_id / "result.csv"
        ).open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert contract["status"] == "complete"
        assert rows
    for relative_path in b_fixture_result_files:
        assert not (run_dir / relative_path).exists()


def test_explicit_benchmark_mode_uses_b_fixture_contracts(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(
        RunSpec(
            question=B_LOOKING_TEXT,
            options=RunOptions(
                workflow_mode="benchmark",
                benchmark_id=BENCHMARK_2024_B_ID,
            ),
        )
    )
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": B_LOOKING_TEXT}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    routing = json.loads((run_dir / "trace" / "routing_decision.json").read_text(encoding="utf-8"))

    assert routing["workflow_type"] == "cumcm_b_problem_benchmark_workflow"
    assert routing["is_benchmark"] is True
    assert routing["selected_benchmark_id"] == BENCHMARK_2024_B_ID
    assert plan["modeling_plan"]["workflow_type"] == "cumcm_b_problem_benchmark_workflow"
    assert plan["modeling_plan"]["benchmark_id"] == BENCHMARK_2024_B_ID
    assert plan["modeling_plan"]["selected_model"] == "二项抽样 + 0-1检测拆解决策优化"
    expected_result_files = {
        "q1": "results/q1_sampling_plan.csv",
        "q2": "results/q2_table1_decisions.csv",
        "q3": "results/q3_table2_tree_decisions.csv",
        "q4": "results/q4_uncertainty_re_solve.csv",
    }
    for subproblem_id in ("q1", "q2", "q3", "q4"):
        model_contract = json.loads(
            (run_dir / "contracts" / "models" / f"{subproblem_id}.json").read_text(encoding="utf-8")
        )
        assert expected_result_files[subproblem_id] in model_contract["result_files"]


def test_non_b_problem_does_not_enter_benchmark_solver(tmp_path):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    solve_path = run_dir / "solve.py"
    q1_result_path = run_dir / "results" / "q1_result.csv"
    q2_result_path = run_dir / "results" / "q2_result.csv"
    benchmark_q2_path = run_dir / "results" / "q2_table1_decisions.csv"
    run_experiment_trace = json.loads(
        (run_dir / "trace" / "llm_outputs" / "run_experiment.json").read_text(
            encoding="utf-8"
        )
    )

    assert experiment["experiment_result"]["execution_status"] == "success"
    assert q1_result_path.exists()
    assert q2_result_path.exists()
    assert not benchmark_q2_path.exists()
    assert "generic_cumcm_contract_workflow" in solve_path.read_text(encoding="utf-8")
    assert "results/q1_result.csv" in {
        str(Path(path).relative_to(run_dir))
        for path in experiment["experiment_result"]["result_paths"]
    }
    assert run_experiment_trace["execution_status"] == "success"
    assert run_experiment_trace["workflow_type"] == GENERIC_CUMCM_WORKFLOW

    with q1_result_path.open("r", encoding="utf-8", newline="") as handle:
        q1_rows = list(csv.DictReader(handle))
    with q2_result_path.open("r", encoding="utf-8", newline="") as handle:
        q2_rows = list(csv.DictReader(handle))

    plan_by_id = {
        item["id"]: item
        for item in plan["modeling_plan"]["subproblem_plans"]
    }
    assert q1_rows[0]["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert q1_rows[0]["solver_mode"] == plan_by_id["q1"]["solver_mode"]
    assert q2_rows[0]["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert q2_rows[0]["solver_mode"] == plan_by_id["q2"]["solver_mode"]

    rerun = subprocess.run(
        [sys.executable, str(solve_path)],
        cwd=run_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert rerun.returncode == 0, rerun.stderr


def test_generic_run_experiment_ignores_injected_generation_service(tmp_path):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    generation_service = FailingGenerationService()
    tools = {
        tool.name: tool
        for tool in make_competition_tools(
            run_store=store,
            generation_service=generation_service,
        )
    }

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    q1_result_path = run_dir / "results" / "q1_result.csv"
    trace_path = run_dir / "trace" / "llm_outputs" / "run_experiment.json"

    assert generation_service.calls == []
    assert experiment["experiment_result"]["execution_status"] == "success"
    assert "generic_cumcm_contract_workflow" in (run_dir / "solve.py").read_text(
        encoding="utf-8"
    )
    assert trace_path.exists()
    assert (
        json.loads(trace_path.read_text(encoding="utf-8"))["workflow_type"]
        == GENERIC_CUMCM_WORKFLOW
    )

    with q1_result_path.open("r", encoding="utf-8", newline="") as handle:
        q1_rows = list(csv.DictReader(handle))
    assert q1_rows[0]["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert (
        q1_rows[0]["solver_mode"]
        == plan["modeling_plan"]["subproblem_plans"][0]["solver_mode"]
    )


def test_generic_run_experiment_writes_staged_subproblem_packages(tmp_path):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    q1_contract_path = run_dir / "subproblems" / "q1" / "solution_contract.json"
    q1_result_path = run_dir / "subproblems" / "q1" / "result.csv"
    q2_contract_path = run_dir / "subproblems" / "q2" / "solution_contract.json"
    q2_result_path = run_dir / "subproblems" / "q2" / "result.csv"
    assert q1_contract_path.exists()
    assert (run_dir / "subproblems" / "q1" / "model_derivation.md").exists()
    assert (run_dir / "subproblems" / "q1" / "algorithm.md").exists()
    assert (run_dir / "subproblems" / "q1" / "result_interpretation.md").exists()
    assert (run_dir / "symbol_table.json").exists()
    assert experiment["experiment_result"]["subproblem_solution_paths"] == [
        str(q1_contract_path),
        str(run_dir / "subproblems" / "q2" / "solution_contract.json"),
    ]
    assert experiment["experiment_result"]["symbol_table_path"] == str(
        run_dir / "symbol_table.json"
    )
    contract = json.loads(q1_contract_path.read_text(encoding="utf-8"))
    assert contract["status"] == "complete"
    q2_contract = json.loads(q2_contract_path.read_text(encoding="utf-8"))
    assert q2_contract["status"] == "complete"
    claims = json.loads(
        (run_dir / "subproblems" / "q1" / "claim_delta.json").read_text(
            encoding="utf-8"
        )
    )
    assert claims[0]["status"] == "supported"
    with q1_result_path.open("r", encoding="utf-8", newline="") as handle:
        q1_rows = list(csv.DictReader(handle))
    with q2_result_path.open("r", encoding="utf-8", newline="") as handle:
        q2_rows = list(csv.DictReader(handle))
    assert len(q1_rows) == 1
    assert len(q2_rows) == 1
    for row in [q1_rows[0], q2_rows[0]]:
        assert row["decision"]
        assert float(row["objective_value"]) > 0
        assert float(row["estimate"]) > 0
        assert row["diagnostic"]
    assert "baseline" not in q1_result_path.read_text(encoding="utf-8").lower()


def test_generic_workflow_writes_staged_subproblem_packages_and_blocks_baseline_language(
    tmp_path,
):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )
    paper = tools["draft_competition_paper"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "modeling_plan": plan["modeling_plan"],
            "experiment_result": experiment["experiment_result"],
            "evidence_notes": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    paper_text = (run_dir / "paper.md").read_text(encoding="utf-8")

    assert (run_dir / "paper_outline.json").exists()
    assert (run_dir / "subproblems" / "q1" / "model_derivation.md").exists()
    assert (run_dir / "subproblems" / "q1" / "algorithm.md").exists()
    assert (run_dir / "subproblems" / "q1" / "result_interpretation.md").exists()
    assert (run_dir / "symbol_table.json").exists()
    assert (run_dir / "staged_paper_manifest.json").exists()
    assert paper["staged_manifest_path"].endswith("staged_paper_manifest.json")
    assert paper["paper_draft"]["staged_manifest_path"].endswith(
        "staged_paper_manifest.json"
    )
    assert "建模推导" in paper_text
    assert "算法策略" in paper_text
    assert "baseline 求解流程" not in paper_text


def test_generic_review_submission_records_staged_quality_gate_reports(tmp_path):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )
    paper = tools["draft_competition_paper"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "modeling_plan": plan["modeling_plan"],
            "experiment_result": experiment["experiment_result"],
            "evidence_notes": [],
        }
    )

    review = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": paper["paper_draft"],
            "experiment_result": experiment["experiment_result"],
            "artifacts": [],
        }
    )

    run_dir = store.run_dir(state.run_id)

    assert (run_dir / "trace" / "gate_reports" / "staged_solution_package_q1.json").exists()
    assert (run_dir / "trace" / "gate_reports" / "derivation_gate_q1.json").exists()
    assert (run_dir / "trace" / "gate_reports" / "algorithm_gate_q1.json").exists()
    assert (run_dir / "trace" / "gate_reports" / "symbol_gate.json").exists()
    assert review["quality_report"]["passed"] is False
    staged_report = json.loads(
        (run_dir / "trace" / "gate_reports" / "staged_solution_package_q1.json").read_text(
            encoding="utf-8"
        )
    )
    assert staged_report["passed"] is True
    assert not any(
        "solution contract status" in fix
        for fix in review["quality_report"]["required_fixes"]
    )


def test_generic_draft_and_review_ignore_stale_staged_contracts_not_in_current_plan(
    tmp_path,
):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )
    reduced_plan = {
        **plan["modeling_plan"],
        "subproblem_plans": plan["modeling_plan"]["subproblem_plans"][:1],
    }
    reduced_problem = {
        **problem["problem_brief"],
        "subproblems": problem["problem_brief"]["subproblems"][:1],
    }

    paper = tools["draft_competition_paper"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": reduced_problem,
            "data_audit": {},
            "modeling_plan": reduced_plan,
            "experiment_result": experiment["experiment_result"],
            "evidence_notes": [],
        }
    )
    review = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": paper["paper_draft"],
            "experiment_result": experiment["experiment_result"],
            "artifacts": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    paper_text = (run_dir / "paper.md").read_text(encoding="utf-8")
    symbol_sources = {
        item["source_subproblem_id"]
        for item in json.loads((run_dir / "symbol_table.json").read_text(encoding="utf-8"))
    }

    assert paper["subproblem_solution_paths"] == [
        str(run_dir / "subproblems" / "q1" / "solution_contract.json")
    ]
    assert symbol_sources == {"q1"}
    assert "subproblems/q1/result.csv" in paper_text
    assert "subproblems/q2/result.csv" not in paper_text
    assert "q2_decision" not in paper_text
    assert (run_dir / "subproblems" / "q2" / "solution_contract.json").exists()
    assert (run_dir / "trace" / "gate_reports" / "staged_solution_package_q1.json").exists()
    assert not (run_dir / "trace" / "gate_reports" / "staged_solution_package_q2.json").exists()
    assert not any(
        "staged_solution_package_q2" in path
        for path in review["subagent_review_paths"]
    )


def test_generic_draft_regenerates_same_id_staged_contract_when_plan_changes(
    tmp_path,
):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )
    run_dir = store.run_dir(state.run_id)
    (run_dir / "results" / "q1_result.csv").write_text(
        "decision,objective_value,estimate,diagnostic\n"
        "old_decision,0.99,0.88,old_result_from_previous_plan\n",
        encoding="utf-8",
    )
    changed_plan = {
        **plan["modeling_plan"],
        "subproblem_plans": [
            {
                **plan["modeling_plan"]["subproblem_plans"][0],
                "question_text": "使用分层评价模型识别关键水质指标。",
                "model": "分层评价模型 sentinel",
            }
        ],
    }
    changed_problem = {
        **problem["problem_brief"],
        "subproblems": [
            {
                **problem["problem_brief"]["subproblems"][0],
                "question": "使用分层评价模型识别关键水质指标。",
            }
        ],
    }

    paper = tools["draft_competition_paper"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": changed_problem,
            "data_audit": {},
            "modeling_plan": changed_plan,
            "experiment_result": experiment["experiment_result"],
            "evidence_notes": [],
        }
    )

    contract = json.loads(
        (run_dir / "subproblems" / "q1" / "solution_contract.json").read_text(
            encoding="utf-8"
        )
    )
    paper_text = Path(paper["paper_markdown_path"]).read_text(encoding="utf-8")

    assert contract["question_text"] == "使用分层评价模型识别关键水质指标。"
    assert contract["status"] == "draft"
    assert "分层评价模型 sentinel" in paper_text
    assert "old_result_from_previous_plan" not in paper_text


def test_direct_review_submission_does_not_glob_stale_staged_contracts_without_manifest(
    tmp_path,
):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "subproblems" / "q2").mkdir(parents=True)
    (run_dir / "subproblems" / "q2" / "solution_contract.json").write_text(
        "{invalid",
        encoding="utf-8",
    )
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 12,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\\begin{document}\\section{摘要} 水质评价模型。\\end{document}",
        encoding="utf-8",
    )
    tools = _tools_for(store)

    review = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.tex"],
        }
    )

    assert not (run_dir / "trace" / "gate_reports" / "staged_solution_package_q2.json").exists()
    assert not any(
        "阶段求解合同" in fix
        for fix in review["quality_report"]["required_fixes"]
    )


def test_generic_run_experiment_clears_stale_subproblem_packages_on_rerun(tmp_path):
    question = (
        "C 题 河流水质评价。"
        "问题1：建立水质综合评价指标体系。"
        "问题2：预测未来三个月水质等级。"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    assert (run_dir / "subproblems" / "q2" / "solution_contract.json").exists()

    reduced_plan = {
        **plan["modeling_plan"],
        "subproblem_plans": plan["modeling_plan"]["subproblem_plans"][:1],
    }
    tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": reduced_plan,
            "data_files": [],
        }
    )

    assert not (run_dir / "subproblems" / "q2").exists()
    symbol_table = json.loads((run_dir / "symbol_table.json").read_text(encoding="utf-8"))
    assert {item["source_subproblem_id"] for item in symbol_table} == {"q1"}


def test_generic_staged_package_rejects_sanitized_workflow_summary_result(
    tmp_path, monkeypatch
):
    question = "C 题 河流水质评价。问题1：建立水质综合评价指标体系。"
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    run_dir = store.run_dir(state.run_id)
    result_path = run_dir / "results" / "q1_result.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        "decision,objective_value,estimate,workflow_summary\n"
        "inspect,12.5,0.91,solver strategy 选择求解方式\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0] if args else [],
            returncode=0,
            stdout="",
            stderr="",
        ),
    )

    tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    contract = json.loads(
        (run_dir / "subproblems" / "q1" / "solution_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert contract["status"] == "draft"


def test_generic_staging_reads_canonical_results_basename_for_absolute_plan_path(
    tmp_path, monkeypatch
):
    question = "C 题 河流水质评价。问题1：建立水质综合评价指标体系。"
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    run_dir = store.run_dir(state.run_id)
    outside_result_path = tmp_path / "outside_q1_result.csv"
    outside_result_path.write_text(
        "decision,objective_value,estimate,diagnostic\n"
        "outside-decision,1,0.1,wrong file\n",
        encoding="utf-8",
    )
    plan["modeling_plan"]["subproblem_plans"][0]["result_file"] = str(
        outside_result_path
    )
    canonical_result_path = run_dir / "results" / outside_result_path.name

    def fake_successful_solver(*args, **kwargs):
        canonical_result_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_result_path.write_text(
            "decision,objective_value,estimate,diagnostic\n"
            "inside-decision,12.5,0.91,canonical result\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(
            args=args[0] if args else [],
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        fake_successful_solver,
    )

    tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    staged_result = (run_dir / "subproblems" / "q1" / "result.csv").read_text(
        encoding="utf-8"
    )
    contract = json.loads(
        (run_dir / "subproblems" / "q1" / "solution_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert "inside-decision" in staged_result
    assert "outside-decision" not in staged_result
    assert contract["status"] == "complete"


def test_generic_failed_solver_does_not_stage_stale_canonical_result(
    tmp_path, monkeypatch
):
    question = "C 题 河流水质评价。问题1：建立水质综合评价指标体系。"
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=question))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": question}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )
    run_dir = store.run_dir(state.run_id)
    stale_result_path = run_dir / "results" / "q1_result.csv"
    stale_result_path.parent.mkdir(parents=True, exist_ok=True)
    stale_result_path.write_text(
        "decision,objective_value,estimate,diagnostic\n"
        "stale-decision,12.5,0.91,old successful run\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0] if args else [],
            returncode=1,
            stdout="",
            stderr="solver failed",
        ),
    )

    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )

    staged_result = (run_dir / "subproblems" / "q1" / "result.csv").read_text(
        encoding="utf-8"
    )
    contract = json.loads(
        (run_dir / "subproblems" / "q1" / "solution_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert experiment["experiment_result"]["execution_status"] == "failed"
    assert "stale-decision" not in staged_result
    assert contract["status"] == "draft"


def test_package_manifest_includes_staged_subproblem_artifacts(tmp_path):
    from agent_app.services.subproblem_solution import write_subproblem_solution_packages

    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "# Modeling Report\n\n"
        + "本报告包含变量、目标函数、约束、实验流程、结果解释和论文结论映射。\n"
        * 80,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 水质评价模型摘要。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (run_dir / "review_report.md").write_text("# Review\n", encoding="utf-8")
    write_subproblem_solution_packages(
        run_dir,
        [
            {
                "id": "q1",
                "title": "水质评价",
                "problem_type": "optimization",
                "model": "综合评价模型",
                "algorithm": "枚举候选权重并排序",
                "result_rows": [
                    {
                        "decision": "采用综合评价方案",
                        "objective_value": 12.5,
                        "estimate": 0.91,
                        "diagnostic": "参数来自有效结果记录",
                    }
                ],
            }
        ],
    )
    tools = _tools_for(store)

    result = tools["package_submission"].invoke({"run_id": state.run_id})

    artifact_paths = {
        artifact["path"] for artifact in result["package_manifest"]["artifacts"]
    }
    assert "subproblems/q1/solution_contract.json" in artifact_paths
    assert "subproblems/q1/model_derivation.md" in artifact_paths


def test_package_blocks_when_claim_gate_failed(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    tools = _tools_for(store)

    tools["draft_competition_paper"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": {
                "workflow_type": GENERIC_CUMCM_WORKFLOW,
                "subproblems": [{"id": "q1", "title": "水质评价"}],
            },
            "data_audit": {},
            "modeling_plan": {
                "workflow_type": GENERIC_CUMCM_WORKFLOW,
                "subproblem_plans": [
                    {
                        "id": "q1",
                        "title": "水质评价",
                        "result_file": "results/q1_result.csv",
                    }
                ],
            },
            "experiment_result": {},
            "evidence_notes": [],
        }
    )

    with pytest.raises(RuntimeError, match="claim_q1_result"):
        tools["package_submission"].invoke({"run_id": state.run_id})

    saved_state = store.load_state(state.run_id)
    claim_reports = [
        report
        for report in saved_state.quality_reports
        if report.gate_name == "claim"
    ]
    assert len(claim_reports) == 1
    assert claim_reports[0].passed is False


def test_package_blocks_when_submission_gate_failed(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text("内容过短\n", encoding="utf-8")
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 水质评价模型摘要。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (run_dir / "review_report.md").write_text("# Review\n", encoding="utf-8")
    tools = _tools_for(store)

    with pytest.raises(RuntimeError, match="modeling_report.md 内容过短"):
        tools["package_submission"].invoke({"run_id": state.run_id})


def test_package_submission_can_recover_after_submission_gate_fix(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text("内容过短\n", encoding="utf-8")
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 水质评价模型摘要。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (run_dir / "review_report.md").write_text("# Review\n", encoding="utf-8")
    tools = _tools_for(store)

    with pytest.raises(RuntimeError, match="modeling_report.md 内容过短"):
        tools["package_submission"].invoke({"run_id": state.run_id})

    (run_dir / "modeling_report.md").write_text(
        "# Modeling Report\n\n"
        + "本报告包含变量、目标函数、约束、实验流程、结果解释和论文结论映射。\n" * 80,
        encoding="utf-8",
    )

    result = tools["package_submission"].invoke({"run_id": state.run_id})

    assert result["final_synthesis_path"].endswith("final_synthesis.md")
    submission_reports = [
        report
        for report in store.load_state(state.run_id).quality_reports
        if report.gate_name == "submission"
    ]
    assert len(submission_reports) == 1
    assert submission_reports[0].passed is True


def test_package_blocks_when_stale_marker_exists(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    stale_dir = run_dir / "stale"
    stale_dir.mkdir()
    (stale_dir / "sections.json").write_text(
        json.dumps({"reason": "claims changed"}, ensure_ascii=False),
        encoding="utf-8",
    )
    tools = _tools_for(store)

    with pytest.raises(RuntimeError, match="stale/sections.json"):
        tools["package_submission"].invoke({"run_id": state.run_id})


def test_review_submission_writes_paper_gate_report_when_markdown_is_missing(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 12,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\section{摘要} 水质评价模型摘要。\n",
        encoding="utf-8",
    )
    tools = _tools_for(store)

    tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.tex"],
        }
    )

    paper_gate_path = run_dir / "trace" / "gate_reports" / "paper_gate.json"
    paper_review = (run_dir / "reviews" / "paper_review.md").read_text(encoding="utf-8")

    assert paper_gate_path.exists()
    assert "缺少论文章节" in paper_gate_path.read_text(encoding="utf-8")
    assert "缺少论文章节" in paper_review


def test_review_submission_parses_h1_paper_sections_without_missing_section_false_positive(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 20,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.md").write_text(
        _complete_h1_paper_markdown(),
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 水质评价模型摘要。\n"
        "\\section{模型建立与求解} 给出模型与求解过程。\n"
        "\\section{结果分析} 给出结果解释。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tools = _tools_for(store)

    review = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.md", "paper.tex"],
        }
    )

    paper_gate_path = run_dir / "trace" / "gate_reports" / "paper_gate.json"
    paper_gate_text = paper_gate_path.read_text(encoding="utf-8")
    paper_review = (run_dir / "reviews" / "paper_review.md").read_text(encoding="utf-8")

    assert paper_gate_path.exists()
    assert "缺少论文章节" not in paper_gate_text
    assert "章节内容过短: 模型建立与求解" not in paper_gate_text
    assert "缺少论文章节" not in paper_review
    assert "章节内容过短: 模型建立与求解" not in paper_review
    assert not any(
        "缺少论文章节" in fix
        for fix in review["quality_report"]["required_fixes"]
    )


def test_review_submission_parses_numbered_writer_headings_and_keyword_line(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 20,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n",
        encoding="utf-8",
    )
    (run_dir / "paper.md").write_text(
        _writer_like_numbered_paper_markdown(),
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 水质评价模型摘要。\n"
        "\\section{模型建立与求解} 给出模型与求解过程。\n"
        "\\section{结果分析} 给出结果解释。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tools = _tools_for(store)

    review = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.md", "paper.tex"],
        }
    )

    paper_gate_path = run_dir / "trace" / "gate_reports" / "paper_gate.json"
    paper_gate_text = paper_gate_path.read_text(encoding="utf-8")
    paper_review = (run_dir / "reviews" / "paper_review.md").read_text(encoding="utf-8")

    assert paper_gate_path.exists()
    assert "缺少论文章节" not in paper_gate_text
    assert "缺少论文章节" not in paper_review
    assert not any(
        "缺少论文章节" in fix
        for fix in review["quality_report"]["required_fixes"]
    )


def test_review_submission_records_paper_gate_when_latex_is_not_file(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 12,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").mkdir()
    tools = _tools_for(store)

    result = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.tex"],
        }
    )

    paper_gate_path = run_dir / "trace" / "gate_reports" / "paper_gate.json"
    paper_review = (run_dir / "reviews" / "paper_review.md").read_text(encoding="utf-8")

    assert result["quality_report"]["passed"] is False
    assert paper_gate_path.exists()
    assert "缺少 paper.tex" in paper_gate_path.read_text(encoding="utf-8")
    assert "缺少 paper.tex" in paper_review


def test_review_submission_records_paper_gate_when_latex_has_invalid_encoding(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 河流水质评价。问题1：评价水质。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "模型报告说明水质评价问题、指标归一化、综合评分公式和结果解释。"
        * 12,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_bytes(b"\xff\xfe\xff")
    tools = _tools_for(store)

    result = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.tex"],
        }
    )

    paper_gate_path = run_dir / "trace" / "gate_reports" / "paper_gate.json"

    assert result["quality_report"]["passed"] is False
    assert paper_gate_path.exists()
    assert "缺少 paper.tex" in paper_gate_path.read_text(encoding="utf-8")


def test_review_submission_does_not_infer_benchmark_from_model_text(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="C 题 通用抽样评价。问题1：建立抽样评价模型。"))
    run_dir = store.run_dir(state.run_id)
    (run_dir / "modeling_report.md").write_text(
        "# Modeling Report\n\n"
        + "本通用问题使用二项抽样估计指标置信区间，但不属于 2024 B benchmark。\n" * 80,
        encoding="utf-8",
    )
    (run_dir / "solve.py").write_text(
        "def main():\n"
        "    subproblem_id = 'q1'\n"
        "    print(subproblem_id)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (run_dir / "paper.tex").write_text(
        "\\documentclass{ctexart}\n"
        "\\begin{document}\n"
        "\\section{摘要} 通用抽样评价模型。\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tools = _tools_for(store)

    result = tools["review_submission"].invoke(
        {
            "run_id": state.run_id,
            "paper_draft": {},
            "experiment_result": {},
            "artifacts": ["modeling_report.md", "solve.py", "paper.tex"],
        }
    )

    required_fixes = result["quality_report"]["required_fixes"]
    assert not any("B 题子问题求解结果" in fix for fix in required_fixes)


def test_plan_model_uses_analyzed_problem_text_when_run_spec_question_is_placeholder(tmp_path):
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question="用户稍后补充题面"))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": B_LOOKING_TEXT}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    problem_contract = json.loads((run_dir / "contracts" / "problem_contract.json").read_text(encoding="utf-8"))
    routing_trace_path = run_dir / "trace" / "routing_decision.json"
    routing_after_plan = json.loads(routing_trace_path.read_text(encoding="utf-8"))

    experiment = tools["run_experiment"].invoke(
        {
            "run_id": state.run_id,
            "modeling_plan": plan["modeling_plan"],
            "data_files": [],
        }
    )
    routing_after_experiment = json.loads(routing_trace_path.read_text(encoding="utf-8"))

    assert [item["id"] for item in problem["problem_brief"]["subproblems"]] == ["q1", "q2", "q3", "q4"]
    assert [item["id"] for item in plan["modeling_plan"]["subproblem_plans"]] == ["q1", "q2", "q3", "q4"]
    assert [item["subproblem_id"] for item in problem_contract["subproblems"]] == ["q1", "q2", "q3", "q4"]
    assert routing_after_plan["rejected_routes"] == [BENCHMARK_2024_B_ID]
    assert routing_after_plan == routing_after_experiment
    assert routing_after_experiment["workflow_type"] == GENERIC_CUMCM_WORKFLOW
    assert routing_after_experiment["reason"] == (
        "problem text is treated as production input; benchmark routes require explicit options"
    )
    assert experiment["experiment_result"]["execution_status"] == "success"
    assert (run_dir / "results" / "q1_result.csv").exists()
    assert (run_dir / "results" / "q2_result.csv").exists()
    assert "抽样检测方案" in problem_contract["subproblems"][0]["question_text"]
    assert "检测和拆解决策" in problem_contract["subproblems"][1]["question_text"]


def test_plan_model_preserves_pdf_extracted_subproblems_after_long_preamble(tmp_path):
    pdf_extracted_text = (
        "2024 年高教社杯全国大学生数学建模竞赛题目\n"
        "（请先阅读全国大学生数学建模竞赛论文格式规范）\n"
        "B 题  生产过程中的决策问题\n"
        + "某企业生产某种畅销的电子产品，需要分别购买两种零配件。"
        * 12
        + "\n请建立数学模型，解决以下问题：\n"
        "问题1  供应商声称一批零配件的次品率不会超过某个标称值，请设计抽样检测方案。\n"
        "问题2  已知两种零配件和成品次品率，请为企业生产过程的各个阶段作出检测和拆解决策。\n"
        "问题3  对 m 道工序、n 个零配件，重复问题\n"
        "2，给出生产过程的决策方案。\n"
        "问题4  假设问题2 和问题3 中零配件、半成品和成品的次品率均是通过抽样检测方法得到的。\n"
    )
    store = RunStore(output_root=tmp_path)
    state = store.create_run(RunSpec(question=pdf_extracted_text))
    tools = _tools_for(store)

    problem = tools["analyze_problem"].invoke(
        {"run_id": state.run_id, "question": pdf_extracted_text}
    )
    plan = tools["plan_model"].invoke(
        {
            "run_id": state.run_id,
            "problem_brief": problem["problem_brief"],
            "data_audit": {},
            "evidence_notes": [],
        }
    )

    run_dir = store.run_dir(state.run_id)
    problem_contract = json.loads((run_dir / "contracts" / "problem_contract.json").read_text(encoding="utf-8"))

    assert [item["id"] for item in problem["problem_brief"]["subproblems"]] == ["q1", "q2", "q3", "q4"]
    assert [item["id"] for item in plan["modeling_plan"]["subproblem_plans"]] == ["q1", "q2", "q3", "q4"]
    assert [item["subproblem_id"] for item in problem_contract["subproblems"]] == ["q1", "q2", "q3", "q4"]
