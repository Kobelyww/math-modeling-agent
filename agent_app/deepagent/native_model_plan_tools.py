from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

from agent_app.deepagent.native_task_leases import current_task_id
from agent_app.domain.contracts import ExperimentContract, ModelContract, ProblemContract
from agent_app.domain.serialization import from_json_dict, to_json_dict
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import NewRunEvent


class _NativeModelPlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(min_length=1)
    problem_brief: dict[str, Any]
    data_audit: dict[str, Any]
    evidence_notes: list[str]


class _NativeModelGoalDraftInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(min_length=1)
    goal_id: str = Field(min_length=1)
    goal_plan: dict[str, Any]


class _FocusedRepairSubmissionError(ValueError):
    pass


def build_native_model_goal_draft_tool(services: RuntimeServices) -> BaseTool:
    def draft_model_goal(
        run_id: str,
        goal_id: str,
        goal_plan: dict[str, Any],
    ) -> dict[str, Any]:
        if run_id != services.run_id:
            raise ValueError("run_id does not match the active run")
        graph = services.goal_graph_store.current(run_id)
        if graph is None:
            raise ValueError("model goal drafting requires a current GoalGraph")
        nodes = {node.goal_id: node for node in graph.nodes}
        if goal_id not in nodes:
            raise ValueError(f"unknown GoalGraph goal_id: {goal_id}")
        if goal_plan.get("id") != goal_id:
            raise ValueError("goal_plan.id must match goal_id")
        try:
            normalized = _validate_plan_item(goal_plan, nodes[goal_id])
        except ValueError as exc:
            return {
                "ok": False,
                "code": "invalid_model_goal_draft",
                "goal_id": goal_id,
                "message": str(exc),
                "repairable": True,
                "required_action": (
                    "Repair only this goal_plan schema and call "
                    "draft_model_goal again."
                ),
            }
        relative_path = Path("contracts") / "model_plan_drafts" / f"{goal_id}.json"
        _write_json(
            services.run_dir / relative_path,
            {
                "goal_graph_digest": graph.digest,
                "goal_plan": normalized,
            },
        )
        event = services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="model_plan.goal_draft_created",
                actor_id="native_model_goal_draft_tool",
                payload={
                    "task_id": current_task_id(),
                    "goal_id": goal_id,
                    "goal_graph_digest": graph.digest,
                    "logical_path": relative_path.as_posix(),
                },
            )
        )
        draft_artifact = services.artifact_graph.register_file(
            run_id,
            relative_path,
            "model_plan_goal_draft",
            event.event_id,
            {"goal_id": goal_id, "goal_graph_digest": graph.digest},
        )
        merged = _merge_current_goal_drafts(services, graph)
        brief_artifact = None
        if merged is not None:
            brief_path = Path("model_plan_brief.json")
            _write_json(
                services.run_dir / brief_path,
                {
                    "title": "GoalGraph-bound model plan",
                    "background": "Merged from independently validated goal drafts.",
                    "goal_graph_digest": graph.digest,
                    "subproblems": merged,
                },
            )
            brief_event = services.event_ledger.append(
                NewRunEvent(
                    event_id=f"event_{uuid4().hex}",
                    run_id=run_id,
                    event_type="model_plan.draft_assembled",
                    actor_id="native_model_goal_draft_tool",
                    payload={
                        "goal_graph_digest": graph.digest,
                        "goal_ids": list(graph.topological_order()),
                        "logical_path": brief_path.as_posix(),
                    },
                    causation_id=event.event_id,
                )
            )
            brief_artifact = services.artifact_graph.register_file(
                run_id,
                brief_path,
                "model_plan_draft",
                brief_event.event_id,
                {"goal_graph_digest": graph.digest},
            )
        return {
            "status": "completed",
            "goal_id": goal_id,
            "goal_draft_artifact_id": draft_artifact.artifact_id,
            "model_plan_brief_artifact_id": (
                brief_artifact.artifact_id if brief_artifact is not None else ""
            ),
            "remaining_goal_ids": [
                item
                for item in graph.topological_order()
                if not current_model_goal_draft_matches(services, graph, item)
            ],
        }

    return StructuredTool.from_function(
        name="draft_model_goal",
        description=(
            "Persist one schema-valid mathematical model draft for the exact bound "
            "GoalGraph goal. goal_plan must contain id, dependencies, variables, "
            "parameters, parameter_sources, assumptions, objective_functions, "
            "constraints, formulas, algorithm, limitations, result_columns, "
            "validation_checks, rerun_conditions, experiment_to_conclusion_links, "
            "and rejected_alternatives."
        ),
        func=draft_model_goal,
        args_schema=_NativeModelGoalDraftInput,
    )


def _merge_current_goal_drafts(services: RuntimeServices, graph: Any):
    merged: list[dict[str, Any]] = []
    for goal_id in graph.topological_order():
        if not current_model_goal_draft_matches(services, graph, goal_id):
            return None
        path = services.run_dir / "contracts" / "model_plan_drafts" / f"{goal_id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("goal_graph_digest") != graph.digest:
            return None
        raw_plan = payload.get("goal_plan")
        if not isinstance(raw_plan, Mapping):
            return None
        nodes = {node.goal_id: node for node in graph.nodes}
        merged.append(_validate_plan_item(raw_plan, nodes[goal_id]))
    return merged


def current_model_goal_draft_matches(
    services: RuntimeServices,
    graph: Any,
    goal_id: str,
) -> bool:
    artifact = services.artifact_graph.current(
        services.run_id,
        Path("contracts") / "model_plan_drafts" / f"{goal_id}.json",
    )
    if (
        artifact is None
        or artifact.metadata.get("goal_graph_digest") != graph.digest
    ):
        return False
    path = services.run_dir / "contracts" / "model_plan_drafts" / f"{goal_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_plan = payload.get("goal_plan")
        node = next(item for item in graph.nodes if item.goal_id == goal_id)
        if payload.get("goal_graph_digest") != graph.digest:
            return False
        if not isinstance(raw_plan, Mapping):
            return False
        _validate_plan_item(raw_plan, node)
    except (
        OSError,
        json.JSONDecodeError,
        StopIteration,
        KeyError,
        TypeError,
        ValueError,
    ):
        return False
    return True


def build_native_model_plan_tool(
    services: RuntimeServices,
    raw_plan_tool: BaseTool,
) -> BaseTool:
    if getattr(raw_plan_tool, "name", "") != "plan_model":
        raise ValueError("native model planning requires the raw plan_model tool")

    def plan_model(
        run_id: str,
        problem_brief: dict[str, Any],
        data_audit: dict[str, Any],
        evidence_notes: list[str],
    ) -> dict[str, Any]:
        if run_id != services.run_id:
            raise ValueError("run_id does not match the active run")
        graph = services.goal_graph_store.current(run_id)
        if graph is None:
            raise ValueError("native model planning requires a current GoalGraph")
        effective_problem_brief = problem_brief
        try:
            if _has_active_focused_repair(services, graph):
                effective_problem_brief = _merge_focused_repair_submission(
                    services,
                    graph=graph,
                    problem_brief=problem_brief,
                )
            else:
                assembled_goal_drafts = _merge_current_goal_drafts(services, graph)
            if not _has_active_focused_repair(services, graph) and assembled_goal_drafts is not None:
                effective_problem_brief = {
                    "subproblems": assembled_goal_drafts,
                }
            plan_items = _validate_plan_items(effective_problem_brief, graph)
        except _FocusedRepairSubmissionError as exc:
            error_payload = _focused_repair_error_payload(services, graph, exc)
            raise ToolException(
                json.dumps(error_payload, ensure_ascii=False, sort_keys=True)
            ) from exc
        except ValueError as exc:
            error_payload = _invalid_plan_payload(exc, graph)
            repair_artifact = _persist_model_plan_repair_packet(
                services,
                graph=graph,
                problem_brief=problem_brief,
                error_payload=error_payload,
            )
            error_payload["repair_packet_path"] = (
                repair_artifact.logical_path.as_posix()
            )
            error_payload["repair_packet_artifact_id"] = repair_artifact.artifact_id
            raise ToolException(
                json.dumps(error_payload, ensure_ascii=False, sort_keys=True)
            ) from exc
        problem_path = services.run_dir / "contracts" / "problem_contract.json"
        if not problem_path.is_file() or problem_path.is_symlink():
            raise ValueError("native model planning requires a regular problem contract")
        original_problem_bytes = problem_path.read_bytes()
        problem_contract = from_json_dict(
            ProblemContract,
            json.loads(original_problem_bytes.decode("utf-8")),
        )
        legacy_models = _read_contracts(
            services.run_dir / "contracts" / "models",
            graph.topological_order(),
        )
        legacy_experiments = _read_contracts(
            services.run_dir / "contracts" / "experiments",
            graph.topological_order(),
        )
        subproblems = {
            item.subproblem_id: item for item in problem_contract.subproblems
        }
        nodes = {item.goal_id: item for item in graph.nodes}
        model_paths: dict[str, Path] = {}
        experiment_paths: dict[str, Path] = {}
        strategies: dict[str, dict[str, Any]] = {}
        subproblem_plans: list[dict[str, Any]] = []
        for goal_id in graph.topological_order():
            item = plan_items[goal_id]
            node = nodes[goal_id]
            legacy_model = legacy_models.get(goal_id, {})
            legacy_experiment = legacy_experiments.get(goal_id, {})
            result_file = (
                node.expected_artifacts[0].as_posix()
                if node.expected_artifacts
                else f"results/{goal_id}_result.csv"
            )
            links = list(item["experiment_to_conclusion_links"])
            model = ModelContract(
                subproblem_id=goal_id,
                variables=dict(item["variables"]),
                parameters=dict(item["parameters"]),
                parameter_sources=dict(item["parameter_sources"]),
                assumptions=list(item["assumptions"]),
                objective_functions=list(item["objective_functions"]),
                constraints=list(item["constraints"]),
                algorithm=item["algorithm"],
                formulas=list(item["formulas"]),
                limitations=list(item["limitations"]),
                result_files=[result_file],
                experiment_to_claim_links=links,
                knowledge_index_version=_string(
                    legacy_model.get("knowledge_index_version")
                ),
                retrieved_card_ids=_string_list(
                    legacy_model.get("retrieved_card_ids")
                ),
                method_selection_rationale=_unique(
                    [
                        *_string_list(
                            legacy_model.get("method_selection_rationale")
                        ),
                        f"Structured plan selected: {item['algorithm']}",
                    ]
                ),
                rejected_alternatives=_unique(
                    [
                        *_string_list(legacy_model.get("rejected_alternatives")),
                        *item["rejected_alternatives"],
                    ]
                ),
            )
            input_files = _input_files_for_goal(
                services,
                subproblems.get(goal_id),
            )
            experiment = ExperimentContract(
                subproblem_id=goal_id,
                entrypoint=Path("subproblems") / goal_id / "solver.py",
                input_files=input_files,
                output_schemas={result_file: list(item["result_columns"])},
                parameter_audit_path=(
                    Path("results") / f"{goal_id}_parameter_audit.json"
                ),
                validation_checks=list(item["validation_checks"]),
                rerun_conditions=list(item["rerun_conditions"]),
                knowledge_index_version=_string(
                    legacy_experiment.get("knowledge_index_version")
                ),
                retrieved_card_ids=_string_list(
                    legacy_experiment.get("retrieved_card_ids")
                ),
                experiment_to_conclusion_links=links,
            )
            model_path = _write_json(
                services.run_dir / "contracts" / "models" / f"{goal_id}.json",
                to_json_dict(model),
            )
            experiment_path = _write_json(
                services.run_dir
                / "contracts"
                / "experiments"
                / f"{goal_id}.json",
                to_json_dict(experiment),
            )
            model_paths[goal_id] = model_path
            experiment_paths[goal_id] = experiment_path
            primary_type = (
                subproblems[goal_id].primary_type.value
                if goal_id in subproblems
                else "analysis"
            )
            strategies[goal_id] = {
                "subproblem_id": goal_id,
                "primary_type": primary_type,
                "mode": "generated_solver",
                "libraries": [],
                "reason": item["algorithm"],
            }
            subproblem_plans.append(
                {
                    "id": goal_id,
                    "title": node.title,
                    "objective": node.objective,
                    "problem_type": primary_type,
                    "dependencies": list(node.dependencies),
                    "model": item["algorithm"],
                    "algorithm": item["algorithm"],
                    "solver_mode": "generated_solver",
                    "result_file": result_file,
                    "formulas": list(item["formulas"]),
                    "validation_checks": list(item["validation_checks"]),
                    "experiment_to_conclusion_links": links,
                }
            )

        solver_strategy_path = _write_json(
            services.run_dir / "contracts" / "solver_strategies.json",
            strategies,
        )
        modeling_plan = {
            "selected_model": "DeepAgent structured mathematical plan",
            "workflow_type": "generic_cumcm_contract_workflow",
            "accepted_goal_graph_digest": graph.digest,
            "accepted_goal_dependencies": {
                goal_id: list(nodes[goal_id].dependencies)
                for goal_id in graph.topological_order()
            },
            "model_contract_paths": {
                key: str(path) for key, path in model_paths.items()
            },
            "experiment_contract_paths": {
                key: str(path) for key, path in experiment_paths.items()
            },
            "solver_strategy_path": str(solver_strategy_path),
            "subproblem_plans": subproblem_plans,
            "candidate_models": _unique(
                [item["algorithm"] for item in plan_items.values()]
            ),
            "evaluation_metrics": _unique(
                [
                    check
                    for item in plan_items.values()
                    for check in item["validation_checks"]
                ]
            ),
            "experiment_conclusion_links": _unique(
                [
                    link
                    for item in plan_items.values()
                    for link in item["experiment_to_conclusion_links"]
                ]
            ),
            "knowledge_index_version": next(
                (
                    version
                    for payload in legacy_models.values()
                    if (version := _string(payload.get("knowledge_index_version")))
                ),
                "",
            ),
            "retrieved_card_ids": _unique(
                [
                    card_id
                    for payload in legacy_models.values()
                    for card_id in _string_list(payload.get("retrieved_card_ids"))
                ]
            ),
        }
        model_plan_path = _write_json(
            services.run_dir / "model_plan.json",
            modeling_plan,
        )
        report_path = services.run_dir / "modeling_report.md"
        _atomic_write_text(
            report_path,
            _modeling_report(graph, plan_items),
        )
        return {
            "modeling_plan": modeling_plan,
            "model_plan_path": str(model_plan_path),
            "modeling_report_path": str(report_path),
            "model_contract_paths": {
                key: str(path) for key, path in model_paths.items()
            },
            "experiment_contract_paths": {
                key: str(path) for key, path in experiment_paths.items()
            },
            "solver_strategy_path": str(solver_strategy_path),
            "knowledge_index_version": modeling_plan["knowledge_index_version"],
            "knowledge_reference_paths": [],
        }

    return StructuredTool.from_function(
        name="plan_model",
        description=(
            "Create goal-specific mathematical model and experiment contracts while "
            "preserving the accepted ProblemContract. Supply exact GoalGraph IDs, "
            "dependencies, variables, equations, algorithms, result columns, checks, "
            "and experiment-to-conclusion links in problem_brief.subproblems. The "
            "variables, parameters, and parameter_sources fields must be nonempty "
            "JSON objects mapping strings to strings; all other collection fields "
            "except root dependencies must be nonempty JSON arrays of strings. For "
            "every goal, parameter_sources keys must exactly equal parameters keys "
            "and result_columns must include subproblem_id."
        ),
        func=plan_model,
        args_schema=_NativeModelPlanInput,
        handle_tool_error=True,
    )


def _validate_plan_items(
    problem_brief: Mapping[str, Any],
    graph: Any,
) -> dict[str, dict[str, Any]]:
    raw_items = problem_brief.get("subproblems")
    if not isinstance(raw_items, list):
        raise ValueError("problem_brief.subproblems must be a list")
    item_ids = [
        item.get("id") if isinstance(item, Mapping) else None for item in raw_items
    ]
    if any(not isinstance(goal_id, str) or not goal_id.strip() for goal_id in item_ids):
        raise ValueError("every structured subproblem requires a nonblank id")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("structured model plan contains duplicate goal IDs")
    graph_ids = {node.goal_id for node in graph.nodes}
    if set(item_ids) != graph_ids:
        raise ValueError("structured model plan must contain the exact accepted goal IDs")
    nodes = {node.goal_id: node for node in graph.nodes}
    normalized: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for raw in raw_items:
        goal_id = raw["id"]
        try:
            normalized[goal_id] = _validate_plan_item(
                raw,
                nodes[goal_id],
            )
        except ValueError as exc:
            errors.append(f"{goal_id}: {exc}")
    if errors:
        raise ValueError("; ".join(errors))
    return normalized


def _merge_focused_repair_submission(
    services: RuntimeServices,
    *,
    graph: Any,
    problem_brief: Mapping[str, Any],
) -> dict[str, Any]:
    raw_items = problem_brief.get("subproblems")
    if not isinstance(raw_items, list):
        return dict(problem_brief)
    graph_ids = {node.goal_id for node in graph.nodes}
    submitted_ids = [
        item.get("id") if isinstance(item, Mapping) else None for item in raw_items
    ]

    packet_path = services.run_dir / "contracts" / "model_plan_repair_packet.json"
    base_path = services.run_dir / "contracts" / ".model_plan_repair_base.json"
    try:
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        base = json.loads(base_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(problem_brief)
    if (
        packet.get("goal_graph_digest") != graph.digest
        or base.get("goal_graph_digest") != graph.digest
    ):
        return dict(problem_brief)
    repair_goal_ids = packet.get("repair_goal_ids")
    if not isinstance(repair_goal_ids, list) or not repair_goal_ids:
        return dict(problem_brief)
    if any(not isinstance(goal_id, str) for goal_id in submitted_ids):
        return dict(problem_brief)
    if len(set(submitted_ids)) != len(submitted_ids):
        raise _FocusedRepairSubmissionError(
            "focused model-plan repair contains duplicate goal IDs"
        )
    submitted_set = set(submitted_ids)
    if not submitted_set:
        raise _FocusedRepairSubmissionError(
            "focused model-plan repair must submit at least one goal"
        )
    unexpected = submitted_set - set(repair_goal_ids)
    if unexpected:
        raise _FocusedRepairSubmissionError(
            "focused model-plan repair submitted goals outside repair_goal_ids: "
            + ", ".join(sorted(unexpected))
        )
    if not submitted_set <= graph_ids:
        raise _FocusedRepairSubmissionError(
            "focused model-plan repair contains unknown goal IDs"
        )

    base_brief = base.get("problem_brief")
    if not isinstance(base_brief, Mapping):
        return dict(problem_brief)
    base_items = base_brief.get("subproblems")
    if not isinstance(base_items, list):
        return dict(problem_brief)
    replacements = {item["id"]: dict(item) for item in raw_items}
    merged = dict(base_brief)
    merged.update(
        {
            key: value
            for key, value in problem_brief.items()
            if key != "subproblems"
        }
    )
    merged["subproblems"] = [
        replacements.get(item.get("id"), dict(item))
        for item in base_items
        if isinstance(item, Mapping)
    ]
    return merged


def _has_active_focused_repair(
    services: RuntimeServices,
    graph: Any,
) -> bool:
    packet_path = services.run_dir / "contracts" / "model_plan_repair_packet.json"
    base_path = services.run_dir / "contracts" / ".model_plan_repair_base.json"
    try:
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        base = json.loads(base_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    repair_goal_ids = packet.get("repair_goal_ids")
    return (
        packet.get("goal_graph_digest") == graph.digest
        and base.get("goal_graph_digest") == graph.digest
        and isinstance(repair_goal_ids, list)
        and bool(repair_goal_ids)
        and all(isinstance(goal_id, str) for goal_id in repair_goal_ids)
    )


def _validate_plan_item(
    raw: Mapping[str, Any],
    node: Any,
) -> dict[str, Any]:
    goal_id = raw["id"]
    errors: list[str] = []

    def collect(key: str, validator, *args, **kwargs):
        try:
            return validator(raw, key, *args, **kwargs)
        except ValueError as exc:
            errors.append(str(exc))
            return None

    dependencies = collect(
        "dependencies", _required_string_list, allow_empty=True
    )
    if dependencies is not None and dependencies != list(node.dependencies):
        errors.append("structured model plan dependencies changed")
    variables = collect("variables", _required_string_mapping)
    parameters = collect("parameters", _required_string_mapping)
    parameter_sources = collect("parameter_sources", _required_string_mapping)
    if parameters is not None and parameter_sources is not None:
        if set(parameter_sources) != set(parameters):
            errors.append("parameter_sources must exactly cover parameters")
    result_columns = collect("result_columns", _required_string_list)
    if result_columns is not None and "subproblem_id" not in result_columns:
        errors.append("result_columns must include subproblem_id")

    normalized = {
        "id": goal_id,
        "dependencies": dependencies,
        "variables": variables,
        "parameters": parameters,
        "parameter_sources": parameter_sources,
        "assumptions": collect("assumptions", _required_string_list),
        "objective_functions": collect("objective_functions", _required_string_list),
        "constraints": collect("constraints", _required_string_list),
        "formulas": collect("formulas", _required_string_list),
        "algorithm": collect("algorithm", _required_string),
        "limitations": collect("limitations", _required_string_list),
        "result_columns": result_columns,
        "validation_checks": collect("validation_checks", _required_string_list),
        "rerun_conditions": collect("rerun_conditions", _required_string_list),
        "experiment_to_conclusion_links": collect(
            "experiment_to_conclusion_links", _required_string_list
        ),
        "rejected_alternatives": collect(
            "rejected_alternatives", _required_string_list
        ),
    }
    if errors:
        raise ValueError("; ".join(errors))
    _validate_semantic_alignment(normalized, node)
    _validate_no_unverified_plan_results(normalized)
    _validate_statistical_consistency(normalized)
    _validate_closed_loop_manufacturing_plan(normalized, node)
    return normalized


_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_CJK_COMMON_BIGRAMS = {
    "问题",
    "给出",
    "进行",
    "根据",
    "具体",
    "以上",
    "以下",
    "这种",
    "以及",
    "如果",
}


def _validate_semantic_alignment(plan: Mapping[str, Any], node: Any) -> None:
    objective = str(getattr(node, "objective", ""))
    if not _CJK_CHAR.search(objective):
        return
    objective_chars = "".join(_CJK_CHAR.findall(objective))
    objective_bigrams = {
        objective_chars[index : index + 2]
        for index in range(len(objective_chars) - 1)
    } - _CJK_COMMON_BIGRAMS
    plan_text = json.dumps(plan, ensure_ascii=False, sort_keys=True)
    plan_chars = "".join(_CJK_CHAR.findall(plan_text))
    plan_bigrams = {
        plan_chars[index : index + 2]
        for index in range(len(plan_chars) - 1)
    }
    shared = sorted(objective_bigrams & plan_bigrams)
    objective_trigrams = {
        objective_chars[index : index + 3]
        for index in range(len(objective_chars) - 2)
    }
    plan_trigrams = {
        plan_chars[index : index + 3]
        for index in range(len(plan_chars) - 2)
    }
    shared_trigrams = objective_trigrams & plan_trigrams
    objective_percentages = set(re.findall(r"\d+(?:\.\d+)?%", objective))
    plan_percentages = set(re.findall(r"\d+(?:\.\d+)?%", plan_text))
    percentages_aligned = (
        not objective_percentages or bool(objective_percentages & plan_percentages)
    )
    if len(shared) < 4 or len(shared_trigrams) < 2 or not percentages_aligned:
        raise ValueError(
            "goal plan is not semantically grounded in the Chinese source objective; "
            "reuse its exact domain terms and material numeric conditions"
        )


def _validate_no_unverified_plan_results(plan: Mapping[str, Any]) -> None:
    links = plan.get("experiment_to_conclusion_links", [])
    for link in links:
        text = str(link)
        has_assignment = bool(
            re.search(r"(?:\b(?:n|k|x|y)\w*|[\u4e00-\u9fff]{1,12})\s*[=*]\s*\d", text)
        )
        claims_completed_result = any(
            marker in text
            for marker in (
                "当n",
                "最优解",
                "基准实验",
                "baseline",
                "solution x",
            )
        )
        if has_assignment and claims_completed_result:
            raise ValueError(
                "experiment_to_conclusion_links must describe evidence relationships "
                "without claiming unverified numerical results during model planning"
            )


def _validate_statistical_consistency(plan: Mapping[str, Any]) -> None:
    plan_text = json.dumps(plan, ensure_ascii=False, sort_keys=True)
    unresolved_markers = ("不对——", "不对--", "待确认", "尚不确定")
    if any(marker in plan_text for marker in unresolved_markers):
        raise ValueError(
            "goal plan contains unresolved self-correction or uncertainty markers"
        )
    has_upper_confidence_bound = any(
        marker in plan_text
        for marker in ("置信上限", "confidence upper bound", "upper confidence bound")
    )
    normalized = (
        plan_text.lower()
        .replace("₀", "0")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace("−", "-")
        .replace("α", "alpha")
    )
    wrong_tail_direction = any(
        re.search(pattern, normalized, flags=re.IGNORECASE | re.DOTALL)
        for pattern in (
            r"p\s*\(\s*x\s*<=.*?(?:p\s*=\s*p0|\|.*?p0).*?\)\s*>=\s*0\.9",
            r"左尾概率.{0,80}>=\s*0\.9",
            r"左尾概率.{0,80}不低于\s*90%",
        )
    )
    if has_upper_confidence_bound and wrong_tail_direction:
        raise ValueError(
            "one-sided upper confidence bound uses the wrong binomial tail "
            "direction; compare the left-tail probability with alpha, not confidence"
        )


def _validate_closed_loop_manufacturing_plan(
    plan: Mapping[str, Any],
    node: Any,
) -> None:
    objective = str(getattr(node, "objective", ""))
    required_domain_terms = ("零配件", "不合格品", "调换", "拆解")
    if not all(term in objective for term in required_domain_terms):
        return

    plan_text = json.dumps(plan, ensure_ascii=False, sort_keys=True)
    if re.search(
        r"成品(?:是否)?检测(?:决策)?\s*=\s*0.{0,80}拆解.{0,40}不影响",
        plan_text,
    ):
        raise ValueError(
            "closed-loop manufacturing plan contradicts the source: returned "
            "defective products still follow the disassembly decision when final "
            "products are not inspected"
        )

    result_columns = {str(item) for item in plan.get("result_columns", [])}
    if not any(
        column == "scenario_id" or "情形编号" in column
        for column in result_columns
    ):
        raise ValueError(
            "closed-loop multi-scenario plan result_columns must include scenario_id"
        )

    algorithm = str(plan.get("algorithm", ""))
    if "16" not in algorithm or not all(
        term in plan_text for term in ("零配件1检测", "零配件2检测", "成品检测", "拆解")
    ):
        raise ValueError(
            "closed-loop two-component plan must enumerate all 16 combinations of "
            "the four binary inspection and disassembly decisions"
        )

    formulas_text = "\n".join(str(item) for item in plan.get("formulas", []))
    if any(
        re.search(pattern, plan_text)
        for pattern in (
            r"拆解回收.{0,30}次品率.{0,20}(?:仍为|等于|同于|同原).{0,20}(?:原|全新|采购)",
            r"回收零配件[12]合格概率.{0,12}(?:=|等于).{0,20}(?:进入装配|全新)",
        )
    ):
        raise ValueError(
            "recovered-component defect probabilities require a conditional posterior; "
            "do not reuse the procurement prior after conditioning on a defective product"
        )
    has_recovery_conditioning = (
        any(term in formulas_text for term in ("条件概率", "贝叶斯", "后验概率"))
        and "成品不合格" in formulas_text
        and "零配件1" in formulas_text
        and "零配件2" in formulas_text
    )
    if not has_recovery_conditioning:
        raise ValueError(
            "closed-loop recovery formulas must condition on the defective-product event "
            "when deriving posterior defect probabilities for both components"
        )
    compact_plan = re.sub(r"\s+", "", plan_text)
    if (
        "p1D=a/P_D" in compact_plan
        and "p2D=b/P_D" in compact_plan
        and "p1D+p2D+p0D=1" in compact_plan
    ):
        raise ValueError(
            "component posterior marginals may overlap when both components are "
            "defective and therefore must not be required to sum to one; retain "
            "p1D and p2D for recovered-component defect rates, and define separate "
            "mutually exclusive cause shares for source attribution"
        )
    distinguishes_reuse = any(term in formulas_text for term in ("回收", "复用"))
    distinguishes_discard = any(term in formulas_text for term in ("丢弃", "报废"))
    distinguishes_repurchase = any(
        term in formulas_text
        for term in ("重新购买", "重新采购", "再购买", "补购", "重新购置")
    )
    if not distinguishes_reuse or not distinguishes_discard or not distinguishes_repurchase:
        raise ValueError(
            "closed-loop cost recursion must distinguish disassembly/reuse from "
            "discarding and repurchasing components"
        )


def _invalid_plan_payload(exc: ValueError, graph: Any) -> dict[str, Any]:
    nodes = {node.goal_id: node for node in graph.nodes}
    ordered_goal_ids = graph.topological_order()
    message = str(exc)
    repair_goal_ids = [
        goal_id for goal_id in ordered_goal_ids if f"{goal_id}:" in message
    ]
    if not repair_goal_ids:
        repair_goal_ids = ordered_goal_ids
    manifest = [
        {
            "id": goal_id,
            "dependencies": list(nodes[goal_id].dependencies),
        }
        for goal_id in ordered_goal_ids
    ]
    return {
        "ok": False,
        "code": "invalid_model_plan",
        "message": message,
        "repair_goal_ids": repair_goal_ids,
        "goal_graph_manifest": manifest,
        "canonical_goal_skeletons": {
            goal_id: _canonical_goal_skeleton(
                goal_id,
                list(nodes[goal_id].dependencies),
            )
            for goal_id in repair_goal_ids
        },
        "required_action": (
            "Repair and submit only repair_goal_ids; plan_model preserves all other "
            "goal objects locally. Copy manifest IDs and dependencies verbatim, "
            "derive parameter_sources from the final parameter keys, and call "
            "plan_model again."
        ),
    }


def _focused_repair_error_payload(
    services: RuntimeServices,
    graph: Any,
    exc: ValueError,
) -> dict[str, Any]:
    packet_path = services.run_dir / "contracts" / "model_plan_repair_packet.json"
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    repair_goal_ids = list(packet["repair_goal_ids"])
    payload = _invalid_plan_payload(exc, graph)
    payload["repair_goal_ids"] = repair_goal_ids
    payload["canonical_goal_skeletons"] = {
        goal_id: packet.get("canonical_goal_skeletons", {}).get(goal_id)
        for goal_id in repair_goal_ids
    }
    artifact = services.artifact_graph.current(
        services.run_id,
        Path("contracts/model_plan_repair_packet.json"),
    )
    payload["repair_packet_path"] = "contracts/model_plan_repair_packet.json"
    if artifact is not None:
        payload["repair_packet_artifact_id"] = artifact.artifact_id
    return payload


def _persist_model_plan_repair_packet(
    services: RuntimeServices,
    *,
    graph: Any,
    problem_brief: Mapping[str, Any],
    error_payload: Mapping[str, Any],
) -> Any:
    relative_path = Path("contracts/model_plan_repair_packet.json")
    repair_goal_ids = list(error_payload["repair_goal_ids"])
    raw_items = problem_brief.get("subproblems")
    repair_goal_objects = (
        [
            dict(item)
            for item in raw_items
            if isinstance(item, Mapping) and item.get("id") in repair_goal_ids
        ]
        if isinstance(raw_items, list)
        else []
    )
    _write_json(
        services.run_dir / "contracts" / ".model_plan_repair_base.json",
        {
            "goal_graph_digest": graph.digest,
            "problem_brief": problem_brief,
        },
    )
    _write_json(
        services.run_dir / relative_path,
        {
            "goal_graph_digest": graph.digest,
            "repair_goal_ids": repair_goal_ids,
            "repair_goal_objects": repair_goal_objects,
            "message": error_payload["message"],
            "goal_graph_manifest": error_payload["goal_graph_manifest"],
            "canonical_goal_skeletons": error_payload[
                "canonical_goal_skeletons"
            ],
        },
    )
    event = services.event_ledger.append(
        NewRunEvent(
            event_id=f"event_{uuid4().hex}",
            run_id=services.run_id,
            event_type="model_plan.repair_packet_created",
            actor_id="native_model_plan_tool",
            payload={
                "task_id": current_task_id(),
                "goal_graph_digest": graph.digest,
                "repair_goal_ids": repair_goal_ids,
                "logical_path": relative_path.as_posix(),
            },
        )
    )
    return services.artifact_graph.register_file(
        services.run_id,
        relative_path,
        "model_plan_repair_packet",
        event.event_id,
        {
            "goal_graph_digest": graph.digest,
            "repair_goal_ids": repair_goal_ids,
        },
    )


def persist_semantic_model_plan_repair_packet(
    services: RuntimeServices,
    *,
    graph: Any,
    repair_goal_ids: Sequence[str],
    message: str,
) -> Any:
    """Persist a focused packet after deterministic semantic verification."""
    nodes = {node.goal_id: node for node in graph.nodes}
    ordered_goal_ids = list(graph.topological_order())
    selected = [goal_id for goal_id in ordered_goal_ids if goal_id in repair_goal_ids]
    if not selected:
        selected = ordered_goal_ids
    models = _read_contracts(
        services.run_dir / "contracts" / "models",
        ordered_goal_ids,
    )
    experiments = _read_contracts(
        services.run_dir / "contracts" / "experiments",
        ordered_goal_ids,
    )
    subproblems = []
    for goal_id in ordered_goal_ids:
        model = models.get(goal_id, {})
        experiment = experiments.get(goal_id, {})
        output_schemas = experiment.get("output_schemas")
        result_columns: list[str] = []
        if isinstance(output_schemas, Mapping) and output_schemas:
            first_columns = next(iter(output_schemas.values()))
            if isinstance(first_columns, list):
                result_columns = [str(item) for item in first_columns]
        subproblems.append(
            {
                "id": goal_id,
                "dependencies": list(nodes[goal_id].dependencies),
                "variables": _mapping_copy(model.get("variables")),
                "parameters": _mapping_copy(model.get("parameters")),
                "parameter_sources": _mapping_copy(
                    model.get("parameter_sources")
                ),
                "assumptions": list(model.get("assumptions") or []),
                "objective_functions": list(
                    model.get("objective_functions") or []
                ),
                "constraints": list(model.get("constraints") or []),
                "formulas": list(model.get("formulas") or []),
                "algorithm": str(model.get("algorithm") or ""),
                "limitations": list(model.get("limitations") or []),
                "result_columns": result_columns,
                "validation_checks": list(
                    experiment.get("validation_checks") or []
                ),
                "rerun_conditions": list(experiment.get("rerun_conditions") or []),
                "experiment_to_conclusion_links": list(
                    experiment.get("experiment_to_conclusion_links") or []
                ),
                "rejected_alternatives": list(
                    model.get("rejected_alternatives") or []
                ),
            }
        )
    error_payload = {
        "message": message,
        "repair_goal_ids": selected,
        "goal_graph_manifest": [
            {
                "id": goal_id,
                "dependencies": list(nodes[goal_id].dependencies),
            }
            for goal_id in ordered_goal_ids
        ],
        "canonical_goal_skeletons": {
            goal_id: _canonical_goal_skeleton(
                goal_id,
                list(nodes[goal_id].dependencies),
            )
            for goal_id in selected
        },
    }
    return _persist_model_plan_repair_packet(
        services,
        graph=graph,
        problem_brief={"subproblems": subproblems},
        error_payload=error_payload,
    )


def _mapping_copy(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _canonical_goal_skeleton(
    goal_id: str,
    dependencies: list[str],
) -> dict[str, Any]:
    return {
        "id": goal_id,
        "dependencies": dependencies,
        "variables": {"<symbol>": "<goal-specific meaning>"},
        "parameters": {"<symbol>": "<goal-specific meaning>"},
        "parameter_sources": {"<same parameter symbol>": "<evidence source>"},
        "assumptions": ["<testable assumption>"],
        "objective_functions": ["<mathematical objective>"],
        "constraints": ["<mathematical constraint>"],
        "formulas": ["<mathematical formula>"],
        "algorithm": "<goal-specific algorithm>",
        "limitations": ["<bounded limitation>"],
        "result_columns": ["subproblem_id", "<result field>"],
        "validation_checks": ["<deterministic validation>"],
        "rerun_conditions": ["<rerun trigger>"],
        "experiment_to_conclusion_links": [
            "<experiment supports, limits, or falsifies a bounded conclusion>"
        ],
        "rejected_alternatives": ["<alternative and rejection reason>"],
    }


def _required_string(value: Mapping[str, Any], key: str) -> str:
    raw = value.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{key} must be a nonblank string")
    return raw.strip()


def _required_string_list(
    value: Mapping[str, Any],
    key: str,
    *,
    allow_empty: bool = False,
) -> list[str]:
    raw = value.get(key)
    if not isinstance(raw, list):
        raise ValueError(f"{key} must be a list")
    items = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{key} must contain nonblank strings")
        items.append(item.strip())
    if not allow_empty and not items:
        raise ValueError(f"{key} must not be empty")
    if len(set(items)) != len(items):
        raise ValueError(f"{key} must contain unique values")
    return items


def _required_string_mapping(
    value: Mapping[str, Any],
    key: str,
) -> dict[str, str]:
    raw = value.get(key)
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{key} must be a nonempty object")
    result = {}
    for raw_key, raw_value in raw.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"{key} keys must be nonblank strings")
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise ValueError(f"{key} values must be nonblank strings")
        result[raw_key.strip()] = raw_value.strip()
    return result


def _input_files_for_goal(
    services: RuntimeServices,
    subproblem: Any,
) -> list[Path]:
    paths = {
        artifact.logical_path
        for artifact in services.artifact_graph.list_current(services.run_id)
        if artifact.logical_path.parts[:2] == ("inputs", "data")
    }
    if subproblem is not None:
        paths.update(subproblem.required_data_files)
    return sorted(paths, key=Path.as_posix)


def _read_contracts(root: Path, goal_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    result = {}
    for goal_id in goal_ids:
        path = root / f"{goal_id}.json"
        if not path.is_file() or path.is_symlink():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            result[goal_id] = payload
    return result


def _modeling_report(graph: Any, items: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        "# Modeling Plan",
        "",
        "## Accepted Goal Topology",
        "",
    ]
    nodes = {node.goal_id: node for node in graph.nodes}
    for goal_id in graph.topological_order():
        node = nodes[goal_id]
        if node.dependencies:
            lines.extend(
                f"- {dependency} -> {goal_id}" for dependency in node.dependencies
            )
        else:
            lines.append(f"- {goal_id}: root")
    lines.extend(["", "## Goal-Specific Models", ""])
    for goal_id in graph.topological_order():
        item = items[goal_id]
        lines.extend(
            [
                f"### {goal_id}: {nodes[goal_id].title}",
                "",
                f"- Algorithm: {item['algorithm']}",
                f"- Objective: {'; '.join(item['objective_functions'])}",
                f"- Variables: {'; '.join(f'{key}: {value}' for key, value in item['variables'].items())}",
                f"- Formulas: {'; '.join(item['formulas'])}",
                f"- Constraints: {'; '.join(item['constraints'])}",
                f"- Assumptions: {'; '.join(item['assumptions'])}",
                f"- Validation: {'; '.join(item['validation_checks'])}",
                f"- Conclusion relation: {'; '.join(item['experiment_to_conclusion_links'])}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _write_json(path: Path, payload: Any) -> Path:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return path


def _atomic_write_text(path: Path, content: str) -> None:
    _atomic_write_bytes(path, content.encode("utf-8"))


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"native model planning refuses symlink output: {path}")
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


__all__ = ["build_native_model_plan_tool"]
