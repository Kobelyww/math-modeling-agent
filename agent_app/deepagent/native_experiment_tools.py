from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from agent_app.deepagent.native_contracts import TaskArtifactRef
from agent_app.deepagent.native_goal_execution import NativeGoalExecutionService
from agent_app.runtime.autosota import (
    AutoSOTAOptimizer,
    AutoSOTAOutcome,
    AutoSOTAOutcomeCode,
)
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    ExperimentTrial,
    OptimizationObjective,
)
from agent_app.runtime.trial_execution import DockerTrialEvaluator, TrialExecutor


NATIVE_EXPERIMENT_TOOL_NAMES = (
    "execute_goal_solver",
    "register_experiment_objective",
    "register_candidate_idea",
    "run_experiment_trial",
)


class _StrictToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExecuteGoalSolverInput(_StrictToolInput):
    task_id: str = Field(min_length=1)


class RegisterExperimentObjectiveInput(_StrictToolInput):
    run_id: str = Field(min_length=1)
    goal_id: str = Field(min_length=1)
    objective: dict[str, Any]


class RegisterCandidateIdeaInput(_StrictToolInput):
    run_id: str = Field(min_length=1)
    goal_id: str = Field(min_length=1)
    idea: dict[str, Any]


class RunExperimentTrialInput(_StrictToolInput):
    run_id: str = Field(min_length=1)
    goal_id: str = Field(min_length=1)
    objective_id: str = Field(min_length=1)
    selected_idea_id: str = Field(min_length=1)
    trial: dict[str, Any]


def build_native_experiment_tools(
    services: RuntimeServices,
    *,
    optimizer: AutoSOTAOptimizer | Any | None = None,
    goal_execution_service: NativeGoalExecutionService | Any | None = None,
) -> list[BaseTool]:
    active_optimizer = optimizer
    if active_optimizer is None:
        evaluator = DockerTrialEvaluator(services.run_dir)
        executor = TrialExecutor(services.run_dir, evaluator)
        active_optimizer = AutoSOTAOptimizer(
            services.experiment_ledger,
            services.budget_ledger,
            executor,
        )
    active_goal_execution = goal_execution_service or NativeGoalExecutionService(services)

    def execute_goal_solver(task_id: str) -> dict[str, Any]:
        binding = _require_task_binding(
            services,
            task_id=task_id,
            subagent_type="experiment_runner",
        )
        _require_expected_output(binding, "GoalSolutionExecution")
        goal_id = binding.get("goal_id")
        if not isinstance(goal_id, str) or not goal_id:
            raise ValueError("experiment runner task has no goal_id binding")
        raw_artifacts = binding.get("input_artifacts")
        if not isinstance(raw_artifacts, list):
            raise ValueError("experiment runner task has no input artifact binding")
        refs = [
            item
            if isinstance(item, TaskArtifactRef)
            else TaskArtifactRef(**item)
            for item in raw_artifacts
        ]
        return active_goal_execution.execute(
            task_id=task_id,
            goal_id=goal_id,
            input_artifacts=refs,
        )

    def register_experiment_objective(
        run_id: str,
        goal_id: str,
        objective: dict[str, Any],
    ) -> dict[str, Any]:
        _require_active_scope(services, run_id, goal_id)
        contract = OptimizationObjective.from_json_dict(objective)
        _require_contract_scope(run_id, goal_id, contract.run_id, contract.goal_id)
        saved = services.experiment_ledger.register_objective(contract)
        return {
            "ok": True,
            "objective_id": saved.objective_id,
            "goal_id": saved.goal_id,
            "revision": saved.revision,
            "digest": saved.digest,
        }

    def register_candidate_idea(
        run_id: str,
        goal_id: str,
        idea: dict[str, Any],
    ) -> dict[str, Any]:
        _require_active_scope(services, run_id, goal_id)
        contract = CandidateIdea.from_json_dict(idea)
        _require_contract_scope(run_id, goal_id, contract.run_id, contract.goal_id)
        saved = services.experiment_ledger.register_idea(contract)
        disposition = services.experiment_ledger.idea_disposition(saved.idea_id)
        return {
            "ok": True,
            "idea_id": saved.idea_id,
            "goal_id": saved.goal_id,
            "objective_id": saved.objective_id,
            "digest": saved.digest,
            "disposition": disposition.value if disposition is not None else "",
        }

    def run_experiment_trial(
        run_id: str,
        goal_id: str,
        objective_id: str,
        selected_idea_id: str,
        trial: dict[str, Any],
    ) -> dict[str, Any]:
        _require_active_scope(services, run_id, goal_id)
        objective = services.experiment_ledger.get_objective(objective_id)
        if objective is None:
            raise ValueError(f"objective_id does not exist: {objective_id}")
        _require_contract_scope(run_id, goal_id, objective.run_id, objective.goal_id)
        idea = services.experiment_ledger.get_idea(selected_idea_id)
        if idea is None:
            raise ValueError(f"selected_idea_id does not exist: {selected_idea_id}")
        _require_contract_scope(run_id, goal_id, idea.run_id, idea.goal_id)
        if idea.objective_id != objective_id:
            raise ValueError("selected idea does not belong to objective_id")
        trial_contract = ExperimentTrial.from_json_dict(trial)
        _require_contract_scope(
            run_id,
            goal_id,
            trial_contract.run_id,
            trial_contract.goal_id,
        )
        if trial_contract.objective_id != objective_id:
            raise ValueError("trial objective_id does not match the selected objective")
        if trial_contract.idea_id != selected_idea_id:
            raise ValueError("trial idea_id does not match selected_idea_id")
        outcome = active_optimizer.run_selected(
            objective,
            selected_idea_id,
            trial_contract,
        )
        return _public_outcome(outcome)

    return [
        StructuredTool.from_function(
            name="execute_goal_solver",
            description=(
                "Execute and promote the one GoalGraph solution bound to this task. "
                "Before calling, write analysis.md, model_derivation.md, algorithm.md, "
                "solver.py, result_interpretation.md, symbol_delta.json, and "
                "claim_delta.json under the sole TaskEnvelope submission write scope. "
                "solver.py must write subproblems/<goal_id>/result.csv relative to its "
                "working directory. model_derivation.md must define variables and "
                "parameters, cite parameter sources, and relate the experiment to a "
                "paper conclusion. algorithm.md must explain complexity or search-space "
                "size, failure conditions, and fallback behavior. result.csv must have "
                "exact `decision`, `objective`, `estimate`, and `diagnostic` columns; "
                "every `objective` and `estimate` cell must be a finite number, while "
                "the other two columns may be descriptive text. result_interpretation.md "
                "must directly answer the goal, cite result.csv, explain the model, "
                "state limitations or sensitivity, and cite a claim ID. Docker execution "
                "and deterministic quality checks must pass before any canonical artifact "
                "is promoted."
            ),
            func=execute_goal_solver,
            args_schema=ExecuteGoalSolverInput,
        ),
        StructuredTool.from_function(
            name="register_experiment_objective",
            description=(
                "Register one strict optimization objective for an active GoalGraph "
                "goal revision. This records policy and does not select an idea."
            ),
            func=register_experiment_objective,
            args_schema=RegisterExperimentObjectiveInput,
        ),
        StructuredTool.from_function(
            name="register_candidate_idea",
            description=(
                "Register one agent-selected candidate hypothesis for the active "
                "optimization objective without executing it."
            ),
            func=register_candidate_idea,
            args_schema=RegisterCandidateIdeaInput,
        ),
        StructuredTool.from_function(
            name="run_experiment_trial",
            description=(
                "Execute exactly one explicitly selected candidate in a protected, "
                "budgeted trial and return only its public verified outcome."
            ),
            func=run_experiment_trial,
            args_schema=RunExperimentTrialInput,
        ),
    ]


def _require_task_binding(
    services: RuntimeServices,
    *,
    task_id: str,
    subagent_type: str,
) -> dict[str, Any]:
    binding = None
    sequence_id = 0
    while True:
        page = services.event_ledger.list_after(
            services.run_id,
            sequence_id,
            limit=1000,
        )
        if not page:
            break
        for event in page:
            if (
                event.event_type == "subagent.started"
                and event.payload.get("task_id") == task_id
            ):
                binding = event.payload
        sequence_id = page[-1].sequence_id
        if len(page) < 1000:
            break
    if binding is None or binding.get("subagent_type") != subagent_type:
        raise ValueError("task is not bound to this subagent role")
    return binding


def _require_expected_output(binding: dict[str, Any], expected: str) -> None:
    actual = binding.get("expected_output_type")
    if actual != expected:
        raise ValueError(
            f"task expected_output_type must be {expected}, got {actual or '<blank>'}"
        )


def _require_active_scope(
    services: RuntimeServices,
    run_id: str,
    goal_id: str,
) -> None:
    if run_id != services.run_id:
        raise ValueError("run_id does not match the active run")
    graph = services.goal_graph_store.current(run_id)
    if graph is None:
        raise ValueError("active run has no current GoalGraph")
    if goal_id not in {node.goal_id for node in graph.nodes}:
        raise ValueError(f"goal_id is not present in the current GoalGraph: {goal_id}")


def _require_contract_scope(
    run_id: str,
    goal_id: str,
    contract_run_id: str,
    contract_goal_id: str,
) -> None:
    if contract_run_id != run_id:
        raise ValueError("contract run_id does not match the active run")
    if contract_goal_id != goal_id:
        raise ValueError("contract goal_id does not match the selected goal_id")


def _public_outcome(outcome: AutoSOTAOutcome) -> dict[str, Any]:
    trial = outcome.trial
    promoted = (
        outcome.code == AutoSOTAOutcomeCode.PROMOTED
        and trial is not None
        and trial.state.value == "promoted"
    )
    published_paths = (
        [path.as_posix() for path in trial.promoted_paths]
        if promoted
        else []
    )
    if any(path == ".runtime" or path.startswith(".runtime/") for path in published_paths):
        raise RuntimeError("private trial paths cannot be returned as public outputs")
    return {
        "ok": outcome.code not in {AutoSOTAOutcomeCode.NEEDS_RECOVERY},
        "code": outcome.code.value,
        "message": outcome.message,
        "run_id": outcome.run_id,
        "goal_id": outcome.goal_id,
        "objective_id": outcome.objective_id,
        "selected_idea_id": outcome.selected_idea_id,
        "trial_id": trial.trial_id if trial is not None else "",
        "trial_state": trial.state.value if trial is not None else "",
        "published_paths": published_paths,
        "budget": {
            "account": outcome.budget.account,
            "limit": outcome.budget.limit,
            "reserved": outcome.budget.reserved,
            "consumed": outcome.budget.consumed,
            "unit": outcome.budget.unit,
            "remaining_trials": outcome.remaining_trials,
        },
        "replayed": outcome.replayed,
    }
