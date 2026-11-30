from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.agents.middleware import ModelCallLimitMiddleware

from agent_app.deepagent.native_backend import NativeBackendBundle
from agent_app.deepagent.native_contracts import Capability, CoordinatorResult
from agent_app.deepagent.native_experiment_tools import build_native_experiment_tools
from agent_app.deepagent.native_input_tools import build_bound_ingest_tool
from agent_app.deepagent.native_model_plan_tools import (
    build_native_model_goal_draft_tool,
    build_native_model_plan_tool,
)
from agent_app.deepagent.native_middleware import (
    NativeArtifactReadinessMiddleware,
    NativeModelDeadlineMiddleware,
    NativeRequiredToolMiddleware,
    NativeToolObservationMiddleware,
    NativeWorkspacePathMiddleware,
    TaskEnvelopeMiddleware,
)
from agent_app.deepagent.native_models import CapabilityModelRouter
from agent_app.deepagent.native_persistence import NativePersistence
from agent_app.deepagent.native_review_tools import build_native_phase4_tools
from agent_app.deepagent.native_subagents import NativeSubagentCatalog
from agent_app.deepagent.native_task_envelopes import build_task_envelope_tool
from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.research_acceptance_contracts import ResearchPhase


NATIVE_INTERRUPT_POLICY: Mapping[str, bool] = MappingProxyType(
    {"package_submission": True}
)

_OBSERVED_SUBAGENT_ROLES = frozenset(
    {
        "problem_analyst",
        "data_auditor",
        "research_scout",
        "model_goal_strategist",
        "model_strategist",
        "experiment_runner",
        "experiment_optimizer",
        "revision_integrator",
    }
)

_SUBAGENT_MODEL_CALL_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        "model_goal_strategist": 6,
        "model_strategist": 12,
        "experiment_runner": 24,
        "revision_integrator": 20,
    }
)
_DEFAULT_SUBAGENT_MODEL_CALL_LIMIT = 16
_LONG_RUNNING_SUBAGENT_ROLES = frozenset(
    {"model_goal_strategist", "model_strategist", "experiment_runner"}
)


def create_native_competition_paper_agent(
    *,
    domain_tools: Sequence[Any],
    runtime_services: RuntimeServices,
    persistence: NativePersistence,
    backend_bundle: NativeBackendBundle,
    model_router: CapabilityModelRouter,
    interrupt_policy: Mapping[str, Any] | None = None,
):
    if not domain_tools:
        raise ValueError("native competition agent requires domain tools")
    _validate_runtime_alignment(runtime_services, persistence, backend_bundle)

    tools = list(domain_tools)
    raw_ingest_tools = [
        tool for tool in tools if getattr(tool, "name", "") == "ingest_inputs"
    ]
    if len(raw_ingest_tools) != 1:
        raise ValueError("native competition agent requires exactly one ingest_inputs tool")
    bound_ingest = build_bound_ingest_tool(runtime_services, raw_ingest_tools[0])
    raw_plan_tools = [
        tool for tool in tools if getattr(tool, "name", "") == "plan_model"
    ]
    if len(raw_plan_tools) != 1:
        raise ValueError("native competition agent requires exactly one plan_model tool")
    native_plan_model = build_native_model_plan_tool(
        runtime_services,
        raw_plan_tools[0],
    )
    native_model_goal_draft = build_native_model_goal_draft_tool(runtime_services)
    coordinator_legacy_tools = [
        bound_ingest
        if getattr(tool, "name", "") == "ingest_inputs"
        else tool
        for tool in tools
    ]
    native_experiment_tools = build_native_experiment_tools(runtime_services)
    phase4_tools = build_native_phase4_tools(
        runtime_services,
        legacy_tools=coordinator_legacy_tools,
    )
    coordinator_model = model_router.resolve(Capability.ORCHESTRATION).model
    subagent_domain_tools = [
        native_plan_model
        if getattr(tool, "name", "") == "plan_model"
        else tool
        for tool in tools
    ]
    subagent_domain_tools.append(native_model_goal_draft)
    subagent_domain_tools.extend(native_experiment_tools)
    subagents = NativeSubagentCatalog(
        model_router=model_router,
        permission_profiles=backend_bundle.permission_profiles,
    ).build(
        subagent_domain_tools,
        role_tools=phase4_tools.role_tools,
    )
    model_deadline = model_router.model_request_timeout
    for subagent in subagents:
        role_deadline = (
            model_router.model_strategist_timeout
            if subagent["name"] in _LONG_RUNNING_SUBAGENT_ROLES
            else model_deadline
        )
        subagent["middleware"] = (
            [
                ModelCallLimitMiddleware(
                    run_limit=_SUBAGENT_MODEL_CALL_LIMITS.get(
                        subagent["name"],
                        _DEFAULT_SUBAGENT_MODEL_CALL_LIMIT,
                    ),
                    exit_behavior="error",
                ),
                NativeModelDeadlineMiddleware(
                    runtime_services,
                    timeout_seconds=role_deadline,
                ),
                NativeToolObservationMiddleware(runtime_services),
                NativeWorkspacePathMiddleware(runtime_services),
            ]
            if subagent["name"] in _OBSERVED_SUBAGENT_ROLES
            else [
                ModelCallLimitMiddleware(
                    run_limit=_SUBAGENT_MODEL_CALL_LIMITS.get(
                        subagent["name"],
                        _DEFAULT_SUBAGENT_MODEL_CALL_LIMIT,
                    ),
                    exit_behavior="error",
                ),
                NativeModelDeadlineMiddleware(
                    runtime_services,
                    timeout_seconds=role_deadline,
                ),
                NativeWorkspacePathMiddleware(runtime_services),
            ]
        )
        required_tool_config = {
            "model_goal_strategist": ("draft_model_goal", None),
            "model_strategist": ("plan_model", ResearchPhase.MODEL_PLANNING),
        }.get(subagent["name"])
        if required_tool_config is not None:
            tool_name, success_phase = required_tool_config
            subagent["middleware"].append(
                NativeRequiredToolMiddleware(
                    tool_name,
                    services=runtime_services,
                    success_phase=success_phase,
                )
            )
            subagent["response_format"] = None
            subagent["runnable"] = create_agent(
                model=subagent["model"],
                tools=subagent["tools"],
                system_prompt=subagent["system_prompt"],
                middleware=subagent["middleware"],
                response_format=None,
                name=subagent["name"],
            )
    coordinator_tools = list(phase4_tools.coordinator_tools)
    coordinator_tools.append(build_task_envelope_tool(runtime_services, subagents))
    task_timeouts = {
        subagent["name"]: model_router.subagent_task_timeout
        for subagent in subagents
    }
    middleware = [
        NativeModelDeadlineMiddleware(
            runtime_services,
            timeout_seconds=model_deadline,
        ),
        TaskEnvelopeMiddleware(
            runtime_services,
            task_timeout_seconds_by_role=task_timeouts,
            model_plan_repair_timeout_seconds=(
                model_router.model_strategist_timeout
            ),
        ),
        NativeArtifactReadinessMiddleware(runtime_services),
        NativeToolObservationMiddleware(runtime_services),
        NativeWorkspacePathMiddleware(runtime_services),
    ]
    active_interrupt_policy = dict(
        NATIVE_INTERRUPT_POLICY
        if interrupt_policy is None
        else interrupt_policy
    )

    from deepagents import create_deep_agent

    return create_deep_agent(
        model=coordinator_model,
        tools=coordinator_tools,
        system_prompt=NATIVE_COMPETITION_COORDINATOR_PROMPT,
        middleware=middleware,
        subagents=subagents,
        skills=list(backend_bundle.skill_sources),
        memory=list(backend_bundle.memory_sources),
        permissions=(
            backend_bundle.permission_profiles.coordinator.deepagent_permissions()
        ),
        backend=backend_bundle.backend,
        interrupt_on=active_interrupt_policy,
        response_format=ToolStrategy(CoordinatorResult),
        checkpointer=persistence.checkpointer,
        store=persistence.store,
        name="competition-paper-coordinator",
    )


def _validate_runtime_alignment(
    runtime_services: RuntimeServices,
    persistence: NativePersistence,
    backend_bundle: NativeBackendBundle,
) -> None:
    runtime_dir = Path(runtime_services.runtime_dir).resolve()
    if persistence.runtime_dir.resolve() != runtime_dir:
        raise ValueError("native persistence must use the active run runtime directory")
    workspace_backend = backend_bundle.backend.routes.get("/workspace/")
    workspace_root = getattr(workspace_backend, "cwd", None)
    if workspace_root is None or Path(workspace_root).resolve() != runtime_services.run_dir:
        raise ValueError("native backend workspace must match the active run directory")
