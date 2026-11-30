from __future__ import annotations

from threading import Barrier, Lock
from typing import Any, Sequence

import pytest
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool

from agent_app.deepagent.native_backend import build_native_permission_profiles
from agent_app.deepagent.native_contracts import Capability, SubagentResult
from agent_app.deepagent.native_models import CapabilityModelRouter
from agent_app.deepagent.native_subagents import NativeSubagentCatalog


EXPECTED_ROLES = {
    "problem_analyst",
    "data_auditor",
    "research_scout",
    "model_goal_strategist",
    "model_strategist",
    "experiment_runner",
    "experiment_optimizer",
    "statistical_validator",
    "section_writer",
    "model_reviewer",
    "experiment_reviewer",
    "paper_reviewer",
    "fact_checker",
    "review_arbiter",
    "revision_integrator",
    "final_verifier",
    "general-purpose",
}

EXPECTED_TOOL_NAMES = {
    "problem_analyst": {"analyze_problem"},
    "data_auditor": {"audit_data"},
    "research_scout": {"retrieve_evidence"},
    "model_goal_strategist": {"draft_model_goal"},
    "model_strategist": {"plan_model"},
    "experiment_runner": {"execute_goal_solver"},
    "experiment_optimizer": {
        "register_experiment_objective",
        "register_candidate_idea",
        "run_experiment_trial",
    },
    "statistical_validator": set(),
    "section_writer": set(),
    "model_reviewer": set(),
    "experiment_reviewer": set(),
    "paper_reviewer": set(),
    "fact_checker": set(),
    "review_arbiter": set(),
    "revision_integrator": set(),
    "final_verifier": set(),
    "general-purpose": set(),
}

EXPECTED_CAPABILITIES = {
    "problem_analyst": Capability.MATHEMATICAL_REASONING,
    "data_auditor": Capability.MATHEMATICAL_REASONING,
    "research_scout": Capability.ONLINE_RETRIEVAL,
    "model_goal_strategist": Capability.MATHEMATICAL_REASONING,
    "model_strategist": Capability.MATHEMATICAL_REASONING,
    "experiment_runner": Capability.EXPERIMENT_EXECUTION,
    "experiment_optimizer": Capability.EXPERIMENT_EXECUTION,
    "statistical_validator": Capability.REVIEW,
    "section_writer": Capability.PAPER_WRITING,
    "model_reviewer": Capability.REVIEW,
    "experiment_reviewer": Capability.REVIEW,
    "paper_reviewer": Capability.REVIEW,
    "fact_checker": Capability.REVIEW,
    "review_arbiter": Capability.REVIEW,
    "revision_integrator": Capability.ORCHESTRATION,
    "final_verifier": Capability.REVIEW,
    "general-purpose": Capability.ORCHESTRATION,
}


class FakeModel:
    def __init__(self, provider: str) -> None:
        self.provider = provider


def _tool(name: str) -> BaseTool:
    return StructuredTool.from_function(
        name=name,
        description=f"Test tool {name}",
        func=lambda run_id: run_id,
    )


def _all_domain_tools() -> list[BaseTool]:
    return [
        _tool(name)
        for name in (
            "ingest_inputs",
            "analyze_problem",
            "audit_data",
            "retrieve_evidence",
            "draft_model_goal",
            "plan_model",
            "run_experiment",
            "draft_competition_paper",
            "review_submission",
            "package_submission",
            "register_experiment_objective",
            "register_candidate_idea",
            "run_experiment_trial",
            "execute_goal_solver",
        )
    ]


def _phase4_role_tools() -> dict[str, list[BaseTool]]:
    reviewer_roles = (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    )
    return {
        **{
            role: [_tool("read_review_packet"), _tool("submit_review_verdict")]
            for role in reviewer_roles
        },
        "section_writer": [_tool("draft_paper_section")],
    }


def _catalog() -> NativeSubagentCatalog:
    router = CapabilityModelRouter(
        deepseek_factory=lambda: FakeModel("deepseek"),
        deepseek_model="deepseek-v4-pro",
        mimo_factory=lambda: FakeModel("mimo"),
        mimo_model="mimo-v2.5-pro",
    )
    return NativeSubagentCatalog(
        model_router=router,
        permission_profiles=build_native_permission_profiles(),
    )


def _tool_names(spec: dict[str, Any]) -> set[str]:
    return {tool.name for tool in spec["tools"]}


def test_catalog_registers_every_approved_role_and_restricted_fallback():
    specs = _catalog().build(_all_domain_tools())

    assert {spec["name"] for spec in specs} == EXPECTED_ROLES
    assert len(specs) == len(EXPECTED_ROLES)
    assert all(spec["description"].strip() for spec in specs)
    assert all(spec["system_prompt"].strip() for spec in specs)
    for spec in specs:
        if spec["name"] == "model_goal_strategist":
            assert spec["response_format"] is None
        else:
            assert isinstance(spec["response_format"], ToolStrategy)
    assert all(
        spec["response_format"].schema is SubagentResult
        for spec in specs
        if spec["name"] != "model_goal_strategist"
    )


def test_catalog_assigns_explicit_narrow_tool_subsets():
    specs = _catalog().build(_all_domain_tools())

    assert {spec["name"]: _tool_names(spec) for spec in specs} == EXPECTED_TOOL_NAMES
    for spec in specs:
        names = _tool_names(spec)
        assert "task" not in names
        assert "write_todos" not in names
        assert "package_submission" not in names
        assert "publish" not in names


def test_catalog_adds_role_local_tools_and_allows_same_names_across_roles():
    specs = {
        spec["name"]: spec
        for spec in _catalog().build(
            _all_domain_tools(),
            role_tools=_phase4_role_tools(),
        )
    }

    for role in (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    ):
        assert _tool_names(specs[role]) == {
            "read_review_packet",
            "submit_review_verdict",
        }
    assert _tool_names(specs["section_writer"]) == {"draft_paper_section"}
    assert _tool_names(specs["revision_integrator"]) == set()

    from deepagents.middleware.filesystem import _check_fs_permission

    for role in (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    ):
        permissions = specs[role]["permissions"]
        assert _check_fs_permission(
            permissions,
            "read",
            "/workspace/paper/paper.md",
        ) == "allow"
        assert _check_fs_permission(
            permissions,
            "write",
            "/workspace/paper/paper.md",
        ) == "deny"


def test_reviewer_prompts_require_committed_tool_submission():
    specs = {
        spec["name"]: spec
        for spec in _catalog().build(
            _all_domain_tools(),
            role_tools=_phase4_role_tools(),
        )
    }

    for role in (
        "model_reviewer",
        "experiment_reviewer",
        "paper_reviewer",
        "fact_checker",
        "review_arbiter",
        "final_verifier",
    ):
        prompt = specs[role]["system_prompt"]
        assert "First call read_review_packet" in prompt
        assert "then call submit_review_verdict" in prompt
        assert "Do not return SubagentResult until" in prompt


def test_catalog_routes_models_by_role_capability():
    catalog = _catalog()
    specs = catalog.build(_all_domain_tools())

    assert catalog.capabilities_by_role == EXPECTED_CAPABILITIES
    assert next(
        spec for spec in specs if spec["name"] == "research_scout"
    )["model"].provider == "deepseek"
    for spec in specs:
        if spec["name"] != "research_scout":
            assert spec["model"].provider == "deepseek"


def test_catalog_assigns_role_specific_skills_and_permissions():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}

    assert specs["section_writer"]["skills"] == [
        "/skills/base/",
        "/skills/project/",
    ]
    assert specs["research_scout"]["skills"] == ["/skills/base/"]
    assert specs["general-purpose"]["skills"] == ["/skills/base/"]
    assert specs["experiment_optimizer"]["permissions"]
    assert specs["section_writer"]["permissions"]
    assert specs["final_verifier"]["permissions"]

    profiles = build_native_permission_profiles()
    assert specs["experiment_optimizer"]["permissions"] == (
        profiles.experimenter.deepagent_permissions()
    )
    assert specs["section_writer"]["permissions"] == (
        profiles.writer.deepagent_permissions()
    )
    assert specs["final_verifier"]["permissions"] == (
        profiles.final_verifier.deepagent_permissions()
    )


def test_model_strategist_prompt_requires_structured_non_placeholder_contracts():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["model_strategist"]["system_prompt"]
    assert "do not perform another retrieval pass" in prompt

    for field in (
        "dependencies",
        "variables",
        "parameters",
        "parameter_sources",
        "assumptions",
        "objective_functions",
        "constraints",
        "formulas",
        "algorithm",
        "limitations",
        "result_columns",
        "validation_checks",
        "rerun_conditions",
        "experiment_to_conclusion_links",
        "rejected_alternatives",
    ):
        assert f"`{field}`" in prompt
    assert "exact GoalGraph IDs" in prompt
    assert "generic placeholder" in prompt
    assert "accepted ProblemContract" in prompt
    assert "nonempty JSON object" in prompt
    assert "`algorithm` as one nonblank string" in prompt
    assert "nonempty JSON arrays of strings" in prompt
    assert "call plan_model again" in prompt
    assert "parameter_sources` keys exactly equal the `parameters` keys" in prompt
    assert "every `result_columns` array contains `subproblem_id`" in prompt
    assert "per-goal preflight" in prompt
    assert "immutable GoalGraph manifest" in prompt
    assert "copy each `id` and `dependencies` array verbatim" in prompt
    assert "repair only the goals listed in `repair_goal_ids`" in prompt
    assert "submit only goals listed in" in prompt
    assert "merges immutable unlisted goals locally" in prompt
    assert "model_plan_repair_mode=true" in prompt
    assert "model_plan_repair_packet.json" in prompt
    assert "do not regenerate the plan from scratch" in prompt
    assert "model_plan_draft_mode=true" in prompt
    assert "model_plan_brief.json" in prompt
    assert "do not derive or write another draft first" in prompt
    assert "status must be exactly `completed`" in prompt
    assert "do not call `plan_model` again" in prompt


def test_problem_analyst_prompt_retries_invalid_goal_graphs():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["problem_analyst"]["system_prompt"]

    assert "invalid_problem_decomposition" in prompt
    assert "call analyze_problem again" in prompt
    assert "problem_analysis_repair_mode=true" in prompt
    assert "required backward repair" in prompt


def test_research_scout_uses_one_text_only_governed_retrieval():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["research_scout"]["system_prompt"]

    assert "at most once" in prompt
    assert "text queries only" in prompt
    assert "do not open or submit PDF binary content" in prompt
    assert "return completed immediately" in prompt


def test_experiment_runner_prompt_obeys_structural_pivot_and_partial_directives():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["experiment_runner"]["system_prompt"].lower()

    assert "structural pivot" in prompt
    assert "model family" in prompt
    assert "objective" in prompt
    assert "constraint" in prompt
    assert "solver family" in prompt
    assert "same direction" in prompt
    assert "partial" in prompt
    assert "stop retrying" in prompt


def test_experiment_runner_prompt_spells_out_claim_and_symbol_json_schemas():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["experiment_runner"]["system_prompt"]

    for field in (
        "claim_id",
        "section",
        "text",
        "status",
        "confidence",
        "evidence",
        "kind",
        "path",
        "locator",
    ):
        assert f"`{field}`" in prompt
    assert "`classification`" in prompt
    assert "`evidence_items`" in prompt
    assert "supported" in prompt
    assert "limited" in prompt
    for field in (
        "symbol",
        "meaning",
        "unit",
        "source_subproblem_id",
        "first_used_in",
        "definition_artifact",
    ):
        assert f"`{field}`" in prompt


def test_experiment_runner_prompt_spells_out_paper_grade_quality_contract():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["experiment_runner"]["system_prompt"]

    assert "变量定义" in prompt
    assert "参数定义" in prompt
    assert "参数来源" in prompt
    assert "论文结论" in prompt
    assert "复杂度" in prompt
    assert "失败条件" in prompt
    assert "回退方案" in prompt
    for column in ("decision", "objective", "estimate", "diagnostic"):
        assert f"`{column}`" in prompt
    assert "每一行" in prompt
    assert "有限数值" in prompt
    assert "描述性文本" in prompt
    assert "直接回答" in prompt
    assert "结果表引用" in prompt
    assert "模型解释" in prompt
    assert "局限或灵敏度" in prompt
    assert "claim ID" in prompt


def test_experiment_runner_prompt_forbids_ad_hoc_solver_execution():
    specs = {spec["name"]: spec for spec in _catalog().build(_all_domain_tools())}
    prompt = specs["experiment_runner"]["system_prompt"]

    assert "GoalSubmissionArtifactDraft" in prompt
    assert "only that file inside the exact write scope" in prompt
    assert "without calling execute_goal_solver" in prompt
    assert "GoalSolutionExecution" in prompt
    assert "all seven staged files are already current" in prompt
    assert "Do not create shell wrappers" in prompt
    assert "/tmp or /scratch" in prompt
    assert "only authorized execution entrypoint" in prompt
    assert "performs the Docker run itself" in prompt


def test_general_purpose_fallback_is_read_only_and_cannot_delegate():
    fallback = next(
        spec
        for spec in _catalog().build(_all_domain_tools())
        if spec["name"] == "general-purpose"
    )

    assert fallback["tools"] == []
    assert "read-only" in fallback["description"].lower()
    assert "do not delegate" in fallback["system_prompt"].lower()
    permissions = fallback["permissions"]
    from deepagents.middleware.filesystem import _check_fs_permission

    assert _check_fs_permission(permissions, "read", "/workspace/paper.md") == "allow"
    assert _check_fs_permission(permissions, "write", "/workspace/paper.md") == "deny"


def test_catalog_rejects_missing_or_duplicate_domain_tools():
    tools = _all_domain_tools()

    with pytest.raises(ValueError, match="plan_model"):
        _catalog().build([tool for tool in tools if tool.name != "plan_model"])

    with pytest.raises(ValueError, match="duplicate"):
        _catalog().build([*tools, _tool("plan_model")])

    with pytest.raises(ValueError, match="duplicate"):
        _catalog().build(
            tools,
            role_tools={
                "model_reviewer": [
                    _tool("read_review_packet"),
                    _tool("read_review_packet"),
                ]
            },
        )


class ScriptedToolCallingModel(BaseChatModel):
    responses: list[AIMessage]
    response_index: int = 0
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        del tool_choice, kwargs
        self.bound_tool_names = [
            tool.name if isinstance(tool, BaseTool) else str(tool)
            for tool in tools
        ]
        return self

    def _generate(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        response = self.responses[self.response_index]
        self.response_index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


def test_real_task_tool_runs_two_compiled_subagents_concurrently():
    barrier = Barrier(2)
    lock = Lock()
    received: dict[str, str] = {}

    def subagent(name: str):
        def run(state: dict[str, Any]) -> dict[str, Any]:
            description = state["messages"][0].content
            with lock:
                received[name] = description
            barrier.wait(timeout=5)
            return {
                "messages": [
                    HumanMessage(content=description),
                    AIMessage(content=f"internal:{name}"),
                    AIMessage(content=f"final:{name}"),
                ]
            }

        return RunnableLambda(run)

    model = ScriptedToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "alpha-only-description",
                            "subagent_type": "alpha",
                        },
                        "id": "call_alpha",
                        "type": "tool_call",
                    },
                    {
                        "name": "task",
                        "args": {
                            "description": "beta-only-description",
                            "subagent_type": "beta",
                        },
                        "id": "call_beta",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="parent complete"),
        ]
    )
    agent = create_deep_agent(
        model=model,
        tools=[],
        backend=StateBackend(),
        subagents=[
            {
                "name": "alpha",
                "description": "Run alpha work",
                "runnable": subagent("alpha"),
            },
            {
                "name": "beta",
                "description": "Run beta work",
                "runnable": subagent("beta"),
            },
        ],
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="run both independent tasks")]}
    )

    assert "task" in model.bound_tool_names
    assert received == {
        "alpha": "alpha-only-description",
        "beta": "beta-only-description",
    }
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert {message.content for message in tool_messages} == {
        "final:alpha",
        "final:beta",
    }
    assert all("internal:" not in message.content for message in tool_messages)
    assert result["messages"][-1].content == "parent complete"
