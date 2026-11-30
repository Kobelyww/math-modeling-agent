from __future__ import annotations

from langchain_core.tools import StructuredTool


class FakeModel:
    pass


def _domain_tool(name: str):
    return StructuredTool.from_function(
        name=name,
        description=f"Test tool {name}",
        func=lambda run_id: run_id,
    )


def _domain_tools():
    return [
        _domain_tool(name)
        for name in (
            "ingest_inputs",
            "analyze_problem",
            "audit_data",
            "retrieve_evidence",
            "plan_model",
            "run_experiment",
            "draft_competition_paper",
            "review_submission",
            "package_submission",
        )
    ]


def test_create_competition_paper_agent_uses_current_deepagents_api(monkeypatch, tmp_path):
    from agent_app.deepagent import coordinator
    from agent_app.services.run_store import RunStore

    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("deepagents.create_deep_agent", fake_create_deep_agent)

    result = coordinator.create_competition_paper_agent(
        llm=object(),
        run_store=RunStore(tmp_path),
    )

    assert result is not None
    assert "system_prompt" in captured
    assert "instructions" not in captured
    assert captured["tools"]
    assert captured["middleware"]


def test_competition_coordinator_prompt_requires_experiment_plan_to_map_paper_conclusions():
    from agent_app.deepagent.prompts import COMPETITION_COORDINATOR_PROMPT

    assert "实验方案" in COMPETITION_COORDINATOR_PROMPT
    assert "论文结论" in COMPETITION_COORDINATOR_PROMPT
    assert "支撑" in COMPETITION_COORDINATOR_PROMPT
    assert "限制" in COMPETITION_COORDINATOR_PROMPT
    assert "证伪" in COMPETITION_COORDINATOR_PROMPT


def test_native_factory_supplies_complete_deepagents_configuration(
    monkeypatch,
    tmp_path,
):
    from agent_app.deepagent.native_agent import (
        NATIVE_INTERRUPT_POLICY,
        create_native_competition_paper_agent,
    )
    from agent_app.deepagent.native_backend import NativeBackendBundle
    from agent_app.deepagent.native_contracts import CoordinatorResult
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
    from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT
    from agent_app.runtime import GoalEnvelope, bootstrap_runtime
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langchain.agents.structured_output import ToolStrategy

    run_id = "run_native_factory"
    run_dir = tmp_path / run_id
    services = bootstrap_runtime(
        run_id,
        run_dir,
        GoalEnvelope(run_id=run_id, objective="produce a verified paper"),
    )
    knowledge = tmp_path / "knowledge"
    base_skills = tmp_path / "skills" / "base"
    project_skills = tmp_path / "skills" / "project"
    memory_seed = tmp_path / "trusted" / "AGENTS.md"
    for directory in (knowledge, base_skills, project_skills, memory_seed.parent):
        directory.mkdir(parents=True, exist_ok=True)
    memory_seed.write_text("# Stable memory\n", encoding="utf-8")
    coordinator_model = FakeModel()
    mimo_model = FakeModel()
    router = CapabilityModelRouter(
        deepseek_factory=lambda: coordinator_model,
        deepseek_model="deepseek-v4-pro",
        mimo_factory=lambda: mimo_model,
        mimo_model="mimo-v2.5-pro",
        event_ledger=services.event_ledger,
        run_id=run_id,
    )
    tools = _domain_tools()
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("deepagents.create_deep_agent", fake_create_deep_agent)

    with NativePersistence.open(services.runtime_dir) as persistence:
        bundle = NativeBackendBundle.build(
            run_dir=run_dir,
            knowledge_dir=knowledge,
            base_skills_dir=base_skills,
            project_skills_dir=project_skills,
            memory_seed_path=memory_seed,
            store=persistence.store,
        )
        result = create_native_competition_paper_agent(
            domain_tools=tools,
            runtime_services=services,
            persistence=persistence,
            backend_bundle=bundle,
            model_router=router,
        )

        assert result is not None
        assert captured["model"] is coordinator_model
        coordinator_tool_names = {tool.name for tool in captured["tools"]}
        assert coordinator_tool_names >= {
            "ingest_inputs",
            "prepare_paper_sections",
            "prepare_review_round",
            "aggregate_review_round",
            "compile_revision_tasks",
            "verify_revision_task",
            "assemble_paper",
            "run_final_verification",
            "prepare_task_envelope",
            "package_submission",
        }
        assert not {
            "analyze_problem",
            "audit_data",
            "retrieve_evidence",
            "plan_model",
            "run_experiment",
            "draft_competition_paper",
            "review_submission",
            "read_review_packet",
            "submit_review_verdict",
        } & coordinator_tool_names
        bound_ingest = next(
            tool for tool in captured["tools"] if tool.name == "ingest_inputs"
        )
        assert set(bound_ingest.args_schema.model_fields) == {"run_id"}
        assert captured["system_prompt"] == NATIVE_COMPETITION_COORDINATOR_PROMPT
        assert [type(item) for item in captured["middleware"]] == [
            NativeModelDeadlineMiddleware,
            TaskEnvelopeMiddleware,
            NativeArtifactReadinessMiddleware,
            NativeToolObservationMiddleware,
            NativeWorkspacePathMiddleware,
        ]
        task_middleware = next(
            item
            for item in captured["middleware"]
            if isinstance(item, TaskEnvelopeMiddleware)
        )
        assert task_middleware.model_plan_repair_timeout_seconds == 600.0
        assert {item["name"] for item in captured["subagents"]} >= {
            "problem_analyst",
            "experiment_optimizer",
            "experiment_runner",
            "section_writer",
            "final_verifier",
            "general-purpose",
        }
        observed_roles = {
            "problem_analyst",
                "data_auditor",
                "research_scout",
                "model_goal_strategist",
                "model_strategist",
            "experiment_runner",
            "experiment_optimizer",
            "revision_integrator",
        }
        for spec in captured["subagents"]:
            expected_middleware = [
                ModelCallLimitMiddleware,
                NativeModelDeadlineMiddleware,
            ]
            if spec["name"] in observed_roles:
                expected_middleware.append(NativeToolObservationMiddleware)
            expected_middleware.append(NativeWorkspacePathMiddleware)
            if spec["name"] in {"model_goal_strategist", "model_strategist"}:
                expected_middleware.append(NativeRequiredToolMiddleware)
            assert [type(item) for item in spec["middleware"]] == expected_middleware
            if spec["name"] in {"model_goal_strategist", "model_strategist"}:
                assert spec["response_format"] is None
                assert "runnable" in spec
            else:
                assert isinstance(spec["response_format"], ToolStrategy)
                assert "runnable" not in spec
        experiment_runner = next(
            item
            for item in captured["subagents"]
            if item["name"] == "experiment_runner"
        )
        runner_deadline = next(
            item
            for item in experiment_runner["middleware"]
            if isinstance(item, NativeModelDeadlineMiddleware)
        )
        assert runner_deadline.timeout_seconds == 600.0
        task_envelopes = next(
            item
            for item in captured["middleware"]
            if isinstance(item, TaskEnvelopeMiddleware)
        )
        assert task_envelopes.task_timeout_seconds_by_role["experiment_runner"] == 1800.0
        assert task_envelopes.task_timeout_seconds_by_role["research_scout"] == 1800.0
        research_scout = next(
            item
            for item in captured["subagents"]
            if item["name"] == "research_scout"
        )
        scout_deadline = next(
            item
            for item in research_scout["middleware"]
            if isinstance(item, NativeModelDeadlineMiddleware)
        )
        assert scout_deadline.timeout_seconds == 120.0
        assert {tool.name for tool in experiment_runner["tools"]} == {
            "execute_goal_solver"
        }
        specialist_tools = {
            item["name"]: {tool.name for tool in item["tools"]}
            for item in captured["subagents"]
        }
        assert specialist_tools["problem_analyst"] == {"analyze_problem"}
        assert specialist_tools["data_auditor"] == {"audit_data"}
        assert specialist_tools["research_scout"] == {"retrieve_evidence"}
        assert specialist_tools["model_strategist"] == {"plan_model"}
        raw_plan_model = next(tool for tool in tools if tool.name == "plan_model")
        model_strategist = next(
            item
            for item in captured["subagents"]
            if item["name"] == "model_strategist"
        )
        native_plan_model = next(
            tool for tool in model_strategist["tools"] if tool.name == "plan_model"
        )
        assert native_plan_model is not raw_plan_model
        assert set(native_plan_model.args_schema.model_fields) == {
            "run_id",
            "problem_brief",
            "data_audit",
            "evidence_notes",
        }
        experiment_optimizer = next(
            item
            for item in captured["subagents"]
            if item["name"] == "experiment_optimizer"
        )
        assert {tool.name for tool in experiment_optimizer["tools"]} == {
            "register_experiment_objective",
            "register_candidate_idea",
            "run_experiment_trial",
        }
        assert not {
            "register_experiment_objective",
            "register_candidate_idea",
            "run_experiment_trial",
            "execute_goal_solver",
        } & {tool.name for tool in captured["tools"]}
        section_writer = next(
            item for item in captured["subagents"] if item["name"] == "section_writer"
        )
        assert {tool.name for tool in section_writer["tools"]} == {
            "draft_paper_section"
        }
        for reviewer_role in (
            "model_reviewer",
            "experiment_reviewer",
            "paper_reviewer",
            "fact_checker",
            "review_arbiter",
            "final_verifier",
        ):
            reviewer = next(
                item
                for item in captured["subagents"]
                if item["name"] == reviewer_role
            )
            assert {tool.name for tool in reviewer["tools"]} == {
                "read_review_packet",
                "submit_review_verdict",
            }
        assert captured["skills"] == ["/skills/base/", "/skills/project/"]
        assert captured["memory"] == ["/memory/AGENTS.md"]
        assert captured["permissions"] == (
            bundle.permission_profiles.coordinator.deepagent_permissions()
        )
        assert captured["backend"] is bundle.backend
        assert captured["interrupt_on"] == NATIVE_INTERRUPT_POLICY
        assert NATIVE_INTERRUPT_POLICY == {"package_submission": True}
        assert isinstance(captured["response_format"], ToolStrategy)
        assert captured["response_format"].schema is CoordinatorResult
        assert captured["checkpointer"] is persistence.checkpointer
        assert captured["store"] is persistence.store
        assert captured["name"] == "competition-paper-coordinator"


def test_native_coordinator_prompt_is_goal_driven_and_sequence_free():
    from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT

    prompt = NATIVE_COMPETITION_COORDINATOR_PROMPT
    lowered = prompt.lower()

    for required in (
        "goal",
        "invariant",
        "artifact",
        "readiness",
        "taskenvelope",
        "capability",
        "completion",
        "coordinatorresult",
        "support",
        "limit",
        "falsify",
        "agent-selected",
        "protected evaluator",
        "guardrail",
    ):
        assert required in lowered

    for forbidden in (
        "1. ingest_inputs",
        "must call in order",
        "stage_index",
        "application-selected next action",
        "你必须按阶段推进",
        "必须按顺序调用",
    ):
        assert forbidden not in lowered


def test_native_coordinator_prompt_separates_done_from_research_acceptance():
    from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT

    prompt = " ".join(NATIVE_COMPETITION_COORDINATOR_PROMPT.lower().split())

    for required in (
        "tool.completed",
        "subagent.completed",
        "done",
        "accepted",
        "verdict_id",
        "structural pivot",
        "partial",
    ):
        assert required in prompt
    assert "does not authorize downstream work" in prompt


def test_native_coordinator_recovers_when_task_predecessors_are_not_ready():
    from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT

    prompt = NATIVE_COMPETITION_COORDINATOR_PROMPT.lower()

    assert "task_envelope_not_ready" in prompt
    assert "model_strategist" in prompt
    assert "prepare_task_envelope again" in prompt
    assert "model_strategist is run-wide" in prompt
    assert "never pass goal_id to model_strategist" in prompt


def test_native_coordinator_reports_terminated_goal_scope_without_redispatch():
    from agent_app.deepagent.prompts import NATIVE_COMPETITION_COORDINATOR_PROMPT

    prompt = " ".join(NATIVE_COMPETITION_COORDINATOR_PROMPT.lower().split())

    assert "task_envelope_scope_terminated" in prompt
    assert "attempt_budget_exhausted" in prompt
    assert "never prepare or dispatch that goal again" in prompt
    assert "independently valid" in prompt


def test_problem_analyst_prompt_requires_dynamic_normalized_decomposition():
    from agent_app.deepagent.native_backend import build_native_permission_profiles
    from agent_app.deepagent.native_subagents import NativeSubagentCatalog

    class _Router:
        def resolve(self, _capability):
            return type("Route", (), {"model": object()})()

    tools = [
        *_domain_tools(),
        *[
            _domain_tool(name)
            for name in (
                "draft_model_goal",
                "execute_goal_solver",
                "register_experiment_objective",
                "register_candidate_idea",
                "run_experiment_trial",
            )
        ],
    ]
    catalog = NativeSubagentCatalog(
        model_router=_Router(),
        permission_profiles=build_native_permission_profiles(),
    )
    specs = catalog.build(tools)
    analyst = next(item for item in specs if item["name"] == "problem_analyst")
    prompt = analyst["system_prompt"].lower()

    assert "normalized numbered" in prompt
    assert "actual number" in prompt
    assert "dependency" in prompt
    assert "analyze_problem" in prompt
    assert "`问题 1：`" in analyst["system_prompt"]


def test_deepagent_package_exports_native_factory_without_changing_legacy_factory():
    from agent_app.deepagent import (
        CompetitionPaperRunner,
        create_native_competition_paper_agent,
    )
    from agent_app.deepagent.coordinator import create_competition_paper_agent

    assert CompetitionPaperRunner is not None
    assert callable(create_native_competition_paper_agent)
    assert callable(create_competition_paper_agent)
