from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from uuid import uuid4

from agent_app.config import APP_ROOT, Settings
from agent_app.deepagent.native_agent import create_native_competition_paper_agent
from agent_app.deepagent.native_backend import NativeBackendBundle
from agent_app.deepagent.native_completion import (
    NativeCompletionCheckSet,
    NativeContinuationDriver,
    NativeContinuationOutcome,
)
from agent_app.deepagent.native_models import CapabilityModelRouter
from agent_app.deepagent.native_persistence import NativePersistence
from agent_app.deepagent.native_model_plan_tools import (
    current_model_goal_draft_matches,
    persist_semantic_model_plan_repair_packet,
)
from agent_app.domain.models import ArtifactRef, RunResult, RunSpec, RunStatus
from agent_app.llm import create_llm
from agent_app.runtime import GoalEnvelope, RuntimeStatus, bootstrap_runtime
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.research_acceptance_contracts import ResearchPhase
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceSource,
    AcceptanceDisposition,
)
from agent_app.runtime.model_plan_acceptance import ModelPlanAcceptanceVerifier
from agent_app.services.rag_service import RagService
from agent_app.services.run_store import RunStore


CoordinatorFactory = Callable[..., Any]
NativeAgentFactory = Callable[..., Any]
NativeDriverFactory = Callable[..., NativeContinuationDriver]
ARTIFACT_KIND_BY_EXTENSION = {
    ".md": "markdown",
    ".py": "python",
    ".tex": "latex",
    ".json": "json",
}


class CompetitionPaperRunner:
    def __init__(
        self,
        output_root: Path | str | None = None,
        settings: Settings | None = None,
        coordinator_factory: CoordinatorFactory | None = None,
        event_handler: Callable[[dict[str, Any]], None] | None = None,
        native_agent_factory: NativeAgentFactory | None = None,
        native_driver_factory: NativeDriverFactory | None = None,
    ) -> None:
        self.settings = settings
        self.output_root = Path(output_root) if output_root is not None else APP_ROOT / "output" / "runs"
        self.run_store = RunStore(self.output_root)
        self.coordinator_factory = coordinator_factory
        self.event_handler = event_handler
        self.native_agent_factory = native_agent_factory
        self.native_driver_factory = native_driver_factory

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        output_root: Path | str | None = None,
        coordinator_factory: CoordinatorFactory | None = None,
        event_handler: Callable[[dict[str, Any]], None] | None = None,
        native_agent_factory: NativeAgentFactory | None = None,
        native_driver_factory: NativeDriverFactory | None = None,
    ) -> "CompetitionPaperRunner":
        return cls(
            output_root=output_root,
            settings=settings,
            coordinator_factory=coordinator_factory,
            event_handler=event_handler,
            native_agent_factory=native_agent_factory,
            native_driver_factory=native_driver_factory,
        )

    def run(self, spec: RunSpec) -> RunResult:
        state = self.run_store.create_run(spec)
        run_dir = self.run_store.run_dir(state.run_id)
        state.status = RunStatus.RUNNING
        self.run_store.save_state(state)

        requested_status = RunStatus.COMPLETED
        try:
            if self._native_runtime_enabled():
                outcome = self._run_native(state.run_id, run_dir, spec)
                requested_status = self._legacy_status_from_runtime(outcome.status)
                summary = self._summarize_response(outcome.response)
            else:
                response = self._run_legacy(state.run_id, run_dir, spec)
                requested_status = self._status_from_response(response)
                summary = self._summarize_response(response)
            state = self.run_store.load_state(state.run_id)
        except Exception as exc:
            state = self._load_latest_state(state)
            requested_status = RunStatus.FAILED
            summary = str(exc)

        state.artifacts = self._collect_artifacts(run_dir)
        state.status = self._resolve_status(requested_status, state)
        if state.status == RunStatus.PARTIAL and self._has_failed_quality_report(state):
            summary = self._quality_failure_summary(state)
        self.run_store.save_state(state)
        return RunResult(
            run_id=state.run_id,
            status=state.status,
            stage=state.stage,
            artifacts=state.artifacts,
            quality_reports=state.quality_reports,
            summary=summary,
        )

    def resume(self, run_id: str) -> RunResult:
        if self.settings is None:
            raise RuntimeError("resume-existing-run requires configured model settings")
        state = self.run_store.load_state(run_id)
        if state.status is RunStatus.COMPLETED:
            raise RuntimeError("completed runs cannot be resumed")
        run_dir = self.run_store.run_dir(run_id)
        runtime_dir = run_dir / ".runtime"
        required_persistence = (
            runtime_dir / "runtime.sqlite3",
            runtime_dir / "checkpoints.sqlite3",
            runtime_dir / "store.sqlite3",
        )
        if not all(path.is_file() and not path.is_symlink() for path in required_persistence):
            raise RuntimeError(
                "resume-existing-run requires existing native persistence databases"
            )

        state.status = RunStatus.RUNNING
        self.run_store.save_state(state)
        requested_status = RunStatus.PARTIAL
        try:
            checkpoint_namespace = f"resume_{uuid4().hex}"
            snapshot = self._native_resume_snapshot(run_id, run_dir, state.spec)
            self._record_native_resume_directive(
                run_id,
                run_dir,
                state.spec,
                snapshot["next_action"],
            )
            prepared_envelope = self._prepare_bound_model_goal_resume(
                run_id,
                run_dir,
                state.spec,
                snapshot["next_action"],
            )
            if prepared_envelope is not None:
                snapshot["prepared_task_envelope"] = prepared_envelope
            outcome = self._run_native(
                run_id,
                run_dir,
                state.spec,
                initial_input=self._build_native_resume_payload(
                    run_id,
                    run_dir,
                    state.spec,
                    snapshot=snapshot,
                ),
                checkpoint_namespace=checkpoint_namespace,
            )
            requested_status = self._legacy_status_from_runtime(outcome.status)
            summary = self._summarize_response(outcome.response)
            state = self.run_store.load_state(run_id)
        except Exception as exc:
            state = self._load_latest_state(state)
            requested_status = RunStatus.FAILED
            summary = str(exc)

        state.artifacts = self._collect_artifacts(run_dir)
        state.status = self._resolve_status(requested_status, state)
        if state.status == RunStatus.PARTIAL and self._has_failed_quality_report(state):
            summary = self._quality_failure_summary(state)
        self.run_store.save_state(state)
        return RunResult(
            run_id=state.run_id,
            status=state.status,
            stage=state.stage,
            artifacts=state.artifacts,
            quality_reports=state.quality_reports,
            summary=summary,
        )

    def _run_legacy(self, run_id: str, run_dir: Path, spec: RunSpec) -> Any:
        coordinator = self._create_coordinator()
        return coordinator.invoke(self._build_coordinator_payload(run_id, run_dir, spec))

    def _run_native(
        self,
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
        *,
        initial_input: dict[str, Any] | None = None,
        checkpoint_namespace: str = "",
    ) -> NativeContinuationOutcome:
        if self.settings is None:
            raise RuntimeError("native DeepAgent runtime requires settings")

        runtime_services = bootstrap_runtime(
            run_id,
            run_dir,
            self._build_native_goal(run_id, spec),
        )
        from agent_app.tools.competition import make_competition_tools

        domain_tools = make_competition_tools(
            run_store=self.run_store,
            **self._domain_tool_services(),
        )
        model_router = CapabilityModelRouter.from_settings(
            self.settings,
            event_ledger=runtime_services.event_ledger,
            run_id=run_id,
        )
        knowledge_dir = Path(
            getattr(self.settings, "knowledge_root", APP_ROOT / "knowledge_base")
        )
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        agent_factory = (
            self.native_agent_factory or create_native_competition_paper_agent
        )
        driver_factory = self.native_driver_factory or NativeContinuationDriver

        with NativePersistence.open(runtime_services.runtime_dir) as persistence:
            backend_bundle = NativeBackendBundle.build(
                run_dir=run_dir,
                knowledge_dir=knowledge_dir,
                base_skills_dir=APP_ROOT / "skills" / "base",
                project_skills_dir=APP_ROOT / "skills" / "project",
                memory_seed_path=APP_ROOT / "memory" / "AGENTS.md",
                store=persistence.store,
            )
            agent = agent_factory(
                domain_tools=domain_tools,
                runtime_services=runtime_services,
                persistence=persistence,
                backend_bundle=backend_bundle,
                model_router=model_router,
            )
            driver = driver_factory(
                runtime_services=runtime_services,
                persistence=persistence,
                completion_checks=NativeCompletionCheckSet(
                    runtime_services,
                    self.run_store,
                ),
                thread_config=persistence.thread_config(
                    run_id,
                    checkpoint_namespace,
                ),
            )
            return driver.run(
                agent,
                initial_input
                or self._build_native_coordinator_payload(run_id, run_dir, spec),
            )

    def _native_runtime_enabled(self) -> bool:
        return bool(
            self.settings is not None
            and self.settings.deepagent_native_runtime
        )

    def _domain_tool_services(self) -> dict[str, Any]:
        service_loader = getattr(self, "_runtime_services", None)
        if callable(service_loader):
            return service_loader()
        if self.settings is None or not self.settings.vision_api_key:
            return {}
        from agent_app.deepagent.native_models import DEFAULT_MIMO_API_BASE
        from agent_app.knowledge.model_clients import MimoSearchJsonGenerator
        from agent_app.services.evidence_retrieval import (
            MimoEvidenceRetriever,
            MimoTextSearchClient,
        )

        generator = MimoSearchJsonGenerator(
            api_key=self.settings.vision_api_key,
            api_base=self.settings.vision_api_base or DEFAULT_MIMO_API_BASE,
            model=self.settings.vision_model,
            timeout=self.settings.tool_timeout,
        )
        return {
            "evidence_service": MimoEvidenceRetriever(
                MimoTextSearchClient(generator)
            )
        }

    @staticmethod
    def _build_native_goal(run_id: str, spec: RunSpec) -> GoalEnvelope:
        return GoalEnvelope(
            run_id=run_id,
            objective=spec.question,
            constraints=[
                "Use only registered current-run inputs for numerical claims.",
                "Infer every subproblem from the supplied statement.",
                "Do not fabricate executed code, results, sources, or review outcomes.",
            ],
            acceptance_criteria=[
                "Every recognized subproblem has a derived and verified solution.",
                "Experiments map evidence to bounded paper conclusions.",
                "The paper and submission package reference current artifact versions.",
                "All blocking deterministic and independent reviews pass.",
            ],
        )

    def _build_native_coordinator_payload(
        self,
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
    ) -> dict[str, Any]:
        data_files = [str(path) for path in spec.data_files]
        reference_files = [str(path) for path in spec.reference_files]
        instruction = self._build_native_user_instruction(
            run_id,
            spec,
            data_files,
            reference_files,
        )
        return {
            "messages": [{"role": "user", "content": instruction}],
            "run_id": run_id,
            "run_dir": str(run_dir),
            "question": spec.question,
            "data_files": data_files,
            "reference_files": reference_files,
        }

    def _build_native_resume_payload(
        self,
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
        *,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = snapshot or self._native_resume_snapshot(run_id, run_dir, spec)
        next_action = snapshot["next_action"]
        prepared = snapshot.get("prepared_task_envelope")
        prepare_args = {
            "run_id": run_id,
            "subagent_type": str(next_action.get("role") or ""),
            "objective": self._resume_action_objective(run_dir, next_action),
            "input_paths": [],
            "acceptance_checks": [],
            "goal_id": str(next_action.get("goal_id") or ""),
        }
        instruction = json.dumps(
            {
                "type": "resume_existing_run",
                "run_id": run_id,
                "durable_state": snapshot,
                "prepare_task_envelope_args": prepare_args,
                "prepared_task_envelope": prepared,
                "directive": (
                    "Trust durable_state over remembered conversation. Execute only "
                    "durable_state.next_action. If prepared_task_envelope is present, "
                    "call task directly with its canonical_description unchanged. "
                    "Otherwise call prepare_task_envelope exactly once "
                    "with prepare_task_envelope_args, then call task using the returned "
                    "canonical_description unchanged. Never construct, summarize, or "
                    "edit task.description yourself. Do not call ingest_inputs, repeat "
                    "an accepted phase, or replace accepted artifacts. Re-read durable "
                    "ledgers only if that task "
                    "returns a stale-binding error. This explicit audited resume resets "
                    "the bounded automatic timeout window for durable_state.next_action; "
                    "historical task_timeout_budget_exhausted events do not cancel this "
                    "new binding and must not be reported as a permanent deadlock."
                ),
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return {
            "messages": [{"role": "user", "content": instruction}],
            "run_id": run_id,
            "run_dir": str(run_dir),
            "question": "Resume only the durable next action.",
            "data_files": [],
            "reference_files": [],
        }

    @staticmethod
    def _resume_action_objective(
        run_dir: Path,
        next_action: dict[str, Any],
    ) -> str:
        generic = "Execute the exact durably bound resume action."
        role = str(next_action.get("role") or "")
        goal_id = str(next_action.get("goal_id") or "")
        if role != "experiment_runner" or not goal_id:
            return generic
        contract_path = run_dir / "contracts" / "experiments" / f"{goal_id}.json"
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return generic
        if not isinstance(contract, dict):
            return generic

        objective = contract.get("experiment_goal") or contract.get("objective")
        entrypoint = contract.get("entrypoint")
        outputs = (
            contract.get("expected_outputs")
            or contract.get("required_outputs")
            or contract.get("output_schemas")
        )
        checks = contract.get("validation_checks")
        payload = {
            "goal_id": goal_id,
            "experiment_goal": objective or f"solve and verify {goal_id}",
            "entrypoint": entrypoint,
            "required_outputs": outputs,
            "validation_checks": checks,
            "conclusion_links": contract.get("experiment_to_conclusion_links"),
        }
        return (
            "Advance the bound goal from its current experiment contract. Prepare a "
            "fresh TaskEnvelope and obey its expected_output_type exactly. In a "
            "GoalSubmissionArtifactDraft phase, create only the named submission "
            "target and return; in GoalSolutionExecution, call execute_goal_solver "
            "until it produces an accepted verdict or governed diagnostics. Contract "
            "summary: "
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        )

    @staticmethod
    def _prepare_bound_model_goal_resume(
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
        next_action: dict[str, Any],
    ) -> dict[str, Any] | None:
        if str(next_action.get("role") or "") != "model_goal_strategist":
            return None
        from agent_app.deepagent.native_task_envelopes import build_task_envelope_tool

        services = bootstrap_runtime(
            run_id,
            run_dir,
            CompetitionPaperRunner._build_native_goal(run_id, spec),
        )
        tool = build_task_envelope_tool(
            services,
            [
                {
                    "name": "model_goal_strategist",
                    "tools": [SimpleNamespace(name="draft_model_goal")],
                }
            ],
        )
        return tool.invoke(
            {
                "run_id": run_id,
                "subagent_type": "model_goal_strategist",
                "objective": "Execute the exact durably bound resume action.",
                "input_paths": [],
                "acceptance_checks": [],
                "goal_id": str(next_action.get("goal_id") or ""),
            }
        )

    @staticmethod
    def _record_native_resume_directive(
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
        next_action: dict[str, Any],
    ) -> None:
        services = bootstrap_runtime(
            run_id,
            run_dir,
            CompetitionPaperRunner._build_native_goal(run_id, spec),
        )
        services.event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type="run.resume_next_action_bound",
                actor_id="competition_paper_runner",
                payload={
                    "role": str(next_action.get("role") or ""),
                    "goal_id": str(next_action.get("goal_id") or ""),
                },
            )
        )

    def _native_resume_snapshot(
        self,
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
    ) -> dict[str, Any]:
        services = bootstrap_runtime(
            run_id,
            run_dir,
            self._build_native_goal(run_id, spec),
        )
        self._revalidate_model_plan_after_policy_change(services)
        graph = services.goal_graph_store.current(run_id)
        phases: dict[str, Any] = {}
        for phase in (ResearchPhase.PROBLEM_ANALYSIS, ResearchPhase.MODEL_PLANNING):
            accepted = services.research_acceptance_ledger.current_acceptance(
                run_id,
                phase,
                "",
            )
            latest = services.research_acceptance_ledger.latest_attempt(
                run_id,
                phase,
                "",
            )
            verdict = (
                services.research_acceptance_ledger.get_verdict(latest.verdict_id)
                if latest is not None and latest.verdict_id
                else None
            )
            phases[phase.value] = {
                "accepted_verdict_id": accepted.verdict_id if accepted else "",
                "latest_state": latest.state.value if latest else "missing",
                "latest_verdict_id": verdict.verdict_id if verdict else "",
                "finding_codes": (
                    [finding.code for finding in verdict.findings]
                    if verdict is not None
                    else []
                ),
            }
        repair = services.artifact_graph.current(
            run_id,
            Path("contracts/model_plan_repair_packet.json"),
        )
        completed_roles = {
            str(event.payload.get("subagent_type") or "")
            for event in services.event_ledger.list_after(run_id)
            if event.event_type == "subagent.completed"
        }
        if "data_auditor" not in completed_roles:
            next_action = {"role": "data_auditor", "goal_id": ""}
        elif "research_scout" not in completed_roles:
            next_action = {"role": "research_scout", "goal_id": ""}
        elif not phases[ResearchPhase.PROBLEM_ANALYSIS.value]["accepted_verdict_id"]:
            next_action = {"role": "problem_analyst", "goal_id": ""}
        elif not phases[ResearchPhase.MODEL_PLANNING.value]["accepted_verdict_id"]:
            missing_model_goal = self._first_missing_model_goal(services, graph)
            next_action = (
                {"role": "model_goal_strategist", "goal_id": missing_model_goal}
                if missing_model_goal
                else {"role": "model_strategist", "goal_id": ""}
            )
        else:
            ready_goal = self._first_ready_experiment_goal(services, graph)
            next_action = (
                {"role": "experiment_runner", "goal_id": ready_goal}
                if ready_goal
                else {"role": "continue_ready_goal_or_review", "goal_id": ""}
            )
        return {
            "goal_graph": {
                "digest": graph.digest if graph is not None else "",
                "nodes": (
                    [
                        {
                            "id": node.goal_id,
                            "dependencies": list(node.dependencies),
                        }
                        for node in graph.nodes
                    ]
                    if graph is not None
                    else []
                ),
            },
            "research_phases": phases,
            "model_plan_repair_packet": (
                {
                    "artifact_id": repair.artifact_id,
                    "version": repair.version,
                    "digest": repair.digest,
                    "repair_goal_ids": repair.metadata.get("repair_goal_ids", []),
                }
                if repair is not None
                else None
            ),
            "next_action": next_action,
        }

    @staticmethod
    def _revalidate_model_plan_after_policy_change(services: Any) -> None:
        ledger = services.research_acceptance_ledger
        latest = ledger.latest_attempt(
            services.run_id, ResearchPhase.MODEL_PLANNING, ""
        )
        if latest is None or not latest.verdict_id:
            return
        prior = ledger.get_verdict(latest.verdict_id)
        verifier = ModelPlanAcceptanceVerifier()
        if (
            prior is None
            or prior.policy_digest == verifier.policy_digest
        ):
            return
        graph = services.goal_graph_store.current(services.run_id)
        if graph is None or ledger.current_acceptance(
            services.run_id, ResearchPhase.PROBLEM_ANALYSIS, ""
        ) is None:
            return
        models: dict[str, tuple[AcceptanceArtifactRef, dict[str, Any]]] = {}
        experiments: dict[str, tuple[AcceptanceArtifactRef, dict[str, Any]]] = {}
        output_refs: list[AcceptanceArtifactRef] = []
        input_refs: list[AcceptanceArtifactRef] = []
        for artifact in services.artifact_graph.list_current(services.run_id):
            ref = AcceptanceArtifactRef(
                artifact_id=artifact.artifact_id,
                logical_path=artifact.logical_path,
                version=artifact.version,
                digest=artifact.digest,
            )
            if (
                artifact.kind not in {"model_contract", "experiment_contract"}
                and artifact.logical_path.parts[:1]
                not in {
                    ("experiments",),
                    ("subproblems",),
                    ("results",),
                    ("paper",),
                    ("reports",),
                }
                and artifact.logical_path
                not in {
                    Path("contracts/modeling_plan.json"),
                    Path("contracts/solver_strategies.json"),
                    Path("model_plan.json"),
                    Path("modeling_report.md"),
                }
            ):
                input_refs.append(ref)
                continue
            if artifact.kind not in {"model_contract", "experiment_contract"}:
                continue
            payload = json.loads(
                (services.run_dir / artifact.logical_path).read_text(encoding="utf-8")
            )
            if not isinstance(payload, dict):
                return
            goal_id = str(artifact.metadata.get("goal_id") or artifact.logical_path.stem)
            (models if artifact.kind == "model_contract" else experiments)[goal_id] = (
                ref,
                payload,
            )
            output_refs.append(ref)
        verification = verifier.verify(
            accepted_graph=graph,
            candidate_graph=graph,
            model_contracts=models,
            experiment_contracts=experiments,
        )
        event_id = f"event_policy_revalidation_{uuid4().hex}"
        attempt = ledger.start_attempt(
            run_id=services.run_id,
            phase=ResearchPhase.MODEL_PLANNING,
            scope_id="",
            input_artifacts=input_refs,
            direction_fingerprint=verifier.policy_digest,
            started_by_event_id=event_id,
            verifier_policy_digest=verifier.policy_digest,
        )
        done = ledger.mark_done(
            attempt.attempt_id,
            output_artifacts=output_refs,
            completed_by_event_id=event_id,
        )
        verdict_kwargs = {
            "source": AcceptanceSource.DETERMINISTIC,
            "verifier_id": verifier.verifier_id,
            "verifier_version": verifier.verifier_version,
            "policy_digest": verification.policy_digest,
            "packet_digest": verification.packet_digest,
            "findings": verification.findings,
        }
        if verification.accepted:
            ledger.accept(done.attempt_id, **verdict_kwargs)
        else:
            goal_id_by_artifact_id = {
                ref.artifact_id: goal_id
                for goal_id, (ref, _payload) in [
                    *models.items(),
                    *experiments.items(),
                ]
            }
            repair_goal_ids = sorted(
                {
                    goal_id_by_artifact_id[artifact_id]
                    for finding in verification.findings
                    for artifact_id in finding.artifact_ids
                    if artifact_id in goal_id_by_artifact_id
                }
            )
            persist_semantic_model_plan_repair_packet(
                services,
                graph=graph,
                repair_goal_ids=repair_goal_ids,
                message=" ".join(
                    finding.message for finding in verification.findings
                ),
            )
            ledger.reject(
                done.attempt_id,
                **verdict_kwargs,
                required_changes=verification.required_changes,
                rejection_fingerprint=verification.rejection_fingerprint,
            )

    @staticmethod
    def _first_ready_experiment_goal(services: Any, graph: Any) -> str:
        if graph is None:
            return ""
        accepted = {
            goal_id
            for goal_id in graph.topological_order()
            if services.research_acceptance_ledger.current_acceptance(
                services.run_id,
                ResearchPhase.GOAL_SOLUTION,
                goal_id,
            )
            is not None
        }
        nodes = {node.goal_id: node for node in graph.nodes}
        for goal_id in graph.topological_order():
            if goal_id in accepted:
                continue
            if all(dependency in accepted for dependency in nodes[goal_id].dependencies):
                return goal_id
        return ""

    @staticmethod
    def _first_missing_model_goal(services: Any, graph: Any) -> str:
        if graph is None:
            return ""
        for goal_id in graph.topological_order():
            if not current_model_goal_draft_matches(services, graph, goal_id):
                return goal_id
        return ""

    @staticmethod
    def _build_native_user_instruction(
        run_id: str,
        spec: RunSpec,
        data_files: list[str],
        reference_files: list[str],
    ) -> str:
        data_block = "\n".join(f"- {path}" for path in data_files) or "- none"
        reference_block = (
            "\n".join(f"- {path}" for path in reference_files) or "- none"
        )
        return (
            "# Goal\n"
            f"{spec.question}\n\n"
            f"run_id: {run_id}\n"
            f"output_profile: {spec.output_profile}\n\n"
            "# Constraints\n"
            "- Use current-run files and verified artifacts for all material claims.\n"
            "- Infer the number and dependencies of subproblems from the statement.\n"
            "- Preserve failed approaches, uncertainty, and conclusion boundaries.\n"
            "- Respect permissions, budgets, and human interrupts.\n\n"
            "# Data Inputs\n"
            f"{data_block}\n\n"
            "# Reference Inputs\n"
            f"{reference_block}\n\n"
            "# Acceptance Criteria\n"
            "- Each required subproblem is modeled, solved, and validated.\n"
            "- Every experiment states how it may support, limit, or falsify a paper conclusion.\n"
            "- Paper claims resolve to current result or source evidence.\n"
            "- Independent reviews pass and the submission package is current."
        )

    def _build_coordinator_payload(self, run_id: str, run_dir: Path, spec: RunSpec) -> dict[str, Any]:
        data_files = [str(path) for path in spec.data_files]
        reference_files = [str(path) for path in spec.reference_files]
        question = self._build_user_instruction(run_id, run_dir, spec, data_files, reference_files)
        return {
            "messages": [{"role": "user", "content": question}],
            "run_id": run_id,
            "run_dir": str(run_dir),
            "question": question,
            "data_files": data_files,
            "reference_files": reference_files,
        }

    def _build_user_instruction(
        self,
        run_id: str,
        run_dir: Path,
        spec: RunSpec,
        data_files: list[str],
        reference_files: list[str],
    ) -> str:
        data_block = "\n".join(f"- {path}" for path in data_files) or "- 无"
        reference_block = "\n".join(f"- {path}" for path in reference_files) or "- 无"
        return (
            "请严格执行数学建模竞赛论文生产工作流，并使用工具完成每个阶段，不要只给聊天式建议。\n\n"
            f"run_id: {run_id}\n"
            f"run_dir: {run_dir}\n\n"
            "## 用户赛题 / 研究任务\n"
            f"{spec.question}\n\n"
            "## 数据文件\n"
            f"{data_block}\n\n"
            "## 参考文件\n"
            f"{reference_block}\n\n"
            "## 必须按顺序调用的工具\n"
            "1. ingest_inputs\n"
            "2. analyze_problem\n"
            "3. audit_data\n"
            "4. retrieve_evidence\n"
            "5. plan_model\n"
            "6. run_experiment\n"
            "7. draft_competition_paper\n"
            "8. review_submission\n"
            "9. package_submission\n\n"
            "每个工具调用都必须传入上面的 run_id。最终只总结 run 目录中真实存在的产物。"
        )

    def _create_coordinator(self) -> Any:
        if self.coordinator_factory is not None:
            return self.coordinator_factory(
                run_store=self.run_store,
                settings=self.settings,
                event_handler=self.event_handler,
            )
        if self.settings is None:
            raise RuntimeError("CompetitionPaperRunner requires settings when no coordinator_factory is provided")

        from agent_app.deepagent.coordinator import create_competition_paper_agent

        llm = create_llm(self.settings)
        services = self._runtime_services()
        return create_competition_paper_agent(
            llm=llm,
            run_store=self.run_store,
            event_handler=self.event_handler,
            **services,
        )

    def _runtime_services(self) -> dict[str, Any]:
        if self.settings is None or not self.settings.knowledge_rag_enabled:
            return {}
        current_pointer = self.settings.knowledge_index_root / "current.json"
        if not current_pointer.is_file():
            return {}
        rag_service = RagService(
            index_root=self.output_root.parent / "rag_indexes",
            embedding_api_key=self.settings.embedding_api_key,
            knowledge_root=self.settings.knowledge_root,
            knowledge_index_root=self.settings.knowledge_index_root,
        )
        rag_service.current_knowledge_index_manifest()
        return {"rag_service": rag_service}

    def _collect_artifacts(self, run_dir: Path) -> list[ArtifactRef]:
        artifacts: list[ArtifactRef] = []
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            relative_path = path.relative_to(run_dir)
            if ".runtime" in relative_path.parts:
                continue
            artifacts.append(
                ArtifactRef(
                    name=path.name,
                    path=relative_path,
                    kind=self._artifact_kind(path),
                )
            )
        return artifacts

    def _artifact_kind(self, path: Path) -> str:
        extension = path.suffix.lower()
        return ARTIFACT_KIND_BY_EXTENSION.get(extension, extension.lstrip("."))

    def _has_core_submission_artifacts(self, artifacts: list[ArtifactRef]) -> bool:
        names = {artifact.path.name for artifact in artifacts}
        return {"modeling_report.md", "solve.py", "paper.tex"}.issubset(names)

    def _has_failed_quality_report(self, state: Any) -> bool:
        return any(not report.passed for report in state.quality_reports)

    def _resolve_status(self, requested_status: RunStatus, state: Any) -> RunStatus:
        has_core_artifacts = self._has_core_submission_artifacts(state.artifacts)
        if self._has_failed_quality_report(state) and has_core_artifacts:
            return RunStatus.PARTIAL
        if requested_status == RunStatus.COMPLETED and not has_core_artifacts:
            return RunStatus.PARTIAL
        return requested_status

    def _quality_failure_summary(self, state: Any) -> str:
        failed_reports = [report for report in state.quality_reports if not report.passed]
        fixes = [
            fix
            for report in failed_reports
            for fix in report.required_fixes
            if fix
        ]
        if fixes:
            return "质量审查未通过，需要修改：" + "；".join(fixes[:6])
        findings = [
            finding
            for report in failed_reports
            for finding in report.findings
            if finding
        ]
        if findings:
            return "质量审查未通过，关键发现：" + "；".join(findings[:6])
        return "质量审查未通过，需要修改后继续。"

    def _load_latest_state(self, state: Any) -> Any:
        try:
            return self.run_store.load_state(state.run_id)
        except Exception:
            return state

    def _status_from_response(self, response: Any) -> RunStatus:
        if isinstance(response, dict):
            status = response.get("status")
            if status in {item.value for item in RunStatus}:
                return RunStatus(status)
            quality_report = response.get("quality_report")
            if isinstance(quality_report, dict) and quality_report.get("passed") is False:
                return RunStatus.PARTIAL
        return RunStatus.COMPLETED

    @staticmethod
    def _legacy_status_from_runtime(status: RuntimeStatus) -> RunStatus:
        status = RuntimeStatus(status)
        if status == RuntimeStatus.COMPLETED:
            return RunStatus.COMPLETED
        if status == RuntimeStatus.FAILED:
            return RunStatus.FAILED
        return RunStatus.PARTIAL

    def _summarize_response(self, response: Any) -> str:
        if isinstance(response, dict):
            messages = response.get("messages")
            if isinstance(messages, list) and messages:
                last_message = messages[-1]
                if isinstance(last_message, dict):
                    content = last_message.get("content")
                    if content is not None:
                        return str(content)
                content = getattr(last_message, "content", None)
                if content is not None:
                    return str(content)
        return str(response)
