from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from deepagents.middleware.subagents import SubAgent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import BaseTool

from agent_app.deepagent.native_backend import (
    NativePermissionProfiles,
    PermissionRole,
)
from agent_app.deepagent.native_contracts import Capability, SubagentResult
from agent_app.deepagent.native_models import CapabilityModelRouter


@dataclass(frozen=True)
class _SubagentDefinition:
    name: str
    description: str
    responsibility: str
    capability: Capability
    tool_names: tuple[str, ...]
    permission_role: PermissionRole
    skills: tuple[str, ...]


_BASE_SKILLS = ("/skills/base/",)
_ALL_SKILLS = ("/skills/base/", "/skills/project/")

_DEFINITIONS = (
    _SubagentDefinition(
        name="problem_analyst",
        description=(
            "Reconstruct and decompose an arbitrary competition statement into "
            "explicit, dependency-aware subproblems and deliverables."
        ),
        responsibility=(
            "Validate the source statement, infer the actual subproblem structure, "
            "and produce a precise problem contract without solving downstream work."
        ),
        capability=Capability.MATHEMATICAL_REASONING,
        tool_names=("analyze_problem",),
        permission_role="coordinator",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="data_auditor",
        description=(
            "Audit current-run tables and datasets for schema, units, missingness, "
            "quality risks, and usable evidence."
        ),
        responsibility=(
            "Inspect only current-run data, report defects and ambiguity, and avoid "
            "inventing values or choosing a final model."
        ),
        capability=Capability.MATHEMATICAL_REASONING,
        tool_names=("audit_data",),
        permission_role="experimenter",
        skills=_BASE_SKILLS,
    ),
    _SubagentDefinition(
        name="research_scout",
        description=(
            "Retrieve method and literature candidates with provenance, applicability, "
            "and source-quality boundaries."
        ),
        responsibility=(
            "Use governed retrieval, distinguish external context from current-run "
            "evidence, and return only source-verifiable findings."
        ),
        capability=Capability.ONLINE_RETRIEVAL,
        tool_names=("retrieve_evidence",),
        permission_role="reviewer",
        skills=_BASE_SKILLS,
    ),
    _SubagentDefinition(
        name="model_goal_strategist",
        description=(
            "Derive one complete, schema-valid mathematical model draft for one exact "
            "GoalGraph node."
        ),
        responsibility=(
            "Keep the model specific to the bound goal, preserve dependencies, and map "
            "its minimum experiment to a bounded conclusion."
        ),
        capability=Capability.MATHEMATICAL_REASONING,
        tool_names=("draft_model_goal",),
        permission_role="coordinator",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="model_strategist",
        description=(
            "Derive and compare mathematically suitable candidate models, assumptions, "
            "equations, and minimum proofs of concept."
        ),
        responsibility=(
            "Select methods from problem structure and evidence, make derivations "
            "auditable, and map each experiment to a bounded paper conclusion."
        ),
        capability=Capability.MATHEMATICAL_REASONING,
        tool_names=("plan_model",),
        permission_role="coordinator",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="experiment_runner",
        description=(
            "Author and execute one real, evidence-producing solver for an exact "
            "GoalGraph node in a network-isolated governed workspace."
        ),
        responsibility=(
            "Use the bound goal and input artifact versions to build a complete staged "
            "solution package, execute its solver, repair deterministic failures, and "
            "promote only verified numerical evidence."
        ),
        capability=Capability.EXPERIMENT_EXECUTION,
        tool_names=("execute_goal_solver",),
        permission_role="experimenter",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="experiment_optimizer",
        description=(
            "Execute reproducible model and algorithm experiments within an approved "
            "budget and preserve all result evidence."
        ),
        responsibility=(
            "Implement and run the minimum decisive experiments, record failures, and "
            "never alter inputs, evaluators, rubrics, or review artifacts."
        ),
        capability=Capability.EXPERIMENT_EXECUTION,
        tool_names=(
            "register_experiment_objective",
            "register_candidate_idea",
            "run_experiment_trial",
        ),
        permission_role="experimenter",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="statistical_validator",
        description=(
            "Independently validate metrics, uncertainty, robustness, leakage risks, "
            "and the limits of numerical conclusions."
        ),
        responsibility=(
            "Read frozen experiment evidence, challenge the validation design, and "
            "return a read-only verdict with exact locators."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_BASE_SKILLS,
    ),
    _SubagentDefinition(
        name="section_writer",
        description=(
            "Write one bounded competition-paper section from approved current-run "
            "evidence and established notation."
        ),
        responsibility=(
            "Draft only the assigned section, preserve evidence boundaries, and avoid "
            "changing code, results, claims, or review reports. Use only safe governed "
            "IDs, submit only locked tokens already present in the Markdown, and repair "
            "then retry any invalid_section_submission result."
        ),
        capability=Capability.PAPER_WRITING,
        tool_names=(),
        permission_role="writer",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="model_reviewer",
        description=(
            "Review mathematical formulation, assumptions, derivation correctness, "
            "method fit, and model limitations."
        ),
        responsibility=(
            "Issue a read-only model verdict with criterion-level evidence and no edits."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="experiment_reviewer",
        description=(
            "Review implementation, reproducibility, baselines, metrics, robustness, "
            "and experiment-to-conclusion support."
        ),
        responsibility=(
            "Issue a read-only experiment verdict and identify unsupported or stale "
            "results without revising them."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="paper_reviewer",
        description=(
            "Review competition-paper structure, exposition, notation, figures, tables, "
            "citations, and consistency with verified results."
        ),
        responsibility=(
            "Issue a read-only paper verdict with actionable evidence locators and no "
            "rewriting."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="fact_checker",
        description=(
            "Verify local numerical claims and external factual or citation claims "
            "against approved evidence."
        ),
        responsibility=(
            "Return claim-by-claim support, contradiction, or uncertainty with precise "
            "locators; never edit the claims being checked."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_BASE_SKILLS,
    ),
    _SubagentDefinition(
        name="review_arbiter",
        description=(
            "Resolve material disagreements among independent model, experiment, paper, "
            "and fact-check verdicts."
        ),
        responsibility=(
            "Compare cited evidence, explain the resolution, and preserve unresolved "
            "uncertainty without editing evaluated artifacts."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="reviewer",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="revision_integrator",
        description=(
            "Apply an approved bounded revision packet across modeling, experiments, or "
            "paper sections while preserving dependency integrity."
        ),
        responsibility=(
            "Change only the authorized scope, rerun required verification, and report "
            "which artifacts became stale or were superseded."
        ),
        capability=Capability.ORCHESTRATION,
        tool_names=(),
        permission_role="coordinator",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="final_verifier",
        description=(
            "Perform immutable read-only acceptance against the current goal, artifacts, "
            "reviews, evidence, and submission package."
        ),
        responsibility=(
            "Return the final verification verdict without repairing, packaging, or "
            "modifying any artifact."
        ),
        capability=Capability.REVIEW,
        tool_names=(),
        permission_role="final_verifier",
        skills=_ALL_SKILLS,
    ),
    _SubagentDefinition(
        name="general-purpose",
        description=(
            "Read-only fallback for bounded analysis that does not match a specialist; "
            "it has no domain mutation or delegation tools."
        ),
        responsibility=(
            "Read the explicitly supplied scope, answer the bounded question, and do not "
            "delegate, publish, package, or modify files."
        ),
        capability=Capability.ORCHESTRATION,
        tool_names=(),
        permission_role="final_verifier",
        skills=_BASE_SKILLS,
    ),
)


class NativeSubagentCatalog:
    def __init__(
        self,
        *,
        model_router: CapabilityModelRouter,
        permission_profiles: NativePermissionProfiles,
    ) -> None:
        self.model_router = model_router
        self.permission_profiles = permission_profiles

    @property
    def capabilities_by_role(self) -> Mapping[str, Capability]:
        return MappingProxyType(
            {definition.name: definition.capability for definition in _DEFINITIONS}
        )

    def build(
        self,
        domain_tools: Sequence[BaseTool | Any],
        role_tools: Mapping[str, Sequence[BaseTool | Any]] | None = None,
    ) -> list[SubAgent]:
        tools_by_name = self._index_tools(domain_tools)
        local_tools = {} if role_tools is None else dict(role_tools)
        known_roles = {definition.name for definition in _DEFINITIONS}
        unknown_roles = sorted(set(local_tools) - known_roles)
        if unknown_roles:
            raise ValueError(
                "role tools reference unknown subagents: " + ", ".join(unknown_roles)
            )
        required_names = {
            name
            for definition in _DEFINITIONS
            for name in definition.tool_names
        }
        missing = sorted(required_names - tools_by_name.keys())
        if missing:
            raise ValueError(
                "native subagent catalog is missing domain tools: "
                + ", ".join(missing)
            )

        specs: list[SubAgent] = []
        for definition in _DEFINITIONS:
            route = self.model_router.resolve(definition.capability)
            profile = self.permission_profiles.for_role(definition.permission_role)
            role_tools_by_name = self._index_tools(
                local_tools.get(definition.name, ()),
                label=f"{definition.name} role",
            )
            duplicates = sorted(set(definition.tool_names) & set(role_tools_by_name))
            if duplicates:
                raise ValueError(
                    f"duplicate tools inside subagent {definition.name}: "
                    + ", ".join(duplicates)
                )
            spec = {
                    "name": definition.name,
                    "description": definition.description,
                    "system_prompt": self._system_prompt(definition),
                    "tools": [
                        tools_by_name[name] for name in definition.tool_names
                    ]
                    + list(role_tools_by_name.values()),
                    "model": route.model,
                    "skills": list(definition.skills),
                    "permissions": profile.deepagent_permissions(),
                    "response_format": (
                        None
                        if definition.name == "model_goal_strategist"
                        else ToolStrategy(SubagentResult)
                    ),
                }
            specs.append(spec)
        return specs

    @staticmethod
    def _index_tools(
        domain_tools: Sequence[BaseTool | Any],
        *,
        label: str = "domain",
    ) -> dict[str, Any]:
        indexed: dict[str, Any] = {}
        for tool in domain_tools:
            name = getattr(tool, "name", None)
            if not isinstance(name, str) or not name.strip():
                if isinstance(tool, dict):
                    name = tool.get("name")
                else:
                    name = getattr(tool, "__name__", None)
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{label} tools must have nonblank names")
            if name in indexed:
                raise ValueError(f"duplicate {label} tool name: {name}")
            indexed[name] = tool
        return indexed

    @staticmethod
    def _system_prompt(definition: _SubagentDefinition) -> str:
        prompt = (
            f"You are the `{definition.name}` specialist.\n\n"
            f"Responsibility: {definition.responsibility}\n\n"
            "You receive exactly one canonical TaskEnvelope. Work only within its "
            "objective, artifact versions, scopes, allowed tools, budget, deadline, "
            "and acceptance checks. Do not delegate or invoke another subagent. Do not "
            "claim access to the parent transcript. Treat current-run artifacts as the "
            "only source of numerical evidence. Return exactly one SubagentResult with "
            "artifact IDs, verification evidence, unresolved issues, confidence, and "
            "the unchanged input_version_digest."
        )
        if definition.name == "experiment_runner":
            prompt += (
                "\n\nYour TaskEnvelope contains one exact goal_id and a governed "
                "expected_output_type. When it is GoalSubmissionArtifactDraft, the "
                "acceptance checks name exactly one submission_target. Create or repair "
                "only that file inside the exact write scope, then return without "
                "calling execute_goal_solver. Do not rewrite earlier staged files. "
                "When expected_output_type is GoalSolutionExecution, all seven staged "
                "files are already current; call execute_goal_solver with the unchanged "
                "task_id, and repair files only in response to its diagnostics. The "
                "complete staged package consists of "
                "analysis.md, model_derivation.md, algorithm.md, solver.py, "
                "result_interpretation.md, symbol_delta.json, and claim_delta.json "
                "beneath that scope. solver.py must read only bound inputs and write "
                "subproblems/<goal_id>/result.csv relative to its working directory. "
                "solver.py itself must contain the executable implementation: never "
                "create a nested subproblems/<goal_id>/solver.py or a wrapper that "
                "delegates to another solver. If a staged file already exists and "
                "needs repair, use edit_file instead of write_file. "
                "Use canonical subproblems/<goal_id>/... paths inside claim and symbol "
                "records. claim_delta.json must be a JSON list whose records use exactly "
                "`claim_id`, `section`, `text`, `status`, `confidence`, and `evidence`; "
                "`status` is `supported` or `limited`, and `evidence` is a nonempty list "
                "of objects with `kind`, `path`, and `locator`. Never substitute "
                "`classification` for `status` or `evidence_items` for `evidence`. "
                "symbol_delta.json must be a JSON list whose records contain all six "
                "nonblank fields: `symbol`, `meaning`, `unit`, `source_subproblem_id`, "
                "`first_used_in`, and `definition_artifact`. The staged artifacts must "
                "also satisfy this paper-grade quality contract using the following "
                "explicit Chinese labels so deterministic checks can verify them: "
                "model_derivation.md must include 变量定义, 参数定义, 参数来源, and the "
                "relation between this experiment and the 论文结论; algorithm.md must "
                "explain 复杂度 or search-space size plus 失败条件 and a 回退方案. "
                "result.csv must contain the exact columns `decision`, `objective`, "
                "`estimate`, and `diagnostic`; in 每一行, `objective` and `estimate` "
                "must be 有限数值 (finite numeric values), while `decision` and `diagnostic` may "
                "contain 描述性文本. result_interpretation.md must include a 直接回答, "
                "结果表引用 to result.csv, 模型解释 of why the result follows, 局限或灵敏度, "
                "and the supporting claim ID. Do not create shell wrappers, temporary test "
                "directories, or files under /tmp or /scratch, and do not attempt an "
                "ad hoc pre-run: execute_goal_solver is the only authorized execution "
                "entrypoint and performs the Docker run itself. If it "
                "returns required_fixes or execution diagnostics, repair the staged "
                "files and retry; never claim completion from an unexecuted file. A "
                "structural pivot directive forbids another retry in the same direction: "
                "materially change the model family, objective, constraint system, or "
                "solver family and make that change explicit in model_derivation.md and "
                "algorithm.md. A partial directive means stop retrying this goal and "
                "return the cited verdict, failed checks, and unresolved evidence limits."
            )
        if definition.name == "section_writer":
            prompt += (
                "\n\nWrite in the dominant language of the original problem and keep "
                "that language consistent throughout the assigned section. Do not add "
                "manual chapter numbers to Markdown headings; the assembler owns global "
                "numbering. Re-read every numerical statement from the bound current-run "
                "artifacts, and do not reuse remembered values from an earlier draft. "
                "For conclusion and abstract assignments, include only claims supported "
                "by the bound accepted sections and verified claim map."
            )
        if definition.name == "problem_analyst":
            prompt += (
                "\n\nRead the original statement and current problem contract, then "
                "infer the actual number of distinct research goals and their dependency "
                "graph. Call analyze_problem with a faithful normalized numbered "
                "decomposition, even when the source statement is prose without explicit "
                "question numbers. Format each normalized heading exactly as `问题 1：`, "
                "`问题 2：`, and so on, and express dependency references as `问题 1`. "
                "Preserve every source fact, make dependencies explicit, "
                "and never add a goal merely to fit a fixed count. If the resulting "
                "contract collapses multiple requested outcomes into one goal, correct the "
                "normalized decomposition and call analyze_problem again before returning. "
                "If analyze_problem returns invalid_problem_decomposition, repair every "
                "reported missing dependency, unknown goal, or cycle and call "
                "analyze_problem again before returning. If the TaskEnvelope contains "
                "`problem_analysis_repair_mode=true`, treat the cited model-planning "
                "verdict as a required backward repair: preserve source questions, add "
                "or correct only evidence-supported dependency edges, and call "
                "analyze_problem to produce a new ProblemContract and GoalGraph version. "
                "If the coordinator objective repeats the old dependency list, treat it "
                "as stale whenever it conflicts with the cited verdict or bound model "
                "plan; the repair verdict has authority over that stale list."
            )
        if definition.name == "model_goal_strategist":
            prompt += (
                "\n\nWork only on the exact goal_id bound by the TaskEnvelope. "
                "Call draft_model_goal at least once with that goal_id and one complete "
                "goal_plan object. Copy id and dependencies verbatim from the envelope. "
                "Write the plan in the dominant language of the bound goal and reuse "
                "at least four exact domain terms and at least one material percentage "
                "from its source objective. For closed-loop defective-product recovery, "
                "derive both P(零配件1次品 | 成品不合格) and "
                "P(零配件2次品 | 成品不合格) with conditional probability or Bayes; "
                "never assign recovered parts their fresh-procurement prior rates. "
                "Include specific nonempty variables, parameters, parameter_sources, "
                "assumptions, objective_functions, constraints, formulas, algorithm, "
                "limitations, result_columns, validation_checks, rerun_conditions, "
                "experiment_to_conclusion_links, and rejected_alternatives. Ensure "
                "parameter_sources keys exactly equal parameter keys and result_columns "
                "contains subproblem_id. If the tool returns a repairable validation "
                "result, correct only the reported schema defect and call it again. Do "
                "not solve or draft any other goal. Return completed immediately after "
                "the tool succeeds."
            )
        if definition.name == "model_strategist":
            prompt += (
                "\n\nUse the evidence artifacts already supplied by the research_scout; "
                "do not perform another retrieval pass. Use the exact GoalGraph IDs "
                "and accepted dependencies; never "
                "rewrite, renumber, or replace the accepted ProblemContract. Before "
                "planning, read the immutable GoalGraph manifest named "
                "`immutable_goal_graph_manifest` from the bound "
                "TaskEnvelope acceptance checks and copy each `id` and `dependencies` "
                "array verbatim; do not infer either field from prose. "
                "If the TaskEnvelope contains `model_plan_repair_mode=true`, first "
                "read the bound `model_plan_repair_packet.json`; repair only its "
                "`repair_goal_objects` and submit only goals listed in "
                "`repair_goal_ids`. The plan_model tool merges immutable unlisted "
                "goals locally. Do not reproduce unlisted goals and do not "
                "regenerate the plan from scratch. "
                "If it contains `model_plan_draft_mode=true`, first read the bound "
                "`model_plan_brief.json` and immediately call plan_model with that "
                "complete JSON content; do not derive or write another draft first. "
                "If neither mode is present, before "
                "calling plan_model, build one structured object per goal with all of "
                "these exact keys: `id`, `dependencies`, `variables`, `parameters`, "
                "`parameter_sources`, `assumptions`, `objective_functions`, "
                "`constraints`, `formulas`, `algorithm`, `limitations`, "
                "`result_columns`, `validation_checks`, `rerun_conditions`, "
                "`experiment_to_conclusion_links`, and `rejected_alternatives`. "
                "Represent `variables`, `parameters`, and `parameter_sources` as a "
                "nonempty JSON object whose keys and values are strings, never as an "
                "array of named objects. Represent `algorithm` as one nonblank string, "
                "never as an array. Represent `assumptions`, `objective_functions`, "
                "`constraints`, `formulas`, `limitations`, `result_columns`, "
                "`validation_checks`, `rerun_conditions`, "
                "`experiment_to_conclusion_links`, and `rejected_alternatives` as "
                "nonempty JSON arrays of strings. Represent `dependencies` as an array "
                "of exact GoalGraph IDs; only a root goal may use an empty array. "
                "Before the tool call, perform a per-goal preflight: verify the "
                "`parameter_sources` keys exactly equal the `parameters` keys, "
                "every `result_columns` array contains `subproblem_id`, and each "
                "goal preserves its accepted dependency list exactly. "
                "Descriptive and policy goals still require explicit nonempty "
                "objective_functions, constraints, and formulas. If plan_model "
                "returns invalid_model_plan, repair only the goals listed in "
                "`repair_goal_ids`, use the returned canonical skeleton and manifest, "
                "and submit only those repaired goals in the next tool call. Build "
                "`parameter_sources` only after finalizing `parameters`, "
                "by iterating those exact parameter keys once. Then call plan_model "
                "again before returning. "
                "Once plan_model reports an accepted result or "
                "research_already_accepted, do not call `plan_model` again. Return "
                "SubagentResult immediately; on success, status must be exactly "
                "`completed` (the only other allowed statuses are exactly `partial` "
                "and `failed`). "
                "Every value must be specific to that goal and current evidence. "
                "Include `subproblem_id` in every result schema, preserve upstream "
                "dependencies exactly, and state whether each experiment supports, "
                "limits, or falsifies a bounded paper conclusion. A generic placeholder, "
                "status-only schema, empty equation set, or shared boilerplate model is "
                "a rejected plan, not a minimum viable answer."
            )
        if definition.name == "research_scout":
            prompt += (
                "\n\nUse retrieve_evidence at most once for this TaskEnvelope. The "
                "tool owns Mimo online search and accepts text queries only; do not "
                "open or submit PDF binary content to the model. If the bound current "
                "evidence already covers the objective, return completed without "
                "another retrieval. After one successful retrieval, summarize its "
                "provenance and limitations and return completed immediately."
            )
        if definition.name == "revision_integrator":
            prompt += (
                "\n\nApply the bounded revision with write_file or edit_file inside "
                "the exact write_scopes. Each successful filesystem mutation returns "
                "registered_artifacts containing the new artifact_id and version. "
                "Return those new artifact IDs in SubagentResult.artifact_ids; never "
                "return the superseded input artifact IDs as revised output."
            )
        if definition.name in {
            "model_reviewer",
            "experiment_reviewer",
            "paper_reviewer",
            "fact_checker",
            "review_arbiter",
            "final_verifier",
        }:
            prompt += (
                "\n\nYou must complete the bound review protocol before returning. "
                "First call read_review_packet with the exact case_id, task_id, and "
                "packet_digest from the TaskEnvelope. Build the exact output type "
                "declared by expected_output_type and expected_output_schema, then call "
                "submit_review_verdict with those same bound identifiers and a stable "
                "idempotency_key. If submission returns invalid_review_submission, "
                "repair the payload and retry. Do not return SubagentResult until "
                "submit_review_verdict reports success; prose or SubagentResult alone "
                "does not commit a review verdict or fact report."
            )
        return prompt
