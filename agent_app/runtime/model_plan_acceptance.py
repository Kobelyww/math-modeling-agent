from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from agent_app.runtime.database import canonical_json
from agent_app.runtime.goal_graph import GoalGraph
from agent_app.runtime.research_acceptance_contracts import (
    AcceptanceArtifactRef,
    AcceptanceFinding,
)


_POLICY = {
    "policy_id": "model_planning.v1",
    "goal_reference_detection": "semantic_context_v2",
    "goal_ids": "exact",
    "problem_contract_digest": "unchanged",
    "accepted_dependency_edges": "must_be_preserved",
    "model_contract": {
        "goal_bound": True,
        "specific_algorithm": True,
        "assumptions_required": True,
        "objective_functions_required": True,
        "formulas_required": True,
        "result_files_required": True,
        "experiment_to_claim_links_required": True,
    },
    "experiment_contract": {
        "goal_bound": True,
        "output_schema_required": True,
        "validation_checks_required": True,
        "experiment_to_conclusion_links_required": True,
    },
    "generic_placeholders": "rejected",
    "posterior_event_partition": "marginals_may_overlap",
    "closed_loop_disassembly": {
        "returned_root_units_may_be_disassembled_without_factory_test": True,
        "explicit_independent_return_decision_satisfies_policy": True,
    },
    "dynamic_program_state": "must_preserve_downstream_relevant_tradeoffs",
}

_PLACEHOLDER_MARKERS = (
    "generated_solver",
    "defined by the generated solver",
    "generic contract requires",
    "respect problem statement constraints and available data schemas",
)

_GENERIC_OUTPUT_SCHEMA = {
    "subproblem_id",
    "problem_type",
    "model",
    "solver_mode",
    "status",
}

_REQUIRED_CHANGES = {
    "run_id_changed": "Bind the candidate plan to the active run.",
    "goal_ids_changed": "Restore the exact accepted semantic goal IDs.",
    "problem_contract_changed": "Preserve the accepted problem contract bytes and digest.",
    "dependency_edge_removed": "Restore every accepted dependency edge.",
    "model_contract_missing": "Create one current model contract for every goal.",
    "experiment_contract_missing": "Create one current experiment contract for every goal.",
    "model_goal_binding_mismatch": "Bind each model contract to its exact GoalGraph ID.",
    "experiment_goal_binding_mismatch": "Bind each experiment contract to its exact GoalGraph ID.",
    "placeholder_model_contract": "Replace generic solver placeholders with goal-specific mathematics.",
    "duplicate_model_contracts": "Use goal-specific formulations for materially different goals.",
    "missing_formula_or_objective": "Provide explicit objective functions and auditable equations.",
    "incomplete_model_contract": "Complete variables, assumptions, algorithm, limitations, and result files.",
    "missing_experiment_claim_link": "Map each experiment to a bounded paper conclusion.",
    "incomplete_experiment_contract": "Provide result schemas, validation checks, and rerun conditions.",
    "result_schema_mismatch": "Define an output schema for every model result file.",
    "placeholder_experiment_contract": "Replace generic status-only output schemas with goal-specific observables.",
    "non_ancestor_goal_reference": "Remove the illegal cross-goal reference or correct the accepted GoalGraph dependency before model planning.",
    "objective_without_adjustable_quantity": "Bind every optimization objective to an explicit decision, control, allocation, or estimated quantity.",
    "unsupported_topology_inference": "Use only explicit figure or source evidence for topology; never infer assembly links from prices or costs.",
    "overlapping_posterior_partition": "Keep marginal posteriors for recovered components separate from mutually exclusive cause shares; do not require overlapping conditional events to sum to one.",
    "root_return_disassembly_coupled_to_factory_test": "Separate root-product disassembly after a customer return from factory inspection; do not require the root disassembly decision to imply factory testing.",
    "state_incomplete_dynamic_program": "Preserve every downstream-relevant state, such as cost and outgoing defect rate, with a Pareto frontier or use an exact global optimizer; per-node local cost minimization is not a globally valid dynamic program.",
}

_UNSUPPORTED_TOPOLOGY_PATTERNS = (
    re.compile(r"(?:按|根据|依据).{0,24}(?:检测成本|检测费用|购买单价|采购价格|价格).{0,24}(?:分组|归组|推断|判断|映射|装配)", re.IGNORECASE),
    re.compile(r"(?:infer|derive|group).{0,40}(?:topology|assembly|mapping).{0,40}(?:price|cost)", re.IGNORECASE),
    re.compile(r"(?:price|cost).{0,40}(?:infer|derive|group).{0,40}(?:topology|assembly|mapping)", re.IGNORECASE),
)

_OPTIMIZATION_MARKERS = (
    "maximize",
    "minimize",
    "maximise",
    "minimise",
    "最大化",
    "最小化",
)

_ADJUSTABLE_MARKERS = (
    "decision",
    "estimate",
    "estimator",
    "allocation",
    "control",
    "choice",
    "policy variable",
    "决策",
    "估计",
    "分配",
    "控制",
    "选择",
)


@dataclass(frozen=True)
class ModelPlanVerification:
    accepted: bool
    policy_digest: str
    packet_digest: str
    accepted_graph_digest: str
    candidate_graph_digest: str
    artifact_refs: list[AcceptanceArtifactRef]
    findings: list[AcceptanceFinding]
    required_changes: list[str]
    rejection_fingerprint: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "policy_digest": self.policy_digest,
            "packet_digest": self.packet_digest,
            "accepted_graph_digest": self.accepted_graph_digest,
            "candidate_graph_digest": self.candidate_graph_digest,
            "artifact_refs": [item.to_json_dict() for item in self.artifact_refs],
            "findings": [item.to_json_dict() for item in self.findings],
            "required_changes": list(self.required_changes),
            "rejection_fingerprint": self.rejection_fingerprint,
        }


class ModelPlanAcceptanceVerifier:
    verifier_id = "deterministic:model_plan_acceptance"
    verifier_version = "model_planning.v4"

    @property
    def policy_digest(self) -> str:
        return hashlib.sha256(canonical_json(_POLICY).encode("utf-8")).hexdigest()

    def verify(
        self,
        *,
        accepted_graph: GoalGraph,
        candidate_graph: GoalGraph,
        model_contracts: Mapping[
            str,
            tuple[AcceptanceArtifactRef, Mapping[str, Any]],
        ],
        experiment_contracts: Mapping[
            str,
            tuple[AcceptanceArtifactRef, Mapping[str, Any]],
        ],
    ) -> ModelPlanVerification:
        findings: dict[str, dict[str, Any]] = {}
        accepted_ids = {node.goal_id for node in accepted_graph.nodes}
        candidate_ids = {node.goal_id for node in candidate_graph.nodes}
        if accepted_graph.run_id != candidate_graph.run_id:
            self._add_finding(
                findings,
                "run_id_changed",
                f"Accepted run {accepted_graph.run_id} became {candidate_graph.run_id}.",
            )
        if candidate_ids != accepted_ids:
            missing = sorted(accepted_ids - candidate_ids)
            added = sorted(candidate_ids - accepted_ids)
            self._add_finding(
                findings,
                "goal_ids_changed",
                f"Missing goals: {missing}; added goals: {added}.",
            )
        if candidate_graph.source_digest != accepted_graph.source_digest:
            self._add_finding(
                findings,
                "problem_contract_changed",
                "The model-planning phase changed the accepted problem contract digest.",
            )

        accepted_edges = self._edges(accepted_graph)
        candidate_edges = self._edges(candidate_graph)
        removed_edges = sorted(accepted_edges - candidate_edges)
        if removed_edges:
            rendered = ", ".join(f"{parent} -> {child}" for parent, child in removed_edges)
            self._add_finding(
                findings,
                "dependency_edge_removed",
                f"Removed accepted dependency edges: {rendered}.",
            )

        model_refs: list[AcceptanceArtifactRef] = []
        experiment_refs: list[AcceptanceArtifactRef] = []
        placeholder_model_ids: list[str] = []
        allowed_goal_references = {
            goal_id: {goal_id, *self._ancestor_goal_ids(candidate_graph, goal_id)}
            for goal_id in candidate_ids
        }
        for goal_id in sorted(candidate_ids):
            model_entry = model_contracts.get(goal_id)
            if model_entry is None:
                self._add_finding(
                    findings,
                    "model_contract_missing",
                    f"No current model contract exists for {goal_id}.",
                )
            else:
                model_ref, model = model_entry
                model_refs.append(model_ref)
                self._check_model_contract(
                    goal_id,
                    model_ref,
                    model,
                    findings,
                    placeholder_model_ids,
                    known_goal_ids=candidate_ids,
                    allowed_goal_ids=allowed_goal_references[goal_id],
                )

            experiment_entry = experiment_contracts.get(goal_id)
            if experiment_entry is None:
                self._add_finding(
                    findings,
                    "experiment_contract_missing",
                    f"No current experiment contract exists for {goal_id}.",
                )
            else:
                experiment_ref, experiment = experiment_entry
                experiment_refs.append(experiment_ref)
                model_payload = model_entry[1] if model_entry is not None else {}
                self._check_experiment_contract(
                    goal_id,
                    experiment_ref,
                    experiment,
                    model_payload,
                    findings,
                )

        extra_model_ids = sorted(set(model_contracts) - candidate_ids)
        extra_experiment_ids = sorted(set(experiment_contracts) - candidate_ids)
        if extra_model_ids:
            self._add_finding(
                findings,
                "model_goal_binding_mismatch",
                f"Model contracts target unknown goals: {extra_model_ids}.",
                [model_contracts[goal_id][0].artifact_id for goal_id in extra_model_ids],
            )
        if extra_experiment_ids:
            self._add_finding(
                findings,
                "experiment_goal_binding_mismatch",
                f"Experiment contracts target unknown goals: {extra_experiment_ids}.",
                [
                    experiment_contracts[goal_id][0].artifact_id
                    for goal_id in extra_experiment_ids
                ],
            )
        if len(placeholder_model_ids) > 1:
            self._add_finding(
                findings,
                "duplicate_model_contracts",
                "Multiple materially different goals reuse the same generic model formulation.",
                placeholder_model_ids,
            )

        artifact_refs = sorted(
            [*model_refs, *experiment_refs],
            key=lambda item: item.logical_path.as_posix(),
        )
        packet_payload = {
            "policy_digest": self.policy_digest,
            "accepted_graph_digest": accepted_graph.digest,
            "candidate_graph_digest": candidate_graph.digest,
            "artifact_refs": [item.to_json_dict() for item in artifact_refs],
        }
        packet_digest = hashlib.sha256(
            canonical_json(packet_payload).encode("utf-8")
        ).hexdigest()
        finding_records = [
            AcceptanceFinding(
                code=code,
                message=" ".join(record["messages"]),
                artifact_ids=sorted(record["artifact_ids"]),
            )
            for code, record in sorted(findings.items())
        ]
        required_changes = [
            _REQUIRED_CHANGES[item.code] for item in finding_records
        ]
        rejection_fingerprint = (
            hashlib.sha256(
                canonical_json(
                    {
                        "findings": [item.to_json_dict() for item in finding_records],
                        "required_changes": required_changes,
                    }
                ).encode("utf-8")
            ).hexdigest()
            if finding_records
            else ""
        )
        return ModelPlanVerification(
            accepted=not finding_records,
            policy_digest=self.policy_digest,
            packet_digest=packet_digest,
            accepted_graph_digest=accepted_graph.digest,
            candidate_graph_digest=candidate_graph.digest,
            artifact_refs=artifact_refs,
            findings=finding_records,
            required_changes=required_changes,
            rejection_fingerprint=rejection_fingerprint,
        )

    def non_ancestor_goal_references(
        self,
        graph: GoalGraph,
        model_contracts: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, list[str]]:
        known_goal_ids = {node.goal_id for node in graph.nodes}
        violations: dict[str, list[str]] = {}
        for goal_id, payload in model_contracts.items():
            if goal_id not in known_goal_ids or not isinstance(payload, Mapping):
                continue
            allowed = {goal_id, *self._ancestor_goal_ids(graph, goal_id)}
            dependency_payload = self._dependency_payload(payload)
            illegal = sorted(
                self._goal_references(dependency_payload, known_goal_ids) - allowed
            )
            if illegal:
                violations[goal_id] = illegal
        return violations

    def _check_model_contract(
        self,
        goal_id: str,
        ref: AcceptanceArtifactRef,
        payload: Mapping[str, Any],
        findings: dict[str, dict[str, Any]],
        placeholder_model_ids: list[str],
        *,
        known_goal_ids: set[str],
        allowed_goal_ids: set[str],
    ) -> None:
        compact_payload = re.sub(
            r"\s+",
            "",
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
        )
        if (
            "p1D=a/P_D" in compact_payload
            and "p2D=b/P_D" in compact_payload
            and "p1D+p2D+p0D=1" in compact_payload
        ):
            self._add_finding(
                findings,
                "overlapping_posterior_partition",
                (
                    f"{goal_id} treats component marginal posteriors as mutually "
                    "exclusive causes even though both components may be defective."
                ),
                [ref.artifact_id],
            )
        artifact_ids = [ref.artifact_id]
        if not isinstance(payload, Mapping) or payload.get("subproblem_id") != goal_id:
            self._add_finding(
                findings,
                "model_goal_binding_mismatch",
                f"Model contract {ref.logical_path} is not bound to {goal_id}.",
                artifact_ids,
            )
            return
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
        placeholder = any(marker in encoded for marker in _PLACEHOLDER_MARKERS)
        if placeholder:
            placeholder_model_ids.append(ref.artifact_id)
            self._add_finding(
                findings,
                "placeholder_model_contract",
                f"Model contract for {goal_id} contains generic solver placeholders.",
                artifact_ids,
            )
        if any(pattern.search(encoded) for pattern in _UNSUPPORTED_TOPOLOGY_PATTERNS):
            self._add_finding(
                findings,
                "unsupported_topology_inference",
                f"Model contract for {goal_id} infers topology from economic fields instead of figure evidence.",
                artifact_ids,
            )
        self._check_closed_loop_assembly_contract(
            goal_id,
            ref,
            payload,
            findings,
        )
        objectives = self._nonblank_list(payload.get("objective_functions"))
        formulas = self._nonblank_list(payload.get("formulas"))
        if not objectives or not formulas:
            self._add_finding(
                findings,
                "missing_formula_or_objective",
                f"Model contract for {goal_id} lacks explicit objectives or equations.",
                artifact_ids,
            )
        dependency_payload = self._dependency_payload(payload)
        illegal_references = sorted(
            self._goal_references(dependency_payload, known_goal_ids)
            - allowed_goal_ids
        )
        if illegal_references:
            self._add_finding(
                findings,
                "non_ancestor_goal_reference",
                (
                    f"Model contract for {goal_id} references non-ancestor goals: "
                    f"{illegal_references}."
                ),
                artifact_ids,
            )
        adjustable_fields = [payload.get("variables"), payload.get("parameters")]
        if self._has_optimization_objective(objectives) and not (
            any(
                isinstance(fields, Mapping)
                and any(
                    marker in f"{name} {description}".lower()
                    for name, description in fields.items()
                    for marker in _ADJUSTABLE_MARKERS
                )
                for fields in adjustable_fields
            )
        ):
            self._add_finding(
                findings,
                "objective_without_adjustable_quantity",
                (
                    f"Model contract for {goal_id} declares an optimization objective "
                    "without an explicit adjustable quantity."
                ),
                artifact_ids,
            )
        complete = (
            self._nonempty_mapping(payload.get("variables"))
            and self._nonblank_list(payload.get("assumptions"))
            and self._nonblank_text(payload.get("algorithm"))
            and self._nonblank_list(payload.get("limitations"))
            and self._nonblank_list(payload.get("result_files"))
        )
        if not complete:
            self._add_finding(
                findings,
                "incomplete_model_contract",
                f"Model contract for {goal_id} is missing required modeling fields.",
                artifact_ids,
            )
        if not self._nonblank_list(payload.get("experiment_to_claim_links")):
            self._add_finding(
                findings,
                "missing_experiment_claim_link",
                f"Model contract for {goal_id} has no experiment-to-claim relation.",
                artifact_ids,
            )

    @classmethod
    def _check_closed_loop_assembly_contract(
        cls,
        goal_id: str,
        ref: AcceptanceArtifactRef,
        payload: Mapping[str, Any],
        findings: dict[str, dict[str, Any]],
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
        is_closed_loop_assembly = (
            any(token in encoded for token in ("disassembl", "拆解"))
            and any(token in encoded for token in ("return", "replacement loss", "退回", "调换损失"))
        )
        if not is_closed_loop_assembly:
            return

        compact = re.sub(r"\s+", "", encoded)
        root_coupled = any(
            token in compact
            for token in (
                "x_dis_v≤x_test_v",
                "x_dis_v<=x_test_v",
                "x_dis≤x_test",
                "x_dis<=x_test",
            )
        ) and any(token in encoded for token in ("root", "成品", "product"))
        explicit_return_decoupling = (
            any(
                token in compact
                for token in ("x_dis_ret_p", "xdisretp", "退货拆解独立性")
            )
            and any(
                token in compact
                for token in (
                    "不要求x_test_p=1",
                    "独立于工厂检测",
                    "与工厂检测完全解耦",
                    "independentoffactory",
                    "independentfromfactory",
                )
            )
        )
        root_coupled = root_coupled and not explicit_return_decoupling
        if root_coupled:
            cls._add_finding(
                findings,
                "root_return_disassembly_coupled_to_factory_test",
                (
                    f"Model contract for {goal_id} couples root-product disassembly "
                    "to factory inspection even though returned defective units can "
                    "trigger disassembly independently."
                ),
                [ref.artifact_id],
            )

        claims_dynamic_program = any(
            token in encoded for token in ("dynamic program", "dynamic programming", "dp", "动态规划")
        )
        performs_local_argmin = any(
            token in encoded
            for token in (
                "逐节点",
                "取最小e_v",
                "e_v=min",
                "per-node",
                "local minimum",
                "local argmin",
            )
        )
        carries_tradeoff_state = any(
            token in encoded
            for token in (
                "pareto",
                "帕累托",
                "value function",
                "价值函数",
                "state=(cost",
                "状态=(成本",
            )
        )
        exact_global_only = any(
            token in encoded
            for token in ("exact global enumeration", "精确全局枚举", "mixed-integer", "混合整数")
        )
        if (
            claims_dynamic_program
            and performs_local_argmin
            and not carries_tradeoff_state
            and not exact_global_only
        ):
            cls._add_finding(
                findings,
                "state_incomplete_dynamic_program",
                (
                    f"Model contract for {goal_id} minimizes node cost locally while "
                    "outgoing defect rate affects downstream cost, but it defines no "
                    "Pareto/value-function state that preserves that tradeoff."
                ),
                [ref.artifact_id],
            )

    def _check_experiment_contract(
        self,
        goal_id: str,
        ref: AcceptanceArtifactRef,
        payload: Mapping[str, Any],
        model_payload: Mapping[str, Any],
        findings: dict[str, dict[str, Any]],
    ) -> None:
        artifact_ids = [ref.artifact_id]
        if not isinstance(payload, Mapping) or payload.get("subproblem_id") != goal_id:
            self._add_finding(
                findings,
                "experiment_goal_binding_mismatch",
                f"Experiment contract {ref.logical_path} is not bound to {goal_id}.",
                artifact_ids,
            )
            return
        output_schemas = payload.get("output_schemas")
        checks = self._nonblank_list(payload.get("validation_checks"))
        rerun = self._nonblank_list(payload.get("rerun_conditions"))
        if not self._nonempty_mapping(output_schemas) or not checks or not rerun:
            self._add_finding(
                findings,
                "incomplete_experiment_contract",
                f"Experiment contract for {goal_id} lacks schemas, checks, or rerun rules.",
                artifact_ids,
            )
        links = self._nonblank_list(payload.get("experiment_to_conclusion_links"))
        if not links:
            self._add_finding(
                findings,
                "missing_experiment_claim_link",
                f"Experiment contract for {goal_id} has no conclusion relation.",
                artifact_ids,
            )
        result_files = self._nonblank_list(model_payload.get("result_files"))
        schema_paths = set(output_schemas) if isinstance(output_schemas, Mapping) else set()
        if result_files and not set(result_files).issubset(schema_paths):
            self._add_finding(
                findings,
                "result_schema_mismatch",
                f"Experiment contract for {goal_id} does not schema every result file.",
                artifact_ids,
            )
        if isinstance(output_schemas, Mapping) and output_schemas:
            column_sets = [
                set(columns)
                for columns in output_schemas.values()
                if isinstance(columns, list)
            ]
            if column_sets and all(columns == _GENERIC_OUTPUT_SCHEMA for columns in column_sets):
                self._add_finding(
                    findings,
                    "placeholder_experiment_contract",
                    f"Experiment contract for {goal_id} exposes only a generic status schema.",
                    artifact_ids,
                )

    @staticmethod
    def _edges(graph: GoalGraph) -> set[tuple[str, str]]:
        return {
            (dependency, node.goal_id)
            for node in graph.nodes
            for dependency in node.dependencies
        }

    @staticmethod
    def _ancestor_goal_ids(graph: GoalGraph, goal_id: str) -> set[str]:
        nodes = {node.goal_id: node for node in graph.nodes}
        ancestors: set[str] = set()

        def visit(current_id: str) -> None:
            for dependency in nodes[current_id].dependencies:
                if dependency in ancestors:
                    continue
                ancestors.add(dependency)
                visit(dependency)

        visit(goal_id)
        return ancestors

    @staticmethod
    def _goal_references(payload: Mapping[str, Any], goal_ids: set[str]) -> set[str]:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        references: set[str] = set()
        for goal_id in goal_ids:
            escaped = re.escape(goal_id)
            patterns = (
                rf"(?:goal|subproblem|dependency|depends\s+on|output\s+from|use|using)\W{{0,12}}{escaped}(?![A-Za-z0-9_.-])",
                rf"(?<![A-Za-z0-9_.-]){escaped}\W{{0,12}}(?:goal|subproblem|output|dependency)",
                rf"(?:问题|子问题|依赖于|使用|读取)(?:目标)?\s*[:：]?\s*{escaped}(?![A-Za-z0-9_.-])",
                rf"(?<![A-Za-z0-9_.-]){escaped}\s*(?:问题|子问题|的输出|输出|结果)",
            )
            if any(re.search(pattern, encoded, re.IGNORECASE) for pattern in patterns):
                references.add(goal_id)
        return references

    @staticmethod
    def _dependency_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: payload.get(key)
            for key in (
                "variables",
                "parameters",
                "parameter_sources",
                "assumptions",
                "objective_functions",
                "constraints",
                "formulas",
                "algorithm",
            )
        }

    @staticmethod
    def _has_optimization_objective(objectives: Sequence[str]) -> bool:
        encoded = " ".join(objectives).lower()
        return any(marker in encoded for marker in _OPTIMIZATION_MARKERS)

    @staticmethod
    def _nonblank_text(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    @classmethod
    def _nonblank_list(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [item.strip() for item in value if cls._nonblank_text(item)]

    @staticmethod
    def _nonempty_mapping(value: Any) -> bool:
        return isinstance(value, Mapping) and bool(value)

    @staticmethod
    def _add_finding(
        findings: dict[str, dict[str, Any]],
        code: str,
        message: str,
        artifact_ids: Sequence[str] = (),
    ) -> None:
        record = findings.setdefault(
            code,
            {"messages": [], "artifact_ids": set()},
        )
        if message not in record["messages"]:
            record["messages"].append(message)
        record["artifact_ids"].update(artifact_ids)
