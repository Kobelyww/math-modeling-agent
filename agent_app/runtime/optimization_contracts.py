from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PAPER_PROSE_MARKERS = (
    "paper",
    "prose",
    "writing",
    "readability",
    "style",
    "论文",
    "文风",
    "写作",
)
_TERMINAL_TRIAL_STATES = frozenset(
    {
        "completed",
        "failed",
        "rejected",
        "promoted",
        "tampered",
        "needs_recovery",
    }
)


class OptimizationContractValidationError(ValueError):
    pass


class MetricDirection(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class ConclusionRelation(str, Enum):
    SUPPORT = "support"
    LIMIT = "limit"
    FALSIFY = "falsify"


class TrialState(str, Enum):
    PREPARED = "prepared"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    PROMOTED = "promoted"
    TAMPERED = "tampered"
    NEEDS_RECOVERY = "needs_recovery"


def _is_paper_prose_metric(value: str) -> bool:
    return isinstance(value, str) and any(
        marker in value.strip().lower() for marker in _PAPER_PROSE_MARKERS
    )


def _nonblank(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OptimizationContractValidationError(f"{name} must be nonblank")
    return value.strip()


def _safe_id(name: str, value: str) -> str:
    value = _nonblank(name, value)
    if _SAFE_ID.fullmatch(value) is None:
        raise OptimizationContractValidationError(f"{name} is not a safe identifier")
    return value


def _digest(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise OptimizationContractValidationError(
            f"{name} must be a lowercase SHA-256 digest"
        )
    return value


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OptimizationContractValidationError(f"{name} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise OptimizationContractValidationError(f"{name} must be finite")
    return normalized


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OptimizationContractValidationError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OptimizationContractValidationError(
            f"{name} must be a nonnegative integer"
        )
    return value


def _safe_path(name: str, value: Path | str, *, allow_private: bool = False) -> Path:
    if not isinstance(value, (Path, str)):
        raise OptimizationContractValidationError(f"{name} must be a relative path")
    path = Path(value)
    if path.is_absolute() or path == Path(".") or ".." in path.parts:
        raise OptimizationContractValidationError(
            f"{name} must be a relative path within the run"
        )
    if not allow_private and ".runtime" in path.parts:
        raise OptimizationContractValidationError(
            f"{name} must not target private runtime"
        )
    return path


def _unique_strings(name: str, values: list[str], *, nonempty: bool = False) -> list[str]:
    if not isinstance(values, list):
        raise OptimizationContractValidationError(f"{name} must be a list")
    normalized = [_nonblank(name, item) for item in values]
    if nonempty and not normalized:
        raise OptimizationContractValidationError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise OptimizationContractValidationError(f"{name} must contain unique values")
    return normalized


def _unique_paths(
    name: str,
    values: list[Path],
    *,
    nonempty: bool = False,
    allow_private: bool = False,
) -> list[Path]:
    if not isinstance(values, list):
        raise OptimizationContractValidationError(f"{name} must be a list")
    normalized = [
        _safe_path(name, value, allow_private=allow_private) for value in values
    ]
    if nonempty and not normalized:
        raise OptimizationContractValidationError(f"{name} must not be empty")
    if len({path.as_posix() for path in normalized}) != len(normalized):
        raise OptimizationContractValidationError(f"{name} must contain unique paths")
    return normalized


@dataclass(frozen=True)
class MetricRule:
    name: str
    direction: MetricDirection
    minimum_improvement: float = 0.0
    regression_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if _is_paper_prose_metric(self.name):
            raise OptimizationContractValidationError(
                "AutoSOTA cannot optimize a paper prose metric"
            )
        object.__setattr__(self, "name", _safe_id("metric name", self.name))
        try:
            direction = MetricDirection(self.direction)
        except ValueError as exc:
            raise OptimizationContractValidationError("invalid metric direction") from exc
        object.__setattr__(self, "direction", direction)
        minimum = _finite("minimum_improvement", self.minimum_improvement)
        tolerance = _finite("regression_tolerance", self.regression_tolerance)
        if minimum < 0 or tolerance < 0:
            raise OptimizationContractValidationError(
                "metric improvements and tolerances must be nonnegative"
            )
        object.__setattr__(self, "minimum_improvement", minimum)
        object.__setattr__(self, "regression_tolerance", tolerance)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction.value,
            "minimum_improvement": self.minimum_improvement,
            "regression_tolerance": self.regression_tolerance,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> MetricRule:
        payload = _object(value, cls, "metric rule")
        return cls(**payload)


@dataclass(frozen=True)
class ExperimentConclusionLink:
    claim: str
    relation: ConclusionRelation
    decision_signal: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim", _nonblank("claim", self.claim))
        try:
            relation = ConclusionRelation(self.relation)
        except ValueError as exc:
            raise OptimizationContractValidationError(
                "relation must be support, limit, or falsify"
            ) from exc
        object.__setattr__(self, "relation", relation)
        object.__setattr__(
            self,
            "decision_signal",
            _nonblank("decision_signal", self.decision_signal),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "relation": self.relation.value,
            "decision_signal": self.decision_signal,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ExperimentConclusionLink:
        return cls(**_object(value, cls, "conclusion link"))


@dataclass(frozen=True)
class PromotableOutput:
    source_path: Path
    target_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_path",
            _safe_path("promotable source_path", self.source_path),
        )
        object.__setattr__(
            self,
            "target_path",
            _safe_path("promotable target_path", self.target_path),
        )

    def to_json_dict(self) -> dict[str, str]:
        return {
            "source_path": self.source_path.as_posix(),
            "target_path": self.target_path.as_posix(),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> PromotableOutput:
        return cls(**_object(value, cls, "promotable output"))


@dataclass(frozen=True)
class OptimizationObjective:
    objective_id: str
    run_id: str
    goal_id: str
    revision: int
    primary_metrics: list[MetricRule]
    secondary_metrics: list[MetricRule]
    guardrail_metrics: list[MetricRule]
    feasibility_checks: list[str]
    baseline_metrics: dict[str, float]
    baseline_artifact_id: str
    baseline_digest: str
    evaluator_path: Path
    protected_paths: list[Path]
    protected_digests: dict[str, str]
    candidate_entrypoint: Path
    workspace_inputs: list[Path]
    promotable_outputs: list[PromotableOutput]
    metrics_path: Path
    max_trials: int
    stagnation_limit: int
    wall_time_seconds: int
    token_budget: int
    compute_budget: int
    conclusion_links: list[ExperimentConclusionLink]

    def __post_init__(self) -> None:
        for name in ("objective_id", "run_id", "goal_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        _positive_integer("revision", self.revision)
        primary = _metric_rules("primary_metrics", self.primary_metrics, nonempty=True)
        secondary = _metric_rules("secondary_metrics", self.secondary_metrics)
        guardrails = _metric_rules("guardrail_metrics", self.guardrail_metrics)
        all_rules = [*primary, *secondary, *guardrails]
        names = [rule.name for rule in all_rules]
        if len(set(names)) != len(names):
            raise OptimizationContractValidationError("metric names must be unique")
        for metric_name in names:
            if _is_paper_prose_metric(metric_name):
                raise OptimizationContractValidationError(
                    "AutoSOTA cannot optimize a paper prose metric"
                )
        object.__setattr__(self, "primary_metrics", primary)
        object.__setattr__(self, "secondary_metrics", secondary)
        object.__setattr__(self, "guardrail_metrics", guardrails)
        object.__setattr__(
            self,
            "feasibility_checks",
            _unique_strings(
                "feasibility_checks",
                self.feasibility_checks,
                nonempty=True,
            ),
        )
        if not isinstance(self.baseline_metrics, dict):
            raise OptimizationContractValidationError("baseline_metrics must be an object")
        baseline = {
            _safe_id("baseline metric name", name): _finite(
                f"baseline metric {name}", value
            )
            for name, value in self.baseline_metrics.items()
        }
        missing_baselines = sorted(set(names) - set(baseline))
        if missing_baselines:
            raise OptimizationContractValidationError(
                "baseline metrics are missing: " + ", ".join(missing_baselines)
            )
        object.__setattr__(self, "baseline_metrics", baseline)
        object.__setattr__(
            self,
            "baseline_artifact_id",
            _nonblank("baseline_artifact_id", self.baseline_artifact_id),
        )
        object.__setattr__(
            self,
            "baseline_digest",
            _digest("baseline_digest", self.baseline_digest),
        )
        evaluator_path = _safe_path("evaluator_path", self.evaluator_path)
        protected_paths = _unique_paths(
            "protected_paths",
            self.protected_paths,
            nonempty=True,
        )
        if evaluator_path not in protected_paths:
            raise OptimizationContractValidationError(
                "evaluator_path must be included in protected_paths"
            )
        object.__setattr__(self, "evaluator_path", evaluator_path)
        object.__setattr__(self, "protected_paths", protected_paths)
        if not isinstance(self.protected_digests, dict):
            raise OptimizationContractValidationError(
                "protected_digests must be an object"
            )
        protected_digests = {
            _safe_path("protected digest path", path).as_posix(): _digest(
                "protected digest", digest
            )
            for path, digest in self.protected_digests.items()
        }
        protected_path_names = {path.as_posix() for path in protected_paths}
        if set(protected_digests) != protected_path_names:
            raise OptimizationContractValidationError(
                "protected digests must exactly cover protected_paths"
            )
        object.__setattr__(self, "protected_digests", protected_digests)
        object.__setattr__(
            self,
            "candidate_entrypoint",
            _safe_path("candidate_entrypoint", self.candidate_entrypoint),
        )
        object.__setattr__(
            self,
            "workspace_inputs",
            _unique_paths("workspace_inputs", self.workspace_inputs),
        )
        outputs = [
            item if isinstance(item, PromotableOutput) else PromotableOutput(**item)
            for item in self.promotable_outputs
        ]
        if not outputs:
            raise OptimizationContractValidationError(
                "promotable_outputs must not be empty"
            )
        target_paths = [item.target_path.as_posix() for item in outputs]
        if len(set(target_paths)) != len(target_paths):
            raise OptimizationContractValidationError(
                "promotable output targets must be unique"
            )
        object.__setattr__(self, "promotable_outputs", outputs)
        object.__setattr__(
            self,
            "metrics_path",
            _safe_path("metrics_path", self.metrics_path),
        )
        for name in (
            "max_trials",
            "stagnation_limit",
            "wall_time_seconds",
            "token_budget",
            "compute_budget",
        ):
            _positive_integer(name, getattr(self, name))
        links = [
            item
            if isinstance(item, ExperimentConclusionLink)
            else ExperimentConclusionLink(**item)
            for item in self.conclusion_links
        ]
        if not links:
            raise OptimizationContractValidationError("conclusion_links must not be empty")
        object.__setattr__(self, "conclusion_links", links)

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            OptimizationObjectiveCodec.dumps(self).encode("utf-8")
        ).hexdigest()

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "run_id": self.run_id,
            "goal_id": self.goal_id,
            "revision": self.revision,
            "primary_metrics": [item.to_json_dict() for item in self.primary_metrics],
            "secondary_metrics": [item.to_json_dict() for item in self.secondary_metrics],
            "guardrail_metrics": [item.to_json_dict() for item in self.guardrail_metrics],
            "feasibility_checks": list(self.feasibility_checks),
            "baseline_metrics": dict(self.baseline_metrics),
            "baseline_artifact_id": self.baseline_artifact_id,
            "baseline_digest": self.baseline_digest,
            "evaluator_path": self.evaluator_path.as_posix(),
            "protected_paths": [path.as_posix() for path in self.protected_paths],
            "protected_digests": dict(self.protected_digests),
            "candidate_entrypoint": self.candidate_entrypoint.as_posix(),
            "workspace_inputs": [path.as_posix() for path in self.workspace_inputs],
            "promotable_outputs": [
                item.to_json_dict() for item in self.promotable_outputs
            ],
            "metrics_path": self.metrics_path.as_posix(),
            "max_trials": self.max_trials,
            "stagnation_limit": self.stagnation_limit,
            "wall_time_seconds": self.wall_time_seconds,
            "token_budget": self.token_budget,
            "compute_budget": self.compute_budget,
            "conclusion_links": [item.to_json_dict() for item in self.conclusion_links],
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> OptimizationObjective:
        payload = _object(value, cls, "optimization objective")
        payload["primary_metrics"] = [
            MetricRule.from_json_dict(item) for item in payload["primary_metrics"]
        ]
        payload["secondary_metrics"] = [
            MetricRule.from_json_dict(item) for item in payload["secondary_metrics"]
        ]
        payload["guardrail_metrics"] = [
            MetricRule.from_json_dict(item) for item in payload["guardrail_metrics"]
        ]
        payload["promotable_outputs"] = [
            PromotableOutput.from_json_dict(item)
            for item in payload["promotable_outputs"]
        ]
        payload["conclusion_links"] = [
            ExperimentConclusionLink.from_json_dict(item)
            for item in payload["conclusion_links"]
        ]
        return cls(**payload)


@dataclass(frozen=True)
class CandidateIdea:
    idea_id: str
    run_id: str
    goal_id: str
    objective_id: str
    hypothesis: str
    expected_benefit: str
    estimated_cost: str
    risk: str
    required_evidence: list[str]
    candidate_path: Path
    input_digest: str

    def __post_init__(self) -> None:
        for name in ("idea_id", "run_id", "goal_id", "objective_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        for name in ("hypothesis", "expected_benefit", "estimated_cost", "risk"):
            object.__setattr__(self, name, _nonblank(name, getattr(self, name)))
        object.__setattr__(
            self,
            "required_evidence",
            _unique_strings(
                "required_evidence",
                self.required_evidence,
                nonempty=True,
            ),
        )
        object.__setattr__(
            self,
            "candidate_path",
            _safe_path("candidate_path", self.candidate_path),
        )
        object.__setattr__(
            self,
            "input_digest",
            _digest("input_digest", self.input_digest),
        )

    @property
    def digest(self) -> str:
        return hashlib.sha256(CandidateIdeaCodec.dumps(self).encode("utf-8")).hexdigest()

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "idea_id": self.idea_id,
            "run_id": self.run_id,
            "goal_id": self.goal_id,
            "objective_id": self.objective_id,
            "hypothesis": self.hypothesis,
            "expected_benefit": self.expected_benefit,
            "estimated_cost": self.estimated_cost,
            "risk": self.risk,
            "required_evidence": list(self.required_evidence),
            "candidate_path": self.candidate_path.as_posix(),
            "input_digest": self.input_digest,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> CandidateIdea:
        return cls(**_object(value, cls, "candidate idea"))


@dataclass(frozen=True)
class MetricObservation:
    name: str
    value: float
    source: str
    unit: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _safe_id("metric name", self.name))
        object.__setattr__(self, "value", _finite("metric value", self.value))
        object.__setattr__(self, "source", _nonblank("metric source", self.source))
        object.__setattr__(self, "unit", _nonblank("metric unit", self.unit))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "source": self.source,
            "unit": self.unit,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> MetricObservation:
        return cls(**_object(value, cls, "metric observation"))


@dataclass(frozen=True)
class TrialEvaluation:
    success: bool
    metrics: list[MetricObservation]
    feasibility: dict[str, bool]
    output_paths: list[Path]
    stdout: str
    stderr: str
    elapsed_seconds: float
    compute_units: int
    error: str = ""

    def __post_init__(self) -> None:
        if type(self.success) is not bool:
            raise OptimizationContractValidationError("success must be a boolean")
        metrics = [
            item if isinstance(item, MetricObservation) else MetricObservation(**item)
            for item in self.metrics
        ]
        metric_names = [item.name for item in metrics]
        if len(set(metric_names)) != len(metric_names):
            raise OptimizationContractValidationError("metric observations must be unique")
        object.__setattr__(self, "metrics", metrics)
        if not isinstance(self.feasibility, dict) or any(
            not isinstance(name, str) or not name.strip() or type(value) is not bool
            for name, value in self.feasibility.items()
        ):
            raise OptimizationContractValidationError(
                "feasibility values must be boolean"
            )
        object.__setattr__(self, "feasibility", dict(self.feasibility))
        object.__setattr__(
            self,
            "output_paths",
            _unique_paths("output_paths", self.output_paths),
        )
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise OptimizationContractValidationError("stdout and stderr must be strings")
        elapsed = _finite("elapsed_seconds", self.elapsed_seconds)
        if elapsed < 0:
            raise OptimizationContractValidationError(
                "elapsed_seconds must be nonnegative"
            )
        object.__setattr__(self, "elapsed_seconds", elapsed)
        _nonnegative_integer("compute_units", self.compute_units)
        if not isinstance(self.error, str):
            raise OptimizationContractValidationError("error must be a string")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "metrics": [item.to_json_dict() for item in self.metrics],
            "feasibility": dict(self.feasibility),
            "output_paths": [path.as_posix() for path in self.output_paths],
            "stdout": self.stdout,
            "stderr": self.stderr,
            "elapsed_seconds": self.elapsed_seconds,
            "compute_units": self.compute_units,
            "error": self.error,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> TrialEvaluation:
        payload = _object(value, cls, "trial evaluation")
        payload["metrics"] = [
            MetricObservation.from_json_dict(item) for item in payload["metrics"]
        ]
        return cls(**payload)


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    disposition: str
    reasons: list[str]
    primary_improvements: dict[str, float]
    guardrail_regressions: dict[str, float]

    def __post_init__(self) -> None:
        if type(self.promote) is not bool:
            raise OptimizationContractValidationError("promote must be a boolean")
        disposition = _nonblank("disposition", self.disposition)
        if disposition not in {"promoted", "rejected", "failed", "tampered"}:
            raise OptimizationContractValidationError("invalid promotion disposition")
        if self.promote != (disposition == "promoted"):
            raise OptimizationContractValidationError(
                "promotion disposition must match promote boolean"
            )
        object.__setattr__(self, "disposition", disposition)
        object.__setattr__(
            self,
            "reasons",
            _unique_strings("reasons", self.reasons, nonempty=True),
        )
        object.__setattr__(
            self,
            "primary_improvements",
            _finite_mapping("primary_improvements", self.primary_improvements),
        )
        object.__setattr__(
            self,
            "guardrail_regressions",
            _finite_mapping("guardrail_regressions", self.guardrail_regressions),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "promote": self.promote,
            "disposition": self.disposition,
            "reasons": list(self.reasons),
            "primary_improvements": dict(self.primary_improvements),
            "guardrail_regressions": dict(self.guardrail_regressions),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> PromotionDecision:
        return cls(**_object(value, cls, "promotion decision"))


@dataclass(frozen=True)
class ExperimentTrial:
    trial_id: str
    run_id: str
    goal_id: str
    objective_id: str
    idea_id: str
    idempotency_key: str
    input_digest: str
    state: TrialState
    candidate_digest: str
    evaluator_digest: str
    protected_digests: dict[str, str]
    workspace_path: Path
    evaluation: TrialEvaluation | None
    decision: PromotionDecision | None
    reservation_id: str
    promoted_paths: list[Path]
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        for name in ("trial_id", "run_id", "goal_id", "objective_id", "idea_id"):
            object.__setattr__(self, name, _safe_id(name, getattr(self, name)))
        object.__setattr__(
            self,
            "idempotency_key",
            _nonblank("idempotency_key", self.idempotency_key),
        )
        for name in ("input_digest", "candidate_digest", "evaluator_digest"):
            object.__setattr__(self, name, _digest(name, getattr(self, name)))
        try:
            state = TrialState(self.state)
        except ValueError as exc:
            raise OptimizationContractValidationError("invalid trial state") from exc
        object.__setattr__(self, "state", state)
        if not isinstance(self.protected_digests, dict):
            raise OptimizationContractValidationError(
                "protected_digests must be an object"
            )
        object.__setattr__(
            self,
            "protected_digests",
            {
                _safe_path("protected digest path", path).as_posix(): _digest(
                    "protected digest", digest
                )
                for path, digest in self.protected_digests.items()
            },
        )
        workspace_path = _safe_path(
            "workspace_path",
            self.workspace_path,
            allow_private=True,
        )
        if workspace_path.parts[:2] != (".runtime", "trials"):
            raise OptimizationContractValidationError(
                "workspace_path must remain beneath .runtime/trials"
            )
        object.__setattr__(self, "workspace_path", workspace_path)
        evaluation = self.evaluation
        if evaluation is not None and not isinstance(evaluation, TrialEvaluation):
            evaluation = TrialEvaluation(**evaluation)
            object.__setattr__(self, "evaluation", evaluation)
        decision = self.decision
        if decision is not None and not isinstance(decision, PromotionDecision):
            decision = PromotionDecision(**decision)
            object.__setattr__(self, "decision", decision)
        terminal = state.value in _TERMINAL_TRIAL_STATES
        if terminal and (evaluation is None or decision is None):
            raise OptimizationContractValidationError(
                "terminal trial requires evaluation and decision"
            )
        if not terminal and (evaluation is not None or decision is not None):
            raise OptimizationContractValidationError(
                "prepared trial cannot contain terminal evaluation or decision"
            )
        object.__setattr__(
            self,
            "reservation_id",
            _nonblank("reservation_id", self.reservation_id),
        )
        promoted_paths = _unique_paths("promoted_paths", self.promoted_paths)
        if state == TrialState.PROMOTED and not promoted_paths:
            raise OptimizationContractValidationError(
                "promoted trial requires promoted paths"
            )
        if state != TrialState.PROMOTED and promoted_paths:
            raise OptimizationContractValidationError(
                "only promoted trials may contain promoted paths"
            )
        object.__setattr__(self, "promoted_paths", promoted_paths)
        object.__setattr__(self, "created_at", _nonblank("created_at", self.created_at))
        object.__setattr__(self, "updated_at", _nonblank("updated_at", self.updated_at))

    @property
    def digest(self) -> str:
        return hashlib.sha256(ExperimentTrialCodec.dumps(self).encode("utf-8")).hexdigest()

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "run_id": self.run_id,
            "goal_id": self.goal_id,
            "objective_id": self.objective_id,
            "idea_id": self.idea_id,
            "idempotency_key": self.idempotency_key,
            "input_digest": self.input_digest,
            "state": self.state.value,
            "candidate_digest": self.candidate_digest,
            "evaluator_digest": self.evaluator_digest,
            "protected_digests": dict(self.protected_digests),
            "workspace_path": self.workspace_path.as_posix(),
            "evaluation": (
                self.evaluation.to_json_dict() if self.evaluation is not None else None
            ),
            "decision": self.decision.to_json_dict() if self.decision is not None else None,
            "reservation_id": self.reservation_id,
            "promoted_paths": [path.as_posix() for path in self.promoted_paths],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> ExperimentTrial:
        payload = _object(value, cls, "experiment trial")
        if payload["evaluation"] is not None:
            payload["evaluation"] = TrialEvaluation.from_json_dict(payload["evaluation"])
        if payload["decision"] is not None:
            payload["decision"] = PromotionDecision.from_json_dict(payload["decision"])
        return cls(**payload)


class OptimizationObjectiveCodec:
    @staticmethod
    def dumps(value: OptimizationObjective) -> str:
        return _canonical(value.to_json_dict())

    @staticmethod
    def loads(value: str) -> OptimizationObjective:
        return OptimizationObjective.from_json_dict(_json_object(value, "objective"))


class CandidateIdeaCodec:
    @staticmethod
    def dumps(value: CandidateIdea) -> str:
        return _canonical(value.to_json_dict())

    @staticmethod
    def loads(value: str) -> CandidateIdea:
        return CandidateIdea.from_json_dict(_json_object(value, "candidate idea"))


class ExperimentTrialCodec:
    @staticmethod
    def dumps(value: ExperimentTrial) -> str:
        return _canonical(value.to_json_dict())

    @staticmethod
    def loads(value: str) -> ExperimentTrial:
        return ExperimentTrial.from_json_dict(_json_object(value, "experiment trial"))


def _metric_rules(
    name: str,
    values: list[MetricRule],
    *,
    nonempty: bool = False,
) -> list[MetricRule]:
    if not isinstance(values, list):
        raise OptimizationContractValidationError(f"{name} must be a list")
    rules = [item if isinstance(item, MetricRule) else MetricRule(**item) for item in values]
    if nonempty and not rules:
        raise OptimizationContractValidationError(f"{name} must not be empty")
    return rules


def _finite_mapping(name: str, value: dict[str, float]) -> dict[str, float]:
    if not isinstance(value, dict):
        raise OptimizationContractValidationError(f"{name} must be an object")
    return {
        _safe_id(f"{name} key", key): _finite(f"{name} value", item)
        for key, item in value.items()
    }


def _object(value: Any, contract_type: type, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise OptimizationContractValidationError(f"{label} must be an object")
    expected = {field.name for field in fields(contract_type)}
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise OptimizationContractValidationError(
            f"{label} is missing fields: {', '.join(missing)}"
        )
    if unknown:
        raise OptimizationContractValidationError(
            f"{label} contains unknown fields: {', '.join(unknown)}"
        )
    return dict(value)


def _json_object(value: str, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise OptimizationContractValidationError(f"{label} must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise OptimizationContractValidationError(f"{label} must be a JSON object")
    return payload


def _canonical(value: dict[str, Any]) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
