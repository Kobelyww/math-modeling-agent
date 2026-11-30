from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    ExperimentTrial,
    MetricDirection,
    MetricObservation,
    OptimizationObjective,
    PromotionDecision,
    TrialEvaluation,
    TrialState,
)
from agent_app.sandbox.docker_sandbox import (
    DockerSandbox,
    SandboxConfig,
    SandboxResult,
)


STDOUT_LIMIT = 4000
STDERR_LIMIT = 2000


class TrialExecutionError(RuntimeError):
    pass


class TrialEvaluator(Protocol):
    def evaluate(
        self,
        *,
        workspace: Path,
        objective: OptimizationObjective,
    ) -> TrialEvaluation: ...


@dataclass(frozen=True)
class TrialExecutionResult:
    trial: ExperimentTrial
    published_paths: tuple[Path, ...]


class DeterministicPromotionPolicy:
    def decide(
        self,
        objective: OptimizationObjective,
        evaluation: TrialEvaluation,
    ) -> PromotionDecision:
        observed = {metric.name: metric.value for metric in evaluation.metrics}
        primary_improvements = self._primary_improvements(objective, observed)
        guardrail_regressions = self._guardrail_regressions(objective, observed)

        if not evaluation.success:
            return self._reject(
                "failed",
                [evaluation.error or "evaluation execution failed"],
                primary_improvements,
                guardrail_regressions,
            )

        required_rules = [
            *objective.primary_metrics,
            *objective.secondary_metrics,
            *objective.guardrail_metrics,
        ]
        missing = sorted(rule.name for rule in required_rules if rule.name not in observed)
        if missing:
            return self._reject(
                "rejected",
                ["missing required metrics: " + ", ".join(missing)],
                primary_improvements,
                guardrail_regressions,
            )

        nonfinite = sorted(
            name for name, value in observed.items() if not math.isfinite(value)
        )
        if nonfinite:
            return self._reject(
                "rejected",
                ["metrics must be finite: " + ", ".join(nonfinite)],
                primary_improvements,
                guardrail_regressions,
            )

        failed_checks = [
            name
            for name in objective.feasibility_checks
            if evaluation.feasibility.get(name) is not True
        ]
        if failed_checks:
            return self._reject(
                "rejected",
                ["feasibility checks failed: " + ", ".join(failed_checks)],
                primary_improvements,
                guardrail_regressions,
            )

        reasons: list[str] = []
        for rule in objective.primary_metrics:
            improvement = primary_improvements[rule.name]
            if improvement < 0:
                reasons.append(f"primary metric {rule.name} regressed")
            elif improvement < rule.minimum_improvement:
                reasons.append(
                    f"primary metric {rule.name} did not meet minimum improvement "
                    f"{rule.minimum_improvement}"
                )
        for rule in objective.guardrail_metrics:
            regression = guardrail_regressions[rule.name]
            if regression > rule.regression_tolerance:
                reasons.append(
                    f"guardrail metric {rule.name} regressed beyond tolerance "
                    f"{rule.regression_tolerance}"
                )
        if reasons:
            return self._reject(
                "rejected",
                reasons,
                primary_improvements,
                guardrail_regressions,
            )

        return PromotionDecision(
            promote=True,
            disposition="promoted",
            reasons=["primary metrics improved and all feasibility and guardrails passed"],
            primary_improvements=primary_improvements,
            guardrail_regressions=guardrail_regressions,
        )

    @staticmethod
    def _primary_improvements(
        objective: OptimizationObjective,
        observed: dict[str, float],
    ) -> dict[str, float]:
        improvements: dict[str, float] = {}
        for rule in objective.primary_metrics:
            value = observed.get(rule.name)
            if value is None or not math.isfinite(value):
                continue
            baseline = objective.baseline_metrics[rule.name]
            improvements[rule.name] = (
                value - baseline
                if rule.direction == MetricDirection.MAXIMIZE
                else baseline - value
            )
        return improvements

    @staticmethod
    def _guardrail_regressions(
        objective: OptimizationObjective,
        observed: dict[str, float],
    ) -> dict[str, float]:
        regressions: dict[str, float] = {}
        for rule in objective.guardrail_metrics:
            value = observed.get(rule.name)
            if value is None or not math.isfinite(value):
                continue
            baseline = objective.baseline_metrics[rule.name]
            regressions[rule.name] = (
                baseline - value
                if rule.direction == MetricDirection.MAXIMIZE
                else value - baseline
            )
        return regressions

    @staticmethod
    def _reject(
        disposition: str,
        reasons: list[str],
        primary_improvements: dict[str, float],
        guardrail_regressions: dict[str, float],
    ) -> PromotionDecision:
        return PromotionDecision(
            promote=False,
            disposition=disposition,
            reasons=list(dict.fromkeys(reasons)),
            primary_improvements=primary_improvements,
            guardrail_regressions=guardrail_regressions,
        )


class DockerTrialEvaluator:
    def __init__(
        self,
        run_dir: Path | str,
        *,
        sandbox: DockerSandbox | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.sandbox = sandbox or DockerSandbox(SandboxConfig(network="none"))
        if self.sandbox.config.network != "none":
            raise ValueError("trial evaluator requires Docker network=none")

    def evaluate(
        self,
        *,
        workspace: Path,
        objective: OptimizationObjective,
    ) -> TrialEvaluation:
        started = time.monotonic()
        if not self.sandbox.available:
            return self._failure(
                objective,
                error="Docker sandbox unavailable; host fallback is disabled",
                elapsed=time.monotonic() - started,
            )
        try:
            evaluator_path = _resolve_contained_file(
                self.run_dir,
                objective.evaluator_path,
                label="evaluator",
            )
            evaluator_code = evaluator_path.read_text(encoding="utf-8")
            result = self.sandbox.run(
                evaluator_code,
                timeout=objective.wall_time_seconds,
                cwd=Path(workspace),
            )
            elapsed = time.monotonic() - started
            if not result.success or result.timed_out:
                return self._failure_from_sandbox(objective, result, elapsed)
            return self._parse_metrics(
                workspace=Path(workspace),
                objective=objective,
                result=result,
                elapsed=elapsed,
            )
        except Exception as exc:
            return self._failure(
                objective,
                error=f"protected evaluator failed: {exc}",
                elapsed=time.monotonic() - started,
            )

    def _parse_metrics(
        self,
        *,
        workspace: Path,
        objective: OptimizationObjective,
        result: SandboxResult,
        elapsed: float,
    ) -> TrialEvaluation:
        metrics_path = _resolve_workspace_file(
            workspace,
            objective.metrics_path,
            label="metrics output",
        )
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TrialExecutionError("metrics output must be an object")
        raw_metrics = payload.get("metrics")
        if not isinstance(raw_metrics, dict):
            raise TrialExecutionError("metrics output must contain a metrics object")
        metrics: list[MetricObservation] = []
        for name, raw_value in raw_metrics.items():
            if isinstance(raw_value, dict):
                value = raw_value.get("value")
                unit = raw_value.get("unit", "value")
                source = raw_value.get(
                    "source",
                    f"{objective.metrics_path.as_posix()}#/metrics/{name}",
                )
            else:
                value = raw_value
                unit = "value"
                source = f"{objective.metrics_path.as_posix()}#/metrics/{name}"
            metrics.append(
                MetricObservation(
                    name=name,
                    value=value,
                    source=source,
                    unit=unit,
                )
            )
        feasibility = payload.get("feasibility", {})
        output_paths = payload.get("output_paths", [])
        return TrialEvaluation(
            success=True,
            metrics=metrics,
            feasibility=feasibility,
            output_paths=[Path(path) for path in output_paths],
            stdout=(result.stdout or "")[:STDOUT_LIMIT],
            stderr=(result.stderr or "")[:STDERR_LIMIT],
            elapsed_seconds=elapsed,
            compute_units=1,
            error="",
        )

    @staticmethod
    def _failure_from_sandbox(
        objective: OptimizationObjective,
        result: SandboxResult,
        elapsed: float,
    ) -> TrialEvaluation:
        error = result.error or result.stderr or "protected evaluator execution failed"
        return TrialEvaluation(
            success=False,
            metrics=[],
            feasibility={name: False for name in objective.feasibility_checks},
            output_paths=[],
            stdout=(result.stdout or "")[:STDOUT_LIMIT],
            stderr=(result.stderr or result.error or "")[:STDERR_LIMIT],
            elapsed_seconds=elapsed,
            compute_units=1,
            error=error,
        )

    @staticmethod
    def _failure(
        objective: OptimizationObjective,
        *,
        error: str,
        elapsed: float,
    ) -> TrialEvaluation:
        return TrialEvaluation(
            success=False,
            metrics=[],
            feasibility={name: False for name in objective.feasibility_checks},
            output_paths=[],
            stdout="",
            stderr=error[:STDERR_LIMIT],
            elapsed_seconds=elapsed,
            compute_units=0,
            error=error,
        )


class TrialExecutor:
    def __init__(
        self,
        run_dir: Path | str,
        evaluator: TrialEvaluator,
        *,
        policy: DeterministicPromotionPolicy | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.evaluator = evaluator
        self.policy = policy or DeterministicPromotionPolicy()
        self.clock = clock or self._now

    def execute(
        self,
        objective: OptimizationObjective,
        idea: CandidateIdea,
        trial: ExperimentTrial,
    ) -> TrialExecutionResult:
        self._validate_scope(objective, idea, trial)
        workspace = self._validate_workspace_path(trial)
        candidate_source = _resolve_contained_file(
            self.run_dir,
            idea.candidate_path,
            label="candidate source",
        )
        input_sources = {
            path: _resolve_contained_file(
                self.run_dir,
                path,
                label="workspace input",
            )
            for path in objective.workspace_inputs
        }

        before_mismatches = self._protected_mismatches(objective, trial)
        actual_candidate_digest = _sha256(candidate_source)
        if actual_candidate_digest != trial.candidate_digest:
            before_mismatches.append("candidate source digest changed")
        if before_mismatches:
            return self._tampered(trial, before_mismatches)

        self._create_workspace(workspace)
        self._copy_into_workspace(
            candidate_source,
            workspace,
            objective.candidate_entrypoint,
        )
        protected_workspace_paths: dict[Path, str] = {}
        for relative_path, source in input_sources.items():
            destination = self._copy_into_workspace(
                source,
                workspace,
                relative_path,
            )
            expected = objective.protected_digests.get(relative_path.as_posix())
            if expected is not None:
                protected_workspace_paths[destination] = expected

        try:
            evaluation = self.evaluator.evaluate(
                workspace=workspace,
                objective=objective,
            )
            if not isinstance(evaluation, TrialEvaluation):
                raise TypeError("evaluator must return TrialEvaluation")
        except Exception as exc:
            evaluation = self._failed_evaluation(
                objective,
                f"evaluation execution failed: {exc}",
            )
        evaluation = replace(
            evaluation,
            stdout=evaluation.stdout[:STDOUT_LIMIT],
            stderr=evaluation.stderr[:STDERR_LIMIT],
        )

        after_mismatches = self._protected_mismatches(objective, trial)
        if _sha256(candidate_source) != trial.candidate_digest:
            after_mismatches.append("candidate source digest changed")
        for path, expected_digest in protected_workspace_paths.items():
            try:
                actual_digest = _sha256(
                    _resolve_workspace_file(
                        workspace,
                        path.relative_to(workspace),
                        label="protected workspace input",
                    )
                )
            except (OSError, TrialExecutionError) as exc:
                after_mismatches.append(
                    f"protected workspace input {path.relative_to(workspace).as_posix()} "
                    f"is invalid: {exc}"
                )
                continue
            if actual_digest != expected_digest:
                after_mismatches.append(
                    "protected workspace input changed: "
                    + path.relative_to(workspace).as_posix()
                )
        if after_mismatches:
            return self._tampered(trial, after_mismatches, evaluation=evaluation)

        decision = self.policy.decide(objective, evaluation)
        published_paths: tuple[Path, ...] = ()
        if decision.promote:
            try:
                published_paths = self._publish_outputs(
                    objective,
                    evaluation,
                    workspace,
                    trial.trial_id,
                )
            except TrialExecutionError as exc:
                decision = PromotionDecision(
                    promote=False,
                    disposition="rejected",
                    reasons=[str(exc)],
                    primary_improvements=decision.primary_improvements,
                    guardrail_regressions=decision.guardrail_regressions,
                )

        state = self._state_for_decision(decision)
        finished = replace(
            trial,
            state=state,
            evaluation=evaluation,
            decision=decision,
            promoted_paths=list(published_paths),
            updated_at=self.clock(),
        )
        return TrialExecutionResult(
            trial=finished,
            published_paths=published_paths,
        )

    @staticmethod
    def _validate_scope(
        objective: OptimizationObjective,
        idea: CandidateIdea,
        trial: ExperimentTrial,
    ) -> None:
        if trial.state not in {TrialState.PREPARED, TrialState.RUNNING}:
            raise TrialExecutionError("trial must be prepared or running")
        if (
            objective.run_id != idea.run_id
            or objective.run_id != trial.run_id
            or objective.goal_id != idea.goal_id
            or objective.goal_id != trial.goal_id
        ):
            raise TrialExecutionError("objective, idea, and trial scope must match")
        if idea.objective_id != objective.objective_id:
            raise TrialExecutionError("idea must reference the objective")
        if trial.objective_id != objective.objective_id:
            raise TrialExecutionError("trial must reference the objective")
        if trial.idea_id != idea.idea_id:
            raise TrialExecutionError("trial must reference the candidate idea")

    def _validate_workspace_path(self, trial: ExperimentTrial) -> Path:
        expected = Path(".runtime") / "trials" / trial.goal_id / trial.trial_id
        if trial.workspace_path != expected:
            raise TrialExecutionError(
                f"trial workspace path must be {expected.as_posix()}"
            )
        workspace = self.run_dir / trial.workspace_path
        _assert_no_symlink_components(self.run_dir, trial.workspace_path)
        if workspace.exists():
            raise TrialExecutionError("trial workspace already exists")
        return workspace

    @staticmethod
    def _create_workspace(workspace: Path) -> None:
        try:
            workspace.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise TrialExecutionError("trial workspace already exists") from exc

    def _protected_mismatches(
        self,
        objective: OptimizationObjective,
        trial: ExperimentTrial,
    ) -> list[str]:
        mismatches: list[str] = []
        if trial.protected_digests != objective.protected_digests:
            mismatches.append("trial protected digest manifest differs from objective")
        evaluator_digest = objective.protected_digests.get(
            objective.evaluator_path.as_posix()
        )
        if evaluator_digest != trial.evaluator_digest:
            mismatches.append("trial evaluator digest differs from objective")
        for relative_path in objective.protected_paths:
            expected = objective.protected_digests[relative_path.as_posix()]
            try:
                source = _resolve_contained_file(
                    self.run_dir,
                    relative_path,
                    label="protected path",
                )
                actual = _sha256(source)
            except (OSError, TrialExecutionError) as exc:
                mismatches.append(
                    f"protected path {relative_path.as_posix()} is invalid: {exc}"
                )
                continue
            if actual != expected:
                mismatches.append(
                    f"protected path digest changed: {relative_path.as_posix()}"
                )
        return mismatches

    @staticmethod
    def _copy_into_workspace(
        source: Path,
        workspace: Path,
        relative_path: Path,
    ) -> Path:
        destination = workspace / relative_path
        try:
            destination.resolve().relative_to(workspace.resolve())
        except ValueError as exc:  # pragma: no cover - contracts reject unsafe paths
            raise TrialExecutionError("workspace destination escapes trial directory") from exc
        if destination.exists() or destination.is_symlink():
            raise TrialExecutionError(
                f"workspace destination already exists: {relative_path.as_posix()}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return destination

    def _publish_outputs(
        self,
        objective: OptimizationObjective,
        evaluation: TrialEvaluation,
        workspace: Path,
        trial_id: str,
    ) -> tuple[Path, ...]:
        declared = {path.as_posix() for path in evaluation.output_paths}
        transfers: list[tuple[Path, Path, Path]] = []
        for output in objective.promotable_outputs:
            source_name = output.source_path.as_posix()
            if source_name not in declared:
                raise TrialExecutionError(
                    f"verified evaluation is missing configured output: {source_name}"
                )
            source = _resolve_workspace_file(
                workspace,
                output.source_path,
                label="promotable output",
            )
            target = self._prepare_public_target(output.target_path)
            transfers.append((source, target, output.target_path))

        staged: list[tuple[Path, Path, Path]] = []
        try:
            for source, target, relative_target in transfers:
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".autosota-{trial_id}-",
                    dir=target.parent,
                )
                os.close(descriptor)
                temporary = Path(temporary_name)
                shutil.copy2(source, temporary)
                staged.append((temporary, target, relative_target))
            self._replace_atomically(staged)
        except Exception as exc:
            for temporary, _, _ in staged:
                temporary.unlink(missing_ok=True)
            if isinstance(exc, TrialExecutionError):
                raise
            raise TrialExecutionError(f"atomic output promotion failed: {exc}") from exc
        return tuple(relative for _, _, relative in staged)

    def _prepare_public_target(self, relative_path: Path) -> Path:
        _assert_no_symlink_components(self.run_dir, relative_path)
        target = self.run_dir / relative_path
        current = self.run_dir
        for part in relative_path.parent.parts:
            current = current / part
            if current.exists():
                if current.is_symlink():
                    raise TrialExecutionError(
                        f"public target contains symlink: {relative_path.as_posix()}"
                    )
                if not current.is_dir():
                    raise TrialExecutionError(
                        f"public target parent is not a directory: {relative_path.as_posix()}"
                    )
            else:
                try:
                    current.mkdir()
                except FileExistsError:
                    if current.is_symlink():
                        raise TrialExecutionError(
                            f"public target contains symlink: {relative_path.as_posix()}"
                        )
                    if not current.is_dir():
                        raise TrialExecutionError(
                            "public target parent is not a directory: "
                            f"{relative_path.as_posix()}"
                        )
        if target.is_symlink():
            raise TrialExecutionError(
                f"public target is a symlink: {relative_path.as_posix()}"
            )
        if target.exists() and not target.is_file():
            raise TrialExecutionError(
                f"public target is not a file: {relative_path.as_posix()}"
            )
        return target

    @staticmethod
    def _replace_atomically(staged: list[tuple[Path, Path, Path]]) -> None:
        committed: list[tuple[Path, Path | None]] = []
        backups: list[Path] = []
        try:
            for temporary, target, _ in staged:
                backup: Path | None = None
                if target.exists():
                    descriptor, backup_name = tempfile.mkstemp(
                        prefix=".autosota-backup-",
                        dir=target.parent,
                    )
                    os.close(descriptor)
                    backup = Path(backup_name)
                    backup.unlink()
                    os.replace(target, backup)
                    backups.append(backup)
                committed.append((target, backup))
                os.replace(temporary, target)
        except Exception:
            for target, backup in reversed(committed):
                target.unlink(missing_ok=True)
                if backup is not None and backup.exists():
                    os.replace(backup, target)
            raise
        finally:
            for backup in backups:
                backup.unlink(missing_ok=True)

    def _tampered(
        self,
        trial: ExperimentTrial,
        reasons: list[str],
        *,
        evaluation: TrialEvaluation | None = None,
    ) -> TrialExecutionResult:
        bounded_reasons = list(dict.fromkeys(reasons))
        evaluation = evaluation or self._failed_evaluation(
            None,
            "; ".join(bounded_reasons),
        )
        decision = PromotionDecision(
            promote=False,
            disposition="tampered",
            reasons=bounded_reasons,
            primary_improvements={},
            guardrail_regressions={},
        )
        finished = replace(
            trial,
            state=TrialState.TAMPERED,
            evaluation=evaluation,
            decision=decision,
            promoted_paths=[],
            updated_at=self.clock(),
        )
        return TrialExecutionResult(trial=finished, published_paths=())

    @staticmethod
    def _failed_evaluation(
        objective: OptimizationObjective | None,
        error: str,
    ) -> TrialEvaluation:
        checks = objective.feasibility_checks if objective is not None else []
        return TrialEvaluation(
            success=False,
            metrics=[],
            feasibility={name: False for name in checks},
            output_paths=[],
            stdout="",
            stderr=error[:STDERR_LIMIT],
            elapsed_seconds=0.0,
            compute_units=0,
            error=error,
        )

    @staticmethod
    def _state_for_decision(decision: PromotionDecision) -> TrialState:
        if decision.promote:
            return TrialState.PROMOTED
        if decision.disposition == "failed":
            return TrialState.FAILED
        if decision.disposition == "tampered":
            return TrialState.TAMPERED
        return TrialState.REJECTED

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _resolve_contained_file(root: Path, relative_path: Path, *, label: str) -> Path:
    _assert_no_symlink_components(root, relative_path)
    path = root / relative_path
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root.resolve())
    except (FileNotFoundError, ValueError) as exc:
        raise TrialExecutionError(
            f"{label} must be a file contained by the run: {relative_path.as_posix()}"
        ) from exc
    if path.is_symlink() or not resolved.is_file():
        raise TrialExecutionError(
            f"{label} must be a regular file without symlinks: {relative_path.as_posix()}"
        )
    return resolved


def _resolve_workspace_file(
    workspace: Path,
    relative_path: Path,
    *,
    label: str,
) -> Path:
    _assert_no_symlink_components(workspace, relative_path)
    path = workspace / relative_path
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(workspace.resolve())
    except (FileNotFoundError, ValueError) as exc:
        raise TrialExecutionError(
            f"{label} is missing or escapes the workspace: {relative_path.as_posix()}"
        ) from exc
    if path.is_symlink() or not resolved.is_file():
        raise TrialExecutionError(
            f"{label} must be a regular file without symlinks: {relative_path.as_posix()}"
        )
    return resolved


def _assert_no_symlink_components(root: Path, relative_path: Path) -> None:
    current = root
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            raise TrialExecutionError(
                f"path contains a symlink: {relative_path.as_posix()}"
            )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
