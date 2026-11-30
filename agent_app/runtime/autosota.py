from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Protocol

from agent_app.runtime.budget import (
    BudgetExceeded,
    BudgetLedger,
)
from agent_app.runtime.contracts import BudgetSnapshot
from agent_app.runtime.database import canonical_json
from agent_app.runtime.experiment_ledger import (
    BestExperimentVersion,
    ExperimentLedger,
    IdeaDisposition,
)
from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    ExperimentTrial,
    OptimizationObjective,
    PromotionDecision,
    TrialEvaluation,
    TrialState,
)
from agent_app.runtime.trial_execution import (
    DeterministicPromotionPolicy,
    TrialExecutionError,
    TrialExecutionResult,
)


class AutoSOTAConflict(RuntimeError):
    pass


class AutoSOTAOutcomeCode(str, Enum):
    CONTINUE = "continue"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    BUDGET_EXHAUSTED = "budget_exhausted"
    STAGNATED = "stagnated"
    IDEAS_DEPLETED = "ideas_depleted"
    NEEDS_RECOVERY = "needs_recovery"


@dataclass(frozen=True)
class AutoSOTAOutcome:
    code: AutoSOTAOutcomeCode
    message: str
    run_id: str
    goal_id: str
    objective_id: str
    selected_idea_id: str
    trial: ExperimentTrial | None
    best: BestExperimentVersion | None
    budget: BudgetSnapshot
    remaining_trials: int
    replayed: bool = False


class TrialExecutionAdapter(Protocol):
    def execute(
        self,
        objective: OptimizationObjective,
        idea: CandidateIdea,
        trial: ExperimentTrial,
    ) -> TrialExecutionResult: ...


class AutoSOTAOptimizer:
    def __init__(
        self,
        experiment_ledger: ExperimentLedger,
        budget_ledger: BudgetLedger,
        executor: TrialExecutionAdapter,
        *,
        policy: DeterministicPromotionPolicy | None = None,
    ) -> None:
        if experiment_ledger.database.path != budget_ledger.database.path:
            raise ValueError("AutoSOTA ledgers must share a runtime database")
        self.experiment_ledger = experiment_ledger
        self.budget_ledger = budget_ledger
        self.executor = executor
        self.policy = policy or DeterministicPromotionPolicy()

    @staticmethod
    def budget_account(objective: OptimizationObjective) -> str:
        return f"autosota:{objective.goal_id}:{objective.objective_id}:trials"

    def status(self, objective: OptimizationObjective) -> AutoSOTAOutcome:
        self._require_current_objective(objective)
        budget = self._ensure_budget(objective)
        trials = self._objective_trials(objective)
        best = self.experiment_ledger.current_best(
            objective.run_id,
            objective.goal_id,
        )

        recoverable = next(
            (
                trial
                for trial in trials
                if trial.state
                in {
                    TrialState.PREPARED,
                    TrialState.RUNNING,
                    TrialState.NEEDS_RECOVERY,
                }
            ),
            None,
        )
        if recoverable is not None:
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.NEEDS_RECOVERY,
                "an existing trial requires explicit recovery",
                trial=recoverable,
                best=best,
            )

        if (
            budget.consumed + budget.reserved >= budget.limit
            or len(trials) >= objective.max_trials
        ):
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.BUDGET_EXHAUSTED,
                "the approved trial budget is exhausted",
                best=best,
            )

        if self._stagnation_count(trials) >= objective.stagnation_limit:
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.STAGNATED,
                "consecutive non-promoting trials reached the stagnation limit",
                best=best,
            )

        proposed = self._proposed_ideas(objective)
        if not proposed:
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.IDEAS_DEPLETED,
                "no agent-proposed eligible ideas remain",
                best=best,
            )
        return self._outcome(
            objective,
            budget,
            AutoSOTAOutcomeCode.CONTINUE,
            "budget and at least one proposed idea remain",
            best=best,
        )

    def run_selected(
        self,
        objective: OptimizationObjective,
        selected_idea_id: str,
        trial: ExperimentTrial,
    ) -> AutoSOTAOutcome:
        self._require_current_objective(objective)
        budget = self._ensure_budget(objective)

        existing = self.experiment_ledger.get_trial_by_idempotency(
            trial.run_id,
            trial.idempotency_key,
        )
        if existing is not None:
            replayed = self.experiment_ledger.prepare_trial(trial)
            return self._replay_outcome(objective, replayed, budget)

        loop_status = self.status(objective)
        if loop_status.code != AutoSOTAOutcomeCode.CONTINUE:
            return loop_status

        idea = self.experiment_ledger.get_idea(selected_idea_id)
        if idea is None:
            raise AutoSOTAConflict(f"selected idea {selected_idea_id} does not exist")
        if (
            idea.run_id != objective.run_id
            or idea.goal_id != objective.goal_id
            or idea.objective_id != objective.objective_id
        ):
            raise AutoSOTAConflict(
                "selected idea must belong to the current objective scope"
            )
        if self.experiment_ledger.idea_disposition(idea.idea_id) != IdeaDisposition.PROPOSED:
            raise AutoSOTAConflict("selected idea is not proposed and eligible")
        self._validate_selected_trial(objective, idea, trial)

        account = self.budget_account(objective)
        try:
            self.budget_ledger.reserve(
                objective.run_id,
                account,
                1,
                trial.reservation_id,
                idempotency_key=f"autosota:{trial.idempotency_key}",
            )
        except BudgetExceeded:
            exhausted = self.budget_ledger.snapshot(objective.run_id, account)
            return self._outcome(
                objective,
                exhausted,
                AutoSOTAOutcomeCode.BUDGET_EXHAUSTED,
                "the approved trial budget was exhausted by a concurrent reservation",
                best=self.experiment_ledger.current_best(
                    objective.run_id,
                    objective.goal_id,
                ),
            )

        try:
            prepared = self.experiment_ledger.prepare_trial(trial)
            running = self.experiment_ledger.mark_trial_running(
                prepared.trial_id,
                updated_at=self._now(),
            )
        except Exception:
            self.budget_ledger.release(trial.reservation_id)
            raise

        effective_objective = self._comparison_objective(objective)
        try:
            execution = self.executor.execute(effective_objective, idea, running)
        except TrialExecutionError as exc:
            recovery_trial = self._needs_recovery_trial(
                objective,
                running,
                str(exc),
            )
            finished = self.experiment_ledger.finish_trial(recovery_trial)
            self.budget_ledger.release(trial.reservation_id)
            return self._terminal_outcome(
                objective,
                finished,
                replayed=False,
            )

        verified_trial = self._verify_execution_result(
            effective_objective,
            running,
            execution,
        )
        finished = self.experiment_ledger.finish_trial(verified_trial)
        self.budget_ledger.settle(trial.reservation_id, 1)
        return self._terminal_outcome(
            objective,
            finished,
            replayed=False,
        )

    def _replay_outcome(
        self,
        objective: OptimizationObjective,
        trial: ExperimentTrial,
        budget: BudgetSnapshot,
    ) -> AutoSOTAOutcome:
        if trial.state in {TrialState.PREPARED, TrialState.RUNNING}:
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.NEEDS_RECOVERY,
                "an interrupted trial must be reconciled before execution resumes",
                selected_idea_id=trial.idea_id,
                trial=trial,
                best=self.experiment_ledger.current_best(
                    objective.run_id,
                    objective.goal_id,
                ),
                replayed=True,
            )

        reservation = self.budget_ledger.get(trial.reservation_id)
        if reservation is None:
            return self._outcome(
                objective,
                budget,
                AutoSOTAOutcomeCode.NEEDS_RECOVERY,
                "committed trial is missing its budget reservation",
                selected_idea_id=trial.idea_id,
                trial=trial,
                best=self.experiment_ledger.current_best(
                    objective.run_id,
                    objective.goal_id,
                ),
                replayed=True,
            )
        if reservation.state == "reserved":
            if trial.state == TrialState.NEEDS_RECOVERY:
                self.budget_ledger.release(reservation.reservation_id)
            else:
                self.budget_ledger.settle(reservation.reservation_id, 1)
        elif reservation.state == "released" and trial.state != TrialState.NEEDS_RECOVERY:
            refreshed = self.budget_ledger.snapshot(
                objective.run_id,
                self.budget_account(objective),
            )
            return self._outcome(
                objective,
                refreshed,
                AutoSOTAOutcomeCode.NEEDS_RECOVERY,
                "completed trial has an inconsistent released budget reservation",
                selected_idea_id=trial.idea_id,
                trial=trial,
                best=self.experiment_ledger.current_best(
                    objective.run_id,
                    objective.goal_id,
                ),
                replayed=True,
            )
        return self._terminal_outcome(objective, trial, replayed=True)

    def _terminal_outcome(
        self,
        objective: OptimizationObjective,
        trial: ExperimentTrial,
        *,
        replayed: bool,
    ) -> AutoSOTAOutcome:
        code = (
            AutoSOTAOutcomeCode.PROMOTED
            if trial.state == TrialState.PROMOTED
            else AutoSOTAOutcomeCode.NEEDS_RECOVERY
            if trial.state == TrialState.NEEDS_RECOVERY
            else AutoSOTAOutcomeCode.REJECTED
        )
        message = {
            AutoSOTAOutcomeCode.PROMOTED: "verified trial became the current best",
            AutoSOTAOutcomeCode.REJECTED: "trial completed without promotion",
            AutoSOTAOutcomeCode.NEEDS_RECOVERY: "trial stopped before safe execution",
        }[code]
        budget = self.budget_ledger.snapshot(
            objective.run_id,
            self.budget_account(objective),
        )
        return self._outcome(
            objective,
            budget,
            code,
            message,
            selected_idea_id=trial.idea_id,
            trial=trial,
            best=self.experiment_ledger.current_best(
                objective.run_id,
                objective.goal_id,
            ),
            replayed=replayed,
        )

    def _verify_execution_result(
        self,
        objective: OptimizationObjective,
        running: ExperimentTrial,
        execution: TrialExecutionResult,
    ) -> ExperimentTrial:
        candidate = execution.trial
        identity_fields = (
            "trial_id",
            "run_id",
            "goal_id",
            "objective_id",
            "idea_id",
            "idempotency_key",
            "input_digest",
            "candidate_digest",
            "evaluator_digest",
            "protected_digests",
            "workspace_path",
            "reservation_id",
            "created_at",
        )
        if any(
            getattr(candidate, name) != getattr(running, name)
            for name in identity_fields
        ):
            raise AutoSOTAConflict("trial executor returned a different trial identity")
        if candidate.state in {TrialState.PREPARED, TrialState.RUNNING}:
            raise AutoSOTAConflict("trial executor returned a nonterminal trial")
        if candidate.evaluation is None or candidate.decision is None:
            raise AutoSOTAConflict("trial executor omitted its evaluation or decision")

        if candidate.state == TrialState.PROMOTED:
            verified_decision = self.policy.decide(objective, candidate.evaluation)
            if not verified_decision.promote:
                return replace(
                    candidate,
                    state=TrialState.REJECTED,
                    decision=verified_decision,
                    promoted_paths=[],
                )
            if tuple(candidate.promoted_paths) != execution.published_paths:
                raise AutoSOTAConflict(
                    "promoted trial paths differ from executor publication result"
                )
        return candidate

    def _comparison_objective(
        self,
        objective: OptimizationObjective,
    ) -> OptimizationObjective:
        best = self.experiment_ledger.current_best(
            objective.run_id,
            objective.goal_id,
        )
        if best is None or best.objective_id != objective.objective_id:
            return objective
        baseline_payload = {
            "trial_id": best.trial_id,
            "metrics": best.metrics,
        }
        digest = hashlib.sha256(
            canonical_json(baseline_payload).encode("utf-8")
        ).hexdigest()
        return replace(
            objective,
            baseline_metrics=dict(best.metrics),
            baseline_artifact_id=f"trial:{best.trial_id}",
            baseline_digest=digest,
        )

    def _require_current_objective(
        self,
        objective: OptimizationObjective,
    ) -> None:
        current = self.experiment_ledger.current_objective(
            objective.run_id,
            objective.goal_id,
        )
        if current is None or current.digest != objective.digest:
            raise AutoSOTAConflict(
                "optimizer requires the current registered optimization objective"
            )

    @staticmethod
    def _validate_selected_trial(
        objective: OptimizationObjective,
        idea: CandidateIdea,
        trial: ExperimentTrial,
    ) -> None:
        if trial.state != TrialState.PREPARED:
            raise AutoSOTAConflict("selected trial must be prepared")
        if (
            trial.run_id != objective.run_id
            or trial.goal_id != objective.goal_id
            or trial.objective_id != objective.objective_id
            or trial.idea_id != idea.idea_id
        ):
            raise AutoSOTAConflict(
                "selected trial must reference the selected idea and current objective"
            )

    def _ensure_budget(self, objective: OptimizationObjective) -> BudgetSnapshot:
        return self.budget_ledger.configure(
            objective.run_id,
            self.budget_account(objective),
            objective.max_trials,
            "trial",
        )

    def _objective_trials(
        self,
        objective: OptimizationObjective,
    ) -> tuple[ExperimentTrial, ...]:
        return tuple(
            trial
            for trial in self.experiment_ledger.list_trials(
                objective.run_id,
                objective.goal_id,
            )
            if trial.objective_id == objective.objective_id
        )

    def _proposed_ideas(
        self,
        objective: OptimizationObjective,
    ) -> tuple[CandidateIdea, ...]:
        return tuple(
            idea
            for idea in self.experiment_ledger.list_ideas(
                objective.run_id,
                objective.goal_id,
                IdeaDisposition.PROPOSED,
            )
            if idea.objective_id == objective.objective_id
        )

    @staticmethod
    def _stagnation_count(trials: tuple[ExperimentTrial, ...]) -> int:
        count = 0
        for trial in reversed(trials):
            if trial.state == TrialState.PROMOTED:
                break
            if trial.state in {
                TrialState.COMPLETED,
                TrialState.FAILED,
                TrialState.REJECTED,
                TrialState.TAMPERED,
            }:
                count += 1
        return count

    @staticmethod
    def _needs_recovery_trial(
        objective: OptimizationObjective,
        running: ExperimentTrial,
        error: str,
    ) -> ExperimentTrial:
        evaluation = TrialEvaluation(
            success=False,
            metrics=[],
            feasibility={name: False for name in objective.feasibility_checks},
            output_paths=[],
            stdout="",
            stderr=error[:2000],
            elapsed_seconds=0.0,
            compute_units=0,
            error=error,
        )
        decision = PromotionDecision(
            promote=False,
            disposition="failed",
            reasons=[error],
            primary_improvements={},
            guardrail_regressions={},
        )
        return replace(
            running,
            state=TrialState.NEEDS_RECOVERY,
            evaluation=evaluation,
            decision=decision,
            promoted_paths=[],
            updated_at=AutoSOTAOptimizer._now(),
        )

    @staticmethod
    def _outcome(
        objective: OptimizationObjective,
        budget: BudgetSnapshot,
        code: AutoSOTAOutcomeCode,
        message: str,
        *,
        selected_idea_id: str = "",
        trial: ExperimentTrial | None = None,
        best: BestExperimentVersion | None = None,
        replayed: bool = False,
    ) -> AutoSOTAOutcome:
        remaining = max(0, budget.limit - budget.consumed - budget.reserved)
        return AutoSOTAOutcome(
            code=code,
            message=message,
            run_id=objective.run_id,
            goal_id=objective.goal_id,
            objective_id=objective.objective_id,
            selected_idea_id=selected_idea_id,
            trial=trial,
            best=best,
            budget=budget,
            remaining_trials=remaining,
            replayed=replayed,
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
