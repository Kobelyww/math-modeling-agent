from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.database import RuntimeDatabase, canonical_json
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.goal_graph import GoalGraphCodec, GoalGraphStore
from agent_app.runtime.optimization_contracts import (
    CandidateIdea,
    CandidateIdeaCodec,
    ExperimentTrial,
    ExperimentTrialCodec,
    OptimizationObjective,
    OptimizationObjectiveCodec,
    TrialState,
)


_TERMINAL_TRIAL_STATES = frozenset(
    {
        TrialState.COMPLETED,
        TrialState.FAILED,
        TrialState.REJECTED,
        TrialState.PROMOTED,
        TrialState.TAMPERED,
        TrialState.NEEDS_RECOVERY,
    }
)
_UNFINISHED_TRIAL_STATES = (
    TrialState.PREPARED.value,
    TrialState.RUNNING.value,
    TrialState.NEEDS_RECOVERY.value,
)


class ExperimentLedgerConflict(RuntimeError):
    pass


class InvalidExperimentTransition(ExperimentLedgerConflict):
    pass


class IdeaDisposition(str, Enum):
    PROPOSED = "proposed"
    TESTED = "tested"
    REJECTED = "rejected"


@dataclass(frozen=True)
class BestExperimentVersion:
    run_id: str
    goal_id: str
    objective_id: str
    trial_id: str
    metrics: dict[str, float]
    updated_at: str

    def __post_init__(self) -> None:
        for name in ("run_id", "goal_id", "objective_id", "trial_id", "updated_at"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonblank")
        if not isinstance(self.metrics, dict):
            raise ValueError("metrics must be an object")
        normalized: dict[str, float] = {}
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("metric names must be nonblank")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("best-version metrics must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("best-version metrics must be finite")
            normalized[name] = numeric
        object.__setattr__(self, "metrics", normalized)


@dataclass(frozen=True)
class ExperimentRecoveryCounts:
    objectives: int
    ideas: int
    trials: int
    unfinished_trials: int
    best_versions: int

    def __post_init__(self) -> None:
        for name in (
            "objectives",
            "ideas",
            "trials",
            "unfinished_trials",
            "best_versions",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


class ExperimentLedger:
    def __init__(
        self,
        database: RuntimeDatabase,
        event_ledger: EventLedger,
        goal_graph_store: GoalGraphStore,
    ) -> None:
        if event_ledger.database.path != database.path:
            raise ValueError("experiment ledger and event ledger must share a database")
        if goal_graph_store.database.path != database.path:
            raise ValueError("experiment ledger and goal graph store must share a database")
        self.database = database
        self.event_ledger = event_ledger
        self.goal_graph_store = goal_graph_store

    def register_objective(
        self,
        objective: OptimizationObjective,
    ) -> OptimizationObjective:
        encoded = OptimizationObjectiveCodec.dumps(objective)
        with self.database.transaction() as connection:
            by_id = connection.execute(
                "SELECT * FROM optimization_objectives WHERE objective_id = ?",
                (objective.objective_id,),
            ).fetchone()
            if by_id is not None:
                existing = self._objective_from_row(by_id)
                if by_id["digest"] == objective.digest and by_id["payload_json"] == encoded:
                    return existing
                raise ExperimentLedgerConflict(
                    f"objective_id {objective.objective_id} already exists with different content"
                )

            self._require_goal_revision(connection, objective)
            slot = connection.execute(
                """
                SELECT * FROM optimization_objectives
                WHERE run_id = ? AND goal_id = ? AND revision = ?
                """,
                (objective.run_id, objective.goal_id, objective.revision),
            ).fetchone()
            if slot is not None:
                raise ExperimentLedgerConflict(
                    f"goal revision {objective.revision} already has an optimization objective"
                )

            current = connection.execute(
                """
                SELECT objective_id, revision FROM optimization_objectives
                WHERE run_id = ? AND goal_id = ? AND state = 'active'
                ORDER BY revision DESC LIMIT 1
                """,
                (objective.run_id, objective.goal_id),
            ).fetchone()
            if current is not None and int(current["revision"]) > objective.revision:
                raise ExperimentLedgerConflict(
                    "cannot activate an objective for a stale goal revision"
                )

            now = self._now()
            superseded_objective_id = ""
            if current is not None:
                superseded_objective_id = str(current["objective_id"])
                connection.execute(
                    """
                    UPDATE optimization_objectives
                    SET state = 'superseded', updated_at = ?
                    WHERE objective_id = ?
                    """,
                    (now, superseded_objective_id),
                )
            connection.execute(
                """
                INSERT INTO optimization_objectives(
                    objective_id, run_id, goal_id, revision, payload_json,
                    digest, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    objective.objective_id,
                    objective.run_id,
                    objective.goal_id,
                    objective.revision,
                    encoded,
                    objective.digest,
                    now,
                    now,
                ),
            )
            connection.execute(
                "DELETE FROM best_experiment_versions WHERE run_id = ? AND goal_id = ?",
                (objective.run_id, objective.goal_id),
            )
            self._append_event(
                connection,
                run_id=objective.run_id,
                event_type="optimization.objective_registered",
                idempotency_key=f"objective:{objective.objective_id}:registered",
                payload={
                    "objective_id": objective.objective_id,
                    "goal_id": objective.goal_id,
                    "revision": objective.revision,
                    "digest": objective.digest,
                    "superseded_objective_id": superseded_objective_id,
                },
            )
            return objective

    def get_objective(self, objective_id: str) -> OptimizationObjective | None:
        self._require_nonblank("objective_id", objective_id)
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM optimization_objectives WHERE objective_id = ?",
                (objective_id,),
            ).fetchone()
        return self._objective_from_row(row) if row is not None else None

    def current_objective(
        self,
        run_id: str,
        goal_id: str,
    ) -> OptimizationObjective | None:
        self._require_nonblank("run_id", run_id)
        self._require_nonblank("goal_id", goal_id)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM optimization_objectives
                WHERE run_id = ? AND goal_id = ? AND state = 'active'
                ORDER BY revision DESC LIMIT 1
                """,
                (run_id, goal_id),
            ).fetchone()
        return self._objective_from_row(row) if row is not None else None

    def register_idea(self, idea: CandidateIdea) -> CandidateIdea:
        encoded = CandidateIdeaCodec.dumps(idea)
        with self.database.transaction() as connection:
            existing_row = connection.execute(
                "SELECT * FROM candidate_ideas WHERE idea_id = ?",
                (idea.idea_id,),
            ).fetchone()
            if existing_row is not None:
                existing = self._idea_from_row(existing_row)
                if (
                    existing_row["digest"] == idea.digest
                    and existing_row["payload_json"] == encoded
                ):
                    return existing
                raise ExperimentLedgerConflict(
                    f"idea_id {idea.idea_id} already exists with different content"
                )

            objective_row = self._require_objective(connection, idea.objective_id)
            self._require_same_scope(
                run_id=idea.run_id,
                goal_id=idea.goal_id,
                reference_run_id=objective_row["run_id"],
                reference_goal_id=objective_row["goal_id"],
                label="idea and objective",
            )
            if objective_row["state"] != "active":
                raise ExperimentLedgerConflict("idea requires the current active objective")

            now = self._now()
            try:
                connection.execute(
                    """
                    INSERT INTO candidate_ideas(
                        idea_id, run_id, goal_id, objective_id, payload_json,
                        digest, state, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'proposed', ?, ?)
                    """,
                    (
                        idea.idea_id,
                        idea.run_id,
                        idea.goal_id,
                        idea.objective_id,
                        encoded,
                        idea.digest,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ExperimentLedgerConflict(
                    "candidate idea conflicts with an existing ledger record"
                ) from exc
            self._append_event(
                connection,
                run_id=idea.run_id,
                event_type="optimization.idea_registered",
                idempotency_key=f"idea:{idea.idea_id}:registered",
                payload={
                    "idea_id": idea.idea_id,
                    "goal_id": idea.goal_id,
                    "objective_id": idea.objective_id,
                    "digest": idea.digest,
                    "disposition": IdeaDisposition.PROPOSED.value,
                },
            )
            return idea

    def get_idea(self, idea_id: str) -> CandidateIdea | None:
        self._require_nonblank("idea_id", idea_id)
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM candidate_ideas WHERE idea_id = ?",
                (idea_id,),
            ).fetchone()
        return self._idea_from_row(row) if row is not None else None

    def list_ideas(
        self,
        run_id: str,
        goal_id: str,
        disposition: IdeaDisposition | None = None,
    ) -> tuple[CandidateIdea, ...]:
        self._require_nonblank("run_id", run_id)
        self._require_nonblank("goal_id", goal_id)
        parameters: list[Any] = [run_id, goal_id]
        state_clause = ""
        if disposition is not None:
            state_clause = " AND state = ?"
            parameters.append(IdeaDisposition(disposition).value)
        with self.database.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM candidate_ideas
                WHERE run_id = ? AND goal_id = ?{state_clause}
                ORDER BY created_at, idea_id
                """,
                parameters,
            ).fetchall()
        return tuple(self._idea_from_row(row) for row in rows)

    def idea_disposition(self, idea_id: str) -> IdeaDisposition | None:
        self._require_nonblank("idea_id", idea_id)
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT state FROM candidate_ideas WHERE idea_id = ?",
                (idea_id,),
            ).fetchone()
        return IdeaDisposition(row["state"]) if row is not None else None

    def set_idea_disposition(
        self,
        idea_id: str,
        disposition: IdeaDisposition,
    ) -> IdeaDisposition:
        with self.database.transaction() as connection:
            return self._set_idea_disposition_in_transaction(
                connection,
                idea_id,
                IdeaDisposition(disposition),
            )

    def prepare_trial(self, trial: ExperimentTrial) -> ExperimentTrial:
        if trial.state != TrialState.PREPARED:
            raise InvalidExperimentTransition("new trial must be in prepared state")
        encoded = ExperimentTrialCodec.dumps(trial)
        with self.database.transaction() as connection:
            replay_row = connection.execute(
                """
                SELECT * FROM experiment_trials
                WHERE run_id = ? AND idempotency_key = ?
                """,
                (trial.run_id, trial.idempotency_key),
            ).fetchone()
            if replay_row is not None:
                existing = self._trial_from_row(replay_row)
                self._assert_prepare_replay(existing, trial)
                return existing

            trial_id_row = connection.execute(
                "SELECT * FROM experiment_trials WHERE trial_id = ?",
                (trial.trial_id,),
            ).fetchone()
            if trial_id_row is not None:
                raise ExperimentLedgerConflict(
                    f"trial_id {trial.trial_id} already exists with another idempotency key"
                )

            objective_row = self._require_objective(connection, trial.objective_id)
            idea_row = self._require_idea(connection, trial.idea_id)
            self._require_same_scope(
                run_id=trial.run_id,
                goal_id=trial.goal_id,
                reference_run_id=objective_row["run_id"],
                reference_goal_id=objective_row["goal_id"],
                label="trial and objective",
            )
            self._require_same_scope(
                run_id=trial.run_id,
                goal_id=trial.goal_id,
                reference_run_id=idea_row["run_id"],
                reference_goal_id=idea_row["goal_id"],
                label="trial and idea",
            )
            if idea_row["objective_id"] != trial.objective_id:
                raise ExperimentLedgerConflict(
                    "trial idea must reference the same objective"
                )
            if objective_row["state"] != "active":
                raise ExperimentLedgerConflict("trial requires the current active objective")
            if idea_row["state"] != IdeaDisposition.PROPOSED.value:
                raise InvalidExperimentTransition("trial requires a proposed idea")

            try:
                connection.execute(
                    """
                    INSERT INTO experiment_trials(
                        trial_id, run_id, goal_id, objective_id, idea_id,
                        idempotency_key, input_digest, state, payload_json, digest,
                        decision_json, workspace_path, reservation_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?)
                    """,
                    (
                        trial.trial_id,
                        trial.run_id,
                        trial.goal_id,
                        trial.objective_id,
                        trial.idea_id,
                        trial.idempotency_key,
                        trial.input_digest,
                        trial.state.value,
                        encoded,
                        trial.digest,
                        trial.workspace_path.as_posix(),
                        trial.reservation_id,
                        trial.created_at,
                        trial.updated_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ExperimentLedgerConflict(
                    "trial idempotency or reference conflict"
                ) from exc
            self._append_event(
                connection,
                run_id=trial.run_id,
                event_type="experiment.trial_prepared",
                idempotency_key=f"trial:{trial.trial_id}:prepared",
                payload={
                    "trial_id": trial.trial_id,
                    "goal_id": trial.goal_id,
                    "objective_id": trial.objective_id,
                    "idea_id": trial.idea_id,
                    "idempotency_key": trial.idempotency_key,
                    "input_digest": trial.input_digest,
                },
            )
            return trial

    def mark_trial_running(
        self,
        trial_id: str,
        *,
        updated_at: str,
    ) -> ExperimentTrial:
        self._require_nonblank("trial_id", trial_id)
        self._require_nonblank("updated_at", updated_at)
        with self.database.transaction() as connection:
            row = self._require_trial(connection, trial_id)
            current = self._trial_from_row(row)
            if current.state == TrialState.RUNNING:
                return current
            if current.state in _TERMINAL_TRIAL_STATES:
                raise InvalidExperimentTransition(
                    f"terminal trial {trial_id} is immutable"
                )
            if current.state != TrialState.PREPARED:
                raise InvalidExperimentTransition(
                    f"cannot transition trial from {current.state.value} to running"
                )
            running = replace(
                current,
                state=TrialState.RUNNING,
                updated_at=updated_at,
            )
            self._update_trial_row(connection, running)
            self._append_event(
                connection,
                run_id=running.run_id,
                event_type="experiment.trial_running",
                idempotency_key=f"trial:{running.trial_id}:running",
                payload={
                    "trial_id": running.trial_id,
                    "goal_id": running.goal_id,
                    "objective_id": running.objective_id,
                    "idea_id": running.idea_id,
                },
            )
            return running

    def finish_trial(self, trial: ExperimentTrial) -> ExperimentTrial:
        if trial.state not in _TERMINAL_TRIAL_STATES:
            raise InvalidExperimentTransition("finished trial must be terminal")
        with self.database.transaction() as connection:
            row = self._require_trial(connection, trial.trial_id)
            existing = self._trial_from_row(row)
            if existing.state in _TERMINAL_TRIAL_STATES:
                if existing == trial:
                    return existing
                raise InvalidExperimentTransition(
                    f"terminal trial {trial.trial_id} is immutable"
                )
            self._assert_same_trial_identity(existing, trial)
            self._update_trial_row(connection, trial)

            if trial.state in {TrialState.PROMOTED, TrialState.COMPLETED}:
                disposition = IdeaDisposition.TESTED
            elif trial.state in {
                TrialState.FAILED,
                TrialState.REJECTED,
                TrialState.TAMPERED,
            }:
                disposition = IdeaDisposition.REJECTED
            else:
                disposition = IdeaDisposition.PROPOSED
            if disposition != IdeaDisposition.PROPOSED:
                self._set_idea_disposition_in_transaction(
                    connection,
                    trial.idea_id,
                    disposition,
                    causation_id=f"trial:{trial.trial_id}:finished",
                )

            if trial.state == TrialState.PROMOTED:
                self._update_best_in_transaction(connection, trial)

            decision = trial.decision
            self._append_event(
                connection,
                run_id=trial.run_id,
                event_type="experiment.trial_finished",
                idempotency_key=f"trial:{trial.trial_id}:finished",
                payload={
                    "trial_id": trial.trial_id,
                    "goal_id": trial.goal_id,
                    "objective_id": trial.objective_id,
                    "idea_id": trial.idea_id,
                    "state": trial.state.value,
                    "decision": {
                        "promote": decision.promote,
                        "disposition": decision.disposition,
                        "reasons": list(decision.reasons),
                    },
                    "metrics": self._trial_metrics(trial),
                },
            )
            return trial

    def get_trial(self, trial_id: str) -> ExperimentTrial | None:
        self._require_nonblank("trial_id", trial_id)
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM experiment_trials WHERE trial_id = ?",
                (trial_id,),
            ).fetchone()
        return self._trial_from_row(row) if row is not None else None

    def get_trial_by_idempotency(
        self,
        run_id: str,
        idempotency_key: str,
    ) -> ExperimentTrial | None:
        self._require_nonblank("run_id", run_id)
        self._require_nonblank("idempotency_key", idempotency_key)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM experiment_trials
                WHERE run_id = ? AND idempotency_key = ?
                """,
                (run_id, idempotency_key),
            ).fetchone()
        return self._trial_from_row(row) if row is not None else None

    def list_trials(self, run_id: str, goal_id: str) -> tuple[ExperimentTrial, ...]:
        self._require_nonblank("run_id", run_id)
        self._require_nonblank("goal_id", goal_id)
        with self.database.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM experiment_trials
                WHERE run_id = ? AND goal_id = ?
                ORDER BY created_at, trial_id
                """,
                (run_id, goal_id),
            ).fetchall()
        return tuple(self._trial_from_row(row) for row in rows)

    def current_best(
        self,
        run_id: str,
        goal_id: str,
    ) -> BestExperimentVersion | None:
        self._require_nonblank("run_id", run_id)
        self._require_nonblank("goal_id", goal_id)
        with self.database.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM best_experiment_versions
                WHERE run_id = ? AND goal_id = ?
                """,
                (run_id, goal_id),
            ).fetchone()
        return self._best_from_row(row) if row is not None else None

    def recovery_counts(self, run_id: str) -> ExperimentRecoveryCounts:
        self._require_nonblank("run_id", run_id)
        with self.database.connection() as connection:
            objectives = self._count(
                connection,
                "optimization_objectives",
                run_id,
            )
            ideas = self._count(connection, "candidate_ideas", run_id)
            trials = self._count(connection, "experiment_trials", run_id)
            unfinished = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM experiment_trials
                    WHERE run_id = ? AND state IN (?, ?, ?)
                    """,
                    (run_id, *_UNFINISHED_TRIAL_STATES),
                ).fetchone()[0]
            )
            best_versions = self._count(
                connection,
                "best_experiment_versions",
                run_id,
            )
        return ExperimentRecoveryCounts(
            objectives=objectives,
            ideas=ideas,
            trials=trials,
            unfinished_trials=unfinished,
            best_versions=best_versions,
        )

    def _require_goal_revision(
        self,
        connection: sqlite3.Connection,
        objective: OptimizationObjective,
    ) -> None:
        row = connection.execute(
            """
            SELECT payload_json FROM goal_graph_versions
            WHERE run_id = ? AND revision = ?
            """,
            (objective.run_id, objective.revision),
        ).fetchone()
        if row is None:
            raise ExperimentLedgerConflict(
                f"goal graph revision {objective.revision} does not exist for run {objective.run_id}"
            )
        graph = GoalGraphCodec.loads(row["payload_json"])
        if objective.goal_id not in {node.goal_id for node in graph.nodes}:
            raise ExperimentLedgerConflict(
                f"unknown goal {objective.goal_id} in goal graph revision {objective.revision}"
            )

    def _set_idea_disposition_in_transaction(
        self,
        connection: sqlite3.Connection,
        idea_id: str,
        disposition: IdeaDisposition,
        *,
        causation_id: str = "",
    ) -> IdeaDisposition:
        row = self._require_idea(connection, idea_id)
        current = IdeaDisposition(row["state"])
        if current == disposition:
            return current
        if current != IdeaDisposition.PROPOSED:
            raise InvalidExperimentTransition(
                f"idea disposition {current.value} is terminal"
            )
        if disposition == IdeaDisposition.PROPOSED:
            raise InvalidExperimentTransition("idea cannot transition back to proposed")
        now = self._now()
        connection.execute(
            "UPDATE candidate_ideas SET state = ?, updated_at = ? WHERE idea_id = ?",
            (disposition.value, now, idea_id),
        )
        self._append_event(
            connection,
            run_id=row["run_id"],
            event_type="optimization.idea_disposition_changed",
            idempotency_key=f"idea:{idea_id}:disposition:{disposition.value}",
            causation_id=causation_id,
            payload={
                "idea_id": idea_id,
                "goal_id": row["goal_id"],
                "objective_id": row["objective_id"],
                "previous_disposition": current.value,
                "disposition": disposition.value,
            },
        )
        return disposition

    def _update_best_in_transaction(
        self,
        connection: sqlite3.Connection,
        trial: ExperimentTrial,
    ) -> None:
        metrics = self._trial_metrics(trial)
        connection.execute(
            """
            INSERT INTO best_experiment_versions(
                run_id, goal_id, objective_id, trial_id, metrics_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, goal_id) DO UPDATE SET
                objective_id = excluded.objective_id,
                trial_id = excluded.trial_id,
                metrics_json = excluded.metrics_json,
                updated_at = excluded.updated_at
            """,
            (
                trial.run_id,
                trial.goal_id,
                trial.objective_id,
                trial.trial_id,
                canonical_json(metrics),
                trial.updated_at,
            ),
        )
        self._append_event(
            connection,
            run_id=trial.run_id,
            event_type="experiment.best_updated",
            idempotency_key=f"trial:{trial.trial_id}:best",
            causation_id=f"trial:{trial.trial_id}:finished",
            payload={
                "goal_id": trial.goal_id,
                "objective_id": trial.objective_id,
                "trial_id": trial.trial_id,
                "metrics": metrics,
            },
        )

    @staticmethod
    def _update_trial_row(
        connection: sqlite3.Connection,
        trial: ExperimentTrial,
    ) -> None:
        encoded = ExperimentTrialCodec.dumps(trial)
        decision_json = (
            canonical_json(trial.decision.to_json_dict())
            if trial.decision is not None
            else "{}"
        )
        connection.execute(
            """
            UPDATE experiment_trials
            SET state = ?, payload_json = ?, digest = ?, decision_json = ?,
                workspace_path = ?, reservation_id = ?, updated_at = ?
            WHERE trial_id = ?
            """,
            (
                trial.state.value,
                encoded,
                trial.digest,
                decision_json,
                trial.workspace_path.as_posix(),
                trial.reservation_id,
                trial.updated_at,
                trial.trial_id,
            ),
        )

    @staticmethod
    def _assert_prepare_replay(
        existing: ExperimentTrial,
        requested: ExperimentTrial,
    ) -> None:
        try:
            ExperimentLedger._assert_same_trial_identity(existing, requested)
        except ExperimentLedgerConflict as exc:
            raise ExperimentLedgerConflict(
                f"idempotency key {requested.idempotency_key} conflicts with an existing trial"
            ) from exc

    @staticmethod
    def _assert_same_trial_identity(
        existing: ExperimentTrial,
        requested: ExperimentTrial,
    ) -> None:
        fields = (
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
        mismatches = [
            name
            for name in fields
            if getattr(existing, name) != getattr(requested, name)
        ]
        if mismatches:
            raise ExperimentLedgerConflict(
                "trial identity differs: " + ", ".join(mismatches)
            )

    @staticmethod
    def _trial_metrics(trial: ExperimentTrial) -> dict[str, float]:
        if trial.evaluation is None:
            return {}
        return {metric.name: metric.value for metric in trial.evaluation.metrics}

    @staticmethod
    def _require_same_scope(
        *,
        run_id: str,
        goal_id: str,
        reference_run_id: str,
        reference_goal_id: str,
        label: str,
    ) -> None:
        if run_id != reference_run_id or goal_id != reference_goal_id:
            raise ExperimentLedgerConflict(
                f"{label} must reference the same run and goal"
            )

    @staticmethod
    def _require_objective(
        connection: sqlite3.Connection,
        objective_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM optimization_objectives WHERE objective_id = ?",
            (objective_id,),
        ).fetchone()
        if row is None:
            raise ExperimentLedgerConflict(f"unknown objective {objective_id}")
        return row

    @staticmethod
    def _require_idea(
        connection: sqlite3.Connection,
        idea_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM candidate_ideas WHERE idea_id = ?",
            (idea_id,),
        ).fetchone()
        if row is None:
            raise ExperimentLedgerConflict(f"unknown idea {idea_id}")
        return row

    @staticmethod
    def _require_trial(
        connection: sqlite3.Connection,
        trial_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM experiment_trials WHERE trial_id = ?",
            (trial_id,),
        ).fetchone()
        if row is None:
            raise ExperimentLedgerConflict(f"unknown trial {trial_id}")
        return row

    @staticmethod
    def _objective_from_row(row: sqlite3.Row) -> OptimizationObjective:
        return OptimizationObjectiveCodec.loads(row["payload_json"])

    @staticmethod
    def _idea_from_row(row: sqlite3.Row) -> CandidateIdea:
        return CandidateIdeaCodec.loads(row["payload_json"])

    @staticmethod
    def _trial_from_row(row: sqlite3.Row) -> ExperimentTrial:
        return ExperimentTrialCodec.loads(row["payload_json"])

    @staticmethod
    def _best_from_row(row: sqlite3.Row) -> BestExperimentVersion:
        metrics = json.loads(row["metrics_json"])
        return BestExperimentVersion(
            run_id=row["run_id"],
            goal_id=row["goal_id"],
            objective_id=row["objective_id"],
            trial_id=row["trial_id"],
            metrics=metrics,
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _count(
        connection: sqlite3.Connection,
        table: str,
        run_id: str,
    ) -> int:
        allowed = {
            "optimization_objectives",
            "candidate_ideas",
            "experiment_trials",
            "best_experiment_versions",
        }
        if table not in allowed:  # pragma: no cover - internal call site is fixed
            raise ValueError("unsupported recovery table")
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]
        )

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        run_id: str,
        event_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
        causation_id: str = "",
    ) -> None:
        self.event_ledger._append_in_transaction(
            connection,
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=run_id,
                event_type=event_type,
                actor_id="experiment_ledger",
                payload=payload,
                causation_id=causation_id,
                idempotency_key=idempotency_key,
            ),
        )

    @staticmethod
    def _require_nonblank(name: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonblank")
        return value.strip()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
