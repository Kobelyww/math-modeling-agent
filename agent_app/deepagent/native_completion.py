from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_app.deepagent.native_contracts import Capability
from agent_app.deepagent.native_persistence import NativePersistence
from agent_app.deepagent.native_task_leases import TaskLeaseService
from agent_app.domain.serialization import to_json_dict
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.completion import CompletionCheck
from agent_app.runtime.contracts import (
    ArtifactState,
    CompletionCondition,
    CompletionVerdict,
    ContinuationDirective,
    NewRunEvent,
    RuntimeStatus,
)
from agent_app.runtime.database import canonical_json
from agent_app.runtime.final_verification import (
    FinalVerificationError,
    FinalVerificationService,
)
from agent_app.runtime.research_acceptance import ResearchScopeTerminationReason
from agent_app.runtime.research_acceptance_contracts import ResearchPhase
from agent_app.services.run_store import RunStore


REQUIRED_CORE_ARTIFACT_PATHS = (
    Path("modeling_report.md"),
    Path("solve.py"),
    Path("paper.md"),
    Path("paper.tex"),
    Path("review_report.md"),
)
PACKAGE_AUDIT_PATH = Path("package_audit.json")
FINAL_SYNTHESIS_PATH = Path("final_synthesis.md")


@dataclass(frozen=True)
class _CallableCompletionCheck:
    evaluator: Callable[[str], CompletionCondition]

    def evaluate(self, run_id: str) -> CompletionCondition:
        return self.evaluator(run_id)


class NativeCompletionCheckSet:
    def __init__(
        self,
        runtime_services: RuntimeServices,
        run_store: RunStore,
        *,
        final_verification_service: FinalVerificationService | Any | None = None,
    ) -> None:
        if run_store.run_dir(runtime_services.run_id).resolve() != runtime_services.run_dir:
            raise ValueError("RunStore and native runtime must reference the same run")
        self.runtime_services = runtime_services
        self.run_store = run_store
        self.final_verification_service = (
            final_verification_service
            or FinalVerificationService(
                review_ledger=runtime_services.review_ledger,
                artifact_graph=runtime_services.artifact_graph,
                event_ledger=runtime_services.event_ledger,
            )
        )

    def checks(self) -> tuple[CompletionCheck, ...]:
        return (
            _CallableCompletionCheck(self._durable_goal_present),
            _CallableCompletionCheck(self._research_acceptance_current),
            _CallableCompletionCheck(self._core_artifact_versions_current),
            _CallableCompletionCheck(self._stale_artifacts),
            _CallableCompletionCheck(self._blocking_quality_reports_resolved),
            _CallableCompletionCheck(self._final_verification_current),
            _CallableCompletionCheck(self._submission_package_current),
        )

    def _research_acceptance_current(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        ledger = self.runtime_services.research_acceptance_ledger
        graph = self.runtime_services.goal_graph_store.current(run_id)
        required_scopes = [
            (ResearchPhase.PROBLEM_ANALYSIS, ""),
            (ResearchPhase.MODEL_PLANNING, ""),
        ]
        if graph is not None:
            required_scopes.extend(
                (ResearchPhase.GOAL_SOLUTION, goal_id)
                for goal_id in graph.topological_order()
            )

        blockers = []
        artifact_ids = []
        partial = False
        budget_exhausted = False
        for phase, scope_id in required_scopes:
            accepted = ledger.current_acceptance(run_id, phase, scope_id)
            if accepted is not None:
                attempt = ledger.get_attempt(accepted.attempt_id)
                if attempt is not None:
                    artifact_ids.extend(
                        item.artifact_id for item in attempt.output_artifacts
                    )
                continue
            latest = ledger.latest_attempt(run_id, phase, scope_id)
            label = phase.value + (f":{scope_id}" if scope_id else "")
            if latest is None:
                blockers.append(f"{label} state=missing")
                continue
            detail = (
                f"{label} state={latest.state.value} "
                f"attempt_id={latest.attempt_id}"
            )
            artifact_ids.extend(
                item.artifact_id for item in latest.output_artifacts
            )
            if latest.verdict_id:
                verdict = ledger.get_verdict(latest.verdict_id)
                detail += f" verdict_id={latest.verdict_id}"
                if verdict is not None:
                    detail += f" pivot={verdict.pivot_directive.value}"
            termination = ledger.scope_termination(run_id, phase, scope_id)
            if termination is not None:
                detail += (
                    f" termination={termination.reason.value}"
                    f" rejected_attempts={termination.rejected_attempts}"
                )
                partial = True
                budget_exhausted = budget_exhausted or (
                    termination.reason
                    is ResearchScopeTerminationReason.ATTEMPT_BUDGET_EXHAUSTED
                )
            blockers.append(detail)
        if graph is None:
            blockers.append("goal_graph state=missing")

        passed = not blockers
        return CompletionCondition(
            code="research_acceptance_current",
            passed=passed,
            blocking=True,
            message=(
                "problem analysis, model planning, and every goal solution have "
                "current accepted verdicts"
                if passed
                else "research acceptance blockers: " + "; ".join(blockers)
            ),
            artifact_ids=tuple(dict.fromkeys(artifact_ids)),
            resolution=(
                "budget" if budget_exhausted else "external" if partial else "agent"
            ),
        )

    def _durable_goal_present(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        with self.runtime_services.database.connection() as connection:
            row = connection.execute(
                """
                SELECT payload_json FROM events
                WHERE run_id = ? AND event_type = 'run.created'
                ORDER BY sequence_id
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        passed = False
        if row is not None:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, json.JSONDecodeError):
                payload = {}
            goal = payload.get("goal")
            passed = (
                isinstance(goal, dict)
                and goal.get("run_id") == run_id
                and isinstance(goal.get("objective"), str)
                and bool(goal["objective"].strip())
                and isinstance(payload.get("goal_digest"), str)
                and len(payload["goal_digest"]) == 64
            )
        return CompletionCondition(
            code="durable_goal_present",
            passed=passed,
            blocking=True,
            message=(
                "durable goal is present"
                if passed
                else "active run has no valid durable GoalEnvelope"
            ),
        )

    def _core_artifact_versions_current(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        current = self._current_valid_by_path(run_id)
        missing = [
            path.as_posix()
            for path in REQUIRED_CORE_ARTIFACT_PATHS
            if path not in current
        ]
        results = self._current_result_artifacts(current)
        if not results:
            missing.append("results/<verified-result-file>")
        relevant = [
            current[path].artifact_id
            for path in REQUIRED_CORE_ARTIFACT_PATHS
            if path in current
        ]
        relevant.extend(artifact.artifact_id for artifact in results)
        passed = not missing
        return CompletionCondition(
            code="core_artifact_versions_current",
            passed=passed,
            blocking=True,
            message=(
                "required core artifacts and verified results are current"
                if passed
                else "missing required current artifacts: " + ", ".join(missing)
            ),
            artifact_ids=tuple(relevant),
        )

    def _stale_artifacts(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        stale = [
            artifact
            for artifact in self.runtime_services.artifact_graph.list_current(
                run_id,
                include_stale=True,
            )
            if artifact.state == ArtifactState.STALE
        ]
        stale_markers = sorted(
            path.name
            for path in (self.runtime_services.run_dir / "stale").glob("*.json")
        )
        passed = not stale and not stale_markers
        details = [artifact.logical_path.as_posix() for artifact in stale]
        details.extend(f"stale/{name}" for name in stale_markers)
        return CompletionCondition(
            code="stale_artifacts",
            passed=passed,
            blocking=True,
            message=(
                "no current artifacts are stale"
                if passed
                else "stale artifacts remain: " + ", ".join(details)
            ),
            artifact_ids=tuple(artifact.artifact_id for artifact in stale),
        )

    def _blocking_quality_reports_resolved(
        self,
        run_id: str,
    ) -> CompletionCondition:
        self._require_run(run_id)
        try:
            state = self.run_store.load_state(run_id)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return CompletionCondition(
                code="blocking_quality_reports_resolved",
                passed=False,
                blocking=True,
                message=f"run state cannot be read for quality checks: {exc}",
            )
        failed = sorted(
            report.gate_name for report in state.quality_reports if not report.passed
        )
        return CompletionCondition(
            code="blocking_quality_reports_resolved",
            passed=not failed,
            blocking=True,
            message=(
                "all blocking quality reports are resolved"
                if not failed
                else "blocking quality reports remain: " + ", ".join(failed)
            ),
        )

    def _submission_package_current(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        current = self._current_valid_by_path(run_id)
        package = current.get(PACKAGE_AUDIT_PATH)
        synthesis = current.get(FINAL_SYNTHESIS_PATH)
        if package is None or synthesis is None:
            missing = [
                path.as_posix()
                for path, artifact in (
                    (PACKAGE_AUDIT_PATH, package),
                    (FINAL_SYNTHESIS_PATH, synthesis),
                )
                if artifact is None
            ]
            return CompletionCondition(
                code="submission_package_current",
                passed=False,
                blocking=True,
                message="submission package evidence is missing: " + ", ".join(missing),
            )

        package_event = self.runtime_services.event_ledger.get(
            run_id,
            package.produced_by_event_id,
        )
        synthesis_event = self.runtime_services.event_ledger.get(
            run_id,
            synthesis.produced_by_event_id,
        )
        package_artifact_ids = (package.artifact_id, synthesis.artifact_id)
        if (
            package_event is None
            or synthesis_event is None
            or package_event.event_id != synthesis_event.event_id
            or package_event.event_type != "tool.completed"
            or package_event.payload.get("tool") != "package_submission"
        ):
            return CompletionCondition(
                code="submission_package_current",
                passed=False,
                blocking=True,
                message=(
                    "submission package evidence was not produced by one verified "
                    "package_submission completion"
                ),
                artifact_ids=package_artifact_ids,
            )

        required = [
            current[path]
            for path in REQUIRED_CORE_ARTIFACT_PATHS
            if path in current
        ]
        required.extend(self._current_result_artifacts(current))
        newer = []
        missing_producers = []
        for artifact in required:
            producer = self.runtime_services.event_ledger.get(
                run_id,
                artifact.produced_by_event_id,
            )
            if producer is None:
                missing_producers.append(artifact)
            elif producer.sequence_id > package_event.sequence_id:
                newer.append(artifact)
        if missing_producers or newer:
            affected = [*missing_producers, *newer]
            return CompletionCondition(
                code="submission_package_current",
                passed=False,
                blocking=True,
                message=(
                    "submission package has missing producer evidence or newer current "
                    "artifact versions"
                ),
                artifact_ids=tuple(
                    [*package_artifact_ids, *(item.artifact_id for item in affected)]
                ),
            )

        try:
            audit = json.loads(
                (self.runtime_services.run_dir / PACKAGE_AUDIT_PATH).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            return CompletionCondition(
                code="submission_package_current",
                passed=False,
                blocking=True,
                message=f"submission package audit is unreadable: {exc}",
                artifact_ids=package_artifact_ids,
            )
        manifest_paths = audit.get("submission_artifact_paths")
        expected_paths = {artifact.logical_path.as_posix() for artifact in required}
        listed_paths = (
            {str(path) for path in manifest_paths}
            if isinstance(manifest_paths, list)
            else set()
        )
        missing_manifest_paths = sorted(expected_paths - listed_paths)
        try:
            verification = self.final_verification_service.require_current_passing(
                run_id
            )
        except (FinalVerificationError, ValueError, OSError) as exc:
            return CompletionCondition(
                code="submission_package_current",
                passed=False,
                blocking=True,
                message=f"submission package final verification is not current: {exc}",
                artifact_ids=package_artifact_ids,
            )
        verification_bound = (
            audit.get("final_verification_id") == verification.verification_id
            and audit.get("final_verification_digest") == verification.digest
            and audit.get("panel_digest") == verification.panel_digest
            and audit.get("artifact_versions") == verification.artifact_versions
        )
        passed = (
            audit.get("run_id") == run_id
            and not missing_manifest_paths
            and verification_bound
        )
        return CompletionCondition(
            code="submission_package_current",
            passed=passed,
            blocking=True,
            message=(
                "submission package references all current core artifact versions"
                if passed
                else "submission package audit is stale, incomplete, or not bound "
                "to the current final verification: "
                + ", ".join(missing_manifest_paths)
            ),
            artifact_ids=package_artifact_ids,
        )

    def _final_verification_current(self, run_id: str) -> CompletionCondition:
        self._require_run(run_id)
        try:
            verification = self.final_verification_service.require_current_passing(
                run_id
            )
        except (FinalVerificationError, ValueError, OSError) as exc:
            return CompletionCondition(
                code="final_verification_current",
                passed=False,
                blocking=True,
                message=f"final verification is missing, failed, or stale: {exc}",
            )
        projection = self.runtime_services.artifact_graph.current(
            run_id,
            Path("review/final_verification.json"),
        )
        artifact_ids = list(verification.artifact_versions)
        if projection is not None:
            artifact_ids.append(projection.artifact_id)
        return CompletionCondition(
            code="final_verification_current",
            passed=True,
            blocking=True,
            message="final verification is passing and current",
            artifact_ids=tuple(artifact_ids),
        )

    def _current_valid_by_path(self, run_id: str):
        return {
            artifact.logical_path: artifact
            for artifact in self.runtime_services.artifact_graph.list_current(run_id)
        }

    @staticmethod
    def _current_result_artifacts(current):
        return sorted(
            (
                artifact
                for path, artifact in current.items()
                if path.parts and path.parts[0] == "results"
            ),
            key=lambda artifact: artifact.logical_path.as_posix(),
        )

    def _require_run(self, run_id: str) -> None:
        if run_id != self.runtime_services.run_id:
            raise ValueError("completion check run_id does not match active runtime")


@dataclass(frozen=True)
class NativeContinuationOutcome:
    status: RuntimeStatus
    response: Any
    verdict: CompletionVerdict | None
    invocation_count: int
    thread_config: dict[str, Any]


def _resume_next_action(initial_input: Any) -> dict[str, str] | None:
    if not isinstance(initial_input, Mapping):
        return None
    messages = initial_input.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    first = messages[0]
    if not isinstance(first, Mapping):
        return None
    content = first.get("content")
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None
    if payload.get("type") != "resume_existing_run":
        return None
    durable_state = payload.get("durable_state")
    if not isinstance(durable_state, Mapping):
        return None
    action = durable_state.get("next_action")
    if not isinstance(action, Mapping) or not action.get("role"):
        return None
    return {
        "role": str(action["role"]),
        "goal_id": str(action.get("goal_id") or ""),
    }


class NativeContinuationDriver:
    def __init__(
        self,
        *,
        runtime_services: RuntimeServices,
        persistence: NativePersistence,
        completion_checks: NativeCompletionCheckSet,
        thread_config: dict[str, Any] | None = None,
        task_quiescence_timeout: float = 605.0,
    ) -> None:
        if persistence.runtime_dir.resolve() != runtime_services.runtime_dir:
            raise ValueError("persistence must belong to the active native runtime")
        if completion_checks.runtime_services is not runtime_services:
            raise ValueError("completion checks must belong to the active native runtime")
        self.runtime_services = runtime_services
        self.persistence = persistence
        self.completion_checks = completion_checks
        self.thread_config = thread_config
        self.task_leases = TaskLeaseService(runtime_services)
        self.task_quiescence_timeout = float(task_quiescence_timeout)

    def run(self, agent: Any, initial_input: Any) -> NativeContinuationOutcome:
        run_id = self.runtime_services.run_id
        thread_config = self.thread_config or self.persistence.thread_config(run_id)
        resume_action = _resume_next_action(initial_input)
        current_status = self.runtime_services.event_ledger.project_status(run_id)
        if resume_action or current_status is not RuntimeStatus.RUNNING:
            self.task_leases.revoke_abandoned(
                causation_id=f"event_driver_start_{uuid4().hex}"
            )
        if current_status is RuntimeStatus.FAILED:
            self.runtime_services.resume_failed(
                "native_continuation_driver",
                reason="resume from the durable checkpoint after a failed invocation",
            )
        elif current_status != RuntimeStatus.RUNNING:
            self.runtime_services.transition_status(
                RuntimeStatus.RUNNING,
                "native_continuation_driver",
            )

        invocation_input = initial_input
        resume_dispatch_attempts = 0
        invocation_count = 0
        while True:
            sequence_before_invoke = self.runtime_services.event_ledger.latest_sequence(
                run_id
            )
            try:
                response = agent.invoke(invocation_input, thread_config)
            except Exception:
                self._transition_failed_if_possible()
                raise
            invocation_count += 1
            self._wait_for_task_quiescence()

            if resume_action:
                if self._matching_subagent_started(
                    sequence_before_invoke,
                    resume_action,
                ):
                    resume_action = None
                    resume_dispatch_attempts = 0
                else:
                    resume_dispatch_attempts += 1
                    if resume_dispatch_attempts <= 2:
                        invocation_input = {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": canonical_json(
                                        {
                                            "type": "resume_dispatch_correction",
                                            "required_action": resume_action,
                                            "prepare_task_envelope_args": {
                                                "run_id": run_id,
                                                "subagent_type": str(
                                                    resume_action.get("role") or ""
                                                ),
                                                "objective": (
                                                    "Execute the exact durably bound "
                                                    "resume action."
                                                ),
                                                "input_paths": [],
                                                "acceptance_checks": [],
                                                "goal_id": str(
                                                    resume_action.get("goal_id") or ""
                                                ),
                                            },
                                            "directive": (
                                                "Your previous response did not dispatch the "
                                                "durably bound subagent. Do not summarize, "
                                                "declare a stall, or inspect another phase. "
                                                "Call prepare_task_envelope exactly with "
                                                "prepare_task_envelope_args now, then pass its "
                                                "canonical_description unchanged to task. Never "
                                                "construct task.description yourself."
                                            ),
                                        }
                                    ),
                                }
                            ]
                        }
                        continue

            if _contains_interrupt(response):
                self.runtime_services.transition_status(
                    RuntimeStatus.WAITING_USER,
                    "native_continuation_driver",
                )
                return NativeContinuationOutcome(
                    status=RuntimeStatus.WAITING_USER,
                    response=response,
                    verdict=None,
                    invocation_count=invocation_count,
                    thread_config=thread_config,
                )

            verdict = self.runtime_services.completion_supervisor.evaluate(
                run_id,
                self.completion_checks.checks(),
            )
            if verdict.passed:
                self.runtime_services.transition_status(
                    RuntimeStatus.COMPLETED,
                    "native_continuation_driver",
                )
                return NativeContinuationOutcome(
                    status=RuntimeStatus.COMPLETED,
                    response=response,
                    verdict=verdict,
                    invocation_count=invocation_count,
                    thread_config=thread_config,
                )

            progress_digest = self._progress_digest()
            stopped_status = self.runtime_services.continuation_tracker.record(
                run_id,
                verdict,
                progress_digest,
            )
            if stopped_status is not None:
                self.runtime_services.transition_status(
                    stopped_status,
                    "native_continuation_driver",
                )
                return NativeContinuationOutcome(
                    status=stopped_status,
                    response=response,
                    verdict=verdict,
                    invocation_count=invocation_count,
                    thread_config=thread_config,
                )

            directive = ContinuationDirective.from_verdict(
                verdict,
                self.runtime_services.budget_ledger.snapshots(run_id),
                available_capabilities=tuple(
                    capability.value for capability in Capability
                ),
            )
            directive_payload = {
                "type": "continuation.directive",
                "failure_signature": verdict.failure_signature,
                "progress_digest": progress_digest,
                "directive": to_json_dict(directive),
            }
            self.runtime_services.event_ledger.append(
                NewRunEvent(
                    event_id=f"event_{uuid4().hex}",
                    run_id=run_id,
                    event_type="continuation.requested",
                    actor_id="native_continuation_driver",
                    payload=directive_payload,
                )
            )
            invocation_input = {
                "messages": [
                    {
                        "role": "user",
                        "content": canonical_json(directive_payload),
                    }
                ]
            }

    def _matching_subagent_started(
        self,
        after_sequence: int,
        action: Mapping[str, Any],
    ) -> bool:
        expected_role = str(action.get("role") or "")
        expected_goal = str(action.get("goal_id") or "")
        return any(
            event.event_type == "subagent.started"
            and str(event.payload.get("subagent_type") or "") == expected_role
            and str(event.payload.get("goal_id") or "") == expected_goal
            for event in self.runtime_services.event_ledger.list_after(
                self.runtime_services.run_id,
                after_sequence,
                limit=1000,
            )
        )

    def _wait_for_task_quiescence(self) -> None:
        deadline = time.monotonic() + self.task_quiescence_timeout
        while self.task_leases.active() and time.monotonic() < deadline:
            time.sleep(0.05)

    def _progress_digest(self) -> str:
        artifacts = [
            {
                "logical_path": artifact.logical_path.as_posix(),
                "version": artifact.version,
                "digest": artifact.digest,
            }
            for artifact in self.runtime_services.artifact_graph.list_current(
                self.runtime_services.run_id
            )
        ]
        control_plane: dict[str, list[dict[str, Any]]] = {}
        table_columns = {
            "review_rubrics": ("rubric_id", "digest"),
            "review_rounds": ("round_id", "state", "digest"),
            "review_cases": (
                "review_case_id",
                "state",
                "attempt_count",
                "digest",
            ),
            "reviewer_verdicts": ("verdict_id", "digest"),
            "review_panel_results": ("panel_id", "digest"),
            "arbitration_verdicts": ("arbitration_id", "digest"),
            "revision_tasks": ("revision_task_id", "state", "digest"),
            "final_verifications": (
                "final_verification_id",
                "package_allowed",
                "digest",
            ),
        }
        with self.runtime_services.database.connection() as connection:
            for table, columns in table_columns.items():
                rows = connection.execute(
                    f"SELECT {', '.join(columns)} FROM {table} "
                    f"WHERE run_id = ? ORDER BY {columns[0]}",
                    (self.runtime_services.run_id,),
                ).fetchall()
                control_plane[table] = [
                    {column: row[column] for column in columns} for row in rows
                ]
        payload = {"artifacts": artifacts, "control_plane": control_plane}
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def _transition_failed_if_possible(self) -> None:
        try:
            self.runtime_services.transition_status(
                RuntimeStatus.FAILED,
                "native_continuation_driver",
            )
        except Exception:
            return


def _contains_interrupt(response: Any) -> bool:
    if isinstance(response, Mapping):
        interrupts = response.get("__interrupt__")
        if interrupts:
            return True
    return bool(getattr(response, "interrupts", None))
