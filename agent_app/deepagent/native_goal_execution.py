from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

from agent_app.deepagent.native_contracts import TaskArtifactRef
from agent_app.deepagent.native_task_leases import (
    TaskLeaseRevokedError,
    TaskLeaseService,
)
from agent_app.domain.contracts import SubproblemSolutionContract
from agent_app.domain.serialization import to_json_dict
from agent_app.evaluators.staged_quality import evaluate_staged_solution_package
from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.sandbox.docker_sandbox import DockerSandbox, SandboxConfig


_SUBMISSION_FILES = (
    "analysis.md",
    "model_derivation.md",
    "algorithm.md",
    "solver.py",
    "result_interpretation.md",
    "symbol_delta.json",
    "claim_delta.json",
)
_PROMOTED_FILES = (*_SUBMISSION_FILES, "result.csv", "solution_contract.json")
_EXECUTION_TIMEOUT_SECONDS = 120


class NativeGoalExecutionService:
    def __init__(
        self,
        services: RuntimeServices,
        *,
        sandbox: DockerSandbox | Any | None = None,
    ) -> None:
        self.services = services
        self.task_leases = TaskLeaseService(services)
        self.sandbox = sandbox or DockerSandbox(SandboxConfig(network="none"))
        if self.sandbox.config.network != "none":
            raise ValueError("goal execution requires Docker network=none")

    def execute(
        self,
        *,
        task_id: str,
        goal_id: str,
        input_artifacts: Sequence[TaskArtifactRef],
    ) -> dict[str, Any]:
        node = self._goal_node(goal_id)
        refs = self._validate_inputs(input_artifacts)
        stage = self.services.run_dir / "experiments" / goal_id / "submission"
        missing = self._missing_submission_files(stage)
        if missing:
            return self._failure(
                f"goal submission is missing files: {', '.join(missing)}",
                required_fixes=[f"write experiments/{goal_id}/submission/{name}" for name in missing],
            )
        nested_solver = f"subproblems/{goal_id}/solver.py"
        solver_source = (stage / "solver.py").read_text(
            encoding="utf-8",
            errors="replace",
        )
        if nested_solver in solver_source:
            return self._failure(
                "solver.py must contain the executable implementation and must not "
                "delegate to a nested solver copy",
                required_fixes=[
                    (
                        "use edit_file to replace "
                        f"experiments/{goal_id}/submission/solver.py with the "
                        "executable implementation"
                    ),
                    (
                        f"remove experiments/{goal_id}/submission/{nested_solver} "
                        "if it exists"
                    ),
                ],
            )
        if not self.sandbox.available:
            return self._failure(
                "Docker sandbox unavailable; host fallback is disabled",
                execution_status="infrastructure_unavailable",
                code="docker_sandbox_unavailable",
                repairable=False,
                rejection_class="infrastructure",
            )

        workspace = self._prepare_workspace(task_id, goal_id, stage, refs)
        relative_root = Path("subproblems") / goal_id
        solver_path = relative_root / "solver.py"
        runner_code = (
            "import runpy\n"
            f"runpy.run_path({solver_path.as_posix()!r}, run_name='__main__')\n"
        )
        sandbox_result = self.sandbox.run(
            runner_code,
            timeout=_EXECUTION_TIMEOUT_SECONDS,
            cwd=workspace,
        )
        if not sandbox_result.success or sandbox_result.timed_out:
            message = (
                sandbox_result.error
                or sandbox_result.stderr
                or "goal solver execution failed"
            )
            return self._failure(
                message,
                stdout=sandbox_result.stdout,
                stderr=sandbox_result.stderr or sandbox_result.error,
            )

        contract = SubproblemSolutionContract(
            subproblem_id=goal_id,
            question_text=node.objective,
            problem_type=self._problem_type(goal_id),
            dependencies=list(node.dependencies),
            input_artifacts=[item.logical_path for item in refs],
            model_derivation_path=relative_root / "model_derivation.md",
            algorithm_path=relative_root / "algorithm.md",
            solver_path=solver_path,
            result_path=relative_root / "result.csv",
            result_interpretation_path=relative_root / "result_interpretation.md",
            symbol_delta_path=relative_root / "symbol_delta.json",
            claim_delta_path=relative_root / "claim_delta.json",
            status="complete",
        )
        contract_path = workspace / relative_root / "solution_contract.json"
        contract_path.write_text(
            json.dumps(
                to_json_dict(contract),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        quality = evaluate_staged_solution_package(contract, workspace)
        if not quality.passed:
            return self._failure(
                "goal solution package failed deterministic quality validation",
                stdout=sandbox_result.stdout,
                stderr=sandbox_result.stderr,
                quality_report=to_json_dict(quality),
                required_fixes=list(quality.required_fixes),
            )

        try:
            self.task_leases.require_active(task_id, "experiment_runner")
        except TaskLeaseRevokedError:
            return self._failure(
                "goal execution completed after its task lease was revoked",
                execution_status="discarded",
                code="task_lease_revoked",
                repairable=False,
                rejection_class="infrastructure",
            )

        promoted = self._promote(workspace, goal_id)
        return {
            "success": True,
            "execution_status": "completed",
            "goal_id": goal_id,
            "solution_contract_path": str(
                self.services.run_dir / relative_root / "solution_contract.json"
            ),
            "result_path": str(self.services.run_dir / relative_root / "result.csv"),
            "result_paths": [
                str(self.services.run_dir / relative_root / "result.csv"),
                str(self.services.run_dir / "results" / f"{goal_id}_result.csv"),
            ],
            "artifact_paths": [str(path) for path in promoted],
            "quality_report": to_json_dict(quality),
            "stdout": sandbox_result.stdout,
            "stderr": sandbox_result.stderr,
        }

    def _goal_node(self, goal_id: str):
        graph = self.services.goal_graph_store.current(self.services.run_id)
        if graph is None:
            raise ValueError("active run has no current GoalGraph")
        node = next((item for item in graph.nodes if item.goal_id == goal_id), None)
        if node is None:
            raise ValueError(f"goal_id is not present in the current GoalGraph: {goal_id}")
        return node

    def _validate_inputs(
        self,
        input_artifacts: Sequence[TaskArtifactRef],
    ) -> list[TaskArtifactRef]:
        current = {
            item.artifact_id: item
            for item in self.services.artifact_graph.list_current(self.services.run_id)
        }
        refs: list[TaskArtifactRef] = []
        seen: set[str] = set()
        for raw in input_artifacts:
            ref = raw if isinstance(raw, TaskArtifactRef) else TaskArtifactRef(**raw)
            if ref.artifact_id in seen:
                raise ValueError("goal execution inputs must contain unique artifact IDs")
            seen.add(ref.artifact_id)
            artifact = current.get(ref.artifact_id)
            if artifact is None:
                raise ValueError(f"goal execution input is not current: {ref.artifact_id}")
            if (
                artifact.logical_path != ref.logical_path
                or artifact.version != ref.version
                or artifact.digest != ref.digest
            ):
                raise ValueError(f"goal execution input version is stale: {ref.artifact_id}")
            source = self.services.run_dir / ref.logical_path
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"goal execution input is not a regular file: {ref.logical_path}")
            if hashlib.sha256(source.read_bytes()).hexdigest() != ref.digest:
                raise ValueError(f"goal execution input bytes changed: {ref.artifact_id}")
            refs.append(ref)
        return refs

    @staticmethod
    def _missing_submission_files(stage: Path) -> list[str]:
        if not stage.is_dir() or stage.is_symlink():
            return list(_SUBMISSION_FILES)
        return [
            name
            for name in _SUBMISSION_FILES
            if not (stage / name).is_file() or (stage / name).is_symlink()
        ]

    def _prepare_workspace(
        self,
        task_id: str,
        goal_id: str,
        stage: Path,
        refs: Sequence[TaskArtifactRef],
    ) -> Path:
        token = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:20]
        workspace = (
            self.services.runtime_dir / "goal-executions" / goal_id / token
        )
        if workspace.exists():
            shutil.rmtree(workspace)
        canonical = workspace / "subproblems" / goal_id
        canonical.mkdir(parents=True)
        for name in _SUBMISSION_FILES:
            shutil.copyfile(stage / name, canonical / name)
        for ref in refs:
            destination = workspace / ref.logical_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.services.run_dir / ref.logical_path, destination)
        return workspace

    def _problem_type(self, goal_id: str) -> str:
        path = self.services.run_dir / "contracts" / "problem_contract.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return "analysis"
        values = payload.get("subproblems") if isinstance(payload, dict) else None
        if not isinstance(values, list):
            return "analysis"
        for item in values:
            if not isinstance(item, dict):
                continue
            candidate_id = item.get("subproblem_id") or item.get("id")
            if candidate_id != goal_id:
                continue
            value = item.get("primary_type") or item.get("problem_type")
            if isinstance(value, str) and value.strip():
                return value.strip()
        return "analysis"

    def _promote(self, workspace: Path, goal_id: str) -> list[Path]:
        source_root = workspace / "subproblems" / goal_id
        target_root = self.services.run_dir / "subproblems" / goal_id
        target_root.mkdir(parents=True, exist_ok=True)
        promoted: list[Path] = []
        for name in _PROMOTED_FILES:
            source = source_root / name
            target = target_root / name
            self._atomic_copy(source, target)
            promoted.append(target)
        public_result = self.services.run_dir / "results" / f"{goal_id}_result.csv"
        public_result.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_copy(source_root / "result.csv", public_result)
        promoted.append(public_result)
        return promoted

    @staticmethod
    def _atomic_copy(source: Path, target: Path) -> None:
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)

    @staticmethod
    def _failure(
        message: str,
        *,
        stdout: str = "",
        stderr: str = "",
        quality_report: dict[str, Any] | None = None,
        required_fixes: Sequence[str] = (),
        execution_status: str = "failed",
        code: str = "goal_execution_failed",
        repairable: bool = True,
        rejection_class: str = "artifact_repair",
    ) -> dict[str, Any]:
        return {
            "success": False,
            "execution_status": execution_status,
            "code": code,
            "message": message,
            "repairable": repairable,
            "rejection_class": rejection_class,
            "stdout": stdout,
            "stderr": stderr,
            "quality_report": quality_report or {"passed": False},
            "required_fixes": list(required_fixes),
            "artifact_paths": [],
        }
