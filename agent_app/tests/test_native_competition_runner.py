from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from agent_app.config import Settings, load_settings
from agent_app.deepagent.native_completion import NativeContinuationOutcome
from agent_app.deepagent.runner import CompetitionPaperRunner
from agent_app.domain.models import RunSpec, RunStatus
from agent_app.runtime import RuntimeStatus


def _settings(*, native: bool = False) -> Settings:
    return Settings(
        api_key="deepseek-test-key",
        api_base="https://deepseek.example.test/v1",
        model="deepseek-v4-pro",
        temperature=0.2,
        deepagent_native_runtime=native,
    )


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on"])
def test_native_runtime_flag_strictly_parses_true_values(tmp_path, monkeypatch, value):
    monkeypatch.delenv("DEEPAGENT_NATIVE_RUNTIME", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    env = tmp_path / ".env"
    env.write_text(f"DEEPAGENT_NATIVE_RUNTIME={value}\n", encoding="utf-8")

    assert load_settings(env).deepagent_native_runtime is True


@pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", "off"])
def test_native_runtime_flag_strictly_parses_false_values(tmp_path, monkeypatch, value):
    monkeypatch.delenv("DEEPAGENT_NATIVE_RUNTIME", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    env = tmp_path / ".env"
    env.write_text(f"DEEPAGENT_NATIVE_RUNTIME={value}\n", encoding="utf-8")

    assert load_settings(env).deepagent_native_runtime is False


def test_native_runtime_flag_defaults_false(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPAGENT_NATIVE_RUNTIME", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    env = tmp_path / ".env"
    env.write_text("DEEPSEEK_MODEL=deepseek-v4-pro\n", encoding="utf-8")

    assert load_settings(env).deepagent_native_runtime is False


@pytest.mark.parametrize("value", ["", "enabled", "2", "truthy"])
def test_invalid_native_runtime_flag_fails_at_startup(tmp_path, monkeypatch, value):
    monkeypatch.delenv("DEEPAGENT_NATIVE_RUNTIME", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    env = tmp_path / ".env"
    env.write_text(f"DEEPAGENT_NATIVE_RUNTIME={value}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="DEEPAGENT_NATIVE_RUNTIME"):
        load_settings(env)


class LegacyCoordinator:
    def __init__(self) -> None:
        self.payload = None

    def invoke(self, payload):
        self.payload = payload
        run_dir = Path(payload["run_dir"])
        (run_dir / "modeling_report.md").write_text("# Model\n", encoding="utf-8")
        (run_dir / "solve.py").write_text("print('ok')\n", encoding="utf-8")
        (run_dir / "paper.tex").write_text("paper\n", encoding="utf-8")
        return {"messages": [{"content": "legacy complete"}]}


def test_legacy_mode_remains_default_and_does_not_create_runtime(tmp_path):
    coordinator = LegacyCoordinator()
    runner = CompetitionPaperRunner(
        output_root=tmp_path,
        settings=_settings(),
        coordinator_factory=lambda **kwargs: coordinator,
    )

    result = runner.run(RunSpec(question="solve this problem"))
    run_dir = runner.run_store.run_dir(result.run_id)

    assert result.status == RunStatus.COMPLETED
    assert "必须按顺序调用的工具" in coordinator.payload["question"]
    assert "1. ingest_inputs" in coordinator.payload["question"]
    assert not (run_dir / ".runtime").exists()


def test_native_mode_uses_full_persistence_lifetime_and_sequence_free_input(tmp_path):
    captured = {}

    def native_agent_factory(**kwargs):
        captured["agent_kwargs"] = kwargs
        return object()

    class FakeDriver:
        def __init__(self, **kwargs):
            captured["driver_kwargs"] = kwargs

        def run(self, agent, initial_input):
            captured["agent"] = agent
            captured["initial_input"] = initial_input
            persistence = captured["driver_kwargs"]["persistence"]
            persistence.checkpointer.conn.execute("SELECT 1").fetchone()
            persistence.store.conn.execute("SELECT 1").fetchone()
            run_dir = captured["driver_kwargs"]["runtime_services"].run_dir
            (run_dir / "modeling_report.md").write_text("# Model\n", encoding="utf-8")
            (run_dir / "solve.py").write_text("print('ok')\n", encoding="utf-8")
            (run_dir / "paper.tex").write_text("paper\n", encoding="utf-8")
            (run_dir / ".runtime" / "private.log").write_text(
                "private\n",
                encoding="utf-8",
            )
            return NativeContinuationOutcome(
                status=RuntimeStatus.COMPLETED,
                response={"messages": [{"content": "native complete"}]},
                verdict=None,
                invocation_count=1,
                thread_config=persistence.thread_config(
                    captured["driver_kwargs"]["runtime_services"].run_id
                ),
            )

    runner = CompetitionPaperRunner(
        output_root=tmp_path / "runs",
        settings=_settings(native=True),
        native_agent_factory=native_agent_factory,
        native_driver_factory=FakeDriver,
    )

    result = runner.run(RunSpec(question="derive and solve all subproblems"))
    run_dir = runner.run_store.run_dir(result.run_id)

    assert result.status == RunStatus.COMPLETED
    assert result.summary == "native complete"
    assert captured["agent_kwargs"]["runtime_services"] is (
        captured["driver_kwargs"]["runtime_services"]
    )
    assert captured["agent_kwargs"]["persistence"] is (
        captured["driver_kwargs"]["persistence"]
    )
    instruction = captured["initial_input"]["messages"][0]["content"]
    assert "derive and solve all subproblems" in instruction
    assert "acceptance criteria" in instruction.lower()
    assert "必须按顺序" not in instruction
    assert "1. ingest_inputs" not in instruction
    assert "run_experiment" not in instruction
    assert (run_dir / ".runtime" / "checkpoints.sqlite3").is_file()
    assert (run_dir / ".runtime" / "store.sqlite3").is_file()
    assert all(".runtime" not in artifact.path.parts for artifact in result.artifacts)
    assert (run_dir / "run.json").is_file()
    assert runner.run_store.load_state(result.run_id).status == RunStatus.COMPLETED

    with pytest.raises(sqlite3.ProgrammingError):
        captured["driver_kwargs"]["persistence"].checkpointer.conn.execute("SELECT 1")


def test_resume_reuses_existing_native_run_and_sends_continuation_only_input(tmp_path):
    invocations = []

    class FakeDriver:
        def __init__(self, **kwargs):
            self.persistence = kwargs["persistence"]
            self.runtime_services = kwargs["runtime_services"]
            self.thread_config = kwargs.get("thread_config")

        def run(self, agent, initial_input):
            invocations.append(
                {
                    "run_id": self.runtime_services.run_id,
                    "input": initial_input,
                    "thread_config": self.thread_config
                    or self.persistence.thread_config(self.runtime_services.run_id),
                }
            )
            return NativeContinuationOutcome(
                status=RuntimeStatus.PARTIAL,
                response={"messages": [{"content": "waiting for remaining review"}]},
                verdict=None,
                invocation_count=1,
                thread_config=self.thread_config
                or self.persistence.thread_config(self.runtime_services.run_id),
            )

    runner = CompetitionPaperRunner(
        output_root=tmp_path / "runs",
        settings=_settings(native=True),
        native_agent_factory=lambda **kwargs: object(),
        native_driver_factory=FakeDriver,
    )
    first = runner.run(RunSpec(question="solve every inferred subproblem"))
    run_dir = runner.run_store.run_dir(first.run_id)
    state_before = runner.run_store.load_state(first.run_id)
    runner.settings = replace(runner.settings, deepagent_native_runtime=False)

    resumed = runner.resume(first.run_id)

    assert resumed.run_id == first.run_id
    assert resumed.status is RunStatus.PARTIAL
    assert runner.run_store.load_state(first.run_id).spec == state_before.spec
    assert len(invocations) == 2
    assert invocations[0]["run_id"] == invocations[1]["run_id"] == first.run_id
    assert invocations[1]["thread_config"]["configurable"]["thread_id"] == first.run_id
    assert invocations[1]["thread_config"]["configurable"][
        "checkpoint_ns"
    ].startswith("resume_")
    instruction = invocations[1]["input"]["messages"][0]["content"]
    assert "resume_existing_run" in instruction
    resume_instruction = json.loads(instruction)
    assert resume_instruction["durable_state"]["next_action"] == {
        "role": "data_auditor",
        "goal_id": "",
    }
    assert resume_instruction["prepare_task_envelope_args"] == {
        "run_id": first.run_id,
        "subagent_type": "data_auditor",
        "objective": "Execute the exact durably bound resume action.",
        "input_paths": [],
        "acceptance_checks": [],
        "goal_id": "",
    }
    assert "durable_state" in resume_instruction["directive"]
    assert "ingest_inputs" in resume_instruction["directive"]
    assert "resets the bounded automatic timeout window" in resume_instruction["directive"]
    assert "must not be reported as a permanent deadlock" in resume_instruction["directive"]
    assert "prepare_task_envelope" in instruction
    assert invocations[1]["input"]["question"] == (
        "Resume only the durable next action."
    )
    assert invocations[1]["input"]["data_files"] == []
    assert invocations[1]["input"]["reference_files"] == []
    assert state_before.spec.question not in instruction
    assert str(run_dir) in invocations[1]["input"]["run_dir"]


def test_resume_experiment_objective_is_grounded_in_current_contract(tmp_path):
    run_dir = tmp_path / "run_q2"
    contract_dir = run_dir / "contracts" / "experiments"
    contract_dir.mkdir(parents=True)
    (contract_dir / "q2.json").write_text(
        json.dumps(
            {
                "experiment_goal": "enumerate all feasible inspection policies",
                "entrypoint": "subproblems/q2/solver.py",
                "expected_outputs": ["results/q2_result.csv"],
                "validation_checks": ["cover every scenario"],
            }
        ),
        encoding="utf-8",
    )

    objective = CompetitionPaperRunner._resume_action_objective(
        run_dir,
        {"role": "experiment_runner", "goal_id": "q2"},
    )

    assert "enumerate all feasible inspection policies" in objective
    assert "results/q2_result.csv" in objective
    assert "subproblems/q2/solver.py" in objective
    assert "cover every scenario" in objective
    assert "obey its expected_output_type exactly" in objective
    assert "create only the named submission target" in objective
    assert "in GoalSolutionExecution, call execute_goal_solver" in objective


def test_resume_payload_delegates_prepared_model_goal_envelope_directly(tmp_path):
    runner = CompetitionPaperRunner(output_root=tmp_path)
    prepared = {
        "ok": True,
        "canonical_description": '{"task_id":"task_q3"}',
        "task_envelope": {"task_id": "task_q3"},
    }

    payload = runner._build_native_resume_payload(
        "run_q3",
        tmp_path / "run_q3",
        RunSpec(question="solve q3"),
        snapshot={
            "next_action": {
                "role": "model_goal_strategist",
                "goal_id": "q3",
            },
            "prepared_task_envelope": prepared,
        },
    )

    instruction = json.loads(payload["messages"][0]["content"])
    assert instruction["prepared_task_envelope"] == prepared
    assert "call task directly" in instruction["directive"]


def test_resume_rejects_run_without_existing_native_persistence(tmp_path):
    runner = CompetitionPaperRunner(
        output_root=tmp_path / "runs",
        settings=_settings(native=True),
        native_agent_factory=lambda **kwargs: object(),
    )
    state = runner.run_store.create_run(RunSpec(question="legacy snapshot"))

    with pytest.raises(RuntimeError, match="native persistence"):
        runner.resume(state.run_id)


@pytest.mark.parametrize(
    "runtime_status,run_status",
    [
        (RuntimeStatus.COMPLETED, RunStatus.COMPLETED),
        (RuntimeStatus.FAILED, RunStatus.FAILED),
        (RuntimeStatus.CANCELLED, RunStatus.PARTIAL),
        (RuntimeStatus.WAITING_USER, RunStatus.PARTIAL),
        (RuntimeStatus.WAITING_EXTERNAL, RunStatus.PARTIAL),
        (RuntimeStatus.REVISION_REQUIRED, RunStatus.PARTIAL),
        (RuntimeStatus.PARTIAL, RunStatus.PARTIAL),
        (RuntimeStatus.PENDING, RunStatus.PARTIAL),
        (RuntimeStatus.RUNNING, RunStatus.PARTIAL),
    ],
)
def test_native_runtime_status_maps_to_legacy_projection(runtime_status, run_status):
    assert CompetitionPaperRunner._legacy_status_from_runtime(runtime_status) == run_status


def test_artifact_collection_hides_only_private_runtime_files(tmp_path):
    runner = CompetitionPaperRunner(
        output_root=tmp_path / "runs",
        coordinator_factory=lambda **kwargs: LegacyCoordinator(),
    )
    run_dir = tmp_path / "manual-run"
    (run_dir / ".runtime").mkdir(parents=True)
    (run_dir / "trace").mkdir()
    (run_dir / "results").mkdir()
    (run_dir / ".runtime" / "runtime.sqlite3").write_text("private", encoding="utf-8")
    (run_dir / "trace" / "events.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "results" / "q1.csv").write_text("x\n1\n", encoding="utf-8")
    (run_dir / "paper.md").write_text("# Paper\n", encoding="utf-8")

    paths = {artifact.path for artifact in runner._collect_artifacts(run_dir)}

    assert paths == {
        Path("paper.md"),
        Path("results/q1.csv"),
        Path("trace/events.jsonl"),
    }
