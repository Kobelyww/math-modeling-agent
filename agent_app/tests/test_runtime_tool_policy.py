from __future__ import annotations

from pathlib import Path

import pytest

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from agent_app.runtime.tool_policy import (
    SideEffectClass,
    ToolContract,
    ToolContractRegistry,
    ToolInvocation,
    ToolPolicy,
)


RUN_ID = "run_policy"


def _policy(
    tmp_path,
    contract: ToolContract,
    *,
    denied_tools_by_role: dict[str, frozenset[str]] | None = None,
    denied_write_scopes: tuple[str, ...] = (),
    protected_write_scopes: tuple[str, ...] = (".runtime", "evaluators"),
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    database = RuntimeDatabase(run_dir / ".runtime" / "runtime.sqlite3")
    database.initialize()
    events = EventLedger(database)
    artifacts = ArtifactGraph(database, events, run_dir)
    budgets = BudgetLedger(database)
    registry = ToolContractRegistry().register(contract)
    policy = ToolPolicy(
        registry,
        artifacts,
        budgets,
        run_dir,
        denied_tools_by_role=denied_tools_by_role,
        denied_write_scopes=denied_write_scopes,
        protected_write_scopes=protected_write_scopes,
    )
    return policy, artifacts, budgets, run_dir


def _contract(**overrides) -> ToolContract:
    values = {
        "name": "solve_subproblem",
        "allowed_roles": frozenset({"modeler"}),
        "side_effect": SideEffectClass.LOCAL_WRITE,
        "required_artifacts": (),
        "read_scopes": ("inputs", "results"),
        "write_scopes": ("results",),
        "budget_account": "trials",
        "budget_amount": 1,
        "timeout_seconds": 30,
        "interrupt_required": False,
    }
    values.update(overrides)
    return ToolContract(**values)


def _invocation(**overrides) -> ToolInvocation:
    values = {
        "run_id": RUN_ID,
        "tool_name": "solve_subproblem",
        "role": "modeler",
        "artifact_versions": {},
        "read_paths": (),
        "write_paths": ("results/solution.json",),
        "interrupt_approved": False,
    }
    values.update(overrides)
    return ToolInvocation(**values)


def test_tool_policy_rejects_role_not_allowed_by_contract(tmp_path):
    policy, _, budgets, _ = _policy(tmp_path, _contract())
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation(role="writer"))

    assert decision.allowed is False
    assert decision.code == "permission_denied"


def test_tool_policy_explicit_deny_takes_precedence_over_contract_allow(tmp_path):
    policy, _, budgets, _ = _policy(
        tmp_path,
        _contract(),
        denied_tools_by_role={"modeler": frozenset({"solve_subproblem"})},
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation())

    assert decision.allowed is False
    assert decision.code == "permission_denied"
    assert "explicitly denied" in decision.message


def test_tool_policy_reports_missing_required_artifact_and_version(tmp_path):
    policy, _, budgets, _ = _policy(
        tmp_path,
        _contract(required_artifacts=("inputs/problem.json",)),
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation())

    assert decision.code == "precondition_missing"
    assert decision.missing_conditions == ("artifact:inputs/problem.json",)


def test_tool_policy_rejects_stale_or_mismatched_artifact_version(tmp_path):
    policy, artifacts, budgets, run_dir = _policy(
        tmp_path,
        _contract(required_artifacts=("inputs/problem.json",)),
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")
    path = run_dir / "inputs" / "problem.json"
    path.parent.mkdir()
    path.write_text('{"question": 1}', encoding="utf-8")
    current = artifacts.register_file(
        RUN_ID,
        Path("inputs/problem.json"),
        "problem",
        "event_ingest",
    )

    decision = policy.evaluate(
        _invocation(artifact_versions={"inputs/problem.json": current.version + 1})
    )

    assert decision.code == "version_conflict"
    assert decision.missing_conditions == ("version:inputs/problem.json",)


def test_tool_policy_reports_exhausted_budget_without_reserving_it(tmp_path):
    policy, _, budgets, _ = _policy(tmp_path, _contract(budget_amount=2))
    budgets.configure(RUN_ID, "trials", 1, "trial")

    decision = policy.evaluate(_invocation())

    assert decision.allowed is False
    assert decision.code == "budget_exhausted"
    assert budgets.snapshot(RUN_ID, "trials").reserved == 0


@pytest.mark.parametrize(
    "write_path,denied_scopes",
    [
        (".runtime/runtime.sqlite3", ()),
        ("results/private.txt", ("results/private.txt",)),
        ("../outside.txt", ()),
    ],
)
def test_tool_policy_rejects_protected_denied_or_escaping_writes(
    tmp_path,
    write_path,
    denied_scopes,
):
    policy, _, budgets, _ = _policy(
        tmp_path,
        _contract(write_scopes=("results", ".runtime")),
        denied_write_scopes=denied_scopes,
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation(write_paths=(write_path,)))

    assert decision.allowed is False
    assert decision.code == "permission_denied"


def test_tool_policy_requires_interrupt_approval(tmp_path):
    policy, _, budgets, _ = _policy(
        tmp_path,
        _contract(interrupt_required=True),
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation())

    assert decision.allowed is False
    assert decision.code == "interrupt_required"
    assert decision.interrupt_required is True


def test_tool_policy_read_only_contract_cannot_write_even_if_scope_is_misconfigured(tmp_path):
    policy, _, budgets, _ = _policy(
        tmp_path,
        _contract(
            side_effect=SideEffectClass.READ_ONLY,
            write_scopes=("results",),
        ),
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")

    decision = policy.evaluate(_invocation())

    assert decision.code == "permission_denied"
    assert "read-only" in decision.message


def test_tool_policy_allows_valid_invocation_without_selecting_another_tool(tmp_path):
    policy, artifacts, budgets, run_dir = _policy(
        tmp_path,
        _contract(required_artifacts=("inputs/problem.json",)),
    )
    budgets.configure(RUN_ID, "trials", 2, "trial")
    path = run_dir / "inputs" / "problem.json"
    path.parent.mkdir()
    path.write_text('{"question": 1}', encoding="utf-8")
    current = artifacts.register_file(
        RUN_ID,
        Path("inputs/problem.json"),
        "problem",
        "event_ingest",
    )

    decision = policy.evaluate(
        _invocation(artifact_versions={"inputs/problem.json": current.version})
    )

    assert decision.allowed is True
    assert decision.code == "allowed"
    assert decision.missing_conditions == ()
    assert not hasattr(decision, "next_tool")


def test_tool_contract_registry_is_immutable_and_rejects_duplicates():
    empty = ToolContractRegistry()
    registered = empty.register(_contract())

    assert empty.get("solve_subproblem") is None
    assert registered.get("solve_subproblem").name == "solve_subproblem"
    with pytest.raises(ValueError, match="duplicate"):
        registered.register(_contract())


def test_tool_contract_rejects_noninteger_budget_amount():
    with pytest.raises(ValueError, match="nonnegative integer"):
        _contract(budget_amount=1.5)
