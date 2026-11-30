from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.budget import BudgetLedger, BudgetNotConfigured
from agent_app.runtime.contracts import ArtifactState


class SideEffectClass(str, Enum):
    READ_ONLY = "read_only"
    LOCAL_WRITE = "local_write"
    SANDBOX_EXECUTION = "sandbox_execution"
    EXTERNAL = "external"


@dataclass(frozen=True)
class ToolContract:
    name: str
    allowed_roles: frozenset[str]
    side_effect: SideEffectClass
    required_artifacts: tuple[str, ...] = ()
    read_scopes: tuple[str, ...] = ()
    write_scopes: tuple[str, ...] = ()
    budget_account: str = ""
    budget_amount: int = 0
    timeout_seconds: int = 30
    interrupt_required: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("tool name must be nonblank")
        roles = frozenset(self.allowed_roles)
        if not roles or any(not role.strip() for role in roles):
            raise ValueError("allowed_roles must contain nonblank roles")
        object.__setattr__(self, "allowed_roles", roles)
        for field_name in ("required_artifacts", "read_scopes", "write_scopes"):
            values = tuple(getattr(self, field_name))
            if any(not value.strip() for value in values):
                raise ValueError(f"{field_name} must contain nonblank paths")
            object.__setattr__(self, field_name, values)
        if (
            isinstance(self.budget_amount, bool)
            or not isinstance(self.budget_amount, int)
            or self.budget_amount < 0
        ):
            raise ValueError("budget_amount must be a nonnegative integer")
        if self.budget_amount and not self.budget_account.strip():
            raise ValueError("budget_account is required when budget_amount is nonzero")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, int)
            or self.timeout_seconds < 1
        ):
            raise ValueError("timeout_seconds must be positive")


@dataclass(frozen=True)
class ToolPolicyDecision:
    allowed: bool
    code: str
    message: str
    missing_conditions: tuple[str, ...] = ()
    interrupt_required: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "missing_conditions", tuple(self.missing_conditions))


@dataclass(frozen=True)
class ToolInvocation:
    run_id: str
    tool_name: str
    role: str
    artifact_versions: Mapping[str, int] = field(default_factory=dict)
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    interrupt_approved: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("tool_name", self.tool_name),
            ("role", self.role),
        ):
            if not value.strip():
                raise ValueError(f"{name} must be nonblank")
        versions = dict(self.artifact_versions)
        if any(
            not path.strip()
            or isinstance(version, bool)
            or not isinstance(version, int)
            or version < 1
            for path, version in versions.items()
        ):
            raise ValueError("artifact_versions must contain positive integer versions")
        object.__setattr__(self, "artifact_versions", MappingProxyType(versions))
        object.__setattr__(self, "read_paths", tuple(self.read_paths))
        object.__setattr__(self, "write_paths", tuple(self.write_paths))


class ToolContractRegistry:
    def __init__(self, contracts: Mapping[str, ToolContract] | None = None) -> None:
        self._contracts = MappingProxyType(dict(contracts or {}))

    def register(self, contract: ToolContract) -> ToolContractRegistry:
        if contract.name in self._contracts:
            raise ValueError(f"duplicate tool contract: {contract.name}")
        contracts = dict(self._contracts)
        contracts[contract.name] = contract
        return ToolContractRegistry(contracts)

    def get(self, name: str) -> ToolContract | None:
        return self._contracts.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._contracts))


class ToolPolicy:
    def __init__(
        self,
        registry: ToolContractRegistry,
        artifact_graph: ArtifactGraph,
        budget_ledger: BudgetLedger,
        run_dir: Path | str,
        *,
        denied_tools_by_role: Mapping[str, frozenset[str]] | None = None,
        denied_write_scopes: tuple[str, ...] = (),
        protected_write_scopes: tuple[str, ...] = (".runtime",),
    ) -> None:
        self.registry = registry
        self.artifact_graph = artifact_graph
        self.budget_ledger = budget_ledger
        self.run_dir = Path(run_dir).resolve()
        self.denied_tools_by_role = {
            role: frozenset(tools)
            for role, tools in (denied_tools_by_role or {}).items()
        }
        self.denied_write_scopes = tuple(denied_write_scopes)
        self.protected_write_scopes = tuple(protected_write_scopes)

    def evaluate(self, invocation: ToolInvocation) -> ToolPolicyDecision:
        contract = self.registry.get(invocation.tool_name)
        if contract is None:
            return self._deny("unknown tool contract")
        if invocation.tool_name in self.denied_tools_by_role.get(
            invocation.role,
            frozenset(),
        ):
            return self._deny("tool is explicitly denied for this role")
        if invocation.role not in contract.allowed_roles:
            return self._deny("role is not allowed to invoke this tool")

        path_decision = self._evaluate_paths(invocation, contract)
        if path_decision is not None:
            return path_decision

        missing_artifacts: list[str] = []
        missing_versions: list[str] = []
        version_conflicts: list[str] = []
        for required_path in contract.required_artifacts:
            try:
                artifact = self.artifact_graph.current(
                    invocation.run_id,
                    Path(required_path),
                )
            except ValueError:
                missing_artifacts.append(f"artifact:{required_path}")
                continue
            if artifact is None or artifact.state == ArtifactState.STALE:
                missing_artifacts.append(f"artifact:{required_path}")
                continue
            expected_version = invocation.artifact_versions.get(required_path)
            if expected_version is None:
                missing_versions.append(f"artifact_version:{required_path}")
            elif expected_version != artifact.version:
                version_conflicts.append(f"version:{required_path}")
        if version_conflicts:
            return ToolPolicyDecision(
                allowed=False,
                code="version_conflict",
                message="required artifact version is no longer current",
                missing_conditions=tuple(version_conflicts),
            )
        if missing_artifacts or missing_versions:
            return ToolPolicyDecision(
                allowed=False,
                code="precondition_missing",
                message="required artifacts or version pins are missing",
                missing_conditions=tuple(missing_artifacts + missing_versions),
            )

        if contract.budget_account:
            try:
                snapshot = self.budget_ledger.snapshot(
                    invocation.run_id,
                    contract.budget_account,
                )
            except BudgetNotConfigured:
                return ToolPolicyDecision(
                    allowed=False,
                    code="budget_exhausted",
                    message=f"budget {contract.budget_account} is not configured",
                    missing_conditions=(f"budget:{contract.budget_account}",),
                )
            available = snapshot.limit - snapshot.reserved - snapshot.consumed
            if available < contract.budget_amount:
                return ToolPolicyDecision(
                    allowed=False,
                    code="budget_exhausted",
                    message=f"budget {contract.budget_account} is exhausted",
                    missing_conditions=(f"budget:{contract.budget_account}",),
                )

        if contract.interrupt_required and not invocation.interrupt_approved:
            return ToolPolicyDecision(
                allowed=False,
                code="interrupt_required",
                message="this tool requires explicit interrupt approval",
                interrupt_required=True,
            )
        return ToolPolicyDecision(
            allowed=True,
            code="allowed",
            message="tool invocation satisfies policy",
        )

    def _evaluate_paths(
        self,
        invocation: ToolInvocation,
        contract: ToolContract,
    ) -> ToolPolicyDecision | None:
        if contract.side_effect == SideEffectClass.READ_ONLY and invocation.write_paths:
            return self._deny("read-only tools cannot declare write paths")
        try:
            read_paths = tuple(self._normalize_path(path) for path in invocation.read_paths)
            write_paths = tuple(self._normalize_path(path) for path in invocation.write_paths)
        except ValueError as exc:
            return self._deny(str(exc))

        for path in write_paths:
            if self._matches_any(path, self.protected_write_scopes):
                return self._deny(f"write path {path} is protected")
            if self._matches_any(path, self.denied_write_scopes):
                return self._deny(f"write path {path} is explicitly denied")
        for path in read_paths:
            if not self._matches_any(path, contract.read_scopes):
                return self._deny(f"read path {path} is outside the tool scope")
        for path in write_paths:
            if not self._matches_any(path, contract.write_scopes):
                return self._deny(f"write path {path} is outside the tool scope")
        return None

    @staticmethod
    def _normalize_path(raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute() or not path.parts or path == Path(".") or ".." in path.parts:
            raise ValueError(f"path {raw_path} must stay beneath the run root")
        return Path(*path.parts)

    @classmethod
    def _matches_any(cls, path: Path, scopes: tuple[str, ...]) -> bool:
        return any(cls._within_scope(path, scope) for scope in scopes)

    @staticmethod
    def _within_scope(path: Path, raw_scope: str) -> bool:
        scope = Path(raw_scope)
        if scope.is_absolute() or ".." in scope.parts or scope == Path("."):
            return False
        return path.parts[: len(scope.parts)] == scope.parts

    @staticmethod
    def _deny(message: str) -> ToolPolicyDecision:
        return ToolPolicyDecision(
            allowed=False,
            code="permission_denied",
            message=message,
        )
