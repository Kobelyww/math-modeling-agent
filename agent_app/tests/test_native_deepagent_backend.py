from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from deepagents.middleware.filesystem import _check_fs_permission

from agent_app.deepagent.native_backend import (
    NativeBackendBundle,
    NativePermissionProfile,
)
from agent_app.deepagent.native_persistence import NativePersistence


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _read_text(bundle: NativeBackendBundle, path: str) -> str:
    result = bundle.backend.read(path)
    assert result.error is None
    assert result.file_data is not None
    return result.file_data["content"]


def _decision(
    profile: NativePermissionProfile,
    operation: str,
    path: str,
) -> str:
    return _check_fs_permission(
        profile.deepagent_permissions(),
        operation,
        path,
    )


@pytest.fixture
def native_backend(tmp_path):
    run_dir = tmp_path / "runs" / "run_native"
    knowledge_dir = tmp_path / "knowledge"
    base_skills_dir = tmp_path / "skills" / "base"
    project_skills_dir = tmp_path / "skills" / "project"
    memory_seed = tmp_path / "trusted" / "AGENTS.md"

    _write(run_dir / "problem.md", "current problem")
    _write(knowledge_dir / "method-card.md", "approved method")
    _write(
        base_skills_dir / "research-plan" / "SKILL.md",
        "---\nname: research-plan\ndescription: plan research\n---\n",
    )
    _write(
        project_skills_dir / "competition-paper" / "SKILL.md",
        "---\nname: competition-paper\ndescription: write paper\n---\n",
    )
    _write(memory_seed, "# Stable memory\n")

    with NativePersistence.open(run_dir / ".runtime") as persistence:
        yield NativeBackendBundle.build(
            run_dir=run_dir,
            knowledge_dir=knowledge_dir,
            base_skills_dir=base_skills_dir,
            project_skills_dir=project_skills_dir,
            memory_seed_path=memory_seed,
            store=persistence.store,
        )


def test_native_backend_routes_filesystems_store_and_ephemeral_state(native_backend):
    backend = native_backend.backend

    assert isinstance(backend, CompositeBackend)
    assert isinstance(backend.default, StateBackend)
    assert backend.artifacts_root == "/scratch/"
    assert isinstance(backend.routes["/workspace/"], FilesystemBackend)
    assert isinstance(backend.routes["/knowledge/"], FilesystemBackend)
    assert isinstance(backend.routes["/skills/base/"], FilesystemBackend)
    assert isinstance(backend.routes["/skills/project/"], FilesystemBackend)
    assert isinstance(backend.routes["/memory/"], StoreBackend)
    assert isinstance(backend.routes["/audit/"], StateBackend)
    assert isinstance(backend.routes["/sandbox/"], StateBackend)
    assert isinstance(backend.routes["/scratch/"], StateBackend)

    assert _read_text(native_backend, "/workspace/problem.md") == "current problem"
    assert _read_text(native_backend, "/knowledge/method-card.md") == "approved method"
    assert "name: research-plan" in _read_text(
        native_backend,
        "/skills/base/research-plan/SKILL.md",
    )
    assert "name: competition-paper" in _read_text(
        native_backend,
        "/skills/project/competition-paper/SKILL.md",
    )
    assert _read_text(native_backend, "/memory/AGENTS.md") == "# Stable memory\n"


def test_filesystem_routes_use_virtual_mode(native_backend):
    filesystem_routes = (
        "/workspace/",
        "/knowledge/",
        "/skills/base/",
        "/skills/project/",
    )

    assert all(
        native_backend.backend.routes[route].virtual_mode is True
        for route in filesystem_routes
    )


def test_workspace_route_rejects_path_traversal(native_backend):
    with pytest.raises(ValueError, match="traversal"):
        native_backend.backend.read("/workspace/../outside.txt")


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/.runtime/checkpoints.sqlite3",
        "/workspace/.runtime/store.sqlite3",
        "/workspace/.git/config",
        "/workspace/.env",
        "/knowledge/private/credentials.json",
        "/skills/project/secret.key",
    ],
)
def test_all_profiles_deny_sensitive_paths(native_backend, path):
    for profile in native_backend.permission_profiles:
        assert _decision(profile, "read", path) == "deny"
        assert _decision(profile, "write", path) == "deny"


@pytest.mark.parametrize("role", ["coordinator", "writer", "experimenter"])
@pytest.mark.parametrize(
    "path",
    [
        "/knowledge/card.md",
        "/skills/base/research-plan/SKILL.md",
        "/skills/project/competition-paper/SKILL.md",
        "/audit/events.jsonl",
        "/workspace/subproblems/q1/claim_delta.json",
        "/workspace/contracts/models/q1.json",
    ],
)
def test_writable_roles_cannot_modify_read_only_or_audit_routes(
    native_backend,
    role,
    path,
):
    profile = native_backend.permission_profiles.for_role(role)
    assert _decision(profile, "write", path) == "deny"


@pytest.mark.parametrize("role", ["reviewer", "final_verifier"])
@pytest.mark.parametrize(
    "path",
    [
        "/workspace/paper.md",
        "/memory/AGENTS.md",
        "/sandbox/solution.py",
        "/scratch/review.md",
    ],
)
def test_review_roles_are_read_only(native_backend, role, path):
    profile = native_backend.permission_profiles.for_role(role)
    assert _decision(profile, "write", path) == "deny"


def test_writer_cannot_modify_results_code_or_evidence(native_backend):
    writer = native_backend.permission_profiles.writer

    assert _decision(writer, "write", "/workspace/results/q1.csv") == "deny"
    assert _decision(writer, "write", "/workspace/code/solve.py") == "deny"
    assert _decision(writer, "write", "/workspace/evidence/claims.json") == "deny"
    assert _decision(writer, "write", "/workspace/paper.md") == "allow"
    assert _decision(writer, "write", "/workspace/sections/q1.md") == "allow"


def test_experimenter_cannot_modify_inputs_evaluators_or_reviews(native_backend):
    experimenter = native_backend.permission_profiles.experimenter

    assert _decision(experimenter, "write", "/workspace/inputs/data.csv") == "deny"
    assert _decision(experimenter, "write", "/workspace/evaluators/score.py") == "deny"
    assert _decision(experimenter, "write", "/workspace/reviews/paper.md") == "deny"
    assert _decision(experimenter, "write", "/workspace/results/q1.csv") == "allow"
    assert _decision(experimenter, "write", "/sandbox/solve.py") == "allow"


def test_memory_and_protected_coordinator_writes_require_interrupt(native_backend):
    profiles = native_backend.permission_profiles

    for role in ("coordinator", "writer", "experimenter"):
        profile = profiles.for_role(role)
        assert _decision(profile, "write", "/memory/learned.md") == "interrupt"

    assert (
        _decision(
            profiles.coordinator,
            "write",
            "/workspace/submission/final.zip",
        )
        == "interrupt"
    )
    assert (
        _decision(
            profiles.coordinator,
            "write",
            "/workspace/evaluators/quality_gate.py",
        )
        == "interrupt"
    )


def test_deny_precedence_and_final_catch_all_are_explicit(native_backend):
    for profile in native_backend.permission_profiles:
        final_rule = profile.rules[-1]
        assert final_rule.mode == "deny"
        assert final_rule.operations == ("read", "write")
        assert final_rule.paths == ("/**",)

    coordinator = native_backend.permission_profiles.coordinator
    assert _decision(coordinator, "read", "/workspace/paper.md") == "allow"
    assert _decision(coordinator, "read", "/workspace/.runtime/run.db") == "deny"


def test_permission_profiles_are_immutable(native_backend):
    profile = native_backend.permission_profiles.coordinator

    with pytest.raises(FrozenInstanceError):
        profile.role = "writer"

    with pytest.raises(TypeError):
        native_backend.permission_profiles.by_role["coordinator"] = profile
