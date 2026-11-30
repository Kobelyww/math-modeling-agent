from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Literal, Mapping, Sequence

from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from deepagents.middleware.filesystem import FilesystemPermission
from langgraph.store.base import BaseStore


PermissionOperation = Literal["read", "write"]
PermissionMode = Literal["allow", "deny", "interrupt"]
PermissionRole = Literal[
    "coordinator",
    "writer",
    "experimenter",
    "reviewer",
    "final_verifier",
]


@dataclass(frozen=True)
class NativePermissionRule:
    operations: tuple[PermissionOperation, ...]
    paths: tuple[str, ...]
    mode: PermissionMode

    def __post_init__(self) -> None:
        if not self.operations:
            raise ValueError("permission rule operations must not be empty")
        if not self.paths:
            raise ValueError("permission rule paths must not be empty")

    def to_deepagent(self) -> FilesystemPermission:
        return FilesystemPermission(
            operations=list(self.operations),
            paths=list(self.paths),
            mode=self.mode,
        )


@dataclass(frozen=True)
class NativePermissionProfile:
    role: PermissionRole
    rules: tuple[NativePermissionRule, ...]

    def deepagent_permissions(self) -> list[FilesystemPermission]:
        return [rule.to_deepagent() for rule in self.rules]


@dataclass(frozen=True)
class NativePermissionProfiles:
    coordinator: NativePermissionProfile
    writer: NativePermissionProfile
    experimenter: NativePermissionProfile
    reviewer: NativePermissionProfile
    final_verifier: NativePermissionProfile

    @property
    def by_role(self) -> Mapping[PermissionRole, NativePermissionProfile]:
        return MappingProxyType(
            {
                "coordinator": self.coordinator,
                "writer": self.writer,
                "experimenter": self.experimenter,
                "reviewer": self.reviewer,
                "final_verifier": self.final_verifier,
            }
        )

    def for_role(self, role: PermissionRole) -> NativePermissionProfile:
        try:
            return self.by_role[role]
        except KeyError as exc:
            raise ValueError(f"unknown native permission role: {role}") from exc

    def __iter__(self) -> Iterator[NativePermissionProfile]:
        return iter(self.by_role.values())


@dataclass(frozen=True)
class NativeBackendBundle:
    backend: CompositeBackend
    permission_profiles: NativePermissionProfiles
    skill_sources: tuple[str, str] = ("/skills/base/", "/skills/project/")
    memory_sources: tuple[str, ...] = ("/memory/AGENTS.md",)

    @classmethod
    def build(
        cls,
        *,
        run_dir: Path | str,
        knowledge_dir: Path | str,
        base_skills_dir: Path | str,
        project_skills_dir: Path | str,
        memory_seed_path: Path | str,
        store: BaseStore,
    ) -> NativeBackendBundle:
        workspace_root = _resolve_directory(run_dir, "run_dir", create=True)
        knowledge_root = _resolve_directory(knowledge_dir, "knowledge_dir")
        base_skills_root = _resolve_directory(base_skills_dir, "base_skills_dir")
        project_skills_root = _resolve_directory(
            project_skills_dir,
            "project_skills_dir",
        )
        memory_seed = _resolve_memory_seed(memory_seed_path)

        memory_backend = StoreBackend(
            store=store,
            namespace=lambda _runtime: ("competition-paper", "native-memory"),
        )
        _seed_stable_memory(memory_backend, memory_seed)

        backend = CompositeBackend(
            default=StateBackend(),
            routes={
                "/workspace/": FilesystemBackend(
                    workspace_root,
                    virtual_mode=True,
                ),
                "/knowledge/": FilesystemBackend(
                    knowledge_root,
                    virtual_mode=True,
                ),
                "/skills/base/": FilesystemBackend(
                    base_skills_root,
                    virtual_mode=True,
                ),
                "/skills/project/": FilesystemBackend(
                    project_skills_root,
                    virtual_mode=True,
                ),
                "/memory/": memory_backend,
                "/audit/": StateBackend(),
                "/sandbox/": StateBackend(),
                "/scratch/": StateBackend(),
            },
            artifacts_root="/scratch/",
        )
        return cls(
            backend=backend,
            permission_profiles=build_native_permission_profiles(),
        )


_SENSITIVE_PATHS = (
    "/**/.runtime",
    "/**/.runtime/**",
    "/**/.git",
    "/**/.git/**",
    "/**/.env",
    "/**/.env.*",
    "/**/credentials",
    "/**/credentials.*",
    "/**/credentials/**",
    "/**/secret",
    "/**/secret.*",
    "/**/secrets",
    "/**/secrets.*",
    "/**/secrets/**",
    "/**/*api-key*",
    "/**/*api_key*",
)

_READ_ONLY_WRITE_PATHS = (
    "/knowledge",
    "/knowledge/**",
    "/skills/base",
    "/skills/base/**",
    "/skills/project",
    "/skills/project/**",
    "/audit",
    "/audit/**",
    "/workspace/contracts",
    "/workspace/contracts/**",
    "/workspace/subproblems",
    "/workspace/subproblems/**",
)

_READABLE_PATHS = (
    "/workspace",
    "/workspace/**",
    "/knowledge",
    "/knowledge/**",
    "/skills/base",
    "/skills/base/**",
    "/skills/project",
    "/skills/project/**",
    "/memory",
    "/memory/**",
    "/audit",
    "/audit/**",
    "/sandbox",
    "/sandbox/**",
    "/scratch",
    "/scratch/**",
)

_MEMORY_WRITE_PATHS = ("/memory", "/memory/**")

_PROTECTED_WORKSPACE_PATHS = (
    "/workspace/submission",
    "/workspace/submission/**",
    "/workspace/package",
    "/workspace/package/**",
    "/workspace/release",
    "/workspace/release/**",
    "/workspace/evaluators",
    "/workspace/evaluators/**",
    "/workspace/rubrics",
    "/workspace/rubrics/**",
    "/workspace/tests",
    "/workspace/tests/**",
    "/workspace/protected",
    "/workspace/protected/**",
)

_WRITER_PROTECTED_PATHS = (
    "/workspace/problem.md",
    "/workspace/problem.pdf",
    "/workspace/problem/**",
    "/workspace/input",
    "/workspace/input/**",
    "/workspace/inputs",
    "/workspace/inputs/**",
    "/workspace/raw",
    "/workspace/raw/**",
    "/workspace/data/raw",
    "/workspace/data/raw/**",
    "/workspace/code",
    "/workspace/code/**",
    "/workspace/scripts",
    "/workspace/scripts/**",
    "/workspace/experiments",
    "/workspace/experiments/**",
    "/workspace/results",
    "/workspace/results/**",
    "/workspace/evidence",
    "/workspace/evidence/**",
    "/workspace/claims",
    "/workspace/claims/**",
    "/workspace/reviews",
    "/workspace/reviews/**",
    *_PROTECTED_WORKSPACE_PATHS,
)

_EXPERIMENTER_PROTECTED_PATHS = (
    "/workspace/problem.md",
    "/workspace/problem.pdf",
    "/workspace/problem/**",
    "/workspace/input",
    "/workspace/input/**",
    "/workspace/inputs",
    "/workspace/inputs/**",
    "/workspace/raw",
    "/workspace/raw/**",
    "/workspace/data/raw",
    "/workspace/data/raw/**",
    "/workspace/test-data",
    "/workspace/test-data/**",
    "/workspace/paper.md",
    "/workspace/paper.tex",
    "/workspace/paper",
    "/workspace/paper/**",
    "/workspace/sections",
    "/workspace/sections/**",
    "/workspace/drafts",
    "/workspace/drafts/**",
    "/workspace/evidence",
    "/workspace/evidence/**",
    "/workspace/claims",
    "/workspace/claims/**",
    "/workspace/reviews",
    "/workspace/reviews/**",
    *_PROTECTED_WORKSPACE_PATHS,
)

_WRITER_OUTPUT_PATHS = (
    "/workspace/paper.md",
    "/workspace/paper.tex",
    "/workspace/paper",
    "/workspace/paper/**",
    "/workspace/sections",
    "/workspace/sections/**",
    "/workspace/drafts",
    "/workspace/drafts/**",
    "/workspace/figures",
    "/workspace/figures/**",
    "/workspace/revisions",
    "/workspace/revisions/**",
    "/scratch",
    "/scratch/**",
)

_EXPERIMENTER_OUTPUT_PATHS = (
    "/workspace/code",
    "/workspace/code/**",
    "/workspace/scripts",
    "/workspace/scripts/**",
    "/workspace/experiments",
    "/workspace/experiments/**",
    "/workspace/results",
    "/workspace/results/**",
    "/workspace/figures",
    "/workspace/figures/**",
    "/sandbox",
    "/sandbox/**",
    "/scratch",
    "/scratch/**",
)


def build_native_permission_profiles() -> NativePermissionProfiles:
    coordinator = _profile(
        "coordinator",
        _deny(("read", "write"), _SENSITIVE_PATHS),
        _deny(("write",), _READ_ONLY_WRITE_PATHS),
        _interrupt(("write",), _MEMORY_WRITE_PATHS),
        _interrupt(("write",), _PROTECTED_WORKSPACE_PATHS),
        _allow(("read",), _READABLE_PATHS),
        _allow(
            ("write",),
            (
                "/workspace",
                "/workspace/**",
                "/sandbox",
                "/sandbox/**",
                "/scratch",
                "/scratch/**",
            ),
        ),
        _catch_all_deny(),
    )
    writer = _profile(
        "writer",
        _deny(("read", "write"), _SENSITIVE_PATHS),
        _deny(("write",), _READ_ONLY_WRITE_PATHS),
        _deny(("write",), _WRITER_PROTECTED_PATHS),
        _interrupt(("write",), _MEMORY_WRITE_PATHS),
        _allow(("read",), _READABLE_PATHS),
        _allow(("write",), _WRITER_OUTPUT_PATHS),
        _catch_all_deny(),
    )
    experimenter = _profile(
        "experimenter",
        _deny(("read", "write"), _SENSITIVE_PATHS),
        _deny(("write",), _READ_ONLY_WRITE_PATHS),
        _deny(("write",), _EXPERIMENTER_PROTECTED_PATHS),
        _interrupt(("write",), _MEMORY_WRITE_PATHS),
        _allow(("read",), _READABLE_PATHS),
        _allow(("write",), _EXPERIMENTER_OUTPUT_PATHS),
        _catch_all_deny(),
    )
    reviewer = _read_only_profile("reviewer")
    final_verifier = _read_only_profile("final_verifier")
    return NativePermissionProfiles(
        coordinator=coordinator,
        writer=writer,
        experimenter=experimenter,
        reviewer=reviewer,
        final_verifier=final_verifier,
    )


def _profile(
    role: PermissionRole,
    *rules: NativePermissionRule,
) -> NativePermissionProfile:
    return NativePermissionProfile(role=role, rules=rules)


def _read_only_profile(role: PermissionRole) -> NativePermissionProfile:
    return _profile(
        role,
        _deny(("read", "write"), _SENSITIVE_PATHS),
        _deny(("write",), ("/**",)),
        _allow(("read",), _READABLE_PATHS),
        _catch_all_deny(),
    )


def _allow(
    operations: Sequence[PermissionOperation],
    paths: Sequence[str],
) -> NativePermissionRule:
    return _permission_rule(operations, paths, "allow")


def _deny(
    operations: Sequence[PermissionOperation],
    paths: Sequence[str],
) -> NativePermissionRule:
    return _permission_rule(operations, paths, "deny")


def _interrupt(
    operations: Sequence[PermissionOperation],
    paths: Sequence[str],
) -> NativePermissionRule:
    return _permission_rule(operations, paths, "interrupt")


def _catch_all_deny() -> NativePermissionRule:
    return _deny(("read", "write"), ("/**",))


def _permission_rule(
    operations: Sequence[PermissionOperation],
    paths: Sequence[str],
    mode: PermissionMode,
) -> NativePermissionRule:
    return NativePermissionRule(
        operations=tuple(operations),
        paths=tuple(paths),
        mode=mode,
    )


def _resolve_directory(
    raw_path: Path | str,
    label: str,
    *,
    create: bool = False,
) -> Path:
    path = Path(raw_path)
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise ValueError(f"{label} must be an existing directory")
    return path.resolve()


def _resolve_memory_seed(raw_path: Path | str) -> Path:
    path = Path(raw_path)
    if path.is_symlink():
        raise ValueError("memory_seed_path must not be a symlink")
    if path.name != "AGENTS.md" or not path.is_file():
        raise ValueError("memory_seed_path must be an existing AGENTS.md file")
    return path.resolve()


def _seed_stable_memory(memory_backend: StoreBackend, source: Path) -> None:
    content = source.read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError("AGENTS.md memory seed must not be blank")

    existing = memory_backend.read("/AGENTS.md", limit=100_000)
    if existing.error is not None:
        result = memory_backend.write("/AGENTS.md", content)
    else:
        if existing.file_data is None:
            raise RuntimeError("memory backend returned AGENTS.md without file data")
        current = existing.file_data["content"]
        if current == content:
            return
        result = memory_backend.edit(
            "/AGENTS.md",
            current,
            content,
            replace_all=False,
        )
    if result.error is not None:
        raise RuntimeError(f"failed to seed stable memory: {result.error}")
