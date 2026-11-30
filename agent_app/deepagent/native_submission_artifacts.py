from __future__ import annotations

import json
from pathlib import Path

from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion


SUBMISSION_ARTIFACT_ORDER = (
    "solver.py",
    "analysis.md",
    "model_derivation.md",
    "algorithm.md",
    "result_interpretation.md",
    "symbol_delta.json",
    "claim_delta.json",
)

_PLACEHOLDER_MARKERS = ("notimplementederror", "todo", "待实现", "placeholder")


def submission_relative_path(goal_id: str, filename: str) -> Path:
    if filename not in SUBMISSION_ARTIFACT_ORDER:
        raise ValueError(f"unknown submission artifact: {filename}")
    return Path("experiments") / goal_id / "submission" / filename


def validate_submission_artifact(path: Path, filename: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"submission artifact is missing or unsafe: {filename}")
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    marker = next((item for item in _PLACEHOLDER_MARKERS if item in lowered), None)
    if marker is not None:
        raise ValueError(f"submission artifact contains placeholder marker {marker}: {filename}")
    if filename == "solver.py":
        if len(text.strip()) < 500:
            raise ValueError("solver.py is too short to be a meaningful implementation")
        compile(text, str(path), "exec")
        return
    if filename.endswith(".md"):
        if len(text.strip()) < 200:
            raise ValueError(f"submission markdown is too short: {filename}")
        return
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"submission JSON is invalid: {filename}") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"submission JSON must be a nonempty list: {filename}")


def current_valid_submission_artifact(
    services: RuntimeServices,
    goal_id: str,
    filename: str,
) -> ArtifactVersion | None:
    relative_path = submission_relative_path(goal_id, filename)
    artifact = services.artifact_graph.current(services.run_id, relative_path)
    if artifact is None or artifact.state is not ArtifactState.VALID:
        return None
    try:
        validate_submission_artifact(services.run_dir / relative_path, filename)
    except (OSError, UnicodeError, ValueError, SyntaxError):
        return None
    return artifact

