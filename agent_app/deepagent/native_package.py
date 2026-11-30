from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from agent_app.runtime.bootstrap import RuntimeServices
from agent_app.runtime.final_verification import (
    FinalVerificationError,
    FinalVerificationService,
)


class _StrictPackageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(min_length=1)


def build_verified_package_tool(
    services: RuntimeServices,
    raw_package_tool: BaseTool,
    *,
    final_verification_service: FinalVerificationService | None = None,
) -> BaseTool:
    if not isinstance(raw_package_tool, BaseTool):
        raise TypeError("raw_package_tool must be a LangChain BaseTool")
    if raw_package_tool.name != "package_submission":
        raise ValueError("raw package tool must be named package_submission")
    verifier = final_verification_service or FinalVerificationService(
        review_ledger=services.review_ledger,
        artifact_graph=services.artifact_graph,
        event_ledger=services.event_ledger,
    )

    def package_submission(run_id: str) -> dict[str, Any]:
        if run_id != services.run_id:
            raise ValueError("run_id does not match the active native runtime")
        before = verifier.require_current_passing(run_id)
        raw_result = raw_package_tool.invoke({"run_id": run_id})
        if not isinstance(raw_result, Mapping):
            raise FinalVerificationError("raw package tool returned no package manifest")
        public_result = _public_result_paths(services.run_dir, dict(raw_result))
        _require_package_outputs(services.run_dir, public_result)

        after = verifier.require_current_passing(run_id)
        if (
            after.verification_id != before.verification_id
            or after.digest != before.digest
        ):
            raise FinalVerificationError(
                "final verification changed while package_submission was running"
            )
        audit_path = services.run_dir / "package_audit.json"
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FinalVerificationError("package audit is unreadable") from exc
        if not isinstance(audit, dict) or audit.get("run_id") != run_id:
            raise FinalVerificationError("package audit does not match the active run")
        audit.update(
            {
                "final_verification_id": after.verification_id,
                "final_verification_digest": after.digest,
                "panel_digest": after.panel_digest,
                "artifact_versions": dict(after.artifact_versions),
            }
        )
        _atomic_json_write(audit_path, audit)

        current = verifier.require_current_passing(run_id)
        if current.verification_id != after.verification_id:
            raise FinalVerificationError(
                "final verification changed while package audit was committed"
            )
        public_result["package_audit_path"] = "package_audit.json"
        return public_result

    return StructuredTool.from_function(
        name="package_submission",
        description=(
            "Package the active run only after deterministic final verification, "
            "then bind the package audit to exact current artifact versions."
        ),
        func=package_submission,
        args_schema=_StrictPackageInput,
    )


def _public_result_paths(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    public = dict(result)
    for key, value in tuple(public.items()):
        if key.endswith("_path") and isinstance(value, (str, Path)):
            public[key] = _public_path(run_dir, value)
        elif key.endswith("_paths") and isinstance(value, list):
            public[key] = [_public_path(run_dir, item) for item in value]
    return public


def _public_path(run_dir: Path, value: str | Path) -> str:
    path = Path(value)
    candidate = path if path.is_absolute() else run_dir / path
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(run_dir.resolve())
    except (FileNotFoundError, ValueError) as exc:
        raise FinalVerificationError(
            "package output path is missing or outside the active run"
        ) from exc
    if ".runtime" in relative.parts or not resolved.is_file():
        raise FinalVerificationError("package output path is not public")
    return relative.as_posix()


def _require_package_outputs(run_dir: Path, result: Mapping[str, Any]) -> None:
    required = {
        "final_synthesis_path": "final_synthesis.md",
        "run_json_path": "run.json",
        "package_audit_path": "package_audit.json",
    }
    missing = [
        key
        for key, expected in required.items()
        if result.get(key) != expected or not (run_dir / expected).is_file()
    ]
    if missing:
        raise FinalVerificationError(
            "package tool did not produce required public outputs: "
            + ", ".join(sorted(missing))
        )


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


__all__ = ["build_verified_package_tool"]
