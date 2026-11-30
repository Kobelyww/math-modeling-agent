from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from agent_app.runtime.bootstrap import RuntimeServices


class _ActiveRunInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(min_length=1)


@dataclass(frozen=True)
class _FrozenRunInputs:
    run_id: str
    question: str
    data_files: tuple[str, ...]
    reference_files: tuple[str, ...]

    def invoke_arguments(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "question": self.question,
            "data_files": list(self.data_files),
            "reference_files": list(self.reference_files),
        }


def build_bound_ingest_tool(
    services: RuntimeServices,
    raw_ingest_tool: BaseTool,
) -> BaseTool:
    if getattr(raw_ingest_tool, "name", "") != "ingest_inputs":
        raise ValueError("bound ingest requires the raw ingest_inputs tool")
    frozen = _freeze_run_inputs(services)

    def ingest_inputs(run_id: str) -> Any:
        if run_id != frozen.run_id:
            raise ValueError("run_id does not match the active run")
        return raw_ingest_tool.invoke(frozen.invoke_arguments())

    return StructuredTool.from_function(
        name="ingest_inputs",
        description=(
            "Register the immutable user-supplied question, data files, and reference "
            "files for the active run. Inputs are bound server-side; pass only run_id."
        ),
        func=ingest_inputs,
        args_schema=_ActiveRunInput,
    )


def _freeze_run_inputs(services: RuntimeServices) -> _FrozenRunInputs:
    state_path = services.run_dir / "run.json"
    if not state_path.is_file():
        return _FrozenRunInputs(
            run_id=services.run_id,
            question=services.goal.objective,
            data_files=(),
            reference_files=(),
        )
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("run.json must contain valid JSON before native agent creation") from exc
    if not isinstance(payload, dict) or payload.get("run_id") != services.run_id:
        raise ValueError("run.json does not belong to the active run")
    spec = payload.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("run.json must contain a spec object")
    question = spec.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("run.json spec.question must be nonblank")
    if question != services.goal.objective:
        raise ValueError("run.json question does not match the immutable runtime goal")
    return _FrozenRunInputs(
        run_id=services.run_id,
        question=question,
        data_files=_string_paths(spec.get("data_files"), "data_files"),
        reference_files=_string_paths(
            spec.get("reference_files"),
            "reference_files",
        ),
    )


def _string_paths(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"run.json spec.{name} must be a list")
    paths: list[str] = []
    for raw in value:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"run.json spec.{name} must contain nonblank paths")
        paths.append(raw)
    return tuple(paths)


__all__ = ["build_bound_ingest_tool"]
