from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from agent_app.runtime.artifact_graph import ArtifactGraph
from agent_app.runtime.contracts import ArtifactState, ArtifactVersion
from agent_app.runtime.database import canonical_json
from agent_app.runtime.evidence_contracts import (
    DeterministicCheckResult,
    EvidenceContractError,
    EvidenceLocator,
    EvidenceSource,
    FrozenResultCell,
    LocatorKind,
)
from agent_app.runtime.review_contracts import CriterionStatus, RubricCriterion


_ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_NONFINITE = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)
_NUMERIC_CELL_TYPES = frozenset({"decimal", "float", "integer"})


class EvidenceVerificationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class ResolvedEvidence:
    locator_id: str
    artifact_id: str
    artifact_version: int
    artifact_digest: str
    logical_path: Path
    locator_kind: LocatorKind
    value: str
    identity: str
    identity_verified: bool
    correctness_assessed: bool
    metadata: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "locator_id": self.locator_id,
            "artifact_id": self.artifact_id,
            "artifact_version": self.artifact_version,
            "artifact_digest": self.artifact_digest,
            "logical_path": self.logical_path.as_posix(),
            "locator_kind": self.locator_kind.value,
            "value": self.value,
            "identity": self.identity,
            "identity_verified": self.identity_verified,
            "correctness_assessed": self.correctness_assessed,
            "metadata": dict(self.metadata),
        }

    @property
    def digest(self) -> str:
        payload = canonical_json(self.to_json_dict()).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class LocalEvidenceVerifier:
    def __init__(self, run_id: str, artifact_graph: ArtifactGraph) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be nonblank")
        if not isinstance(artifact_graph, ArtifactGraph):
            raise TypeError("artifact_graph must be an ArtifactGraph")
        self.run_id = run_id.strip()
        self.artifact_graph = artifact_graph

    def resolve(self, locator: EvidenceLocator) -> ResolvedEvidence:
        if not isinstance(locator, EvidenceLocator):
            raise TypeError("locator must be an EvidenceLocator")
        if locator.source_type is not EvidenceSource.ARTIFACT:
            raise EvidenceVerificationError(
                "source_snapshot_required",
                "external source locators must be resolved by SourceSnapshotStore",
            )
        artifact, path = self._resolve_current_artifact(locator)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise EvidenceVerificationError(
                "artifact_not_utf8",
                "local textual evidence must be valid UTF-8",
            ) from exc

        kind = locator.locator_kind
        if kind is LocatorKind.CSV_CELL:
            value, identity, metadata = self._resolve_csv(text, locator)
        elif kind is LocatorKind.JSON_POINTER:
            value, identity, metadata = self._resolve_json(text, locator)
        elif kind is LocatorKind.MARKDOWN_BLOCK:
            value, identity, metadata = self._resolve_markdown(text, locator)
        elif kind in {
            LocatorKind.FORMULA_ID,
            LocatorKind.TABLE_ID,
            LocatorKind.FIGURE_ID,
        }:
            value, identity, metadata = self._resolve_explicit_id(text, locator)
        elif kind is LocatorKind.CODE_SPAN:
            value, identity, metadata = self._resolve_code_span(text, locator)
        else:
            raise EvidenceVerificationError(
                "unsupported_local_locator",
                f"{kind.value} is not supported for local artifact evidence",
            )
        metadata["artifact_metadata"] = dict(artifact.metadata)
        return ResolvedEvidence(
            locator_id=locator.locator_id,
            artifact_id=artifact.artifact_id,
            artifact_version=artifact.version,
            artifact_digest=artifact.digest,
            logical_path=artifact.logical_path,
            locator_kind=kind,
            value=value,
            identity=identity,
            identity_verified=True,
            correctness_assessed=False,
            metadata=metadata,
        )

    def freeze_result_cell(self, locator: EvidenceLocator) -> FrozenResultCell:
        if locator.locator_kind is not LocatorKind.CSV_CELL:
            raise EvidenceVerificationError(
                "result_cell_requires_csv",
                "only a CSV cell locator can create a frozen result cell",
            )
        resolved = self.resolve(locator)
        value = resolved.value.strip()
        if not value:
            raise EvidenceVerificationError("empty_cell", "result cell is empty")

        artifact_metadata = resolved.metadata.get("artifact_metadata", {})
        column = str(resolved.metadata["column"])
        column_types = artifact_metadata.get("column_types", {})
        if not isinstance(column_types, dict):
            raise EvidenceVerificationError(
                "invalid_artifact_metadata",
                "column_types metadata must be an object",
            )
        declared_type = column_types.get(column)
        data_type = (
            str(declared_type)
            if declared_type is not None
            else self._infer_cell_type(value)
        )
        if data_type in _NUMERIC_CELL_TYPES:
            self._require_finite_decimal(value)

        comparison_rules = artifact_metadata.get("comparison_rules", {})
        if not isinstance(comparison_rules, dict):
            raise EvidenceVerificationError(
                "invalid_artifact_metadata",
                "comparison_rules metadata must be an object",
            )
        comparison_rule = comparison_rules.get(column)
        if comparison_rule is None:
            comparison_rule = (
                "display_rounding"
                if locator.display_precision is not None and data_type in _NUMERIC_CELL_TYPES
                else "exact"
            )
        result_set_id = artifact_metadata.get(
            "result_set_id",
            f"result_set_{resolved.artifact_id}",
        )
        table_id = artifact_metadata.get(
            "table_id",
            f"table_{resolved.artifact_id}",
        )
        try:
            return FrozenResultCell(
                cell_id=f"cell_{locator.locator_id}",
                result_set_id=str(result_set_id),
                artifact_id=resolved.artifact_id,
                artifact_version=resolved.artifact_version,
                artifact_digest=resolved.artifact_digest,
                table_id=str(table_id),
                row_key=str(resolved.metadata["row_key"]),
                column=column,
                canonical_value=value,
                data_type=data_type,
                unit=locator.unit,
                display_precision=locator.display_precision,
                comparison_rule=str(comparison_rule),
            )
        except EvidenceContractError as exc:
            raise EvidenceVerificationError(
                "invalid_frozen_cell",
                str(exc),
            ) from exc

    def compare_cell(
        self,
        criterion: RubricCriterion,
        cell: FrozenResultCell,
        claimed_value: str,
    ) -> DeterministicCheckResult:
        if not isinstance(criterion, RubricCriterion):
            raise TypeError("criterion must be a RubricCriterion")
        if not isinstance(cell, FrozenResultCell):
            raise TypeError("cell must be a FrozenResultCell")
        if not isinstance(claimed_value, str):
            raise TypeError("claimed_value must be a string")

        passed, rule, message = self._compare_value(
            criterion,
            cell,
            claimed_value.strip(),
        )
        locator_id = (
            cell.cell_id.removeprefix("cell_")
            if cell.cell_id.startswith("cell_loc_")
            else cell.cell_id
        )
        return DeterministicCheckResult(
            check_id=f"check:{criterion.criterion_id}:{cell.cell_id}",
            criterion_id=criterion.criterion_id,
            status=(CriterionStatus.PASS if passed else CriterionStatus.FAIL),
            blocking=criterion.blocking,
            expected_value=cell.canonical_value,
            observed_value=claimed_value,
            comparison_rule=rule,
            locator_ids=[locator_id],
            message=message,
        )

    def verify_locator_current(
        self,
        criterion_id: str,
        locator: EvidenceLocator,
    ) -> DeterministicCheckResult:
        try:
            resolved = self.resolve(locator)
        except EvidenceVerificationError as exc:
            return DeterministicCheckResult(
                check_id=f"check:{criterion_id}:{locator.locator_id}",
                criterion_id=criterion_id,
                status=CriterionStatus.FAIL,
                blocking=True,
                expected_value="current_artifact_identity",
                observed_value=exc.code,
                comparison_rule="artifact_identity",
                locator_ids=[locator.locator_id],
                message=str(exc),
            )
        return DeterministicCheckResult(
            check_id=f"check:{criterion_id}:{locator.locator_id}",
            criterion_id=criterion_id,
            status=CriterionStatus.PASS,
            blocking=True,
            expected_value=locator.artifact_digest,
            observed_value=resolved.artifact_digest,
            comparison_rule="artifact_identity",
            locator_ids=[locator.locator_id],
            message=(
                "Current artifact and explicit locator identity were verified; "
                "mathematical correctness was not assessed."
            ),
        )

    def _resolve_current_artifact(
        self,
        locator: EvidenceLocator,
    ) -> tuple[ArtifactVersion, Path]:
        if locator.logical_path is None:  # pragma: no cover - contract enforces this
            raise EvidenceVerificationError(
                "artifact_path_missing",
                "artifact locator has no logical path",
            )
        current = self.artifact_graph.current(self.run_id, locator.logical_path)
        if current is None:
            raise EvidenceVerificationError(
                "artifact_missing",
                "no artifact is registered at the locator path for this run",
            )
        if current.state is ArtifactState.STALE:
            raise EvidenceVerificationError(
                "artifact_stale",
                "the current artifact record is stale",
            )
        if (
            current.artifact_id != locator.artifact_id
            or current.version != locator.artifact_version
            or current.digest != locator.artifact_digest
        ):
            raise EvidenceVerificationError(
                "artifact_identity_mismatch",
                "locator artifact ID, version, or digest is not current",
            )

        path = self.artifact_graph.run_dir
        for part in current.logical_path.parts:
            path = path / part
            if path.is_symlink():
                raise EvidenceVerificationError(
                    "artifact_path_symlink",
                    "artifact evidence path contains a symlink",
                )
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise EvidenceVerificationError(
                "artifact_file_missing",
                "registered artifact bytes are missing",
            ) from exc
        try:
            resolved.relative_to(self.artifact_graph.run_dir)
        except ValueError as exc:
            raise EvidenceVerificationError(
                "artifact_path_escape",
                "artifact evidence path escapes the run directory",
            ) from exc
        if not resolved.is_file():
            raise EvidenceVerificationError(
                "artifact_not_file",
                "artifact evidence path is not a regular file",
            )
        observed_digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if observed_digest != current.digest:
            raise EvidenceVerificationError(
                "artifact_bytes_changed",
                "registered artifact bytes changed without a new artifact version",
            )
        return current, resolved

    @staticmethod
    def _resolve_csv(
        text: str,
        locator: EvidenceLocator,
    ) -> tuple[str, str, dict[str, Any]]:
        selector = locator.selector
        reader = csv.DictReader(io.StringIO(text, newline=""))
        headers = reader.fieldnames
        if headers is None:
            raise EvidenceVerificationError("csv_header_missing", "CSV has no header")
        row_key_column = str(selector["row_key_column"])
        row_key = str(selector["row_key"])
        column = str(selector["column"])
        if row_key_column not in headers or column not in headers:
            raise EvidenceVerificationError(
                "csv_column_missing",
                "CSV locator references a missing row-key or value column",
            )
        matches = [row for row in reader if row.get(row_key_column) == row_key]
        if not matches:
            raise EvidenceVerificationError(
                "csv_row_missing",
                "CSV row key was not found",
            )
        if len(matches) > 1:
            raise EvidenceVerificationError(
                "csv_row_ambiguous",
                "CSV row key matches more than one row",
            )
        value = matches[0].get(column)
        if value is None:
            raise EvidenceVerificationError(
                "csv_cell_missing",
                "CSV cell is absent",
            )
        identity = f"{row_key_column}={row_key};column={column}"
        return value, identity, {
            "row_key_column": row_key_column,
            "row_key": row_key,
            "column": column,
        }

    @classmethod
    def _resolve_json(
        cls,
        text: str,
        locator: EvidenceLocator,
    ) -> tuple[str, str, dict[str, Any]]:
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EvidenceVerificationError(
                "json_invalid",
                "artifact is not valid JSON",
            ) from exc
        pointer = str(locator.selector["pointer"])
        if not pointer.startswith("/"):
            raise EvidenceVerificationError(
                "json_pointer_invalid",
                "JSON pointer must begin with '/'",
            )
        current: Any = document
        for raw_token in pointer[1:].split("/"):
            token = cls._decode_pointer_token(raw_token)
            if isinstance(current, dict):
                if token not in current:
                    raise EvidenceVerificationError(
                        "json_pointer_missing",
                        "JSON pointer object key does not exist",
                    )
                current = current[token]
            elif isinstance(current, list):
                if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
                    raise EvidenceVerificationError(
                        "json_pointer_invalid_index",
                        "JSON pointer array index is invalid",
                    )
                index = int(token)
                if index >= len(current):
                    raise EvidenceVerificationError(
                        "json_pointer_missing",
                        "JSON pointer array index is out of range",
                    )
                current = current[index]
            else:
                raise EvidenceVerificationError(
                    "json_pointer_missing",
                    "JSON pointer traverses through a scalar value",
                )
        value = current if isinstance(current, str) else canonical_json(current)
        return value, pointer, {"pointer": pointer}

    @staticmethod
    def _decode_pointer_token(token: str) -> str:
        result: list[str] = []
        index = 0
        while index < len(token):
            if token[index] != "~":
                result.append(token[index])
                index += 1
                continue
            if index + 1 >= len(token) or token[index + 1] not in {"0", "1"}:
                raise EvidenceVerificationError(
                    "json_pointer_invalid_escape",
                    "JSON pointer contains an invalid '~' escape",
                )
            result.append("~" if token[index + 1] == "0" else "/")
            index += 2
        return "".join(result)

    @staticmethod
    def _resolve_markdown(
        text: str,
        locator: EvidenceLocator,
    ) -> tuple[str, str, dict[str, Any]]:
        heading = str(locator.selector["heading"])
        paragraph_index = int(locator.selector["paragraph_index"])
        lines = text.splitlines()
        matches: list[tuple[int, int]] = []
        for index, line in enumerate(lines):
            match = _ATX_HEADING.match(line)
            if match and match.group(2).strip() == heading:
                matches.append((index, len(match.group(1))))
        if not matches:
            raise EvidenceVerificationError(
                "markdown_heading_missing",
                "exact Markdown heading was not found",
            )
        if len(matches) > 1:
            raise EvidenceVerificationError(
                "markdown_heading_ambiguous",
                "exact Markdown heading appears more than once",
            )
        start, level = matches[0]
        end = len(lines)
        for index in range(start + 1, len(lines)):
            match = _ATX_HEADING.match(lines[index])
            if match and len(match.group(1)) <= level:
                end = index
                break
        body = "\n".join(lines[start + 1 : end]).strip()
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n[ \t]*\n", body)
            if paragraph.strip()
        ]
        if paragraph_index >= len(paragraphs):
            raise EvidenceVerificationError(
                "markdown_paragraph_missing",
                "Markdown paragraph index is out of range",
            )
        identity = f"heading={heading};paragraph={paragraph_index}"
        return paragraphs[paragraph_index], identity, {
            "heading": heading,
            "paragraph_index": paragraph_index,
        }

    @staticmethod
    def _resolve_explicit_id(
        text: str,
        locator: EvidenceLocator,
    ) -> tuple[str, str, dict[str, Any]]:
        identity = str(locator.selector["id"])
        escaped = re.escape(identity)
        patterns = (
            re.compile(rf"\{{#{escaped}\}}"),
            re.compile(rf"\\label\{{{escaped}\}}"),
            re.compile(rf"<a[ \t]+id=[\"']{escaped}[\"'][ \t]*></a>"),
            re.compile(rf"<!--[ \t]*id:[ \t]*{escaped}[ \t]*-->"),
        )
        matching_lines = [
            line
            for line in text.splitlines()
            if any(pattern.search(line) for pattern in patterns)
        ]
        if not matching_lines:
            raise EvidenceVerificationError(
                "explicit_id_missing",
                f"explicit {locator.locator_kind.value} marker was not found",
            )
        if len(matching_lines) > 1:
            raise EvidenceVerificationError(
                "explicit_id_ambiguous",
                "explicit evidence ID appears more than once",
            )
        return matching_lines[0].strip(), identity, {"id": identity}

    @staticmethod
    def _resolve_code_span(
        text: str,
        locator: EvidenceLocator,
    ) -> tuple[str, str, dict[str, Any]]:
        start = int(locator.selector["start_line"])
        end = int(locator.selector["end_line"])
        lines = text.splitlines()
        if end > len(lines):
            raise EvidenceVerificationError(
                "code_span_missing",
                "code span extends beyond the artifact",
            )
        value = "\n".join(lines[start - 1 : end])
        return value, f"lines={start}-{end}", {
            "start_line": start,
            "end_line": end,
        }

    @staticmethod
    def _infer_cell_type(value: str) -> str:
        if value.casefold() in _NONFINITE:
            raise EvidenceVerificationError(
                "non_finite_cell",
                "numeric result cell is non-finite",
            )
        try:
            numeric = Decimal(value)
        except InvalidOperation:
            return "text"
        if not numeric.is_finite():
            raise EvidenceVerificationError(
                "non_finite_cell",
                "numeric result cell is non-finite",
            )
        return "decimal"

    @staticmethod
    def _require_finite_decimal(value: str) -> Decimal:
        if value.casefold() in _NONFINITE:
            raise EvidenceVerificationError(
                "non_finite_cell",
                "numeric result cell is non-finite",
            )
        try:
            numeric = Decimal(value)
        except InvalidOperation as exc:
            raise EvidenceVerificationError(
                "non_numeric_cell",
                "declared numeric result cell is not a decimal",
            ) from exc
        if not numeric.is_finite():
            raise EvidenceVerificationError(
                "non_finite_cell",
                "numeric result cell is non-finite",
            )
        return numeric

    @classmethod
    def _compare_value(
        cls,
        criterion: RubricCriterion,
        cell: FrozenResultCell,
        claimed_value: str,
    ) -> tuple[bool, str, str]:
        if cell.data_type not in {"decimal", "float"}:
            passed = claimed_value == cell.canonical_value
            return (
                passed,
                "exact",
                "Discrete value matches exactly."
                if passed
                else "Discrete values require exact textual equality.",
            )
        try:
            claimed_numeric, claimed_unit = cls._parse_numeric_claim(claimed_value)
        except EvidenceVerificationError as exc:
            return False, cell.comparison_rule, str(exc)
        if claimed_unit and claimed_unit != cell.unit:
            return False, cell.comparison_rule, (
                f"Claimed unit {claimed_unit!r} does not match frozen unit {cell.unit!r}."
            )
        expected = cls._require_finite_decimal(cell.canonical_value)
        if criterion.absolute_tolerance:
            tolerance = Decimal(criterion.absolute_tolerance)
            passed = abs(claimed_numeric - expected) <= tolerance
            rule = f"absolute_tolerance:{criterion.absolute_tolerance}"
        elif criterion.relative_tolerance:
            tolerance = Decimal(criterion.relative_tolerance)
            scale = abs(expected)
            passed = abs(claimed_numeric - expected) <= tolerance * scale
            rule = f"relative_tolerance:{criterion.relative_tolerance}"
        elif cell.display_precision is not None:
            quantum = Decimal(1).scaleb(-cell.display_precision)
            displayed = expected.quantize(quantum, rounding=ROUND_HALF_UP)
            passed = claimed_numeric == displayed
            rule = f"display_rounding:{cell.display_precision}"
        else:
            passed = claimed_numeric == expected
            rule = "exact_decimal"
        return (
            passed,
            rule,
            "Claimed numeric value matches the frozen result policy."
            if passed
            else "Claimed numeric value does not match the frozen result policy.",
        )

    @staticmethod
    def _parse_numeric_claim(value: str) -> tuple[Decimal, str]:
        if not value:
            raise EvidenceVerificationError("empty_claim", "claimed value is empty")
        parts = value.rsplit(maxsplit=1)
        candidates = [(value, "")]
        if len(parts) == 2:
            candidates.append((parts[0], parts[1]))
        for numeric_text, unit in candidates:
            try:
                numeric = Decimal(numeric_text)
            except InvalidOperation:
                continue
            if not numeric.is_finite():
                raise EvidenceVerificationError(
                    "non_finite_claim",
                    "claimed numeric value is non-finite",
                )
            return numeric, unit
        raise EvidenceVerificationError(
            "non_numeric_claim",
            "claimed numeric value is not a decimal",
        )


__all__ = [
    "EvidenceVerificationError",
    "LocalEvidenceVerifier",
    "ResolvedEvidence",
]
