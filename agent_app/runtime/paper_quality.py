from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from agent_app.runtime.contracts import ArtifactVersion
from agent_app.runtime.paper_contracts import SectionArtifact, SectionKind


_MANUAL_HEADING_NUMBER = re.compile(
    r"^#{1,6}\s+(?:(?:第[一二三四五六七八九十百]+章)|(?:\d+(?:\.\d+)*[.、]?))\s*",
    re.MULTILINE,
)
_CJK = re.compile(r"[\u3400-\u9fff]")
_ENGLISH_WORD = re.compile(r"\b[A-Za-z]{3,}\b")
_ZERO_ANOMALY = re.compile(
    r"(?:无|没有|未发现|不存在|零)(?:任何|显著)?异常|"
    r"(?:no|zero)\s+(?:significant\s+)?anomal(?:y|ies)",
    re.IGNORECASE,
)
_TRUE_VALUES = frozenset({"1", "true", "yes", "y", "是"})


@dataclass(frozen=True)
class PaperQualityIssue:
    code: str
    section_id: str
    detail: str

    def render(self) -> str:
        return f"{self.code} [{self.section_id}]: {self.detail}"


def validate_paper_sections(
    *,
    run_dir: Path,
    sections: Iterable[SectionArtifact],
    current_artifacts: Iterable[ArtifactVersion],
    source_text: str,
) -> tuple[PaperQualityIssue, ...]:
    sections = tuple(sections)
    artifacts = tuple(current_artifacts)
    issues: list[PaperQualityIssue] = []
    result_rows = _flagged_result_rows(run_dir, artifacts)
    chinese_source = len(_CJK.findall(source_text)) >= 20

    for section in sections:
        path = run_dir / section.logical_path
        markdown = path.read_text(encoding="utf-8")
        heading = (
            None
            if section.kind is SectionKind.TITLE
            else _MANUAL_HEADING_NUMBER.search(markdown)
        )
        if heading is not None:
            issues.append(
                PaperQualityIssue(
                    code="manual heading numbering",
                    section_id=section.section_id,
                    detail=(
                        f"remove '{heading.group(0).strip()}'; chapter numbering is owned "
                        "by the deterministic assembler"
                    ),
                )
            )
        if (
            chinese_source
            and section.kind not in {SectionKind.TITLE, SectionKind.REFERENCES}
            and _is_english_dominant(markdown)
        ):
            issues.append(
                PaperQualityIssue(
                    code="language consistency",
                    section_id=section.section_id,
                    detail="rewrite prose in Chinese while retaining necessary technical terms",
                )
            )
        if _ZERO_ANOMALY.search(markdown):
            relevant = result_rows.get(section.subproblem_id, ())
            if not relevant and section.kind in {SectionKind.ABSTRACT, SectionKind.CONCLUSION}:
                relevant = tuple(row for rows in result_rows.values() for row in rows)
            for artifact_path, column, row_label in relevant:
                issues.append(
                    PaperQualityIssue(
                        code="fact consistency",
                        section_id=section.section_id,
                        detail=(
                            f"claim of no anomalies contradicts {artifact_path}: "
                            f"{row_label}, {column}=1; rewrite from the current result artifact"
                        ),
                    )
                )
                break
    return tuple(issues)


def _is_english_dominant(markdown: str) -> bool:
    body = "\n".join(line for line in markdown.splitlines() if not line.startswith("#"))
    english_words = len(_ENGLISH_WORD.findall(body))
    cjk_chars = len(_CJK.findall(body))
    return english_words >= 40 and english_words > cjk_chars


def _flagged_result_rows(
    run_dir: Path,
    artifacts: tuple[ArtifactVersion, ...],
) -> dict[str, tuple[tuple[str, str, str], ...]]:
    by_goal: dict[str, list[tuple[str, str, str]]] = {}
    for artifact in artifacts:
        if artifact.kind != "frozen_result" or artifact.logical_path.suffix.lower() != ".csv":
            continue
        goal_id = str(artifact.metadata.get("goal_id", ""))
        if not goal_id:
            continue
        path = run_dir / artifact.logical_path
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error, UnicodeError):
            continue
        for row_index, row in enumerate(rows, start=2):
            for column, value in row.items():
                normalized_column = (column or "").strip().lower()
                if "anomal" not in normalized_column or "flag" not in normalized_column:
                    continue
                if str(value).strip().lower() not in _TRUE_VALUES:
                    continue
                identity = next(
                    (
                        f"{key}={item}"
                        for key, item in row.items()
                        if key != column and item not in (None, "")
                    ),
                    f"row={row_index}",
                )
                by_goal.setdefault(goal_id, []).append(
                    (str(artifact.logical_path), column or "anomaly_flag", identity)
                )
    return {goal_id: tuple(rows) for goal_id, rows in by_goal.items()}
