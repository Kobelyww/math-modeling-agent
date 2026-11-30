from __future__ import annotations

import re

from agent_app.domain.contracts import SubproblemContract
from agent_app.runtime.problem_decomposition import (
    EXPLICIT_SUBPROBLEM_PATTERN,
    explicit_subproblem_matches,
)
from agent_app.workflow_packs.cumcm.taxonomy import classify_subproblem


QUESTION_PATTERN = EXPLICIT_SUBPROBLEM_PATTERN
QUESTION_REF_PATTERN = re.compile(
    r"(?i)(?:问题|questions?|tasks?|goals?|subproblems?)\s*"
    r"(?P<num>[0-9一二三四五六七八九十]+)"
    r"(?:\s*(?:[-—–]|to|至|到)\s*"
    r"(?P<end_num>[0-9一二三四五六七八九十]+))?"
)
CHAINED_REF_PATTERN = re.compile(
    r"(?i)^\s*(?:\([^\n)]*\))?\s*(?:,|and|和|、)\s*"
    r"(?P<num>[0-9一二三四五六七八九十]+)"
)
DEPENDENCY_DECLARATION_PATTERN = re.compile(
    r"(?im)(?:^|(?<=[.;。；]))[ \t]*"
    r"(?:dependencies?\s*[：:]|depends[ \t]+on\s*[：:]?|"
    r"依赖(?:于|关系|项|问题)?\s*[：:]?)[ \t]*"
    r"(?P<body>[^\n.;。；]*)"
)
DEPENDENCY_TABLE_ENTRY_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:[-+*][ \t]+)?"
    r"(?:问题|question|goal|task)[ \t]*"
    r"(?P<owner>[0-9一二三四五六七八九十]+)[ \t]*"
    r"(?:depends[ \t]+on|依赖(?:于)?)[ \t]*[：:]?[ \t]*"
    r"(?P<body>[^\n.;。；]*)"
)
NO_DEPENDENCY_PATTERN = re.compile(
    r"(?i)^\s*(?:none\b|no\s+(?:dependencies?|prerequisites?)\b|"
    r"n/?a\b|independent\b|无(?:依赖)?|不依赖)"
)
NO_UPSTREAM_DEPENDENCIES_PATTERN = re.compile(
    r"(?i)\bno\s+(?:upstream\s+)?dependencies\b|"
    r"(?:无|没有)(?:上游)?依赖|不依赖(?:任何)?(?:上游)?"
)
TRANSITIVE_DEPENDENCY_NOTE_PATTERN = re.compile(
    r"(?i)\(\s*(?:(?:and|且)\s+)?"
    r"(?:transitively\b|传递(?:地|依赖)?)[^)]*\)"
)
DOWNSTREAM_DIRECTION_PATTERN = re.compile(
    r"(?i)\b(?:feeds?|flows?)\s+into\b|\bused\s+by\b|"
    r"\bdownstream\b|下游|流向|供后续|用于后续"
)
NUMBER_MAP = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _question_number(raw_num: str, fallback: int) -> int:
    if raw_num in NUMBER_MAP:
        return NUMBER_MAP[raw_num]
    if raw_num.isdigit():
        return int(raw_num)
    return fallback


def recognize_subproblems(problem_text: str) -> list[SubproblemContract]:
    matches = _question_matches(problem_text)
    if not matches:
        classification = classify_subproblem(problem_text)
        return [
            SubproblemContract(
                subproblem_id="q1",
                question_text=problem_text.strip(),
                primary_type=classification.primary,
                secondary_types=classification.secondary,
                expected_outputs=["results/q1_result.csv"],
            )
        ]

    dependency_table = _dependency_table(problem_text)
    subproblems: list[SubproblemContract] = []
    for index, match in enumerate(matches):
        raw_num = match.group("num")
        number = _question_number(raw_num, fallback=index + 1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(problem_text)
        question_text = problem_text[start:end].strip()
        classification = classify_subproblem(question_text)
        problem_id = f"q{number}"
        subproblems.append(
            SubproblemContract(
                subproblem_id=problem_id,
                question_text=question_text,
                primary_type=classification.primary,
                secondary_types=classification.secondary,
                dependencies=dependency_table.get(
                    problem_id,
                    _dependencies(question_text, current=problem_id),
                ),
                expected_outputs=[f"results/{problem_id}_result.csv"],
            )
        )
    return subproblems


def _dependencies(text: str, current: str) -> list[str]:
    if NO_UPSTREAM_DEPENDENCIES_PATTERN.search(text):
        return []
    declarations = list(DEPENDENCY_DECLARATION_PATTERN.finditer(text))
    if declarations:
        text = declarations[-1].group("body").strip()
        if NO_DEPENDENCY_PATTERN.match(text):
            return []
    else:
        text = " ".join(
            segment
            for segment in re.split(r"(?<=[.!?;。！？；])|\n+", text)
            if not DOWNSTREAM_DIRECTION_PATTERN.search(segment)
        )
    text = TRANSITIVE_DEPENDENCY_NOTE_PATTERN.sub("", text)
    dependencies: list[str] = []
    for match in QUESTION_REF_PATTERN.finditer(text):
        start = _question_number(match.group("num"), fallback=0)
        raw_end = match.group("end_num")
        end = _question_number(raw_end, fallback=0) if raw_end else start
        numbers = (
            range(start, end + 1)
            if 0 < start <= end <= 50
            else (start,)
        )
        for number in numbers:
            dependency = f"q{number}"
            if dependency != current and dependency not in dependencies:
                dependencies.append(dependency)
        cursor = match.end()
        while chained := CHAINED_REF_PATTERN.match(text[cursor:]):
            number = _question_number(chained.group("num"), fallback=0)
            dependency = f"q{number}"
            if number > 0 and dependency != current and dependency not in dependencies:
                dependencies.append(dependency)
            cursor += chained.end()
    return dependencies


def _dependency_table(problem_text: str) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for match in DEPENDENCY_TABLE_ENTRY_PATTERN.finditer(problem_text):
        number = _question_number(match.group("owner"), fallback=0)
        if number <= 0:
            continue
        goal_id = f"q{number}"
        body = match.group("body").strip()
        table[goal_id] = (
            []
            if NO_DEPENDENCY_PATTERN.match(body)
            else _dependencies(body, current=goal_id)
        )
    return table


def _question_matches(problem_text: str) -> list[re.Match[str]]:
    return explicit_subproblem_matches(problem_text)
