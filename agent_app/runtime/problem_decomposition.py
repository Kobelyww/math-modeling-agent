from __future__ import annotations

import re


EXPLICIT_SUBPROBLEM_PATTERN = re.compile(
    r"(?im)(?:^|(?<=。))[ \t]*"
    r"(?:(?:[-+*]|[0-9]{1,2}[.)、])[ \t]+)?"
    r"(?:#{1,6}[ \t]*)?(?:(?:\*\*|__)[ \t]*)?"
    r"(?:问题|第|question|task|goal)[ \t]*"
    r"(?P<num>[0-9一二三四五六七八九十]+)[ \t]*?(?:问[ \t]*)?"
    r"(?:(?:\*\*|__)[ \t]*)?(?:[：:]|[-—–]|[ \t]{2,})"
    r"[ \t]*(?:\*\*|__)?"
)
DECOMPOSITION_MARKER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:subproblem|goal|task)\s+decomposition\s*[：:]?[ \t]*$"
)
BARE_NUMBERED_SUBPROBLEM_PATTERN = re.compile(
    r"(?m)^[ \t]*(?P<num>[0-9]{1,2})[.)、：:][ \t]+"
)


def explicit_subproblem_matches(problem_text: str) -> list[re.Match[str]]:
    labeled = list(EXPLICIT_SUBPROBLEM_PATTERN.finditer(problem_text))
    if labeled:
        return labeled
    marker = DECOMPOSITION_MARKER_PATTERN.search(problem_text)
    if marker is None:
        return []
    return list(
        BARE_NUMBERED_SUBPROBLEM_PATTERN.finditer(problem_text, marker.end())
    )


def explicit_subproblem_heading_count(problem_text: str) -> int:
    return len(explicit_subproblem_matches(problem_text))
