from __future__ import annotations

import re
from typing import Any


REDACTED = "[REDACTED]"
SECRET_KEY_EXACT = {"apikey", "authorization"}
SECRET_KEY_PATTERNS = {"api_key", "token", "secret", "password", "private_key", "cookie"}
SECRET_TEXT_PATTERN = re.compile(r"\b(?:sk-[^\s\"']+|Bearer\s+[^\s\"']+)")


def redact_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: REDACTED if is_secret_key(str(key)) else redact_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return [redact_payload(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def redact_text(content: str) -> str:
    return SECRET_TEXT_PATTERN.sub(REDACTED, content)


def is_secret_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return normalized in SECRET_KEY_EXACT or any(
        pattern in normalized for pattern in SECRET_KEY_PATTERNS
    )
