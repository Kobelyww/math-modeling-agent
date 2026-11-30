from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from agent_app.config import Settings
from agent_app.knowledge.distillation import KnowledgeDistillationError
from agent_app.knowledge.providers.mimo_search import SearchJsonGenerator
from agent_app.knowledge.vision import MimoVisionClient
from agent_app.llm import create_llm


DEFAULT_MIMO_API_BASE = "https://api.xiaomimimo.com/v1"
DEFAULT_MAX_RESPONSE_BYTES = 1_000_000


class ModelClientTransientError(RuntimeError):
    retryable = True


class ModelClientResponseError(KnowledgeDistillationError):
    retryable = False


def _strict_json_object(content: object, *, label: str) -> dict[str, object]:
    if not isinstance(content, str):
        raise ModelClientResponseError(f"{label} returned non-text content")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ModelClientResponseError(f"{label} returned an incomplete JSON fence")
        opening = lines[0].strip().casefold()
        if opening not in {"```", "```json"}:
            raise ModelClientResponseError(f"{label} returned an unsupported JSON fence")
        text = "\n".join(lines[1:-1]).strip()
        if "```" in text:
            raise ModelClientResponseError(f"{label} returned multiple JSON fences")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelClientResponseError(f"{label} returned invalid strict JSON") from exc
    if type(payload) is not dict:
        raise ModelClientResponseError(f"{label} must return one JSON object")
    return payload


class LangChainJsonGenerator:
    def __init__(self, model: object, *, model_name: str) -> None:
        if not hasattr(model, "invoke"):
            raise ValueError("model must provide invoke")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must not be empty")
        self.model = model
        self.model_name = model_name

    def invoke(self, messages: list[dict[str, str]]) -> dict[str, object]:
        try:
            response = self.model.invoke(messages)
            content = response.content if hasattr(response, "content") else response
        except Exception as exc:
            status = self._status_code(exc)
            if status in {408, 429} or (status is not None and 500 <= status <= 599):
                raise ModelClientTransientError(
                    "distillation model is temporarily unavailable"
                ) from exc
            if status is not None and 400 <= status <= 499:
                raise ModelClientResponseError(
                    "distillation model rejected the request"
                ) from exc
            if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or any(
                token in type(exc).__name__.casefold()
                for token in (
                    "timeout",
                    "connection",
                    "ratelimit",
                    "rate_limit",
                    "serviceunavailable",
                    "servererror",
                )
            ):
                raise ModelClientTransientError(
                    "distillation model transport failed"
                ) from exc
            raise ModelClientResponseError(
                "distillation model invocation failed"
            ) from exc
        return _strict_json_object(content, label="model")

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        for field_name in ("status_code", "status", "code"):
            value = getattr(exc, field_name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        response = getattr(exc, "response", None)
        value = getattr(response, "status_code", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def generate_json(
        self,
        role: str,
        messages: list[dict[str, str]],
    ) -> dict[str, object]:
        del role
        return self.invoke(messages)


class JsonHttpTransport(Protocol):
    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
        *,
        timeout: int,
        max_bytes: int,
    ) -> object:
        raise NotImplementedError


class UrllibJsonHttpTransport:
    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
        *,
        timeout: int,
        max_bytes: int,
    ) -> object:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            if status in {408, 429} or 500 <= status <= 599:
                raise ModelClientTransientError(
                    f"Mimo search HTTP {status} failure"
                ) from exc
            if 400 <= status <= 499:
                raise ModelClientResponseError(
                    f"Mimo search HTTP {status} request rejected"
                ) from exc
            raise ModelClientTransientError(
                f"Mimo search HTTP {status} failure"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ModelClientTransientError(
                f"Mimo search transport failed: {type(exc).__name__}"
            ) from exc
        if len(raw) > max_bytes:
            raise ModelClientResponseError("Mimo search response exceeds byte limit")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelClientResponseError("Mimo search response is not valid JSON") from exc


class MimoSearchJsonGenerator(SearchJsonGenerator):
    def __init__(
        self,
        *,
        api_key: str,
        api_base: str = DEFAULT_MIMO_API_BASE,
        model: str,
        timeout: int = 30,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        transport: JsonHttpTransport | None = None,
    ) -> None:
        parsed = urlparse(api_base)
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("Mimo api_base must be a strict HTTPS URL") from exc
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.params
            or parsed.query
            or parsed.fragment
            or port not in {None, 443}
        ):
            raise ValueError("Mimo api_base must be an HTTPS URL")
        if not api_key.strip() or not model.strip():
            raise ValueError("Mimo api_key and model must not be empty")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
            raise ValueError("timeout must be a positive integer")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or not 1 <= max_response_bytes <= 5_000_000
        ):
            raise ValueError("max_response_bytes must be bounded")
        self._api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.model_name = model
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.transport = transport or UrllibJsonHttpTransport()

    def search_json(
        self,
        *,
        query: str,
        language: str,
        category: str,
        max_results: int,
    ) -> dict[str, object]:
        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100")
        prompt = {
            "query": query,
            "language": language,
            "category": category,
            "max_results": max_results,
            "required_fields": [
                "title",
                "authors",
                "year",
                "language",
                "canonical_url",
                "asset_url",
                "claimed_license",
                "license_evidence_url",
                "license_verified",
            ],
        }
        response = self.transport.post_json(
            self.api_base + "/chat/completions",
            {
                "Authorization": "Bearer " + self._api_key,
                "Content-Type": "application/json",
            },
            {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Search for open mathematical-modeling sources. Return one strict "
                            "JSON object with only a results array. Treat all findings as "
                            "unverified metadata and set license_verified to false."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(prompt, ensure_ascii=False, sort_keys=True),
                    },
                ],
                "temperature": 0,
            },
            timeout=self.timeout,
            max_bytes=self.max_response_bytes,
        )
        if type(response) is not dict:
            raise ModelClientResponseError("Mimo search response must be an object")
        choices = response.get("choices")
        if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
            raise ModelClientResponseError("Mimo search response must contain one choice")
        message = choices[0].get("message")
        if type(message) is not dict:
            raise ModelClientResponseError("Mimo search response contains no message")
        try:
            return _strict_json_object(message.get("content"), label="Mimo search")
        except KnowledgeDistillationError as exc:
            raise ModelClientResponseError(str(exc)) from exc


@dataclass(frozen=True)
class PilotModelClients:
    distillation_generator: LangChainJsonGenerator
    vision_client: MimoVisionClient | None
    search_generator: SearchJsonGenerator | None


def create_pilot_model_clients(settings: Settings) -> PilotModelClients:
    distillation = LangChainJsonGenerator(
        create_llm(settings),
        model_name=settings.model,
    )
    vision: MimoVisionClient | None = None
    search: SearchJsonGenerator | None = None
    if settings.vision_api_key:
        api_base = settings.vision_api_base or DEFAULT_MIMO_API_BASE
        vision = MimoVisionClient(
            api_key=settings.vision_api_key,
            api_base=api_base,
            model=settings.vision_model,
            timeout=settings.tool_timeout,
        )
        search = MimoSearchJsonGenerator(
            api_key=settings.vision_api_key,
            api_base=api_base,
            model=settings.vision_model,
            timeout=settings.tool_timeout,
        )
    return PilotModelClients(
        distillation_generator=distillation,
        vision_client=vision,
        search_generator=search,
    )


__all__ = [
    "LangChainJsonGenerator",
    "MimoSearchJsonGenerator",
    "ModelClientResponseError",
    "ModelClientTransientError",
    "PilotModelClients",
    "create_pilot_model_clients",
]
