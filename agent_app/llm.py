from __future__ import annotations

from langchain_deepseek import ChatDeepSeek

from .config import Settings


class NativeChatDeepSeek(ChatDeepSeek):
    """DeepSeek adapter for compatible endpoints without forced tool choice."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tool_choice
        return super().bind_tools(tools, tool_choice=None, **kwargs)


def _llm_kwargs(
    settings: Settings,
    temperature: float | None,
    max_tokens: int | None,
    model: str | None = None,
) -> dict:
    kwargs: dict = {
        "model": model or settings.model,
        "temperature": temperature if temperature is not None else settings.temperature,
        "api_key": settings.api_key,
        "max_retries": settings.max_retries,
        "request_timeout": settings.model_request_timeout,
    }
    if settings.api_base:
        kwargs["api_base"] = settings.api_base
    effective_max_tokens = max_tokens if max_tokens is not None else settings.max_tokens
    if effective_max_tokens:
        kwargs["max_tokens"] = effective_max_tokens
    return kwargs


def create_llm(settings: Settings, temperature: float | None = None,
               max_tokens: int | None = None) -> ChatDeepSeek:
    return ChatDeepSeek(**_llm_kwargs(settings, temperature, max_tokens))


def create_native_llm(
    settings: Settings,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
) -> NativeChatDeepSeek:
    return NativeChatDeepSeek(
        **_llm_kwargs(settings, temperature, max_tokens, model=model)
    )
