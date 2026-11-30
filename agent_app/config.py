from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values

APP_ROOT = Path(__file__).resolve().parent

MODEL_ALIASES = {
    "deepseek-v4": "deepseek-v4-pro",
}

_TRUE_BOOLEAN_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_BOOLEAN_VALUES = frozenset({"false", "0", "no", "off"})


def _strict_boolean_env(
    name: str,
    *,
    default: bool,
    environ: Mapping[str, str] = os.environ,
) -> bool:
    raw_value = environ.get(name)
    if raw_value is None:
        return default
    value = raw_value.strip().lower()
    if value in _TRUE_BOOLEAN_VALUES:
        return True
    if value in _FALSE_BOOLEAN_VALUES:
        return False
    raise RuntimeError(
        f"Invalid {name}: expected true|false|1|0|yes|no|on|off"
    )


@dataclass(frozen=True)
class AgentConfig:
    role: str
    temperature: float = 0.3
    max_tokens: int = 0  # 0 表示不限制，使用模型默认值


@dataclass(frozen=True)
class Settings:
    api_key: str
    api_base: str | None
    model: str
    temperature: float
    max_retries: int = 1
    retry_delay: float = 1.0
    tool_timeout: int = 30
    sandbox_memory_mb: int = 512
    max_tokens: int = 0
    model_request_timeout: float = 120.0
    model_strategist_timeout: float = 600.0
    subagent_task_timeout: float = 1800.0
    agent_configs: dict[str, AgentConfig] = field(default_factory=dict)
    embedding_api_key: str | None = None
    vision_provider: str = "mimo"
    vision_api_key: str | None = None
    vision_api_base: str | None = None
    vision_model: str = "mimo-v2.5-pro"
    text_agent_provider: str = "deepseek"
    llm_provider: str = "deepseek"
    deepagent_native_runtime: bool = False
    knowledge_rag_enabled: bool = True
    knowledge_root: Path = APP_ROOT / "knowledge_base"
    knowledge_index_root: Path = APP_ROOT / "knowledge_base" / "indexes"
    experiment_model: str = "deepseek-chat"

    def get_agent_config(self, role: str) -> AgentConfig:
        return self.agent_configs.get(role, AgentConfig(role=role, temperature=self.temperature))


def load_settings(env_path: str | Path | None = None) -> Settings:
    if env_path is None:
        candidates = [APP_ROOT / ".env", APP_ROOT.parent / ".env"]
        env_path = next((p for p in candidates if p.exists()), candidates[0])

    file_values = {
        key: value
        for key, value in dotenv_values(env_path).items()
        if value is not None
    }
    config_env = {**file_values, **os.environ}
    getenv = config_env.get

    legacy_provider = getenv("LLM_PROVIDER")
    legacy_provider = legacy_provider.strip().lower() if legacy_provider else None
    if legacy_provider and legacy_provider not in {"deepseek", "mimo"}:
        raise RuntimeError(f"Unsupported LLM_PROVIDER: {legacy_provider}")

    deepseek_api_key = getenv("DEEPSEEK_API_KEY")
    vision_provider = getenv("VISION_PROVIDER", "mimo").strip().lower()
    if legacy_provider == "mimo":
        vision_provider = "mimo"

    text_agent_provider = getenv("TEXT_AGENT_PROVIDER")
    if text_agent_provider:
        text_agent_provider = text_agent_provider.strip().lower()
    elif legacy_provider == "mimo" and not deepseek_api_key:
        text_agent_provider = "mimo"
    else:
        text_agent_provider = "deepseek"

    if text_agent_provider not in {"deepseek", "mimo"}:
        raise RuntimeError(f"Unsupported TEXT_AGENT_PROVIDER: {text_agent_provider}")
    if vision_provider != "mimo":
        raise RuntimeError(f"Unsupported VISION_PROVIDER: {vision_provider}")

    provider_prefix = "MIMO" if text_agent_provider == "mimo" else "DEEPSEEK"
    api_key = getenv(f"{provider_prefix}_API_KEY")
    if not api_key:
        raise RuntimeError(f"Missing {provider_prefix}_API_KEY in .env")

    temperature = float(getenv("DEEPSEEK_TEMPERATURE", "0.3"))
    model_default = (
        "mimo-v2.5-pro"
        if provider_prefix == "MIMO"
        else "deepseek-v4-flash"
    )
    raw_model = getenv(f"{provider_prefix}_MODEL", model_default)
    model = MODEL_ALIASES.get(raw_model, raw_model)
    experiment_model = getenv("DEEPSEEK_EXPERIMENT_MODEL", "deepseek-chat").strip()
    if not experiment_model:
        raise RuntimeError("Invalid DEEPSEEK_EXPERIMENT_MODEL: expected a model name")
    max_retries = int(getenv("DEEPSEEK_MAX_RETRIES", "1"))
    if max_retries < 0:
        raise RuntimeError("Invalid DEEPSEEK_MAX_RETRIES: expected a nonnegative integer")
    retry_delay = float(getenv("DEEPSEEK_RETRY_DELAY", "1.0"))
    tool_timeout = int(getenv("TOOL_TIMEOUT", "30"))
    sandbox_memory_mb = int(getenv("SANDBOX_MEMORY_MB", "512"))
    max_tokens = int(getenv("DEEPSEEK_MAX_TOKENS", "0"))
    model_request_timeout = float(getenv("LLM_REQUEST_TIMEOUT", "120"))
    if model_request_timeout <= 0:
        raise RuntimeError("Invalid LLM_REQUEST_TIMEOUT: expected a positive number")
    model_strategist_timeout = float(getenv("MODEL_STRATEGIST_TIMEOUT", "600"))
    if model_strategist_timeout <= 0:
        raise RuntimeError("Invalid MODEL_STRATEGIST_TIMEOUT: expected a positive number")
    subagent_task_timeout = float(getenv("SUBAGENT_TASK_TIMEOUT", "1800"))
    if subagent_task_timeout <= 0:
        raise RuntimeError("Invalid SUBAGENT_TASK_TIMEOUT: expected a positive number")

    agent_configs: dict[str, AgentConfig] = {}
    for role in ["data_engineer", "modeler", "programmer", "code_debugger", "writer", "reviewer", "synthesizer"]:
        temp_key = f"DEEPSEEK_{role.upper()}_TEMPERATURE"
        tokens_key = f"DEEPSEEK_{role.upper()}_MAX_TOKENS"
        if temp_key in config_env or tokens_key in config_env:
            agent_configs[role] = AgentConfig(
                role=role,
                temperature=float(getenv(temp_key, "0.3")),
                max_tokens=int(getenv(tokens_key, "0")),
            )

    embedding_api_key = getenv("EMBEDDING_API_KEY", api_key)
    vision_model = getenv("MIMO_VISION_MODEL") or getenv("MIMO_MODEL") or "mimo-v2.5-pro"
    deepagent_native_runtime = _strict_boolean_env(
        "DEEPAGENT_NATIVE_RUNTIME",
        default=False,
        environ=config_env,
    )
    knowledge_rag_enabled = getenv("KNOWLEDGE_RAG_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    knowledge_root = Path(
        getenv("KNOWLEDGE_ROOT", str(APP_ROOT / "knowledge_base"))
    ).expanduser()
    knowledge_index_root = Path(
        getenv("KNOWLEDGE_INDEX_ROOT", str(knowledge_root / "indexes"))
    ).expanduser()

    return Settings(
        api_key=api_key,
        api_base=getenv(f"{provider_prefix}_API_BASE") or None,
        model=model,
        experiment_model=experiment_model,
        temperature=temperature,
        vision_provider=vision_provider,
        vision_api_key=getenv("MIMO_API_KEY"),
        vision_api_base=getenv("MIMO_API_BASE") or None,
        vision_model=vision_model,
        text_agent_provider=text_agent_provider,
        llm_provider=text_agent_provider,
        max_retries=max_retries,
        retry_delay=retry_delay,
        tool_timeout=tool_timeout,
        sandbox_memory_mb=sandbox_memory_mb,
        max_tokens=max_tokens,
        model_request_timeout=model_request_timeout,
        model_strategist_timeout=model_strategist_timeout,
        subagent_task_timeout=subagent_task_timeout,
        agent_configs=agent_configs,
        embedding_api_key=embedding_api_key,
        deepagent_native_runtime=deepagent_native_runtime,
        knowledge_rag_enabled=knowledge_rag_enabled,
        knowledge_root=knowledge_root,
        knowledge_index_root=knowledge_index_root,
    )
