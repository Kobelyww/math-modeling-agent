from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

from langchain_openai import ChatOpenAI

from agent_app.config import Settings
from agent_app.deepagent.native_contracts import Capability
from agent_app.llm import create_native_llm
from agent_app.runtime.contracts import NewRunEvent
from agent_app.runtime.event_ledger import EventLedger


DEFAULT_MIMO_API_BASE = "https://api.xiaomimimo.com/v1"
ModelProvider = Literal["deepseek", "mimo"]
ModelFactory = Callable[[], Any]

_MIMO_CAPABILITIES = frozenset(
    {
        Capability.VISION_RECONSTRUCTION,
    }
)


@dataclass(frozen=True)
class ResolvedModelRoute:
    capability: Capability
    provider: ModelProvider
    model_name: str
    model: Any
    fallback_reason: str | None = None

    def safe_metadata(self) -> dict[str, str]:
        metadata = {
            "capability": self.capability.value,
            "provider": self.provider,
            "model": self.model_name,
        }
        if self.fallback_reason is not None:
            metadata["fallback_reason"] = self.fallback_reason
        return metadata


class CapabilityModelRouter:
    def __init__(
        self,
        *,
        deepseek_factory: ModelFactory,
        deepseek_model: str,
        experiment_factory: ModelFactory | None = None,
        experiment_model: str | None = None,
        mimo_factory: ModelFactory | None = None,
        mimo_model: str | None = None,
        event_ledger: EventLedger | None = None,
        run_id: str | None = None,
        model_request_timeout: float = 120.0,
        model_strategist_timeout: float = 600.0,
        subagent_task_timeout: float = 1800.0,
    ) -> None:
        if not callable(deepseek_factory):
            raise TypeError("deepseek_factory must be callable")
        if not isinstance(deepseek_model, str) or not deepseek_model.strip():
            raise ValueError("deepseek_model must be nonblank")
        if (experiment_factory is None) != (experiment_model is None):
            raise ValueError(
                "experiment_factory and experiment_model must be configured together"
            )
        if experiment_factory is not None and not callable(experiment_factory):
            raise TypeError("experiment_factory must be callable")
        if experiment_model is not None and not experiment_model.strip():
            raise ValueError("experiment_model must be nonblank when configured")
        if (mimo_factory is None) != (mimo_model is None):
            raise ValueError("mimo_factory and mimo_model must be configured together")
        if mimo_factory is not None and not callable(mimo_factory):
            raise TypeError("mimo_factory must be callable")
        if mimo_model is not None and not mimo_model.strip():
            raise ValueError("mimo_model must be nonblank when configured")
        if (event_ledger is None) != (run_id is None):
            raise ValueError("event_ledger and run_id must be configured together")
        if run_id is not None and not run_id.strip():
            raise ValueError("run_id must be nonblank")
        if (
            isinstance(model_request_timeout, bool)
            or not isinstance(model_request_timeout, (int, float))
            or model_request_timeout <= 0
        ):
            raise ValueError("model_request_timeout must be positive")
        if (
            isinstance(model_strategist_timeout, bool)
            or not isinstance(model_strategist_timeout, (int, float))
            or model_strategist_timeout <= 0
        ):
            raise ValueError("model_strategist_timeout must be positive")
        if (
            isinstance(subagent_task_timeout, bool)
            or not isinstance(subagent_task_timeout, (int, float))
            or subagent_task_timeout <= 0
        ):
            raise ValueError("subagent_task_timeout must be positive")

        self._deepseek_factory = deepseek_factory
        self._deepseek_model_name = deepseek_model.strip()
        self._experiment_factory = experiment_factory
        self._experiment_model_name = (
            experiment_model.strip() if experiment_model is not None else None
        )
        self._mimo_factory = mimo_factory
        self._mimo_model_name = mimo_model.strip() if mimo_model is not None else None
        self._event_ledger = event_ledger
        self._run_id = run_id
        self.model_request_timeout = float(model_request_timeout)
        self.model_strategist_timeout = float(model_strategist_timeout)
        self.subagent_task_timeout = float(subagent_task_timeout)
        self._deepseek_model: Any | None = None
        self._experiment_model: Any | None = None
        self._mimo_model: Any | None = None
        self._deepseek_lock = Lock()
        self._experiment_lock = Lock()
        self._mimo_lock = Lock()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        event_ledger: EventLedger | None = None,
        run_id: str | None = None,
    ) -> CapabilityModelRouter:
        if settings.text_agent_provider != "deepseek":
            raise ValueError(
                "native reasoning routes require a DeepSeek text configuration"
            )

        mimo_factory: ModelFactory | None = None
        mimo_model: str | None = None
        if settings.vision_api_key:
            mimo_model = settings.vision_model

            def create_mimo() -> ChatOpenAI:
                kwargs: dict[str, Any] = {
                    "api_key": settings.vision_api_key,
                    "base_url": settings.vision_api_base or DEFAULT_MIMO_API_BASE,
                    "max_retries": settings.max_retries,
                    "model": settings.vision_model,
                    "request_timeout": settings.model_request_timeout,
                    "temperature": settings.temperature,
                }
                if settings.max_tokens:
                    kwargs["max_completion_tokens"] = settings.max_tokens
                return ChatOpenAI(**kwargs)

            mimo_factory = create_mimo

        return cls(
            deepseek_factory=lambda: create_native_llm(settings),
            deepseek_model=settings.model,
            experiment_factory=lambda: create_native_llm(
                settings,
                model=settings.experiment_model,
            ),
            experiment_model=settings.experiment_model,
            mimo_factory=mimo_factory,
            mimo_model=mimo_model,
            event_ledger=event_ledger,
            run_id=run_id,
            model_request_timeout=settings.model_request_timeout,
            model_strategist_timeout=settings.model_strategist_timeout,
            subagent_task_timeout=settings.subagent_task_timeout,
        )

    def resolve(self, capability: Capability | str) -> ResolvedModelRoute:
        resolved_capability = Capability(capability)
        if resolved_capability in _MIMO_CAPABILITIES and self._mimo_factory is not None:
            route = ResolvedModelRoute(
                capability=resolved_capability,
                provider="mimo",
                model_name=self._mimo_model_name or "",
                model=self._get_mimo_model(),
            )
        elif resolved_capability in _MIMO_CAPABILITIES:
            route = ResolvedModelRoute(
                capability=resolved_capability,
                provider="deepseek",
                model_name=self._deepseek_model_name,
                model=self._get_deepseek_model(),
                fallback_reason="mimo_not_configured",
            )
        elif (
            resolved_capability is Capability.EXPERIMENT_EXECUTION
            and self._experiment_factory is not None
        ):
            route = ResolvedModelRoute(
                capability=resolved_capability,
                provider="deepseek",
                model_name=self._experiment_model_name or "",
                model=self._get_experiment_model(),
            )
        else:
            route = ResolvedModelRoute(
                capability=resolved_capability,
                provider="deepseek",
                model_name=self._deepseek_model_name,
                model=self._get_deepseek_model(),
            )
        self._record_route(route)
        return route

    def _get_deepseek_model(self) -> Any:
        if self._deepseek_model is None:
            with self._deepseek_lock:
                if self._deepseek_model is None:
                    self._deepseek_model = self._deepseek_factory()
        return self._deepseek_model

    def _get_mimo_model(self) -> Any:
        if self._mimo_model is None:
            with self._mimo_lock:
                if self._mimo_model is None:
                    if self._mimo_factory is None:
                        raise RuntimeError("Mimo model factory is not configured")
                    self._mimo_model = self._mimo_factory()
        return self._mimo_model

    def _get_experiment_model(self) -> Any:
        if self._experiment_model is None:
            with self._experiment_lock:
                if self._experiment_model is None:
                    if self._experiment_factory is None:
                        raise RuntimeError("experiment model factory is not configured")
                    self._experiment_model = self._experiment_factory()
        return self._experiment_model

    def _record_route(self, route: ResolvedModelRoute) -> None:
        if self._event_ledger is None or self._run_id is None:
            return
        self._event_ledger.append(
            NewRunEvent(
                event_id=f"event_{uuid4().hex}",
                run_id=self._run_id,
                event_type="model.route_selected",
                actor_id="capability_model_router",
                payload=route.safe_metadata(),
            )
        )
