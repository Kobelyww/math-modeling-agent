from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from agent_app.config import Settings
from agent_app.deepagent.native_contracts import Capability
from agent_app.deepagent.native_models import CapabilityModelRouter
from agent_app.llm import NativeChatDeepSeek
from agent_app.runtime.database import RuntimeDatabase
from agent_app.runtime.event_ledger import EventLedger
from langchain_deepseek import ChatDeepSeek


class FakeModel:
    def __init__(self, name: str) -> None:
        self.name = name


def _router(
    *,
    deepseek_factory=None,
    experiment_factory=None,
    mimo_factory=None,
    event_ledger=None,
) -> CapabilityModelRouter:
    return CapabilityModelRouter(
        deepseek_factory=deepseek_factory or (lambda: FakeModel("deepseek")),
        deepseek_model="deepseek-v4-pro",
        experiment_factory=experiment_factory,
        experiment_model="deepseek-chat" if experiment_factory is not None else None,
        mimo_factory=mimo_factory,
        mimo_model="mimo-v2.5-pro" if mimo_factory is not None else None,
        event_ledger=event_ledger,
        run_id="run_routes" if event_ledger is not None else None,
    )


@pytest.mark.parametrize(
    "capability",
    [Capability.VISION_RECONSTRUCTION],
)
def test_visual_capability_routes_to_configured_mimo(capability):
    mimo = FakeModel("mimo")
    router = _router(mimo_factory=lambda: mimo)

    route = router.resolve(capability)

    assert route.model is mimo
    assert route.provider == "mimo"
    assert route.model_name == "mimo-v2.5-pro"
    assert route.capability is capability
    assert route.fallback_reason is None


@pytest.mark.parametrize(
    "capability",
    [
        Capability.ORCHESTRATION,
        Capability.MATHEMATICAL_REASONING,
        Capability.EXPERIMENT_EXECUTION,
        Capability.PAPER_WRITING,
        Capability.REVIEW,
        Capability.ONLINE_RETRIEVAL,
    ],
)
def test_reasoning_and_writing_capabilities_route_to_deepseek(capability):
    deepseek = FakeModel("deepseek")
    router = _router(
        deepseek_factory=lambda: deepseek,
        mimo_factory=lambda: FakeModel("mimo"),
    )

    route = router.resolve(capability)

    assert route.model is deepseek
    assert route.provider == "deepseek"
    assert route.model_name == "deepseek-v4-pro"
    assert route.fallback_reason is None


def test_experiment_execution_routes_to_non_thinking_tool_model():
    reasoning = FakeModel("reasoning")
    experiment = FakeModel("experiment")
    router = _router(
        deepseek_factory=lambda: reasoning,
        experiment_factory=lambda: experiment,
    )

    route = router.resolve(Capability.EXPERIMENT_EXECUTION)

    assert route.model is experiment
    assert route.model_name == "deepseek-chat"
    assert route.provider == "deepseek"


@pytest.mark.parametrize(
    "capability",
    [Capability.VISION_RECONSTRUCTION],
)
def test_missing_mimo_configuration_falls_back_with_explicit_reason(capability):
    router = _router()

    route = router.resolve(capability)

    assert route.provider == "deepseek"
    assert route.model_name == "deepseek-v4-pro"
    assert route.fallback_reason == "mimo_not_configured"


def test_router_does_not_construct_or_probe_models_until_resolve():
    calls = {"deepseek": 0, "mimo": 0}

    def deepseek_factory():
        calls["deepseek"] += 1
        return FakeModel("deepseek")

    def mimo_factory():
        calls["mimo"] += 1
        return FakeModel("mimo")

    router = _router(
        deepseek_factory=deepseek_factory,
        mimo_factory=mimo_factory,
    )
    assert calls == {"deepseek": 0, "mimo": 0}

    router.resolve(Capability.REVIEW)
    router.resolve(Capability.PAPER_WRITING)
    router.resolve(Capability.ONLINE_RETRIEVAL)
    router.resolve(Capability.VISION_RECONSTRUCTION)

    assert calls == {"deepseek": 1, "mimo": 1}


def test_mimo_runtime_failure_is_not_silently_routed_to_deepseek():
    calls = {"deepseek": 0}

    def deepseek_factory():
        calls["deepseek"] += 1
        return FakeModel("deepseek")

    def failing_mimo_factory():
        raise RuntimeError("provider unavailable")

    router = _router(
        deepseek_factory=deepseek_factory,
        mimo_factory=failing_mimo_factory,
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        router.resolve(Capability.VISION_RECONSTRUCTION)

    assert calls["deepseek"] == 0


def test_route_event_contains_only_safe_model_metadata(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    ledger = EventLedger(database)
    router = _router(
        mimo_factory=lambda: FakeModel("mimo"),
        event_ledger=ledger,
    )

    route = router.resolve(Capability.ONLINE_RETRIEVAL)
    event = ledger.list_after("run_routes")[-1]

    assert event.event_type == "model.route_selected"
    assert event.actor_id == "capability_model_router"
    assert event.payload == route.safe_metadata()
    assert event.payload == {
        "capability": "online_retrieval",
        "provider": "deepseek",
        "model": "deepseek-v4-pro",
    }
    serialized = repr(event.payload).lower()
    assert "api_key" not in serialized
    assert "base_url" not in serialized
    assert "api base" not in serialized


def test_fallback_event_records_reason_without_configuration_values(tmp_path):
    database = RuntimeDatabase(tmp_path / "runtime.sqlite3")
    database.initialize()
    ledger = EventLedger(database)
    router = _router(event_ledger=ledger)

    router.resolve(Capability.VISION_RECONSTRUCTION)
    event = ledger.list_after("run_routes")[-1]

    assert event.payload == {
        "capability": "vision_reconstruction",
        "provider": "deepseek",
        "model": "deepseek-v4-pro",
        "fallback_reason": "mimo_not_configured",
    }


def test_resolved_route_is_immutable():
    route = _router().resolve(Capability.REVIEW)

    with pytest.raises(FrozenInstanceError):
        route.provider = "mimo"


def test_production_factory_uses_openai_compatible_mimo_configuration(monkeypatch):
    captured = {}
    deepseek = FakeModel("deepseek")

    class FakeChatOpenAI(FakeModel):
        def __init__(self, **kwargs):
            super().__init__("mimo")
            captured.update(kwargs)

    monkeypatch.setattr(
        "agent_app.deepagent.native_models.ChatOpenAI",
        FakeChatOpenAI,
    )
    monkeypatch.setattr(
        "agent_app.deepagent.native_models.create_native_llm",
        lambda settings: deepseek,
    )
    settings = Settings(
        api_key="deepseek-test-key",
        api_base="https://deepseek.example.test/v1",
        model="deepseek-v4-pro",
        temperature=0.2,
        max_retries=4,
        model_request_timeout=17.5,
        model_strategist_timeout=245.0,
        subagent_task_timeout=735.0,
        max_tokens=4096,
        vision_api_key="mimo-test-key",
        vision_api_base="https://mimo.example.test/v1",
        vision_model="mimo-v2.5-pro",
        text_agent_provider="deepseek",
    )

    router = CapabilityModelRouter.from_settings(settings)
    assert router.model_request_timeout == 17.5
    assert router.model_strategist_timeout == 245.0
    assert router.subagent_task_timeout == 735.0
    assert router.resolve(Capability.ORCHESTRATION).model is deepseek
    assert router.resolve(Capability.VISION_RECONSTRUCTION).model.name == "mimo"

    assert captured == {
        "api_key": "mimo-test-key",
        "base_url": "https://mimo.example.test/v1",
        "max_completion_tokens": 4096,
        "max_retries": 4,
        "model": "mimo-v2.5-pro",
        "request_timeout": 17.5,
        "temperature": 0.2,
    }


def test_production_factory_treats_missing_mimo_key_as_unconfigured(monkeypatch):
    deepseek = FakeModel("deepseek")
    monkeypatch.setattr(
        "agent_app.deepagent.native_models.create_native_llm",
        lambda settings: deepseek,
    )
    settings = Settings(
        api_key="deepseek-test-key",
        api_base=None,
        model="deepseek-v4-pro",
        temperature=0.2,
        vision_api_key=None,
        vision_api_base="https://mimo.example.test/v1",
        vision_model="mimo-v2.5-pro",
        text_agent_provider="deepseek",
    )

    route = CapabilityModelRouter.from_settings(settings).resolve(
        Capability.ONLINE_RETRIEVAL
    )

    assert route.model is deepseek
    assert route.fallback_reason is None


def test_native_deepseek_adapter_omits_unsupported_forced_tool_choice(monkeypatch):
    captured = {}
    sentinel = object()

    def fake_bind_tools(self, tools, **kwargs):
        del self
        captured["tools"] = tools
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(ChatDeepSeek, "bind_tools", fake_bind_tools)
    model = NativeChatDeepSeek(
        model="deepseek-v4-pro",
        api_key="test-key",
        api_base="https://deepseek.example.test/v1",
    )

    result = model.bind_tools([{"name": "finish"}], tool_choice="any")

    assert result is sentinel
    assert captured["tool_choice"] is None


def test_native_router_rejects_non_deepseek_text_configuration():
    settings = Settings(
        api_key="mimo-test-key",
        api_base="https://mimo.example.test/v1",
        model="mimo-v2.5-pro",
        temperature=0.2,
        text_agent_provider="mimo",
    )

    with pytest.raises(ValueError, match="DeepSeek"):
        CapabilityModelRouter.from_settings(settings)
