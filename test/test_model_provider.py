from unittest.mock import Mock, sentinel

import pytest

from langchain_cli.model_provider import main as provider
from langchain_cli.model_provider.anthropic import main as anthropic
from langchain_cli.model_provider.aws import main as aws
from langchain_cli.model_provider.google_vertexai_model_garden import (
    main as google,
)
from langchain_cli.model_provider.openai import main as openai

ADAPTERS = {
    "AWS": aws,
    "Anthropic": anthropic,
    "OpenAi": openai,
    "Google_Vertexai_Model_Garden": google,
}


@pytest.mark.parametrize("provider_name", ADAPTERS)
def test_get_model_dispatches_only_to_selected_adapter(
    monkeypatch, provider_name
):
    monkeypatch.setenv("MODEL_PROVIDER", provider_name)
    adapter_gets = {
        name: Mock(return_value=sentinel.model) for name in ADAPTERS
    }
    for name, adapter in ADAPTERS.items():
        monkeypatch.setattr(adapter, "get", adapter_gets[name])

    assert provider.get_model() is sentinel.model

    for name, adapter_get in adapter_gets.items():
        if name == provider_name:
            adapter_get.assert_called_once_with()
        else:
            adapter_get.assert_not_called()


@pytest.mark.parametrize(
    "provider_name",
    [
        None,
        "",
        "unknown",
        "aws",
        "anthropic",
        "OpenAI",
        "Google_VertexAI_Model_Garden",
    ],
)
def test_get_model_rejects_missing_or_invalid_provider(
    monkeypatch, provider_name
):
    if provider_name is None:
        monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("MODEL_PROVIDER", provider_name)

    adapter_gets = {name: Mock() for name in ADAPTERS}
    for name, adapter in ADAPTERS.items():
        monkeypatch.setattr(adapter, "get", adapter_gets[name])

    with pytest.raises(ValueError) as exc_info:
        provider.get_model()

    assert str(exc_info.value) == "Invalid MODEL_PROVIDER"
    for adapter_get in adapter_gets.values():
        adapter_get.assert_not_called()


@pytest.mark.parametrize("provider_name", ADAPTERS)
def test_get_model_propagates_adapter_exception(
    monkeypatch, provider_name
):
    monkeypatch.setenv("MODEL_PROVIDER", provider_name)
    error = RuntimeError("adapter failed")
    adapter_gets = {
        name: Mock(side_effect=error) for name in ADAPTERS
    }
    for name, adapter in ADAPTERS.items():
        monkeypatch.setattr(adapter, "get", adapter_gets[name])

    with pytest.raises(RuntimeError) as exc_info:
        provider.get_model()

    assert exc_info.value is error
    for name, adapter_get in adapter_gets.items():
        if name == provider_name:
            adapter_get.assert_called_once_with()
        else:
            adapter_get.assert_not_called()


def test_build_passes_model_to_agent_constructor_and_returns_agent(
    monkeypatch,
):
    model = sentinel.model
    agent = sentinel.agent
    get_model = Mock(return_value=model)
    create_deep_agent = Mock(return_value=agent)
    monkeypatch.setattr(provider, "get_model", get_model)
    monkeypatch.setattr(
        provider.deepagents, "create_deep_agent", create_deep_agent
    )

    assert provider.build() is agent

    get_model.assert_called_once_with()
    create_deep_agent.assert_called_once_with(model=model)


def test_build_propagates_model_selection_failure_without_creating_agent(
    monkeypatch,
):
    error = ValueError("Invalid MODEL_PROVIDER")
    get_model = Mock(side_effect=error)
    create_deep_agent = Mock()
    monkeypatch.setattr(provider, "get_model", get_model)
    monkeypatch.setattr(
        provider.deepagents, "create_deep_agent", create_deep_agent
    )

    with pytest.raises(ValueError) as exc_info:
        provider.build()

    assert exc_info.value is error
    get_model.assert_called_once_with()
    create_deep_agent.assert_not_called()
