from unittest.mock import Mock, sentinel

import pytest

from langchain_cli.model_provider.anthropic import main as anthropic
from langchain_cli.model_provider.aws import main as aws
from langchain_cli.model_provider.google_vertexai_model_garden import (
    main as google,
)
from langchain_cli.model_provider.openai import main as openai


@pytest.mark.parametrize(
    (
        "adapter",
        "library_name",
        "constructor_name",
        "model_env",
        "extra_env",
        "expected_kwargs",
    ),
    [
        (
            anthropic,
            "langchain_anthropic",
            "ChatAnthropic",
            "ANTHROPIC_PROVIDED_MODEL",
            {},
            {"model": "configured-model"},
        ),
        (
            aws,
            "langchain_aws",
            "ChatBedrockConverse",
            "AWS_PROVIDED_MODEL",
            {"AWS_REGION": "us-west-2"},
            {"model": "configured-model", "region_name": "us-west-2"},
        ),
        (
            openai,
            "langchain_openai",
            "ChatOpenAI",
            "OPENAI_PROVIDED_MODEL",
            {},
            {"model": "configured-model"},
        ),
    ],
)
def test_required_model_adapters_construct_and_return_client(
    monkeypatch,
    adapter,
    library_name,
    constructor_name,
    model_env,
    extra_env,
    expected_kwargs,
):
    monkeypatch.setenv(model_env, "configured-model")
    for name, value in extra_env.items():
        monkeypatch.setenv(name, value)

    constructor = Mock(return_value=sentinel.model)
    monkeypatch.setattr(
        getattr(adapter, library_name), constructor_name, constructor
    )

    assert adapter.get() is sentinel.model
    constructor.assert_called_once_with(**expected_kwargs)


def test_aws_adapter_passes_none_when_region_is_unset(monkeypatch):
    monkeypatch.setenv("AWS_PROVIDED_MODEL", "configured-model")
    monkeypatch.delenv("AWS_REGION", raising=False)
    constructor = Mock(return_value=sentinel.model)
    monkeypatch.setattr(
        aws.langchain_aws, "ChatBedrockConverse", constructor
    )

    assert aws.get() is sentinel.model
    constructor.assert_called_once_with(
        model="configured-model", region_name=None
    )


@pytest.mark.parametrize(
    ("adapter", "library_name", "constructor_name", "model_env"),
    [
        (
            anthropic,
            "langchain_anthropic",
            "ChatAnthropic",
            "ANTHROPIC_PROVIDED_MODEL",
        ),
        (
            aws,
            "langchain_aws",
            "ChatBedrockConverse",
            "AWS_PROVIDED_MODEL",
        ),
        (
            openai,
            "langchain_openai",
            "ChatOpenAI",
            "OPENAI_PROVIDED_MODEL",
        ),
    ],
)
@pytest.mark.parametrize("model", [None, ""])
def test_required_model_adapters_reject_missing_or_empty_model(
    monkeypatch,
    adapter,
    library_name,
    constructor_name,
    model_env,
    model,
):
    if model is None:
        monkeypatch.delenv(model_env, raising=False)
    else:
        monkeypatch.setenv(model_env, model)

    constructor = Mock()
    monkeypatch.setattr(
        getattr(adapter, library_name), constructor_name, constructor
    )

    with pytest.raises(ValueError) as exc_info:
        adapter.get()

    assert str(exc_info.value) == f"{model_env} is required"
    constructor.assert_not_called()


@pytest.mark.parametrize(
    "environment",
    [
        {
            "GCP_PROJECT_ID": "project-id",
            "GCP_REGION_AND_ZONE": "us-central1-a",
            "VERTEXAI_MODEL_GARDEN_ENDPOINT_ID": "endpoint-id",
        },
        {},
        {
            "GCP_PROJECT_ID": "project-id",
            "VERTEXAI_MODEL_GARDEN_ENDPOINT_ID": "endpoint-id",
        },
    ],
)
def test_google_adapter_forwards_configuration_and_wraps_model(
    monkeypatch, environment
):
    environment_names = (
        "GCP_PROJECT_ID",
        "GCP_REGION_AND_ZONE",
        "VERTEXAI_MODEL_GARDEN_ENDPOINT_ID",
    )
    for name in environment_names:
        if name in environment:
            monkeypatch.setenv(name, environment[name])
        else:
            monkeypatch.delenv(name, raising=False)

    vertex_model = sentinel.vertex_model
    chat_model = sentinel.chat_model
    vertex_constructor = Mock(return_value=vertex_model)
    chat_constructor = Mock(return_value=chat_model)
    monkeypatch.setattr(
        google.langchain_google_vertexai,
        "VertexAIModelGarden",
        vertex_constructor,
    )
    monkeypatch.setattr(
        google.langchain_huggingface, "ChatHuggingFace", chat_constructor
    )

    assert google.get() is chat_model
    vertex_constructor.assert_called_once_with(
        project_id=environment.get("GCP_PROJECT_ID"),
        location=environment.get("GCP_REGION_AND_ZONE"),
        endpoint_id=environment.get("VERTEXAI_MODEL_GARDEN_ENDPOINT_ID"),
    )
    chat_constructor.assert_called_once_with(llm=vertex_model)
