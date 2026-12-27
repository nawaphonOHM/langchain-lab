import contextlib
import importlib
import sys
import types
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage

_CLI_MODULES = (
    "langchain_cli.langchain_cli_application",
    "langchain_cli.deep_research",
)
_MISSING = object()
_SAMPLE_QUERY = (
    "What are the main differences between RAG and fine-tuning for LLM "
    "applications?"
)


@contextlib.contextmanager
def fresh_cli_import_state():
    cli_package = importlib.import_module("langchain_cli")
    previous_modules = {
        name: sys.modules.get(name, _MISSING) for name in _CLI_MODULES
    }
    previous_app_attribute = getattr(
        cli_package, "langchain_cli_application", _MISSING
    )
    previous_deep_research_attribute = getattr(
        cli_package, "deep_research", _MISSING
    )

    for name in _CLI_MODULES:
        sys.modules.pop(name, None)
    if previous_app_attribute is not _MISSING:
        delattr(cli_package, "langchain_cli_application")
    if previous_deep_research_attribute is not _MISSING:
        delattr(cli_package, "deep_research")

    try:
        yield
    finally:
        for name in _CLI_MODULES:
            sys.modules.pop(name, None)
        for name, module in previous_modules.items():
            if module is not _MISSING:
                sys.modules[name] = module
        if previous_app_attribute is not _MISSING:
            cli_package.langchain_cli_application = previous_app_attribute
        elif hasattr(cli_package, "langchain_cli_application"):
            delattr(cli_package, "langchain_cli_application")
        if previous_deep_research_attribute is not _MISSING:
            cli_package.deep_research = previous_deep_research_attribute
        elif hasattr(cli_package, "deep_research"):
            delattr(cli_package, "deep_research")


@pytest.fixture
def cli_context(monkeypatch):
    with fresh_cli_import_state():
        deep_research_stub = types.ModuleType(
            "langchain_cli.deep_research"
        )
        research_runner = Mock()
        deep_research_factory = Mock(return_value=research_runner)
        deep_research_stub.DeepResearchMain = deep_research_factory
        cli_package = importlib.import_module("langchain_cli")
        sys.modules["langchain_cli.deep_research"] = deep_research_stub
        cli_package.deep_research = deep_research_stub
        application = importlib.import_module(
            "langchain_cli.langchain_cli_application"
        )

        yield application, deep_research_factory, research_runner


def test_main_loads_dotenv_and_runs_sample_query(
    monkeypatch, capsys, cli_context
):
    application, deep_research_factory, research_runner = cli_context
    research_runner.run.return_value = {"messages": []}
    load_dotenv = Mock()
    monkeypatch.setattr(application.dotenv, "load_dotenv", load_dotenv)

    application.main()

    load_dotenv.assert_called_once_with()
    deep_research_factory.assert_called_once_with()
    research_runner.run.assert_called_once_with(message=_SAMPLE_QUERY)
    assert capsys.readouterr().out == "load .env...\nload .env...Done\n"


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage(content="Research answer"),
        {"content": "Research answer"},
    ],
    ids=["message-object", "message-dictionary"],
)
def test_main_prints_content_for_object_and_dictionary_messages(
    capsys, cli_context, message
):
    application, _, research_runner = cli_context
    research_runner.run.return_value = {"messages": [message]}

    application.main()

    assert capsys.readouterr().out == (
        "load .env...\nload .env...Done\nResearch answer\n"
    )


def test_main_handles_an_empty_result(capsys, cli_context):
    application, _, research_runner = cli_context
    research_runner.run.return_value = {}

    application.main()

    assert capsys.readouterr().out == "load .env...\nload .env...Done\n"


def test_cli_imports_without_test_substitutions():
    with fresh_cli_import_state():
        application = importlib.import_module(
            "langchain_cli.langchain_cli_application"
        )

        assert application.main is not None
