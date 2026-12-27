import contextlib
import datetime
import importlib
import pathlib
import sys
from unittest.mock import Mock, sentinel

import pytest
from langchain_core.messages import HumanMessage

_DEEP_RESEARCH_MODULES = (
    "langchain_cli.deep_research",
    "langchain_cli.deep_research.main",
    "langchain_cli.deep_research.tools",
    "langchain_cli.deep_research.tools.search",
)
_MISSING = object()


@contextlib.contextmanager
def fresh_deep_research_import_state():
    cli_package = importlib.import_module("langchain_cli")
    previous_modules = {
        name: sys.modules.get(name, _MISSING)
        for name in _DEEP_RESEARCH_MODULES
    }
    previous_package_attribute = getattr(
        cli_package, "deep_research", _MISSING
    )

    for name in reversed(_DEEP_RESEARCH_MODULES):
        sys.modules.pop(name, None)
    if previous_package_attribute is not _MISSING:
        delattr(cli_package, "deep_research")

    try:
        yield
    finally:
        for name in reversed(_DEEP_RESEARCH_MODULES):
            sys.modules.pop(name, None)
        for name, module in previous_modules.items():
            if module is not _MISSING:
                sys.modules[name] = module
        if previous_package_attribute is not _MISSING:
            cli_package.deep_research = previous_package_attribute
        elif hasattr(cli_package, "deep_research"):
            delattr(cli_package, "deep_research")


@pytest.fixture
def isolated_research_main(monkeypatch):
    with fresh_deep_research_import_state():
        with monkeypatch.context() as isolated_patch:
            langchain_tools = importlib.import_module("langchain.tools")

            def identity_tool(*args, **kwargs):
                if args and callable(args[0]):
                    return args[0]
                return lambda function: function

            isolated_patch.setattr(langchain_tools, "tool", identity_tool)
            yield importlib.import_module(
                "langchain_cli.deep_research.main"
            )


def write_instruction_files(directory):
    (directory / "RESEARCH_WORKFKOW_INSTRUCTIONS.md").write_text(
        "Workflow instructions", encoding="utf-8"
    )
    (directory / "SUBAGENT_DELEGATION_INSTRUCTIONS.md").write_text(
        "Limits: {max_concurrent_research_units}/{max_researcher_iterations}",
        encoding="utf-8",
    )
    (directory / "RESEARCHER_INSTRUCTIONS.md").write_text(
        "Research date: {date}", encoding="utf-8"
    )


def freeze_research_date(monkeypatch, research_main, date):
    class FrozenDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(*date)

    monkeypatch.setattr(
        research_main.datetime, "datetime", FrozenDateTime
    )


def test_instruction_helpers_read_and_format_local_files(
    monkeypatch, tmp_path, isolated_research_main
):
    write_instruction_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    freeze_research_date(
        monkeypatch, isolated_research_main, (2031, 4, 5)
    )

    assert (
        isolated_research_main.get_research_workflow_instructions()
        == "Workflow instructions"
    )
    assert (
        isolated_research_main.get_subagent_delegation_instructions(3, 7)
        == "Limits: 3/7"
    )
    assert (
        isolated_research_main.get_researcher_instructions()
        == "Research date: 2031-04-05"
    )


def test_instruction_helpers_return_empty_strings_when_files_are_missing(
    monkeypatch, tmp_path, isolated_research_main
):
    monkeypatch.setattr(
        isolated_research_main, "__file__", str(tmp_path / "main.py")
    )
    monkeypatch.chdir(tmp_path)

    assert isolated_research_main.get_research_workflow_instructions() == ""
    assert (
        isolated_research_main.get_subagent_delegation_instructions(1, 2)
        == ""
    )
    assert isolated_research_main.get_researcher_instructions() == ""


def test_bundled_instructions_load_from_another_working_directory(
    monkeypatch, tmp_path, isolated_research_main
):
    research_main = isolated_research_main
    instruction_directory = (
        pathlib.Path(research_main.__file__).resolve().parent
    )
    expected_workflow = (
        instruction_directory / "RESEARCH_WORKFKOW_INSTRUCTIONS.md"
    ).read_text(encoding="utf-8")
    expected_delegation = (
        instruction_directory / "SUBAGENT_DELEGATION_INSTRUCTIONS.md"
    ).read_text(encoding="utf-8").format(
        max_concurrent_research_units=3,
        max_researcher_iterations=4,
    )
    expected_researcher = (
        instruction_directory / "RESEARCHER_INSTRUCTIONS.md"
    ).read_text(encoding="utf-8").format(date="2031-04-05")
    monkeypatch.chdir(tmp_path)
    freeze_research_date(monkeypatch, research_main, (2031, 4, 5))

    assert (
        research_main.get_research_workflow_instructions(),
        research_main.get_subagent_delegation_instructions(3, 4),
        research_main.get_researcher_instructions(),
    ) == (
        expected_workflow,
        expected_delegation,
        expected_researcher,
    )


@pytest.mark.parametrize(
    ("environment", "expected_limits"),
    [
        ({}, "Limits: 0/0"),
        (
            {
                "MAX_CONCURRENT_RESEARCH_UNITS": "3",
                "MAX_RESEARCHER_ITERATIONS": "7",
            },
            "Limits: 3/7",
        ),
    ],
)
def test_deep_research_main_builds_agent_with_configured_components(
    monkeypatch,
    tmp_path,
    isolated_research_main,
    environment,
    expected_limits,
):
    research_main = isolated_research_main
    write_instruction_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    for name in (
        "MAX_CONCURRENT_RESEARCH_UNITS",
        "MAX_RESEARCHER_ITERATIONS",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    freeze_research_date(monkeypatch, research_main, (2031, 4, 5))

    search_tool = Mock()
    search_tool.tavily_search = sentinel.search_tool
    search_tool_factory = Mock(return_value=search_tool)
    model_builder = Mock(return_value=sentinel.model)
    agent_factory = Mock(return_value=sentinel.agent)
    middleware_factory = Mock(return_value=sentinel.middleware)
    monkeypatch.setattr(
        research_main.langchain_cli.deep_research.tools,
        "SearchTool",
        search_tool_factory,
    )
    monkeypatch.setattr(
        research_main.langchain_cli.model_provider, "build", model_builder
    )
    monkeypatch.setattr(
        research_main.deepagents, "create_deep_agent", agent_factory
    )
    monkeypatch.setattr(
        research_main.langchain.agents.middleware,
        "TodoListMiddleware",
        middleware_factory,
    )

    deep_research = research_main.DeepResearchMain()

    assert deep_research.agent is sentinel.agent
    search_tool_factory.assert_called_once_with()
    model_builder.assert_called_once_with()
    middleware_factory.assert_called_once_with()
    agent_factory.assert_called_once_with(
        model=sentinel.model,
        tools=[sentinel.search_tool],
        system_prompt=(
            "Workflow instructions\n\n"
            + "=" * 80
            + f"\n\n{expected_limits}"
        ),
        subagents=[
            {
                "name": "research_sub_agent",
                "description": (
                    "Delegate research to the sub-agent. Give one topic at a "
                    "time."
                ),
                "system_prompt": "Research date: 2031-04-05",
                "tools": [sentinel.search_tool],
            }
        ],
        middleware=[sentinel.middleware],
    )


def test_run_invokes_agent_with_a_human_message(isolated_research_main):
    deep_research = object.__new__(isolated_research_main.DeepResearchMain)
    deep_research.agent = Mock()
    deep_research.agent.invoke.return_value = sentinel.research_result

    result = deep_research.run("Research question")

    assert result is sentinel.research_result
    deep_research.agent.invoke.assert_called_once()
    invocation = deep_research.agent.invoke.call_args.args[0]
    assert list(invocation) == ["messages"]
    assert len(invocation["messages"]) == 1
    assert isinstance(invocation["messages"][0], HumanMessage)
    assert invocation["messages"][0].content == "Research question"


def test_deep_research_package_imports_without_test_substitutions():
    with fresh_deep_research_import_state():
        package = importlib.import_module("langchain_cli.deep_research")

        assert package.DeepResearchMain is not None
