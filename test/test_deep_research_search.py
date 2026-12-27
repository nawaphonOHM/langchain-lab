import contextlib
import importlib
import sys
from unittest.mock import Mock, call

import httpx
import pytest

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
def isolated_search_module(monkeypatch):
    with fresh_deep_research_import_state():
        with monkeypatch.context() as isolated_patch:
            langchain_tools = importlib.import_module("langchain.tools")

            def identity_tool(*args, **kwargs):
                if args and callable(args[0]):
                    return args[0]
                return lambda function: function

            isolated_patch.setattr(langchain_tools, "tool", identity_tool)
            yield importlib.import_module(
                "langchain_cli.deep_research.tools.search"
            )


@pytest.fixture
def search_context(monkeypatch, isolated_search_module):
    tavily_client = Mock()
    tavily_client_factory = Mock(return_value=tavily_client)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(
        isolated_search_module.tavily,
        "TavilyClient",
        tavily_client_factory,
    )

    search_tool = isolated_search_module.SearchTool()

    return (
        isolated_search_module,
        search_tool,
        tavily_client,
        tavily_client_factory,
    )


def test_search_forwards_options_and_formats_multiple_pages(
    monkeypatch, search_context
):
    search_module, search_tool, tavily_client, _ = search_context
    tavily_client.search.return_value = {
        "results": [
            {"url": "https://one.example", "title": "First"},
            {"url": "https://two.example", "title": "Second"},
        ]
    }
    first_response = Mock(text="<p>First HTML</p>")
    second_response = Mock(text="<p>Second HTML</p>")
    http_get = Mock(side_effect=[first_response, second_response])
    markdownify = Mock(side_effect=["First Markdown", "Second Markdown"])
    monkeypatch.setattr(search_module.httpx, "get", http_get)
    monkeypatch.setattr(search_module.markdownify, "markdownify", markdownify)

    result = search_tool.tavily_search(
        query="research topic", max_results=2, topic="news"
    )

    assert result == (
        "Found 2 result(s) for 'research topic':\n\n"
        "## First\n**URL:** https://one.example\n\nFirst Markdown\n---\n"
        "## Second\n**URL:** https://two.example\n\nSecond Markdown\n---"
    )
    tavily_client.search.assert_called_once_with(
        query="research topic", max_results=2, topic="news"
    )
    assert http_get.call_args_list == [
        call(
            url="https://one.example",
            headers=search_tool.headers,
            timeout=10.0,
        ),
        call(
            url="https://two.example",
            headers=search_tool.headers,
            timeout=10.0,
        ),
    ]
    markdownify.assert_has_calls(
        [call("<p>First HTML</p>"), call("<p>Second HTML</p>")]
    )


def test_search_formats_empty_results_without_fetching_pages(
    monkeypatch, search_context
):
    search_module, search_tool, tavily_client, _ = search_context
    tavily_client.search.return_value = {"results": []}
    http_get = Mock()
    monkeypatch.setattr(search_module.httpx, "get", http_get)

    assert search_tool.tavily_search(query="nothing found") == (
        "Found 0 result(s) for 'nothing found':\n\n"
    )
    http_get.assert_not_called()


def test_search_handles_missing_result_fields(monkeypatch, search_context):
    search_module, search_tool, tavily_client, _ = search_context
    tavily_client.search.return_value = {
        "results": [
            {"title": "No URL"},
            {"url": "https://missing-title.example"},
        ]
    }
    response = Mock(text="<p>Page</p>")
    http_get = Mock(return_value=response)
    monkeypatch.setattr(search_module.httpx, "get", http_get)
    monkeypatch.setattr(
        search_module.markdownify, "markdownify", Mock(return_value="Page")
    )

    assert search_tool.tavily_search(query="fields") == (
        "Found 2 result(s) for 'fields':\n\n"
        "## No URL\n**URL:** \n\nPage\n---\n"
        "## None\n**URL:** https://missing-title.example\n\nPage\n---"
    )
    assert [entry.kwargs["url"] for entry in http_get.call_args_list] == [
        "",
        "https://missing-title.example",
    ]


def test_fetch_converts_response_html_to_markdown(monkeypatch, search_context):
    search_module, search_tool, _, _ = search_context
    response = Mock(text="<h1>Research</h1>")
    http_get = Mock(return_value=response)
    converter = Mock(return_value="# Research")
    monkeypatch.setattr(search_module.httpx, "get", http_get)
    monkeypatch.setattr(search_module.markdownify, "markdownify", converter)

    assert search_tool.fetch_webpage_content("https://page.example") == (
        "# Research"
    )
    response.raise_for_status.assert_called_once_with()
    converter.assert_called_once_with("<h1>Research</h1>")


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            httpx.TimeoutException("timed out"),
            "Error fetching webpage: timed out",
        ),
        (
            httpx.HTTPStatusError(
                "503 Service Unavailable",
                request=Mock(),
                response=Mock(),
            ),
            "Error fetching webpage: 503 Service Unavailable",
        ),
    ],
)
def test_fetch_returns_timeout_and_http_error_text(
    monkeypatch, search_context, failure, expected
):
    search_module, search_tool, _, _ = search_context
    if isinstance(failure, httpx.TimeoutException):
        http_get = Mock(side_effect=failure)
    else:
        response = Mock()
        response.raise_for_status.side_effect = failure
        http_get = Mock(return_value=response)
    monkeypatch.setattr(search_module.httpx, "get", http_get)

    assert (
        search_tool.fetch_webpage_content("https://page.example") == expected
    )


def test_search_propagates_tavily_errors(search_context):
    _, search_tool, tavily_client, _ = search_context
    tavily_client.search.side_effect = RuntimeError("Tavily unavailable")

    with pytest.raises(RuntimeError, match="Tavily unavailable"):
        search_tool.tavily_search(query="research topic")


def test_real_decorated_search_tool_invokes_without_network(monkeypatch):
    with fresh_deep_research_import_state():
        search_module = importlib.import_module(
            "langchain_cli.deep_research.tools.search"
        )
        tavily_client = Mock()
        tavily_client.search.return_value = {"results": []}
        tavily_client_factory = Mock(return_value=tavily_client)
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.setattr(
            search_module.tavily,
            "TavilyClient",
            tavily_client_factory,
        )

        search_tool = search_module.SearchTool()
        result = search_tool.tavily_search.invoke(
            {"query": "offline smoke test"}
        )

        assert result == "Found 0 result(s) for 'offline smoke test':\n\n"
        tavily_client_factory.assert_called_once_with(api_key=None)
        tavily_client.search.assert_called_once_with(
            query="offline smoke test", max_results=1, topic="general"
        )
