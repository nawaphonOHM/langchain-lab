import os
import typing

import httpx
import langchain.tools
import langchain_core.tools
import markdownify
import tavily


class SearchTool:
    def __init__(self) -> None:
        self.tavily_client = tavily.TavilyClient(
            api_key=os.getenv("TAVILY_API_KEY")
        )

        self.headers = {
            "User-Agent": " ".join(
                [
                    "Mozilla/5.0",
                    "(X11; Linux x86_64)",
                    "AppleWebKit/537.36",
                    "(KHTML, like Gecko)",
                    "Chrome/159.0.0.0 Safari/537.36",
                ]
            )
        }
        self.tavily_search = langchain.tools.tool(
            self._tavily_search,
            parse_docstring=True,
        )

    def fetch_webpage_content(self, url: str, timeout: float = 10.0) -> str:
        """Fetch webpage and convert HTML to Markdown."""

        try:
            response = httpx.get(
                url=url, headers=self.headers, timeout=timeout
            )
            response.raise_for_status()
            return markdownify.markdownify(response.text)
        except Exception as e:
            return f"Error fetching webpage: {e}"

    def _tavily_search(
        self,
        query: str,
        max_results: typing.Annotated[
            int, langchain_core.tools.InjectedToolArg
        ] = 1,
        topic: typing.Annotated[
            typing.Literal["general", "news", "finance"],
            langchain_core.tools.InjectedToolArg,
        ] = "general",
    ) -> str:
        """Search the web for information on a given query.

        Uses tavily to discover relevant URLs, then fetches and returns full
        webpage content as Markdown.

        Args:
            query: Search query to execute
            max_results: Maximum number of results to return
            topic: Topic filter - 'general', 'news', or 'finance'

        Returns:
            Formatted search results with full webpage content
        """

        search_results = typing.cast(
            dict[typing.Literal["results"], typing.Any],
            self.tavily_client.search(
                query=query, max_results=max_results, topic=topic
            ),
        )
        result_texts = []
        for result in typing.cast(
            dict[dict[typing.Literal["url", "title"], str], typing.Any],
            search_results.get("results", []),
        ):
            url = result.get("url") or ""
            title = result.get("title")
            content = self.fetch_webpage_content(url)
            result_texts.append(
                f"## {title}\n**URL:** {url}\n\n{content}\n---"
            )

        return (
            f"Found {len(result_texts)} result(s) for '{query}':\n\n"
            + "\n".join(result_texts)
        )
