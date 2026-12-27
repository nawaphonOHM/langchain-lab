import typing

import dotenv

from langchain_cli import deep_research


def main() -> None:
    print("load .env...")
    dotenv.load_dotenv()
    print("load .env...Done")
    messages: list[typing.Any] = deep_research.DeepResearchMain().run(
        message=" ".join([
            "What",
            "are",
            "the",
            "main",
            "differences",
            "between",
            "RAG",
            "and",
            "fine-tuning",
            "for",
            "LLM",
            "applications?",
        ]),
    ).get("messages", [])

    for message in messages:
        if isinstance(message, dict):
            print(message.get("content"))
        elif hasattr(message, "content"):
            print(message.content)
