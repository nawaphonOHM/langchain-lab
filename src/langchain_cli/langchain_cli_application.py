import typing

import dotenv

import langchain_cli.deep_research as dr


def main() -> None:
    print("load .env...")
    dotenv.load_dotenv()
    print("load .env...Done")
    messages: list[typing.Any] = dr.DeepResearchMain().run(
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
