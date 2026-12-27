import typing

import dotenv

import langchain_cli.deep_research as dr


class DeepResearchMessageTypedResponse(typing.TypedDict):
    content: typing.NotRequired[str]


def main() -> None:
    print("load .env...")
    dotenv.load_dotenv()
    print("load .env...Done")
    messages: DeepResearchMessageTypedResponse = dr.DeepResearchMain().run(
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
