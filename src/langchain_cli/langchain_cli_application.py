import typing

import deep_research
import dotenv


class DeepResearchTypedMessages(typing.TypedDict):
    content: typing.NotRequired[str]


def main() -> None:
    print("load .env...")
    dotenv.load_dotenv()
    print("load .env...Done")
    messages: list[DeepResearchTypedMessages] = (deep_research
                                                 .DeepResearchMain().run(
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
    ).get("messages", []))

    for message in messages:
        if hasattr(message, "content"):
            print(message.get("content"))
