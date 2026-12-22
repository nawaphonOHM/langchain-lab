import os

import langchain_anthropic


def get() -> langchain_anthropic.ChatAnthropic:
    model = os.getenv("ANTHROPIC_PROVIDED_MODEL")
    if not model:
        raise ValueError("ANTHROPIC_PROVIDED_MODEL is required")

    return langchain_anthropic.ChatAnthropic(model=model)
