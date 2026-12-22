import os

import langchain_openai


def get() -> langchain_openai.ChatOpenAI:
    model = os.getenv("OPENAI_PROVIDED_MODEL")
    if not model:
        raise ValueError("OPENAI_PROVIDED_MODEL is required")

    return langchain_openai.ChatOpenAI(model=model)
