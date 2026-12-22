import os

import langchain_aws


def get() -> langchain_aws.ChatBedrockConverse:
    model = os.getenv("AWS_PROVIDED_MODEL")
    if not model:
        raise ValueError("AWS_PROVIDED_MODEL is required")

    return langchain_aws.ChatBedrockConverse(
            model=model,
            region_name=os.getenv("AWS_REGION"),
        )
