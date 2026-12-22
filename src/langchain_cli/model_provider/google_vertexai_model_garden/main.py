import os

import langchain_google_vertexai
import langchain_huggingface


def get() -> langchain_huggingface.ChatHuggingFace:
    llm = langchain_google_vertexai.VertexAIModelGarden(
        project_id=os.getenv("GCP_PROJECT_ID"),
        location=os.getenv("GCP_REGION_AND_ZONE"),
        endpoint_id=os.getenv("VERTEXAI_MODEL_GARDEN_ENDPOINT_ID"),
    )

    return langchain_huggingface.ChatHuggingFace(llm=llm)
