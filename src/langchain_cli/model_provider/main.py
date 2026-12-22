import os

import deepagents
import langchain.agents.middleware as lam
import langchain_core.language_models
import langgraph.graph.state as lgs
import langgraph.typing as lt

import langchain_cli.model_provider.anthropic
import langchain_cli.model_provider.aws
import langchain_cli.model_provider.google_vertexai_model_garden
import langchain_cli.model_provider.openai


def get_model() -> langchain_core.language_models.BaseChatModel:
    match os.getenv("MODEL_PROVIDER"):
        case "AWS":
            return langchain_cli.model_provider.aws.main.get()
        case "Anthropic":
            return langchain_cli.model_provider.anthropic.main.get()
        case "OpenAi":
            return langchain_cli.model_provider.openai.main.get()
        case "Google_Vertexai_Model_Garden":
            return (langchain_cli.model_provider.google_vertexai_model_garden
                    .main.get())
        case _:
            raise ValueError("Invalid MODEL_PROVIDER")


def build() -> lgs.CompiledStateGraph[lam.AgentState[lam.types.ResponseT],
lt.ContextT, lam.types.InputAgentState,
lam.types.OutputAgentState[lam.types.ResponseT]]:
    return deepagents.create_deep_agent(model=get_model())
