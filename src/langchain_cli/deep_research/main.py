import datetime
import os
import pathlib
import typing as tp

import deepagents
import langchain.agents.middleware
import langchain_core.messages

import langchain_cli.deep_research.tools
import langchain_cli.model_provider


def get_research_workflow_instructions() -> str:
    research_workflow_instructions_path = pathlib.Path(
        "./RESEARCH_WORKFKOW_INSTRUCTIONS.md",
    )

    if research_workflow_instructions_path.exists():
        return research_workflow_instructions_path.read_text(encoding='utf-8')
    else:
        return ""


def get_subagent_delegation_instructions(
    max_concurrent_research_units: int,
    max_researcher_iterations: int,
) -> str:
    subagent_delegation_instructions_path = pathlib.Path(
        "./SUBAGENT_DELEGATION_INSTRUCTIONS.md",
    )

    if subagent_delegation_instructions_path.exists():
        return (subagent_delegation_instructions_path
        .read_text(encoding='utf-8')
        .format(
            max_concurrent_research_units=max_concurrent_research_units,
            max_researcher_iterations=max_researcher_iterations,
        ))
    else:
        return ""


def get_researcher_instructions() -> str:
    researcher_instructions_path = pathlib.Path("./RESEARCHER_INSTRUCTIONS.md")

    if researcher_instructions_path.exists():
        return researcher_instructions_path.read_text(encoding='utf-8').format(
            date=datetime.datetime.now().strftime("%Y-%m-%d"),
        )
    else:
        return ""


def build_deepagents_supported_message(
    message: str,
) -> langchain_core.messages.AnyMessage | dict[
    str,
    tp.Any,
]:
    return langchain_core.messages.human.HumanMessage(content=message)


class DeepResearchMain:
    def __init__(self):
        max_concurrent_research_units = int(
            os.getenv("MAX_CONCURRENT_RESEARCH_UNITS") or 0,
        )

        max_researcher_iterations_as_string = (
            os.getenv("MAX_RESEARCHER_ITERATIONS") or '0'
        )

        max_researcher_iterations = int(max_researcher_iterations_as_string)

        instructions = "\n\n".join([
            get_research_workflow_instructions(),
            "=" * 80,
            get_subagent_delegation_instructions(
                max_concurrent_research_units=max_concurrent_research_units,
                max_researcher_iterations=max_researcher_iterations,
            ),
        ])

        tools = [langchain_cli.deep_research.tools.SearchTool().tavily_search]

        research_sub_agent: deepagents.SubAgent = {
            "name": "research_sub_agent",
            "description": " ".join([
                "Delegate",
                "research",
                "to",
                "the",
                "sub-agent.",
                "Give",
                "one",
                "topic",
                "at",
                "a",
                "time.",
            ]),
            "system_prompt": get_researcher_instructions(),
            "tools": tools,
        }

        model = langchain_cli.model_provider.build()
        subagents: tp.Sequence[deepagents.SubAgent] = [research_sub_agent]
        middleware = [langchain.agents.middleware.TodoListMiddleware()]

        self.agent = deepagents.create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=instructions,
            subagents=subagents,
            middleware=middleware,
        )

    def run(self, message: str) -> (dict[tp.Literal["messages"], tp.Any] |
                                    tp.Any):
        full_message = [build_deepagents_supported_message(message)]

        input_: langchain.agents.middleware.InputAgentState = {
            "messages": full_message,
        }

        return self.agent.invoke(input_)
