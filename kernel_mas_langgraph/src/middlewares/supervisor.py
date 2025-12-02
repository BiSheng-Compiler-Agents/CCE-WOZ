import sys
from pathlib import Path
sys.path.insert(0, '.')

from typing import TYPE_CHECKING, Annotated, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langchain_core.tools import tool
import os
from kernel_mas_langgraph import PROMPT_PATH
import yaml
from typing import Any
from langgraph.runtime import Runtime
import json

from langchain.agents.middleware.types import AgentMiddleware, AgentState
from kernel_mas_langgraph.src.models import ChatOpenAI
from textwrap import dedent
import re
from langchain.messages import RemoveMessage

from langchain.tools import InjectedToolCallId
from kernel_mas_langgraph.src.utils import AgentLogger

class Supervisor(AgentMiddleware):
    """Middleware that provides feedback to agents based on their actions and observations

    """
    
    def __init__(
        self,
        *,
        openai_api_base: str,
        model: str,
        openai_api_key: str = "EMPTY",
        temperature: float = 0.7,
        max_tokens: int = 10000,
        top_p: float = 0.8,
        frequency_penalty: float = 1.05,
        prompt_file: str = None,
        **kwargs
    ) -> None:
        super().__init__()

        assert prompt_file, ValueError("prompt_file cannot be None!")

        with open(os.path.join(PROMPT_PATH, f'{prompt_file}.yaml'), 'r') as f:
            self.system_message = SystemMessage(yaml.safe_load(f)['system_prompt'])

        self.supervisor = ChatOpenAI(openai_api_base=openai_api_base,
                                     openai_api_key=openai_api_key,
                                     model=model,
                                     temperature=temperature,
                                     max_tokens=max_tokens,
                                     top_p=top_p,
                                     frequency_penalty=frequency_penalty
                                     )

    def before_model(
        self,
        state: AgentState,
        runtime: Runtime
    ) -> dict[str, Any]:

        is_final_answer = state.get("is_final_answer", False)
        if len(state["messages"]) < 2:
            return None

        if isinstance(state["messages"][-1], ToolMessage):
            agent_message = state["messages"][-2]
            tool_message = state["messages"][-1]
        else: # model did not call any tools
            return None
        observations = tool_message.content
        rag_output = len(re.findall("Retrieved documents:", observations)) != 0
        io_output = len(re.findall("Loaded file content:", observations)) != 0
        if rag_output or io_output or is_final_answer:
            return None

        if agent_message.tool_calls[0]['name'] == 'write_plan':
            return None

        action = agent_message.pretty_repr()
        message = dedent(f'''
                         Here are the agent's actions:\n{action}\n
                         Here are the agent's observations:\n{observations}''').strip()

        messages = [
            self.system_message,
            HumanMessage(message)
            ]
        supervisor_feedback = self.supervisor.invoke(messages)

        new_tool_message = ToolMessage(
            content=observations + '\n' + supervisor_feedback.content,
            tool_call_id=tool_message.tool_call_id,
            name=tool_message.name
        )
        
        return {"messages": [RemoveMessage(tool_message.id), new_tool_message]}
