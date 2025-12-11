from langchain.agents import AgentState
from langchain.agents.middleware import after_model, wrap_tool_call
from langgraph.runtime import Runtime
from langchain_core.messages import HumanMessage
from typing import Any
from kernel_mas_langgraph.src.utils import AgentLogger
from enum import auto, Enum
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from .fsm import FSMCONFIG
from langgraph.types import Command

logger = AgentLogger()

# Invalid tool calls will still be executed if model calls them. Check for them here. 
# TODO check for empty tool calls here
@after_model(can_jump_to=["model"])
def check_invalid_tools(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    fsm_state = state["fsm_state"] # should not be empty at this point
    model_message = state["messages"][-1]
    agent = runtime.context["agent"]
    agent_fsm_config = FSMCONFIG.get(agent, None)
    if agent_fsm_config:
        valid_tools = agent_fsm_config["valid_tools"][fsm_state]
        valid_tools_str = ','.join(valid_tools)
        for tc in model_message.tool_calls:
            if tc['name'] not in valid_tools:
                return Command(update={
                    "messages": [
                        HumanMessage(content=f"Invalid tool call {tc['name']}! You are only allowed to call from these tools:\n{valid_tools_str}")
                    ],
                    "jump_to": "model"
                })
        
    return None