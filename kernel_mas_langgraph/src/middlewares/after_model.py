from langchain.agents import AgentState
from langchain.agents.middleware import after_model, wrap_tool_call
from langgraph.runtime import Runtime
from langchain_core.messages import HumanMessage
from typing import Any
from kernel_mas_langgraph.src.utils import AgentLogger
from enum import auto, Enum
from langchain.agents.middleware.types import AgentState, AgentMiddleware, hook_config
from langgraph.channels.ephemeral_value import EphemeralValue
from .fsm import FSM_CONFIG_CCE, FSM_CONFIG_TRITON
from langgraph.types import Command
from langchain.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

logger = AgentLogger()

# Invalid tool calls will still be executed if model calls them. Check for them here. 
class CheckInvalidTools(AgentMiddleware):
    def __init__(self, dsl: str, planning_interval: int, check_empty_calls_only: bool = True):
        super().__init__()
        self.planning_interval = planning_interval
        self.check_empty_calls_only = check_empty_calls_only
        if dsl == "triton":
            self.fsm_config = FSM_CONFIG_TRITON
        elif dsl == "cce":
            self.fsm_config = FSM_CONFIG_CCE
        else:
            raise ValueError(f"Unknown dsl: {dsl}")

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any]:
        step = state["step"]
        model_message = state["messages"][-1]
        if isinstance(model_message, AIMessage):
            if step % self.planning_interval != 0 and not model_message.tool_calls:
                return Command(update={
                                        "messages": [
                                            HumanMessage(content=f"No tool call found! Make sure to provide a tool call in your response!")
                                        ],
                                        "jump_to": "model"
                                    })
            if not self.check_empty_calls_only:
                agent = runtime.context["agent"]
                agent_fsm_config = self.fsm_config.get(agent, None)
                fsm_state = state["fsm_state"] # should not be empty at this point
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