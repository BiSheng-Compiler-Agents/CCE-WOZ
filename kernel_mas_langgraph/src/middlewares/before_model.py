from langchain.messages import RemoveMessage
from langchain.agents import AgentState
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.agents.middleware import before_model, after_model, hook_config
from langgraph.runtime import Runtime
from typing import Any
from kernel_mas_langgraph.src.utils import AgentLogger
from enum import auto, Enum
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput, AgentMiddleware
from langgraph.channels.ephemeral_value import EphemeralValue
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.messages.utils import trim_messages as trim_messages_utils
from typing import Annotated
from langgraph.errors import GraphRecursionError
import time
from typing import Any, Literal
from operator import add

logger = AgentLogger()

class CountState(AgentState):
    step: Annotated[int | None, PrivateStateAttr]
    start_time: Annotated[int | None, PrivateStateAttr]
    cumulative_hitl_time: Annotated[int | None, PrivateStateAttr, add]

@before_model(state_schema=CountState)
def step_counter(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    step = state.get("step", -1)
    start_time = state.get("start_time", time.time())
    hitl_offset = state.get("cumulative_hitl_time", 0.0)
    recursion_limit = runtime.context.get("recursion_limit", None)
    time_limit = runtime.context.get("time_limit", None)
    agent = runtime.context["agent"]

    time_spent = int((time.time() - start_time - hitl_offset) / 60) # in minutes
    step += 1
    logger.log(f"Number of total steps spent in agent {agent}: {step}")
    if time_limit:
        logger.log(f"Time (minutes) spent in agent {agent}: {time_spent}")
        if time_spent >= time_limit:
            raise GraphRecursionError
    else:
        if step == recursion_limit:
            raise GraphRecursionError

    return {"step": step, "start_time": start_time}

@before_model(can_jump_to=["end"])
def check_final_answer(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    is_final_answer = state.get("is_final_answer", False)
    if is_final_answer:
        return {"jump_to": "end"}

class Trimming(AgentMiddleware):
    def __init__(self, max_tokens_to_keep: int):
        super().__init__()
    
        self.max_tokens_to_keep = max_tokens_to_keep

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """Keep only the last few messages to fit context window."""
        messages = state["messages"]
        
        new_messages = trim_messages_utils(
            messages,
            max_tokens=self.max_tokens_to_keep,
            token_counter=count_tokens_approximately,
            strategy='last',
            start_on='human',
            include_system=True

        )

        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *new_messages
            ],
        }


