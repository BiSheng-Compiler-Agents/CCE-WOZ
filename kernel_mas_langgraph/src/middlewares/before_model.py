from langchain.messages import RemoveMessage
from langchain.agents import AgentState
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.agents.middleware import before_model, after_model, hook_config
from langgraph.runtime import Runtime
from typing import Any
from kernel_mas_langgraph.src.utils import AgentLogger
from enum import auto, Enum
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from typing import Annotated
from langgraph.errors import GraphRecursionError

logger = AgentLogger()

class CountState(AgentState):
    step: Annotated[int | None, PrivateStateAttr]

@before_model(state_schema=CountState)
def step_counter(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    step = state.get("step", -1)
    agent = runtime.context["agent"]
    step += 1
    logger.log(f"Number of total steps spent in agent {agent}: {step}")
    if step == runtime.context.get("recursion_limit", 25):
        raise GraphRecursionError

    return {"step": step}

@before_model(can_jump_to=["end"])
def check_final_answer(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    is_final_answer = state.get("is_final_answer", False)
    if is_final_answer:
        return {"jump_to": "end"}

@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the last few messages to fit context window."""
    messages = state["messages"]

    if len(messages) <= 21:
        return None  # No changes needed

    first_msg = messages[0] # user message (task)
    recent_messages = messages[-21:] if len(messages) % 2 == 0 else messages[-22:]
    new_messages = [first_msg] + recent_messages

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages
        ],
    }
