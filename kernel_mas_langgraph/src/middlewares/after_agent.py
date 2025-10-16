from langchain.agents.middleware import after_agent
from langgraph.runtime import Runtime
from typing import Any
from kernel_mas_langgraph.src.utils import AgentLogger
from langchain.agents.middleware.types import AgentState

logger = AgentLogger()

# This catches failed tool calls and unwanted termination


@after_agent(can_jump_to=["model"])
def check_agent_output(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    is_final_answer = state.get("is_final_answer", False)
    if is_final_answer:
        return None

    return {"jump_to": "model"}
