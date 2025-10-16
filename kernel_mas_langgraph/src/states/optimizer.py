from typing import Annotated
from langchain.agents.middleware.types import AgentState, OmitFromInput


class OptimizerFSM(AgentState):
    is_final_answer: Annotated[bool | None, OmitFromInput]
