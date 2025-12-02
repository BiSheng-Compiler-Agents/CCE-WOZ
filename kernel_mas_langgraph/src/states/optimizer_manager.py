from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from typing import Annotated


class OptimizerManagerFSM(AgentState):
    optimized: Annotated[bool | None, PrivateStateAttr]
    partition_number: Annotated[int | None, PrivateStateAttr]
    is_final_answer: Annotated[bool | None, OmitFromInput]