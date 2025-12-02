from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from typing import Annotated


class ManagerFSM(AgentState):
    partition_number: Annotated[int | None, PrivateStateAttr]
    translated: Annotated[bool | None, PrivateStateAttr]
    memory_translated: Annotated[bool | None, PrivateStateAttr]
    optimized: Annotated[bool | None, PrivateStateAttr]
    is_final_answer: Annotated[bool | None, OmitFromInput]