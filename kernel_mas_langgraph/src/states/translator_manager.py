from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput
from typing import Annotated


class TranslatorManagerFSM(AgentState):
    partition_number: Annotated[int | None, PrivateStateAttr]
    is_final_answer: Annotated[bool | None, OmitFromInput]
