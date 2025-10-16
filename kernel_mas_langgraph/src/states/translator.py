from typing import Annotated
from langchain.agents.middleware.types import AgentState, OmitFromInput


class TranslatorFSM(AgentState):
    is_final_answer: Annotated[bool | None, OmitFromInput]
