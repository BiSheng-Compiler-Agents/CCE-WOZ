from typing import Annotated
from langchain.agents.middleware.types import AgentState, OmitFromInput


class TesterFSM(AgentState):
    is_final_answer: Annotated[bool | None, OmitFromInput]
    host_code: Annotated[str | None, OmitFromInput]
    correct: Annotated[bool | None, OmitFromInput]
