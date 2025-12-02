import sys
sys.path.insert(0, '.')

from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from typing import Annotated

class TesterFSM(AgentState):
    is_final_answer: Annotated[bool | None, OmitFromInput]
    host_code: Annotated[str | None, OmitFromInput]
    correct: Annotated[bool | None, OmitFromInput]



