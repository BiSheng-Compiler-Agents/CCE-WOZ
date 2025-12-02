import sys
sys.path.insert(0, '.')

from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue
from typing import Annotated

class OptimizerFSM(AgentState):
    is_final_answer: Annotated[bool | None, OmitFromInput]
    debugged: Annotated[bool | None, PrivateStateAttr]
    tested: Annotated[bool | None, PrivateStateAttr]

