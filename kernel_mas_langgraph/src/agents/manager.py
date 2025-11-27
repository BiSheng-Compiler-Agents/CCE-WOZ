import sys
sys.path.insert(0, '.')
from langchain.tools import ToolRuntime
from textwrap import dedent
from kernel_mas_langgraph.src.agents import BaseAgent
from langchain_core.language_models.chat_models import BaseChatModel
from collections.abc import Callable, Sequence
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage, AnyMessage
from typing import List
from typing import Any
from langchain.agents.middleware.types import AgentMiddleware, StateT_co, ResponseT, AgentState
from langgraph.typing import ContextT
from langgraph.types import Checkpointer
from langchain.agents.structured_output import ResponseFormat
from langgraph.store.base import BaseStore
from langgraph.cache.base import BaseCache
from langchain.tools import tool
from typing import Annotated
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, OmitFromInput, OmitFromOutput
from langgraph.channels.ephemeral_value import EphemeralValue

class CustomState(AgentState):
    state: Annotated[str | None, PrivateStateAttr]

class Manager(BaseAgent):
    def __init__(self,
                 model: str | BaseChatModel,
                 tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
                 system_prompt: str | SystemMessage | None = None,
                 middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (),
                 response_format: ResponseFormat[ResponseT] | type[ResponseT] | None = None,
                 state_schema: type[AgentState[ResponseT]] | None = None,
                 context_schema: type[ContextT] | None = None,
                 checkpointer: Checkpointer | None = None,
                 store: BaseStore | None = None,
                 interrupt_before: list[str] | None = None,
                 interrupt_after: list[str] | None = None,
                 debug: bool = False,
                 name: str | None = None,
                 cache: BaseCache | None = None,
                 ):
        super().__init__(
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            middleware=middleware,
            response_format=response_format,
            state_schema=CustomState,
            context_schema=context_schema,
            checkpointer=checkpointer,
            store=store,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
            debug=debug,
            name=name,
            cache=cache,
            )
   
    @property
    def agent_call(self):
        pass
