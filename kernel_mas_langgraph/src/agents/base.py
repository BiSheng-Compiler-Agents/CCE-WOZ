from abc import ABC, abstractmethod
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from collections.abc import Callable, Sequence
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage
from typing import Any
from langchain.agents.middleware.types import AgentMiddleware, StateT_co, ResponseT, AgentState
from langgraph.typing import ContextT
from langgraph.types import Checkpointer
from langchain.agents.structured_output import ResponseFormat
from langgraph.store.base import BaseStore
from langgraph.cache.base import BaseCache

class BaseAgent(ABC):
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
        
        self.agent = create_agent(model=model,
                                  tools=tools,
                                  system_prompt=system_prompt,
                                  middleware=middleware,
                                  response_format=response_format,
                                  state_schema=state_schema,
                                  context_schema=context_schema,
                                  checkpointer=checkpointer,
                                  store=store,
                                  interrupt_before=interrupt_before,
                                  interrupt_after=interrupt_after,
                                  debug=debug,
                                  name=name,
                                  cache=cache
                                  )

    @property
    @abstractmethod
    def agent_call(self) -> str:
        """This method must be implemented in child classes that uses @tool decorator to create a langchain tool.   `"""
        pass
