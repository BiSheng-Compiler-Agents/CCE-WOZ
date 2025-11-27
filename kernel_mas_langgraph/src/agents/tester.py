import sys
sys.path.insert(0, '.')

from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from textwrap import dedent
from kernel_mas_langgraph.src.agents import BaseAgent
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
from langchain.tools import tool

class Tester(BaseAgent):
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
            state_schema=state_schema,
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
        @tool(name_or_callable="tester", parse_docstring=True)
        def wrapped_agent_call(task: str, cce_code: str, grid_dim: int, inputs_size: int, runtime: ToolRuntime[None, AgentState]) -> str:
            """""This agent is specialized in testing cce kernels. Accepts CCE codes as input and tests them.

            Args:
                task: Task description for the agent to complete.
                cce_code: The cce kernel to be debugged.
                grid_dim: The number of blocks to use whne launching the cce kernel.
                inputs_size: The size of inputs to test the cce kernel with. 
            """
            user_message = f'Task:\n{task}\CCE code:\n{cce_code}'
            result = self.agent.invoke({
                "messages": [{"role": "user", "content": user_message}]
            })
            return result["messages"][-1].content

        return wrapped_agent_call

