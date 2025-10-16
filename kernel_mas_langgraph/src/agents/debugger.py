import uuid
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from kernel_mas_langgraph.src.utils import TaskFailedError
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field
from typing import Annotated
from langchain.tools import InjectedToolCallId
from langchain.messages import ToolMessage
from langgraph.types import Command
from kernel_mas_langgraph import RECURSION_LIMIT
from langchain.tools import tool
from langgraph.cache.base import BaseCache
from langgraph.store.base import BaseStore
from langchain.agents.structured_output import ResponseFormat
from langgraph.types import Checkpointer
from langgraph.typing import ContextT
from langchain.agents.middleware.types import AgentMiddleware, StateT_co, ResponseT, AgentState
from typing import Any
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from collections.abc import Callable, Sequence
from langchain_core.language_models.chat_models import BaseChatModel
from kernel_mas_langgraph.src.agents import BaseAgent
from langchain.tools import ToolRuntime
import sys
sys.path.insert(0, '.')


class ArgsSchema(BaseModel):
    task: str = Field(...,
                      description="Task description for the agent to complete.")
    code: str = Field(..., description="The kernel to be debugged.")


class Debugger(BaseAgent):
    def __init__(self,
                 model: str | BaseChatModel,
                 tools: Sequence[BaseTool | Callable |
                                 dict[str, Any]] | None = None,
                 system_prompt: str | SystemMessage | None = None,
                 middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (
                 ),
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
                 **kwargs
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
            **kwargs
        )

    @property
    def agent_call(self):
        @tool(name_or_callable="debugger", args_schema=ArgsSchema)
        def wrapped_agent_call(task: str,
                               code: str,
                               runtime: ToolRuntime,
                               tool_call_id: Annotated[str,
                                                       InjectedToolCallId]) -> str | Command:
            """This agent is specialized in debugging kernel codes. Accepts kernel codes as input and debugs them.

            """
            thread_id = str(uuid.uuid4())
            config = runtime.config
            if isinstance(self.checkpointer, InMemorySaver):
                config: RunnableConfig = {
                    "recursion_limit": RECURSION_LIMIT,
                    "configurable": {
                        "thread_id": thread_id}}

            agent = runtime.context["agent"]
            partition_number = runtime.context.get("partition_number", 0)
            user_message = f'Task:\n{task}\nKernel code to be debugged:\n{code}'
            context = {
                "agent": "debugger",
                "manager_agent": agent,
                "recursion_limit": self.recursion_limit,
                "time_limit": self.time_limit,
                "partition_number": partition_number
            }
            time_spent_in_hitl = 0.0
            for i in range(self.num_retries):
                states_list = list(self.agent.get_state_history(config))
                if states_list:
                    # Reset states
                    time_spent_in_hitl += states_list[0].values.get(
                        "cumulative_hitl_time", 0.0)
                self._reset_state(thread_id)
                try:
                    result = self.stream_agent(config, user_message, context)

                    # Extract episodes
                    self._extract_episodes(config)

                    break
                except GraphRecursionError:
                    if self.prompt_optimizer and i < self.num_retries - 1:
                        self.logger.log_human_messages(
                            "Running prompt optimizer...")
                        self._optimize_prompt(
                            config=config, iteration=i, key='init')
                        self.logger.log_human_messages(
                            "Running prompt optimizer successfully completed!")

                    # Extract episodes
                    self._extract_episodes(config)

                    self.logger.log_error(
                        "Reached max recursion limit. Trying again...")
            else:
                if self.terminate_when_failed:
                    raise TaskFailedError(
                        f"Debugger agent failed its task after {self.num_retries} retries!")

                return Command(update={
                    "messages": [
                        ToolMessage(
                            content="Agent could not complete its task please try again!",
                            tool_call_id=tool_call_id
                        )
                    ],
                    "fsm_state_transition": -2,  # Set optimizer to init state to try a different approach
                    "cumulative_hitl_time": time_spent_in_hitl
                })

            final_answer = result["messages"][-1].content
            is_final_answer = result.get("is_final_answer", False)
            self.logger.log_final_answer(final_answer, self.agent.name)

            return Command(update={
                "messages": [
                    ToolMessage(
                        content=final_answer,
                        tool_call_id=tool_call_id
                    )
                ],
                "is_final_answer": is_final_answer,
                "cumulative_hitl_time": time_spent_in_hitl
            })

        return wrapped_agent_call
