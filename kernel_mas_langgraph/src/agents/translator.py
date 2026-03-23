from langgraph.checkpoint.memory import InMemorySaver
import uuid
from langchain_core.runnables import RunnableConfig
import json
from kernel_mas_langgraph.src.utils import TaskFailedError, Helion
from langgraph.errors import GraphRecursionError
from kernel_mas_langgraph import OUTPUT_PATH, RECURSION_LIMIT
import os
from pydantic import BaseModel, Field
from typing import Annotated
from langchain.tools import InjectedToolCallId
from langchain.messages import ToolMessage
from langgraph.types import Command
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


class ArgsSchema(BaseModel):
    task: str = Field(...,
                      description="Task description for the agent to complete.")
    code: str = Field(...,
                      description=("The original Triton kernel code which should be translated helion/cce kernel. "
                                   "This could be the name of the file containing the Triton kernel as well"))


class Translator(BaseAgent):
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

        self.partition = kwargs.get('partition', False)
        helion_flags = kwargs.get('helion_flags', {})
        epsilon = kwargs.get('epsilon', 0.1)
        self.helion_optimizer = Helion(
            self.kernel_path, self.experiment, helion_flags, epsilon)

    @property
    def agent_call(self):
        @tool(name_or_callable="translator", args_schema=ArgsSchema)
        def wrapped_agent_call(task: str,
                               code: str,
                               runtime: ToolRuntime,
                               tool_call_id: Annotated[str,
                                                       InjectedToolCallId]):
            """This agent is specialized in translating triton kernels to cce/helion kernels.
            Accepts Triton codes as input and translates them to CCE/Helion without any optimizations.

            """
            thread_id = str(uuid.uuid4())
            config = runtime.config
            if isinstance(self.checkpointer, InMemorySaver):
                config: RunnableConfig = {
                    "recursion_limit": RECURSION_LIMIT,
                    "configurable": {
                        "thread_id": thread_id}}

            total_partitions = 0
            if self.partition:
                kernel_path = os.path.dirname(self.kernel_path)
                metadata_path = os.path.join(
                    OUTPUT_PATH,
                    self.experiment,
                    kernel_path,
                    'metadata_translator_manager.json')
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                total_partitions = len(metadata)

            partition_number = runtime.state.get("partition_number", 0)
            kernel_name = os.path.basename(self.kernel_path).split('.')[0]
            kernel_dir = os.path.dirname(self.kernel_path)
            output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
            file_extension = 'py' if self.dsl == 'triton' else 'cce'
            file_name = f'{kernel_name}_partition_{partition_number}_translator.{file_extension}' \
                if self.partition else \
                f'{kernel_name}_translator.{file_extension}'
            cce_file = os.path.join(output_dir, file_name)
            file_name = f'{kernel_name}_partition_{partition_number}_helion.{file_extension}' \
                if self.partition else f'{kernel_name}_helion.{file_extension}'
            helion_file = os.path.join(output_dir, file_name)
            if self.resume and os.path.isfile(cce_file):
                with open(cce_file, 'r') as f:
                    final_answer = f.read()
                partition_number += 1
                is_final_answer = True
                self.logger.log_final_answer(final_answer, self.agent.name)
                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content=final_answer,
                                tool_call_id=tool_call_id)],
                        "partition_number": partition_number,
                        "fsm_state_transition": 1 if (
                            partition_number == total_partitions and self.partition) or (
                            not self.partition and is_final_answer) else 0})

            user_message = f'Task:\n{task}\nKernel code:\n{code}'
            context = {
                "agent": "translator",
                "recursion_limit": self.recursion_limit,
                "time_limit": self.time_limit,
                "partition_number": partition_number
            }
            time_spent_in_hitl = 0.0
            for i in range(self.num_retries):
                states_list = list(self.agent.get_state_history(config))
                if states_list:
                    time_spent_in_hitl += states_list[0].values.get(
                        "cumulative_hitl_time", 0.0)
                # Reset states
                self._reset_state(thread_id)
                try:
                    result = self.stream_agent(config, user_message, context)

                    # Extract episodes
                    self._extract_episodes(config)

                    break
                except GraphRecursionError:
                    # Checkpointer must be set, otherwise there will be no
                    # state!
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
                    raise TaskFailedError(("Translator agent failed its task in partition "
                                           f"{partition_number} after {self.num_retries} retries!"))

                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content="Agent could not complete its task please try again!",
                                tool_call_id=tool_call_id)],
                        "fsm_state_transition": 0,
                        "cumulative_hitl_time": time_spent_in_hitl})

            final_answer = result["messages"][-1].content
            is_final_answer = result.get("is_final_answer", False)
            self.logger.log_final_answer(final_answer, self.agent.name)

            if is_final_answer:
                with open(cce_file, 'w') as f:
                    f.write(final_answer)

                # Overwrite translator's final answer with Helion's best answer
                if not self.partition and self.dsl == 'triton':
                    self.logger.log_human_messages("Running Helion optimizer...")
                    final_answer = self.helion_optimizer.optimize(final_answer)
                    self.logger.log_human_messages(
                        "Running Helion optimizer successfully completed!")
                    self.logger.log_final_answer(final_answer, "Helion")
                    with open(helion_file, 'w') as f:
                        f.write(final_answer)
                partition_number += 1

            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=final_answer,
                            tool_call_id=tool_call_id)],
                    "partition_number": partition_number,
                    "fsm_state_transition": 1 if (
                        partition_number == total_partitions and self.partition) or (
                        not self.partition and is_final_answer) else 0,
                    "cumulative_hitl_time": time_spent_in_hitl})

        return wrapped_agent_call
