from langgraph.checkpoint.memory import InMemorySaver
import uuid
from langchain_core.runnables import RunnableConfig
from kernel_mas_langgraph.src.utils import TaskFailedError
from langgraph.errors import GraphRecursionError
import re
import shutil
from kernel_mas_langgraph.src.tools import CCEFinalAnswerTool, TritonFinalAnswerTool
from kernel_mas_langgraph import OUTPUT_PATH, RECURSION_LIMIT
import tempfile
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
    code: str = Field(..., description="The kernel to be tested.")
    grid_dim: int = Field(
        default=1,
        description="The number of blocks to use when launching the cce kernel.")
    inputs_size: int = Field(
        default=64,
        description="The size of inputs to test the cce kernel with.")


class Tester(BaseAgent):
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

        self.gpp_flags = kwargs.get('gpp_flags', None)
        self.cce_flags = kwargs.get('cce_flags', None)
        self.bishengir_flags = kwargs.get('bishengir_flags', None)
        self.dsl = kwargs.get('dsl', 'cce')
        self._register_verifiers()

    def _register_verifiers(self):
        if self.dsl == 'cce':
            self.verifier = CCEFinalAnswerTool(
                self.kernel_path,
                self.experiment,
                self.cce_flags,
                self.gpp_flags,
                True)
        elif self.dsl == 'triton':
            self.verifier = TritonFinalAnswerTool(
                self.kernel_path, self.experiment, self.bishengir_flags, True)

    @property
    def agent_call(self):
        @tool(name_or_callable="tester", args_schema=ArgsSchema)
        def wrapped_agent_call(task: str,
                               code: str,
                               grid_dim: int,
                               inputs_size: int,
                               runtime: ToolRuntime,
                               tool_call_id: Annotated[str,
                                                       InjectedToolCallId]) -> str:
            """This agent is specialized in testing cce kernels. Accepts CCE codes as input and tests them.

            """
            thread_id = str(uuid.uuid4())
            config = runtime.config
            if isinstance(self.checkpointer, InMemorySaver):
                config: RunnableConfig = {
                    "recursion_limit": RECURSION_LIMIT,
                    "configurable": {
                        "thread_id": thread_id}}

            partition_number = runtime.context.get("partition_number", 0)
            agent = runtime.context["agent"]
            kernel_name = os.path.basename(self.kernel_path).split('.')[0]
            kernel_dir = os.path.dirname(self.kernel_path)
            output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
            keyword = 'cuda' if self.dsl == 'triton' else 'ascend'
            file_extension = 'py' if self.dsl == 'triton' else 'cpp'
            host_file_name = f'{kernel_name}_partition_{partition_number}_{agent}_{keyword}_host.{file_extension}'
            host_file = os.path.join(output_dir, host_file_name)

            match = re.search(r"__VEC_SCOPE__", code)
            simplified = False
            if not match and self.dsl == 'cce':
                simplified = True

            # check if debugger's cce code is correct and skip tester. Should
            # not be a simplified kernel.
            if agent == "debugger" and not simplified:
                # write cce kernel into a temp directory
                manager_agent = runtime.context["manager_agent"]
                status, _ = self.verifier.verify(
                    code, partition_number, agent, manager_agent)

                # The cce code is correct. Tested with host code saved from
                # optimizers TESTING state
                if status:
                    self.logger.log_final_answer(
                        f"Debugger code is correct:\n{code}", self.agent.name)
                    return Command(update={
                        "messages": [
                            ToolMessage(
                                content=code,
                                tool_call_id=tool_call_id
                            )
                        ],
                        "is_final_answer": True,
                    })

            # write cce kernel into a file to be used later by correctness
            # verifier tool
            temp_path = tempfile.mkdtemp(prefix="tester_", dir="/tmp")
            file_extension = 'py' if self.dsl == 'triton' else 'cce'
            test_file = os.path.join(
                temp_path, f'kernel_test.{file_extension}')
            with open(test_file, 'w') as f:
                f.write(code)
            user_message = (f"Task:\n{task}\nKernel code to be tested:\n"
                            f"{code}\nInput sizes: {inputs_size}\nGrid dim value: {grid_dim}")
            context = {
                "agent": "tester",
                "partition_number": partition_number,
                "recursion_limit": self.recursion_limit,
                "time_limit": self.time_limit,
                "test_file": test_file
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
                # cleanup
                shutil.rmtree(temp_path)
                if self.terminate_when_failed:
                    raise TaskFailedError(
                        f"Tester agent failed its task after {self.num_retries} retries!")

                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content="Agent could not complete its task please try again!",
                                tool_call_id=tool_call_id)],
                        "fsm_state_transition": 0,
                        "cumulative_hitl_time": time_spent_in_hitl})

            # cleanup
            shutil.rmtree(temp_path)

            final_answer = result["messages"][-1].content
            is_final_answer = result.get("is_final_answer", False)
            test_correct = result.get("correct", False)

            # Save host code in optimizer's Testing state
            if agent in ["optimizer", "translator"]:
                host_code = result.get("host_code", None)
                with open(host_file, 'w') as f:
                    f.write(host_code)

            if test_correct and agent in ["optimizer", "translator"]:
                self.logger.log_final_answer(
                    f"{agent} code is correct:\n{code}", self.agent.name)
                return Command(update={
                    "messages": [
                        ToolMessage(
                            content=code,
                            tool_call_id=tool_call_id
                        )
                    ],
                    "is_final_answer": True,
                    "cumulative_hitl_time": time_spent_in_hitl
                })

            self.logger.log_final_answer(final_answer, self.agent.name)
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=final_answer,
                            tool_call_id=tool_call_id)],
                    "fsm_state_transition": 1 if is_final_answer and agent in [
                        "optimizer",
                        "translator"] else 0,
                    "cumulative_hitl_time": time_spent_in_hitl})

        return wrapped_agent_call
