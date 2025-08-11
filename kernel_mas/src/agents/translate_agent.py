import sys
import os
sys.path.insert(0, '.')

from typing import (
    Any,
    List,
    Dict,
    Union,
    Optional,
    Callable,
)
from enum import IntEnum
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from kernel_mas import OUTPUT_PATH
import kernel_mas
from kernel_mas.src.utils import get_logger
from kernel_mas.src.tools import CCECTool

from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.syntax import Syntax
from rich.live import Live
from rich.markdown import Markdown
import time
import textwrap
import re
from pathlib import Path
import shutil
import tempfile

YELLOW_HEX = "#d4b702"

from smolagents import (
    MultiStepAgent,
    Tool,
    MessageRole,
    PlanningStep,
    TokenUsage,
    Timing,
)

from smolagents.tools import (
    validate_tool_arguments,
)

from smolagents.models import (
    ChatMessage,
    ChatMessageStreamDelta,
    agglomerate_stream_deltas,
    parse_json_if_needed,
)

from smolagents.agents import (
    ActionStep,
    ToolOutput,    
    ActionOutput,
    populate_template,
)

from smolagents.utils import (
    AgentError,
    AgentParsingError,
    AgentGenerationError,
    AgentToolExecutionError,
    AgentToolCallError,
)

from smolagents.memory import (
    ToolCall,
)

from smolagents.monitoring import (
    AgentLogger,
    LogLevel
)

logger = get_logger(__name__, enable_console=True)

class TranslateAgent(MultiStepAgent):
    '''
    This is the core agent which translates Triton into Ascend C.
    '''
    def __init__(
        self,
        tools: List[Tool],
        model: Callable[[List[Dict[str, str]]], ChatMessage],
        experiment: str, 
        kernel_path: str,
        prompt_templates: Optional[str] = None,
        planning_interval: Optional[int] = None,
        verbosity_level: LogLevel = LogLevel.INFO,
        **kwargs,
    ):
        self.prompt_templates = prompt_templates
        self.max_tool_threads = kwargs.pop("max_tool_threads", 1)
        self.summary_mode = kwargs.pop("summary_mode", False)
        self.guided_json = kwargs.pop("guided_json", False)
        self.partition = kwargs.pop("partition", False)
        self.cce_flags = kwargs.pop("cce_flags", None)
        self.experiment = experiment
        self.kernel_path = kernel_path
        logger = AgentLogger(level=verbosity_level)
        self.logger = logger

        super().__init__(
            tools=tools,
            model=model,
            planning_interval=planning_interval,
            prompt_templates=prompt_templates,
            logger=logger,            
            **kwargs,
        )
        self.context = {}

    def initialize_system_prompt(self) -> str:
        # Get the system prompt template (may be empty)
        template = self.prompt_templates.get("system_prompt", "").strip()

        # If the template is empty, generate a fallback template using agent tasks
        if not template:
            # Collect 'task' fields from all managed agents
            tasks = [agent.get("task", "") for agent in self.managed_agents if agent.get("task", "").strip()]
            # Format them as bullet points or any desired structure
            template = "\n".join(f"- {task}" for task in tasks)

        # Now populate the final system prompt using the (possibly fallback) template
        system_prompt = populate_template(
            template,
            variables={"tools": self.tools,
                        "managed_agents": self.managed_agents,
                        "custom_instructions": self.instructions},
        )
        return system_prompt

    @property
    def tools_and_managed_agents(self):
        """Returns a combined list of tools and managed agents."""
        return list(self.tools.values()) + list(self.managed_agents.values())
    
    def _check_agent_input(self, tool_name: str, tool_arguments: Dict):
        # We must raise AgentErrors otherwise the agent run is terminated
        if tool_name == "debugger":
            # Check if the file kernel_debug.cce exists
            kernel_name = os.path.basename(self.kernel_path).split('.')[0]
            kernel_dir = os.path.dirname(self.kernel_path)
            output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
            os.makedirs(output_dir, exist_ok=True)
            temp_path = tempfile.mkdtemp(prefix="translate_agent_", dir="/tmp")
            os.makedirs(temp_path, exist_ok=True)

            # check if there are compilation errors
            # debugger agent should not deal with compilation issues
            if not isinstance(tool_arguments['additional_args'], dict) or len(tool_arguments['additional_args'].keys()) != 1:
                message = '''
                Please pass the cce code to the `debugger` agent using exactly one argument in `additional_args` like:
                {
                    "name": "debugger",
                    "arguments": {
                        "task": **/ task description /**,
                        "additional_args": {
                            "code": **/ cce code to be debugged /**
                        }
                    }
                }
                '''
                logger.error(message)
                raise AgentError(message, self.logger)

            cce_file_temp = os.path.join(temp_path, 'kernel_debug.cce')
            cce_code = next(iter(tool_arguments['additional_args'].values()))
            with open(cce_file_temp, 'w') as f:
                f.write(cce_code)
            compiler_result = CCECTool.compile(cce_file_temp, **(self.cce_flags or {}))
            shutil.rmtree(temp_path)
            if not compiler_result['status']:
                message = f'''The code you tried to provide to the debugger agent cannot be compiled due to following errors:
                {compiler_result['compiler_stderr']}
                '''
                logger.error(message)
                raise AgentError(message, self.logger)

            # If the optimzier agent is trying to call debugger, make sure it has optimized the code 
            if self.name == "optimizer": 
                match = re.search(r"__VEC_SCOPE__", cce_code)
                if not match:
                    message = '''The code you tried to provide to the debugger agent is not optimized!
                    Make sure to optimize the cce code using vector instructions such as `vlds` before giving it to the debugger agent.
                    '''
                    logger.error(message)
                    raise AgentError(message, self.logger)
            # update arguments of debugger agent with kernel name
            tool_arguments['additional_args']["dav_lib_path"] = f"./{kernel_name}.o"
            
        if self.partition and tool_name == "optimizer":
            value = kernel_mas.PARTITION["optimizer"]
            passed_partition_val = None
            match = re.search(r"partition_(\d+)", tool_arguments["task"])
            if match:
                passed_partition_val = int(match.group(1))
            else:
                for text in tool_arguments['additional_args'].values():
                    match = re.search(r"partition_(\d+)", text)
                    if match:
                        passed_partition_val = int(match.group(1))
                        break
            if passed_partition_val is None:
                message = f'''
                Please provide the partition file name like `partition_i.txt.`
                `i` should be the number of partition to be processed.  
                '''
                logger.error(message)
                raise AgentError(message, self.logger)
            elif passed_partition_val != value:
                message = f'''
                Invalid partition is provided to the optimizer agent! 
                The correct partition to provide is partition_{value}.txt. 
                '''
                logger.error(message)
                raise AgentError(message, self.logger)
    
    def process_tool_calls(
        self, chat_message: ChatMessage, memory_step: ActionStep
    ) -> Generator[ToolCall | ToolOutput]:
        """Process tool calls from the model output and update agent memory.

        Args:
            chat_message (`ChatMessage`): Chat message containing tool calls from the model.
            memory_step (`ActionStep)`: Memory ActionStep to update with results.

        Yields:
            `ToolCall | ToolOutput`: The tool call or tool output.
        """
        parallel_calls: dict[str, ToolCall] = {}
        assert chat_message.tool_calls is not None
        for chat_tool_call in chat_message.tool_calls:
            tool_call = ToolCall(
                name=chat_tool_call.function.name, arguments=chat_tool_call.function.arguments, id=chat_tool_call.id
            )
            yield tool_call
            parallel_calls[tool_call.id] = tool_call

        # Helper function to process a single tool call
        def process_single_tool_call(tool_call: ToolCall) -> ToolOutput:
            tool_name = tool_call.name
            tool_arguments = tool_call.arguments or {}
            if tool_name == "final_answer" and \
                isinstance(tool_arguments, dict) and \
                len(tool_arguments.keys()) != 1:
                tool_arguments = {"answer": tool_arguments["choices"][0]['message']['content']}

            self._check_agent_input(tool_name, tool_arguments)
                
            self.logger.log(
                Panel(Text(f"Calling tool: '{tool_name}' with arguments: {tool_arguments}")),
                level=LogLevel.INFO,
            )
            tool_call_result = self.execute_tool_call(tool_name, tool_arguments)
            tool_call_result_type = type(tool_call_result)
            observation = str(tool_call_result).strip()
            self.logger.log(
                f"Observations: {observation.replace('[', '|')}",  # escape potential rich-tag-like components
                level=LogLevel.INFO,
            )
            is_final_answer = tool_name == "final_answer"

            return ToolOutput(
                id=tool_call.id,
                output=tool_call_result,
                is_final_answer=is_final_answer,
                observation=observation,
                tool_call=tool_call,
            )

        # Process tool calls in parallel
        outputs = {}
        if len(parallel_calls) == 1:
            # If there's only one call, process it directly
            tool_call = list(parallel_calls.values())[0]
            tool_output = process_single_tool_call(tool_call)
            outputs[tool_output.id] = tool_output
            yield tool_output
        else:
            # If multiple tool calls, process them in parallel
            with ThreadPoolExecutor(self.max_tool_threads) as executor:
                futures = [
                    executor.submit(process_single_tool_call, tool_call) for tool_call in parallel_calls.values()
                ]
                for future in as_completed(futures):
                    tool_output = future.result()
                    outputs[tool_output.id] = tool_output
                    yield tool_output

        memory_step.tool_calls = [parallel_calls[k] for k in sorted(parallel_calls.keys())]
        memory_step.model_output = memory_step.model_output or ""
        memory_step.observations = memory_step.observations or ""
        for tool_output in [outputs[k] for k in sorted(outputs.keys())]:
            message = f"Tool call {tool_output.id}: calling '{tool_output.tool_call.name}' with arguments: {tool_output.tool_call.arguments}\n"
            # memory_step.model_output += message #TODO maybe remove this
            memory_step.observations += tool_output.observation + "\n" #TODO maybe make list
        memory_step.model_output = memory_step.model_output.rstrip("\n")
        memory_step.observations = (
            memory_step.observations.rstrip("\n") if memory_step.observations else memory_step.observations
        )

    def _step_stream(self, memory_step: ActionStep) -> Union[None, Any]:
        """
        Perform one step in the ReAct framework: the agent thinks, acts, and observes the result.
        """
        memory_messages = self.write_memory_to_messages(summary_mode=self.summary_mode) # Will not save model outputs in in the input messages
        input_messages = memory_messages
        # Add new steps in logs
        memory_step.model_input_messages = input_messages

        try:
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                output_stream = self.model.generate_stream(
                    input_messages,
                    # stop_sequences=["Observation:"],
                    guided_json=self.guided_json,
                    stop_sequences=["Observation:", "Calling tools:"],
                    tools_to_call_from=self.tools_and_managed_agents,
                )

                chat_message_stream_deltas: list[ChatMessageStreamDelta] = []
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in output_stream:
                        chat_message_stream_deltas.append(event)
                        live.update(
                            Markdown(agglomerate_stream_deltas(chat_message_stream_deltas).render_as_markdown())
                        )
                        yield event
                chat_message = agglomerate_stream_deltas(chat_message_stream_deltas)            
            else:
                chat_message: ChatMessage = self.model(
                    input_messages,
                    # stop_sequences=["Observation:"],
                    guided_json=self.guided_json,
                    stop_sequences=["Observation:", "Calling tools:"],
                    tools_to_call_from=self.tools_and_managed_agents,
                )
                if chat_message.content is None and chat_message.raw is not None:
                    log_content = str(chat_message.raw)
                else:
                    log_content = str(chat_message.content) or ""

                self.logger.log_markdown(
                    content=log_content,
                    title="Output message of the LLM:",
                    level=LogLevel.DEBUG,
                )
                
            # Record model output
            memory_step.model_output_message = chat_message
            memory_step.model_output = chat_message.content
            memory_step.token_usage = chat_message.token_usage
        except Exception as e:
            raise AgentGenerationError(f"Error while generating output:\n{e}", self.logger) from e
        
        if chat_message.tool_calls is None or len(chat_message.tool_calls) == 0:
            try:
                chat_message = self.model.parse_tool_calls(chat_message)
            except Exception as e:
                self.logger.log_markdown(
                    content=f"chat_message causing error: {chat_message}",
                    title="Output from LLM resulting parsing error:",
                    level=LogLevel.ERROR,
                )
                raise AgentParsingError(f"{e}", self.logger)
        else:
            for tool_call in chat_message.tool_calls:
                tool_call.function.arguments = parse_json_if_needed(tool_call.function.arguments)        

        final_answer, got_final_answer = None, False
        for output in self.process_tool_calls(chat_message, memory_step):
            yield output
            if isinstance(output, ToolOutput):
                if output.is_final_answer:
                    if got_final_answer:
                        raise AgentToolExecutionError(
                            "You returned multiple final answers. Please return only one single final answer!",
                            self.logger,
                        )
                    final_answer = output.output
                    got_final_answer = True

                    # Manage state variables
                    if isinstance(final_answer, str) and final_answer in self.state.keys():
                        final_answer = self.state[final_answer]
        yield ActionOutput(
            output=final_answer,
            is_final_answer=got_final_answer,
        )

    def _generate_planning_step(
        self, task, is_first_step: bool, step: int
    ) -> Generator[ChatMessageStreamDelta | PlanningStep]:
        start_time = time.time()
        if is_first_step:
            input_messages = [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[
                        {
                            "type": "text",
                            "text": populate_template(
                                self.prompt_templates["planning"]["initial_plan"],
                                variables={"task": task, "tools": self.tools, "managed_agents": self.managed_agents},
                            ),
                        }
                    ],
                )
            ]
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                plan_message_content = ""
                output_stream = self.model.generate_stream(input_messages, stop_sequences=["<end_plan>"])  # type: ignore
                input_tokens, output_tokens = 0, 0
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in output_stream:
                        if event.content is not None:
                            plan_message_content += event.content
                            live.update(Markdown(plan_message_content))
                            if event.token_usage:
                                output_tokens += event.token_usage.output_tokens
                                input_tokens = event.token_usage.input_tokens
                        yield event
            else:
                plan_message = self.model(input_messages, stop_sequences=["<end_plan>"])
                plan_message_content = plan_message.content
                input_tokens, output_tokens = (
                    (
                        plan_message.token_usage.input_tokens,
                        plan_message.token_usage.output_tokens,
                    )
                    if plan_message.token_usage
                    else (None, None)
                )
            plan = textwrap.dedent(
                f"""Here are the facts I know and the plan of action that I will follow to solve the task:\n```\n{plan_message_content}\n```"""
            )
        else:
            # Summary mode removes the system prompt and previous planning messages output by the model.
            # Removing previous planning messages avoids influencing too much the new plan.
            memory_messages = self.write_memory_to_messages(summary_mode=True)
            plan_update_pre = ChatMessage(
                role=MessageRole.SYSTEM,
                content=[
                    {
                        "type": "text",
                        "text": populate_template(
                            self.prompt_templates["planning"]["update_plan_pre_messages"], variables={"task": task}
                        ),
                    }
                ],
            )
            plan_update_post = ChatMessage(
                role=MessageRole.USER,
                content=[
                    {
                        "type": "text",
                        "text": populate_template(
                            self.prompt_templates["planning"]["update_plan_post_messages"],
                            variables={
                                "task": task,
                                "tools": self.tools,
                                "managed_agents": self.managed_agents,
                                "remaining_steps": (self.max_steps - step),
                            },
                        ),
                    }
                ],
            )
            input_messages = [plan_update_pre] + memory_messages + [plan_update_post]
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                plan_message_content = ""
                input_tokens, output_tokens = 0, 0
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in self.model.generate_stream(
                        input_messages,
                        stop_sequences=["<end_plan>"],
                    ):  # type: ignore
                        if event.content is not None:
                            plan_message_content += event.content
                            live.update(Markdown(plan_message_content))
                            if event.token_usage:
                                output_tokens += event.token_usage.output_tokens
                                input_tokens = event.token_usage.input_tokens
                        yield event
            else:
                plan_message = self.model(input_messages, stop_sequences=["<end_plan>"])
                plan_message_content = plan_message.content
                if plan_message.token_usage is not None:
                    input_tokens, output_tokens = (
                        plan_message.token_usage.input_tokens,
                        plan_message.token_usage.output_tokens,
                    )
            plan = textwrap.dedent(
                f"""I still need to solve the task I was given:\n```\n{self.task}\n```\n\nHere are the facts I know and my new/updated plan of action to solve the task:\n```\n{plan_message_content}\n```"""
            )
        log_headline = "Initial plan" if is_first_step else "Updated plan"
        self.logger.log(Rule(f"[bold]{log_headline}", style="orange"), Text(plan), level=LogLevel.INFO)
        yield PlanningStep(
            model_input_messages=input_messages,
            plan=plan,
            model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content=plan_message_content),
            token_usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            timing=Timing(start_time=start_time, end_time=time.time()),
        )

    def _execute_step(self, task: str, memory_step: ActionStep):
        """
        Override MultiStepAgent _execute_step to integrate with step() and tool execution.
        """
        result = self.step(memory_step)
        # If step != None, then final answer reached
        if result is not None:
            return result
        return None

    def _substitute_state_variables(self, arguments: dict[str, str] | str) -> dict[str, Any] | str:
        """Replace string values in arguments with their corresponding state values if they exist."""
        if isinstance(arguments, dict):
            return {
                key: self.state.get(value, value) if isinstance(value, str) else value
                for key, value in arguments.items()
            }
        return arguments    
    
    def execute_tool_call(self, tool_name: str, tool_arguments: Dict[str, Any]) -> Any:
        """
        Execute a tool or managed agent with the provided arguments.

        The arguments are replaced with the actual values from the state if they refer to state variables.

        Args:
            tool_name (`str`): Name of the tool or managed agent to execute.
            arguments (dict[str, str] | str): Arguments passed to the tool call.
        """
        # Check if the tool exists
        available_tools = {**self.tools, **self.managed_agents}
        if tool_name not in available_tools:
            raise AgentToolExecutionError(
                f"Unknown tool {tool_name}, should be one of: {', '.join(available_tools)}.", self.logger
            )

        # Get the tool and substitute state variables in arguments
        tool = available_tools[tool_name]
        arguments = self._substitute_state_variables(tool_arguments)
        is_managed_agent = tool_name in self.managed_agents

        error_msg = validate_tool_arguments(tool, arguments)
        if error_msg:
            raise AgentToolCallError(error_msg, self.logger)

        try:
            # Call tool with appropriate arguments
            if isinstance(arguments, dict):
                return tool(**arguments) if is_managed_agent else tool(**arguments, sanitize_inputs_outputs=True)
            else:
                return tool(arguments) if is_managed_agent else tool(arguments, sanitize_inputs_outputs=True)

        except Exception as e:
            # Handle execution errors
            if is_managed_agent:
                error_msg = (
                    f"Error executing request to team member '{tool_name}' with arguments {str(arguments)}: {e}\n"
                    "Please try again or request to another team member"
                )
            else:
                error_msg = (
                    f"Error executing tool '{tool_name}' with arguments {str(arguments)}: {type(e).__name__}: {e}\n"
                    "Please try again or use another tool"
                )
            raise AgentToolExecutionError(error_msg, self.logger) from e        
    

class VectorAgent(TranslateAgent):
    def __init__(
        self, 
        tools, 
        model, 
        prompt_templates = None, 
        planning_interval = None, 
        **kwargs
    ):
        super().__init__(
            tools,
            model, 
            prompt_templates,
            planning_interval,
            **kwargs
        )    

__all__ = [
    "TranslateAgent",
    "VectorAgent",
]
