import json
import os
import yaml

from typing import (
    Any,
    List,
    Dict,
    Union,
    Optional,
    Callable,
)
from enum import IntEnum
from rich.panel import Panel
from rich.text import Text
from rich.console import (
    Console,
    Group,
)
from rich.rule import Rule
from rich.syntax import Syntax

console = Console(width=200)
YELLOW_HEX = "#d4b702"

from smolagents import (
    MultiStepAgent,
    Tool,
)

from smolagents.models import (
    MessageRole,
    ChatMessage,
)

from smolagents.agents import (
    ActionStep,
    ToolCall,
    PromptTemplates,
    EMPTY_PROMPT_TEMPLATES,
    populate_template,
)

from smolagents.utils import (
    AgentError,
    AgentGenerationError,
    AgentToolExecutionError,
)

from smolagents.agent_types import (
    AgentText,
)


class LogLevel(IntEnum):
    ERROR = 0  # Only errors
    INFO = 1  # Normal output (default)
    DEBUG = 2  # Detailed output


class TranslateAgent(MultiStepAgent):
    '''
    This is the core agent which translates Triton into Ascend C.
    '''
    def __init__(
        self,
        tools: List[Tool],
        model: Callable[[List[Dict[str, str]]], ChatMessage],
        prompt_path: Optional[str] = None,
        planning_interval: Optional[int] = None,
        **kwargs,
    ):
        yaml_path = os.path.join(os.path.dirname(__file__), "../../", "prompts", prompt_path)
        with open(yaml_path, "r") as f:
            prompt_templates = yaml.safe_load(f)
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=prompt_templates,
            planning_interval=planning_interval,
            **kwargs,
        )
        self.context = {}

    def initialize_system_prompt(self) -> str:
        system_prompt = populate_template(
            self.prompt_templates.get("system_prompt", ""),
            variables={"tools": self.tools, "managed_agents": self.managed_agents},
        )
        return system_prompt

    def step(self, memory_step: ActionStep) -> Union[None, Any]:
        """
        Perform one step in the ReAct framework: the agent thinks, acts, and observes the result.
        Returns None if the step is not final.
        """
        memory_messages = self.write_memory_to_messages()
        self.input_messages = memory_messages

        # Add new steps in logs
        memory_step.agent_memory = memory_messages.copy()

        try:
            model_message: ChatMessage = self.model(
                memory_messages,
                tools_to_call_from=list(self.tools.values()),
                stop_sequences=["Observation:"],
                max_new_tokens=16000,
                grammar=self.grammar,
            )
            memory_step.model_output_message = model_message

            if not model_message.tool_calls:
                raise Exception("Model did not call any tools. Call `final_answer` tool to return a final answer.")

            tool_call = model_message.tool_calls[0]
            tool_name, tool_call_id = tool_call.function.name, tool_call.id
            tool_arguments = tool_call.function.arguments

        except Exception as e:
            self.logger.log(f"Error generating tool call: {e}", level=LogLevel.ERROR)
            raise AgentGenerationError(f"Error in generating tool call with model:\n{e}", self.logger) from e

        memory_step.tool_calls = [ToolCall(name=tool_name, arguments=tool_arguments, id=tool_call_id)]

        # If LLM called 'final_answer', return it directly
        if tool_name == "final_answer":
            if isinstance(tool_arguments, dict):
                answer = tool_arguments.get("answer", tool_arguments)
            else:
                try:
                    parsed = json.loads(tool_arguments)
                    parsed_final_answer = parsed["choices"][0]["message"]["content"]
                    answer = json.loads(parsed_final_answer.strip("<tool_call>").strip("</tool_call>"))["arguments"]["answer"]
                except Exception:
                    answer = tool_arguments

            if isinstance(answer, str) and answer in self.state:
                final_answer = self.state[answer]
                self.logger.log(
                    f"[bold {YELLOW_HEX}]Final answer:[/bold {YELLOW_HEX}] Extracting key '{answer}' from state to return value '{final_answer}'.",
                    level=LogLevel.INFO,
                )
            else:
                final_answer = answer
                self.logger.log(
                    Text(f"Final answer:\n{final_answer}", style=f"bold {YELLOW_HEX}"),
                    level=LogLevel.INFO,
                )
            memory_step.action_output = final_answer
            return final_answer

        # Otherwise, execute 'tool_call'
        if tool_arguments is None:
            tool_arguments = {}

        observation = self.execute_tool_call(tool_name, tool_arguments)
        observation_type = type(observation)

        if observation_type in (AgentText,):
            observation_name = "Success" if observation_type == AgentText else f"Expected 'AgentText' got {observation_type}"
            self.state[observation_name] = observation
            updated_information = f"{observation.to_raw()}"
            self.logger.log(
                Group(
                    Rule(
                        f"[italic]Output of {tool_name}:",
                        align="left",
                        style="orange",
                    ),
                    Syntax(
                        observation.to_string(),
                        lexer="c",
                        theme="github-dark",
                        word_wrap=True,
                    ),
                ),
                level=LogLevel.INFO,
            )
        else:
            updated_information = str(observation).strip()
            self.logger.log(f"Observations: {updated_information}", level=LogLevel.INFO)

        memory_step.observations = updated_information
        self.context['memory_step'] = memory_step
        return None

    def _execute_step(self, task: str, memory_step: ActionStep):
        """
        Override MultiStepAgent _execute_step to integrate with step() and tool execution.
        """
        result = self.step(memory_step)
        # If step != None, then final answer reached
        if result is not None:
            return result
        return None
    
    def execute_tool_call(self, tool_name: str, tool_arguments: Dict[str, Any]) -> Any:
        if tool_name not in self.tools:
            raise AgentToolExecutionError(f"Tool '{tool_name}' not found in agent tools.", self.logger)
        
        tool = self.tools[tool_name]
        try:
            result = tool(tool_arguments)
        except Exception as e:
            self.logger.log(f"Error executing tool '{tool_name}': {e}", level=LogLevel.ERROR)
            raise AgentToolExecutionError(f"Error executing tool '{tool_name}': {e}", self.logger) from e
        
        return result    

__all__ = [
    "TranslateAgent",
]
