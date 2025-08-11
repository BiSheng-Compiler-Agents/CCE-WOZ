from smolagents import ActionStep, PlanningStep, AgentParsingError
from typing import Any
import re

def summarize_memory(memory_step: ActionStep | PlanningStep, agent: Any, supervisor: Any = None, prompt: str = None, remove_tool_calls: bool = True) -> None:
    task = agent.task
    action = memory_step.model_output
    if not memory_step.is_final_answer: # if final answer passes checks, do nothing
        # The tool calls are not necessary. Plus, they are added to the model_output in translate_agent
        if remove_tool_calls and memory_step.tool_calls:
            memory_step.tool_calls = None
        if supervisor and memory_step.error:
            error = str(memory_step.error)
            max_step_error = len(re.findall("Reached max steps.", error)) != 0
            if not max_step_error:
                prompt_filled = prompt.replace('{OBSERVATIONS}', error)
                prompt_filled = prompt_filled.replace('{ACTION}', action)
                supervisor_response = supervisor.run(prompt_filled)
                memory_step.error = error + "\n" + supervisor_response
                # memory_step.error = supervisor_response
        # use elif because only final answer may have both observation and error
        elif supervisor and memory_step.observations:
            observation = memory_step.observations
            rag_output = len(re.findall("Retrieved documents:", observation)) != 0
            io_output = len(re.findall("Loaded file content:", observation)) != 0
            if not rag_output and not io_output:
                prompt_filled = prompt.replace('{OBSERVATIONS}', observation)
                prompt_filled = prompt_filled.replace('{ACTION}', action)
                supervisor_response = supervisor.run(prompt_filled)
                # memory_step.observations = supervisor_response
                memory_step.observations += "\n" + supervisor_response
