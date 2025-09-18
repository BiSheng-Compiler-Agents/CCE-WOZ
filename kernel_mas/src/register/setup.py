import sys 
sys.path.insert(0, '.')

from typing import *
from kernel_mas.src.utils import get_logger
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from kernel_mas.src.agents import TranslateAgent, VectorAgent
from smolagents import ToolCallingAgent, CodeAgent, LiteLLMModel
from kernel_mas.src.models import VLLMModelClient, LiteLLMModelv2
from kernel_mas.src.tools import (
    CCECTool, FileSaveTool,
    FileLoadTool, CCECompileTool,
    InstructionRetrieverTool, ExampleRetrieverTool
    )
from kernel_mas.src.checkers import is_compiled_correct
import argparse
from functools import partial, wraps
from kernel_mas import PROMPT_PATH
import os
import yaml
import textwrap

logger = get_logger(__name__, enable_console=True)

AGENTS = {"ToolCalling": ToolCallingAgent,
          "Code": CodeAgent,
          "Translate": TranslateAgent,
          "Vector": VectorAgent}
MODELS = {"VLLM": VLLMModelClient,
          "LiteLLM": LiteLLMModel,
          "LiteLLMv2": LiteLLMModelv2}
TOOLS = {"FileSave": FileSaveTool,
         "FileLoad": FileLoadTool,
         "CCEC": CCECTool,
         "ExampleRetriever": ExampleRetrieverTool,
         "InstructionRetriever": InstructionRetrieverTool,
         "CCEC_KM": CCECompileTool}

FINAL_ANSWER_CHECKS = {"is_compiled_correct": is_compiled_correct,
                       }

def register_agent(config: Dict, args: argparse.Namespace = None) -> Tuple[Any, str]:
    agent_name = config["name"]
    agent_class = config["class"]
    agent_params = config["params"]
    logger.info(f'Registering agent {agent_name}...')

    # Register model
    core_agent_model_config = agent_params.pop("model")
    model = register_model(core_agent_model_config)

    # Register tools
    tools = []
    tool_configs = agent_params.pop("tools")
    for tool_config in tool_configs:
        tools += [register_tool(tool_config)]

    # Register managed agents and their models
    managed_agents = []
    managed_agent_configs = agent_params.pop("managed_agents")
    for managed_agent_config in managed_agent_configs:
        managed, _ = register_agent(managed_agent_config, args)
        managed_agents += [managed]

    # Register final answer checks
    final_answer_checks = []
    final_answer_checks_configs = agent_params.pop("final_answer_checks")
    for final_answer_checks_config in final_answer_checks_configs:
        final_answer_checks += [register_final_answer_check(final_answer_checks_config, args)]

    # Register prompt
    prompt_file_name = agent_params.pop("prompt")
    with open(os.path.join(PROMPT_PATH, f'{prompt_file_name}.yaml'), 'r') as f:
        prompt_templates = yaml.safe_load(f)
    user_prompt = prompt_templates.pop("user_prompt", None)
        
    if agent_class not in AGENTS.keys():
        logger.error((f"Given agent class is {agent_class}. "
                      f"Please select from the list of available agents:\n{AGENTS.keys()}"))
        raise Exception((f"Given agent class is {agent_class}. "
                         f"Please select from the list of available agents:\n{AGENTS.keys()}"))
    agent_cls = AGENTS.get(agent_class)
    try:
        agent = agent_cls(tools=tools, model=model, managed_agents=managed_agents,
                        final_answer_checks=final_answer_checks, **(agent_params or {}), prompt_templates=prompt_templates)  
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering tool {agent_name} successfully completed.')
    return agent, user_prompt

def register_model(model_config: Dict) -> Any:
    model_name = model_config["name"]
    model_class = model_config["class"]
    model_params = model_config["params"]
    logger.info(f'Registering model {model_name}...')
    if model_class not in MODELS.keys():
        logger.error((f"Given model class is {model_class}. "
                     f"Please select from the list of available models:\n{MODELS.keys()}"))
        raise Exception((f"Given model class is {model_class}. "
                         f"Please select from the list of available models:\n{MODELS.keys()}"))
    model_cls = MODELS.get(model_class)
    try:
        model = model_cls(**(model_params or {}))  
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering model {model_name} successfully completed.')
    return model

def register_tool(tool_config: Dict) -> Any:
    tool_name = tool_config["name"]
    tool_class = tool_config["class"]
    tool_params = tool_config["params"]
    logger.info(f'Registering tool {tool_name}...')
    if tool_class not in TOOLS.keys():
        logger.error((f"Given tool class is {tool_class}. "
                      f"Please select from the list of available tools:\n{TOOLS.keys()}"))
        raise Exception((f"Given tool class is {tool_class}. "
                      f"Please select from the list of available tools:\n{TOOLS.keys()}"))
    tool_cls = TOOLS.get(tool_class)
    try:
        tool = tool_cls(**(tool_params or {}))  
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering tool {tool_name} successfully completed.')
    return tool

def register_final_answer_check(final_answer_check_config: Dict, args: argparse.Namespace) -> Any:
    check_name = final_answer_check_config["name"]
    check_function = final_answer_check_config["function"]
    check_params = final_answer_check_config["params"]
    logger.info(f'Registering final answer check {check_name}...')
    if check_function not in FINAL_ANSWER_CHECKS.keys():
        logger.error((f"Given final answer check function is {check_function}. "
                     f"Please select from the list of available final answer checks:\n{FINAL_ANSWER_CHECKS.keys()}"))
        raise Exception((f"Given final answer check function is {check_function}. "
                     f"Please select from the list of available final answer checks:\n{FINAL_ANSWER_CHECKS.keys()}"))
    final_answer_check_func = FINAL_ANSWER_CHECKS.get(check_function)
    try:
        if final_answer_check_func is is_compiled_correct:
            final_answer_check_partial = partial(final_answer_check_func, **(check_params or {}),
                                                kernel_path=args.kernel, experiment=args.experiment)  
        else:
            final_answer_check_partial = partial(final_answer_check_func, **(check_params or {}))  
        @wraps(final_answer_check_func)
        def wrapped(final_answer: str, agent_memory=None):
            return final_answer_check_partial(final_answer, agent_memory)
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info('Registering final answer check successfully completed.')
    return wrapped

def register_telemetry(has_custom_agent : bool = False) -> None:
    logger.info('Registering default smolagents telemetry...')
    register()
    SmolagentsInstrumentor().instrument()
    logger.info('Registering smolagents telemetry successfully completed.')
    
    # Custom agent subclassing from 'MultiStepAgent' needs a special handler for OpenTelemetry
    if has_custom_agent:
        logger.info("Registering custom agents' telemetry...")
        