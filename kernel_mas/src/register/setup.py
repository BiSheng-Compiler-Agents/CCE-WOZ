import sys 
sys.path.insert(0, '.')

from typing import *
from kernel_mas.src.utils import get_logger
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from wrapt import wrap_function_wrapper
from opentelemetry import trace as trace_api
from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.smolagents._wrappers import _RunWrapper, _StepWrapper, _ModelWrapper, _ToolCallWrapper
from kernel_mas.src.agents import TranslateAgent, VectorAgent
from smolagents import ToolCallingAgent, CodeAgent, LiteLLMModel, ActionStep, PlanningStep, Model
from kernel_mas.src.models import VLLMModelClient, LiteLLMModelv2
from kernel_mas.src.tools import \
CCECTool, FileSaveTool, FileLoadTool, \
CCECompileTool, ExampleRetrieverTool, HostRetrieverTool, \
InstructionRetrieverTool, TSPTool, \
CorrectnessTool, PartitionTool, CombinerTool
from kernel_mas.src.checkers import is_compiled_correct, debugger_final_answer
from kernel_mas.src.callbacks import summarize_memory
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
         "Correctness": CorrectnessTool,
         "ExampleRetriever": ExampleRetrieverTool,
         "HostRetriever": HostRetrieverTool,
         "InstructionRetriever": InstructionRetrieverTool,
         "CCEC_KM": CCECompileTool,
         "TSP": TSPTool,
         "Partition": PartitionTool,
         "Combiner": CombinerTool}

FINAL_ANSWER_CHECKS = {"is_compiled_correct": is_compiled_correct,
                       "debugger_final_answer": debugger_final_answer
                       }

STEP_CALLBACKS = {"summarize_memory": summarize_memory,
                       }

def register_agent(config: Dict, args: argparse.Namespace) -> Tuple[Any, str]:
    agent_name = config["name"]
    agent_class = config["class"]
    agent_params = config["params"]
    if "has_custom_agent" in config["params"]:
        config["params"].pop("has_custom_agent")
    logger.info(f'Registering agent {agent_name}...')

    # Register model
    core_agent_model_config = agent_params.pop("model")
    model = register_model(core_agent_model_config)

    # Register tools
    tools = []
    tool_configs = agent_params.pop("tools")
    for tool_config in tool_configs:
        tools += [register_tool(tool_config, args)]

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

    # Register final answer checks
    step_callbacks = []
    step_callbacks_configs = agent_params.pop("step_callbacks")
    for step_callbacks_config in step_callbacks_configs:
        step_callbacks += [register_step_callback(step_callbacks_config, args)]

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
        if agent_cls is TranslateAgent:
            agent = agent_cls(tools=tools, model=model,
                            managed_agents=managed_agents, final_answer_checks=final_answer_checks,
                            step_callbacks=step_callbacks, prompt_templates=prompt_templates,
                            experiment=args.experiment, 
                            kernel_path=args.kernel,
                            **(agent_params or {}))  
        else:
            agent = agent_cls(tools=tools, model=model,
                managed_agents=managed_agents, final_answer_checks=final_answer_checks,
                step_callbacks=step_callbacks, prompt_templates=prompt_templates,
                **(agent_params or {}))   
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering agent {agent_name} successfully completed.')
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

def register_tool(tool_config: Dict, args: argparse.Namespace) -> Any:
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
        if tool_cls in [TSPTool, PartitionTool, FileSaveTool, FileLoadTool, CorrectnessTool, CombinerTool]:
            tool = tool_cls(**(tool_params or {}), kernel_path=args.kernel, experiment=args.experiment)  
        else:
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
    debug = check_params.get("debug", False)
    partition = check_params.get("partition", False)    
    assert not (partition and not debug), "You must use a debugger agent when partition mode is active!" 
    logger.info(f'Registering final answer check {check_name}...')
    if check_function not in FINAL_ANSWER_CHECKS.keys():
        logger.error((f"Given final answer check function is {check_function}. "
                     f"Please select from the list of available final answer checks:\n{FINAL_ANSWER_CHECKS.keys()}"))
        raise Exception((f"Given final answer check function is {check_function}. "
                     f"Please select from the list of available final answer checks:\n{FINAL_ANSWER_CHECKS.keys()}"))
    final_answer_check_func = FINAL_ANSWER_CHECKS.get(check_function)
    try:
        final_answer_check_partial = partial(final_answer_check_func, **(check_params or {}),
                                            kernel_path=args.kernel, experiment=args.experiment)  
        @wraps(final_answer_check_func)
        def wrapped(final_answer: str, agent_memory=None):
            return final_answer_check_partial(final_answer, agent_memory)
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering final answer check {check_name} successfully completed.')
    return wrapped

def register_step_callback(step_callback_config: Dict, args: argparse.Namespace) -> Any:
    callback_name = step_callback_config["name"]
    callback_function = step_callback_config["function"]
    callback_params = step_callback_config["params"]
    supervisor_params = callback_params.pop("supervisor", None)
    supervisor = None
    user_prompt = None
    if supervisor_params:
        supervisor, user_prompt = register_agent(supervisor_params, args)
    logger.info(f'Registering step callback {callback_name}...')
    if callback_function not in STEP_CALLBACKS.keys():
        logger.error((f"Given step callback function is {callback_function}. "
                     f"Please select from the list of available step callbacks:\n{STEP_CALLBACKS.keys()}"))
        raise Exception((f"Given step callback function is {callback_function}. "
                     f"Please select from the list of available step callbacks:\n{STEP_CALLBACKS.keys()}"))
    step_callback_func = STEP_CALLBACKS.get(callback_function)
    try:
        step_callback_partial = partial(step_callback_func, supervisor=supervisor, prompt=user_prompt, **(callback_params or {}))  
        @wraps(step_callback_func)
        def wrapped(memory_step: ActionStep | PlanningStep, agent: Any):
            return step_callback_partial(memory_step, agent)
    except Exception as e:
        logger.error(e)
        raise Exception(e)
    logger.info(f'Registering step callback {callback_name} successfully completed.')
    return wrapped

def instrument_agent_class(
    agent_cls: Type,
    tracer: Optional[OITracer] = None,
    wrap_run: bool = True,
    wrap_step: bool = True,
    wrap_model_calls: bool = True,
    wrap_tools: bool = True,
) -> None:
    """
    Instrument a custom Smolagents Agent class:
    - wraps run() if MultiStepAgent
    - wraps step() if CodeAgent / ToolCallingAgent
    - wraps all Model subclasses __call__
    - wraps Tool.__call__

    Args:
        agent_cls: Custom agent class
        tracer: Optional OITracer. If None, a default will be created
        wrap_run: wrap agent_cls.run
        wrap_step: wrap agent_cls.step
        wrap_model_calls: wrap all Model subclasses __call__
        wrap_tools: wrap Tool.__call__
    """
    if tracer is None:
        from opentelemetry import trace as trace_api
        tracer = OITracer(trace_api.get_tracer(__name__), config=TraceConfig())

    # Wrap run()
    if wrap_run and hasattr(agent_cls, "run"):
        run_wrapper = _RunWrapper(tracer=tracer)
        wrap_function_wrapper(
            module=agent_cls.__module__,
            name=f"{agent_cls.__name__}.run",
            wrapper=run_wrapper,
        )

    # Wrap step()
    if wrap_step and hasattr(agent_cls, "step"):
        step_wrapper = _StepWrapper(tracer=tracer)
        wrap_function_wrapper(
            module=agent_cls.__module__,
            name=f"{agent_cls.__name__}.step",
            wrapper=step_wrapper,
        )

    # Wrap all Model subclasses __call__
    if wrap_model_calls:
        model_subclasses = Model.__subclasses__()
        for model_cls in model_subclasses:
            model_wrapper = _ModelWrapper(tracer=tracer)
            wrap_function_wrapper(
                module=model_cls.__module__,
                name=f"{model_cls.__name__}.__call__",
                wrapper=model_wrapper,
            )

    # Wrap Tool.__call__
    if wrap_tools:
        tool_wrapper = _ToolCallWrapper(tracer=tracer)
        wrap_function_wrapper(
            module="smolagents",
            name="Tool.__call__",
            wrapper=tool_wrapper,
        )

def register_telemetry(config : Dict = None, has_custom_agent : bool = False) -> None:
    logger.info('Registering default smolagents telemetry...')
    register()
    SmolagentsInstrumentor().instrument()
    logger.info('Registering smolagents telemetry successfully completed.')
    
    # Custom agent subclassing from 'MultiStepAgent' needs a special handler for OpenTelemetry
    if config and config.get("params", {}).get("has_custom_agent", False):
        logger.info("Registering custom agents' telemetry...")
        from openinference.instrumentation import OITracer, TraceConfig
        tracer = OITracer(trace_api.get_tracer("my_instrumentation"), config=TraceConfig())
        instrument_agent_class(TranslateAgent, tracer=tracer)
        logger.info("Registering custom agents' telemetry successfully completed.")
        