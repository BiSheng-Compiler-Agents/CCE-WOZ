import os

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from pathlib import Path
from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, ActionStep
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from kernel_mas.src.utils import set_logger, check_env, check_config, get_logger
from kernel_mas.src.tools import CCECVerifier
from kernel_mas.src.checkers import is_compiled_correct
import yaml
from functools import partial, wraps
from argparse import ArgumentParser
import json
from kernel_mas import DATASET_PATH, CONFIG_PATH, PROMPT_PATH
import logging

logger = get_logger(__name__, enable_console=True)

def main(args):
    # Configure root logger 
    set_logger(args.experiment, level=logging.INFO)

    # Check enironment variables
    check_env()

    # Read config file 
    with open(os.path.join(CONFIG_PATH, f'{args.config}.json'), 'r') as f:
        config = json.load(f)

    # Check config file
    check_config(config)

    # Setup syntax verifier
    logger.info('Registering syntax verifier tool...')
    syntax_verifier = CCECVerifier(config["cce_compiler"])
    logger.info('Registering syntax verifier tool successfully completed')

    # Register telemetry
    logger.info('Registering telemetry...')
    register()
    SmolagentsInstrumentor().instrument()
    logger.info('Registering telemetry successfully completed.')

    # Register LLM  
    logger.info('Registering generator model...')
    model = LiteLLMModel(**(config["generator_agent"] or {}))    
    logger.info('Registering generator model successfully completed.')

    # Create wrapped function of original is_compilable function with the provided compiler flags 
    is_compiled_correct_partial = partial(is_compiled_correct, cce_flags=config["cce_compiler"],
                                        gpp_flags=config["gpp_compiler"], kernel_path=args.kernel,
                                        check_correctness=config["check_correctness"])
    @wraps(is_compiled_correct)
    def wrapped(final_answer: str, agent_memory=None):
        return is_compiled_correct_partial(final_answer, agent_memory)
    
    # Initialize prompt to the generator agent
    with open(os.path.join(PROMPT_PATH, f'{config["generator_agent_prompt"]}.yaml'), 'r') as f:
        prompt = yaml.safe_load(f)

    # Register generator agent
    logger.info('Registering generator agent...')
    agent = ToolCallingAgent(tools=[syntax_verifier], model=model, final_answer_checks=[wrapped], instructions=prompt['system']) 
    logger.info('Registering generator agent successfully completed.')
    logger.info('Content of system prompt to the generator agent:')
    logger.info(agent.system_prompt)

    # read kernel
    with open(os.path.join(DATASET_PATH, args.kernel), 'r') as file:
        kernel_code = file.read()    
    logger.info('Provided Triton kernel to translate:')
    logger.info(kernel_code)

    # Run the generator agent 
    user_prompt = prompt['user'].replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the generator agent:')
    logger.info(user_prompt)

    logger.info('Running agent...')   
    agent.run(user_prompt)
    logger.info('Running agent successfully completed.')   

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment. Used to initialize logger.")
    args = parser.parse_args()

    main(args)