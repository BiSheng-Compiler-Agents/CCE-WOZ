import sys
sys.path.insert(0, '.')

from pathlib import Path
from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, ActionStep
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from kernel_mas.src.utils import set_logger, check_env
from kernel_mas.src.tools import SyntaxVerifier
from kernel_mas.src.checkers import is_compiled_correct
import yaml
from functools import partial, wraps
import os
from argparse import ArgumentParser
import json
from kernel_mas import DATASET_PATH, CONFIG_PATH, PROMPT_PATH
import logging

logger = logging.getLogger(__name__)

def main(args):
    # Read config file 
    with open(os.path.join(CONFIG_PATH, f'{args.config}.json'), 'r') as f:
        config = json.load(f)

    # Configure root logger 
    set_logger(config['experiment'])

    # Configure enironment variables
    check_env()

    # Setup syntax verifier
    syntax_verifier = SyntaxVerifier(config["cce_compiler"])

    # Register telemetry
    register()
    SmolagentsInstrumentor().instrument()

    # Register LLM  
    model = LiteLLMModel(**config["generator_agent"])    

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
    agent = ToolCallingAgent(tools=[syntax_verifier], model=model, final_answer_checks=[wrapped], instructions=prompt['system']) 

    # read kernel
    with open(os.path.join(DATASET_PATH, args.kernel), 'r') as file:
        kernel_code = file.read()    

    # Run the generator agent 
    agent.run(prompt['user'].replace('{ORIGINAL}', kernel_code))


if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    args = parser.parse_args()
    main(args)