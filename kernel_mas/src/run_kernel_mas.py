import sys
sys.path.insert(0, '.')

from pathlib import Path
from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, ActionStep
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from kernel_mas.src.utils import set_logger
from kernel_mas.src.tools import SyntaxVerifier
from kernel_mas.src.checkers import is_compilable, is_correct
import yaml
from functools import partial, wraps
import os
from argparse import ArgumentParser
import json

CONFIG_PATH = Path(__file__).parent.parent / 'configs'
PROMPT_PATH = Path(__file__).parent.parent / 'prompts'
DATASET_PATH = Path(__file__).parent.parent / 'datasets'

def main(args):
    # Read config fle 
    with open(os.path.join(CONFIG_PATH, f'{args.config}.json'), 'r') as f:
        config = json.load(f)
    
    # Configure root logger 
    set_logger(config['experiment'])

    # Setup syntax verifier
    compiler_flags = config["compiler"]
    syntax_verifier = SyntaxVerifier()
    syntax_verifier.set_compiler_flags(compiler_flags)

    # Register telemetry
    register()
    SmolagentsInstrumentor().instrument()

    # Register LLM  
    model = LiteLLMModel(**config["generator_agent"])    

    # Create wrapped function of original is_compilable function with the provided compiler flags 
    is_compilable_partial = partial(is_compilable, flags=compiler_flags)
    @wraps(is_compilable)
    def wrapped(final_answer: str, agent_memory=None):
        return is_compilable_partial(final_answer, agent_memory)
    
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