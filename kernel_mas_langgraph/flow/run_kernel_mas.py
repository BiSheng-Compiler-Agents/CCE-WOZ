import os

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from kernel_mas_langgraph.src.utils import set_logger, check_env, check_config, get_logger, read_kernel
from kernel_mas_langgraph.src.register import AgentFactory
from langchain.agents.structured_output import ToolStrategy
from langchain_core.runnables import RunnableConfig
from argparse import ArgumentParser
import json
from phoenix.otel import register
from kernel_mas_langgraph import DATASET_PATH, CONFIG_PATH
import logging
from jinja2 import Template
from pathlib import Path
import uuid

logger = get_logger(__name__, enable_console=True)

def main(args):
    # Configure root logger 
    kernel_dir = os.path.dirname(args.kernel_path)
    set_logger(dirname=os.path.join(args.experiment, kernel_dir), name='log', level=logging.INFO)

    # Check enironment variables
    check_env()

    # Read config file 
    _, ext = os.path.splitext(args.config)
    config_file = f'{args.config}.json' if ext == '' else args.config 
    with open(os.path.join(CONFIG_PATH, config_file), 'r') as f:
        config = json.load(f)
    globals = config.pop("globals", None)
    if globals:
        safe_globals = {
            k: json.dumps(v) if not isinstance(v, str) else v
            for k, v in globals.items()
            }
        config = json.dumps(config).replace('"{{', "{{").replace('}}"', "}}")
        tpl = Template(config)
        rendered = tpl.render(**safe_globals)
        config = json.loads(rendered)

    # Check config file
    check_config(config)
    
    # Setup opentelemetry
    tracer_provider = register(
        project_name="kernel_mas",
        auto_instrument=True 
        )

    # Create MAS
    factory = AgentFactory()
    _, agent, user_prompt = factory.create_agent(config, args)

    # read kernel
    kernel_code = read_kernel(args.kernel_path)

    # Run the MAS 
    user_prompt = user_prompt.replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the core agent:')
    logger.info(user_prompt)
    logger.info('Running agent...')   
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid.uuid4())}}
    # If the subagents don't call any tools the run is terminated.
    for namespace, step in agent.stream(  
        {"messages": {"role": "user", "content": user_prompt}},
        config,
        subgraphs=True,
        stream="values"
        ):
        for update in step.values():
            for message in update.get("messages", []):
                message.pretty_print()
    logger.info('Running agent successfully completed.')   

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel_path', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment.")
    args = parser.parse_args()

    main(args)
