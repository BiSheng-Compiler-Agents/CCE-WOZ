import os
import asyncio

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from kernel_mas_langgraph.src.utils import set_logger, check_env, check_config, get_logger, read_kernel, AgentLogger, LogLevel
from kernel_mas_langgraph.src.register import AgentFactory
from langchain.agents.structured_output import ToolStrategy
from langchain_core.runnables import RunnableConfig
from langchain.messages import HumanMessage, AIMessage, ToolMessage
from argparse import ArgumentParser
import json
from phoenix.otel import register
from opentelemetry import trace
from kernel_mas_langgraph import DATASET_PATH, CONFIG_PATH, RECURSION_LIMIT, OUTPUT_PATH
import logging
from jinja2 import Template
from pathlib import Path
import uuid
from langgraph.pregel import Pregel
from kernel_mas_langgraph.flow.run_create_db import FilesDataBase, StoreDataBase
from langgraph.errors import GraphRecursionError
from kernel_mas_langgraph.src.utils import TaskFailedError
from langgraph.types import Command, Interrupt
import shutil
import tempfile

logger = get_logger(__name__, enable_console=True)

def main(args):
    # Configure root logger 
    kernel_dir = os.path.dirname(args.kernel_path)
    set_logger(dirname=os.path.join(args.experiment, kernel_dir), name='log', level=logging.INFO)
    agent_logger = AgentLogger()

    # Check enironment variables
    check_env()

    # Read config file 
    _, ext = os.path.splitext(args.config)
    config_file = f'{args.config}.json' if ext == '' else args.config 
    with open(os.path.join(CONFIG_PATH, config_file), 'r') as f:
        config = json.load(f)
    globals = config.pop("globals", None)
    safe_globals = {}
    if globals:
        safe_globals = {
            k: json.dumps(v) if not isinstance(v, str) else v
            for k, v in globals.items()
            }
    safe_args = {k: json.dumps(v) if not isinstance(v, str) else v
                for k, v in vars(args).items()
                }
    safe_globals.update(safe_args)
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
    tracer = trace.get_tracer(__name__)

    # Update RAG database:
    store_config = globals.get('store', {})
    store_class = store_config.get('class', None)
    if store_class == 'DataBase':
        db_updater = StoreDataBase(store_config=store_config, dsl=args.dsl, prohibited_kernels=args.prohibited_kernels)
        db_updater.update()
    file_updater = FilesDataBase(dsl=args.dsl, prohibited_kernels=args.prohibited_kernels)
    file_updater.update()

    # Create MAS
    factory = AgentFactory()
    graph = agent_logger.visualize_agent_system(config)
    # graph.render("multi_agent_graph", format="png")
    agent_cls, agent, user_prompt = factory.create_agent(config)

    # read kernel
    kernel_code, file_extension = read_kernel(args.kernel_path)

    # Run the MAS 
    user_prompt = user_prompt.replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the core agent:')
    logger.info(user_prompt)
    logger.info('Running agent...')   
    config: RunnableConfig = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": str(uuid.uuid4())}}
    # If the subagents don't call any tools the run is terminated.
    # Any channel in agent states need to get a value in runtime or they won't exist.
    # Only channels in input_schema of agents will be updated in runtime and nothing else. Even if we provide them!
    kernel_name = Path(os.path.dirname(args.kernel_path)).parts[-1]
    with tracer.start_as_current_span(kernel_name):
        try:
            context = {
                "agent": agent.name.lower(),
                "recursion_limit": agent_cls.recursion_limit,
                "time_limit": agent_cls.time_limit,
                "input_type": file_extension
                }
            agent_cls.stream_agent(config, user_prompt, context)
        except GraphRecursionError:
            logger.error('Reached max steps in the manager agent!')   
        except TaskFailedError as e:
            logger.error(e)

    logger.info('Running agent successfully completed.')   

def main_wrapper(args):
    kernel_dir = os.path.dirname(args.kernel_path)
    kernel_dir_full = os.path.join(DATASET_PATH, kernel_dir)
    experiment_dir = os.path.join(OUTPUT_PATH, args.experiment, kernel_dir)
    basename = os.path.basename(args.kernel_path)
    kernel_name = basename.split('.')[0]
    with tempfile.TemporaryDirectory(prefix=f"{kernel_name}_copy_", dir=DATASET_PATH) as temp_path:
        shutil.copytree(kernel_dir_full, temp_path, dirs_exist_ok=True)
        relative_temp_path = str(Path(temp_path).relative_to(DATASET_PATH))
        args.kernel_path = os.path.join(relative_temp_path, basename)
        main(args)
        temp_experiment_dir = os.path.join(OUTPUT_PATH, args.experiment, relative_temp_path)
        if os.path.exists(temp_experiment_dir):
            shutil.copytree(temp_experiment_dir, experiment_dir, dirs_exist_ok=True)
            shutil.rmtree(temp_experiment_dir)

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel_path', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment.")
    parser.add_argument('--dsl', required=True, type=str, help="Target dsl.")
    parser.add_argument('--resume', action='store_true', help="Resume an unfinished run of a kernel")
    parser.add_argument('--prohibited_kernels', nargs='*', type=str, default=[], help="List of prohibited kernels to not include in RAG databases.")
    args = parser.parse_args()

    main_wrapper(args)
