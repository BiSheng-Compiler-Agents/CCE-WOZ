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
from kernel_mas_langgraph import DATASET_PATH, CONFIG_PATH
import logging
from jinja2 import Template
from pathlib import Path
import uuid
from langmem import create_manage_memory_tool, create_search_memory_tool, create_prompt_optimizer
from langgraph.pregel import Pregel
from kernel_mas_langgraph.flow.run_create_db import update_agents_db
from langgraph.errors import GraphRecursionError
from kernel_mas_langgraph.src.utils import TaskFailedError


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
    update_agents_db(args.prohibited_kernels)

    # Create MAS
    factory = AgentFactory()
    graph = agent_logger.visualize_agent_system(config)
    graph.render("multi_agent_graph", format="png")
    agent_cls, agent, user_prompt = factory.create_agent(config)

    # read kernel
    kernel_code = read_kernel(args.kernel_path)

    # Run the MAS 
    user_prompt = user_prompt.replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the core agent:')
    logger.info(user_prompt)
    logger.info('Running agent...')   
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid.uuid4())}}
    # If the subagents don't call any tools the run is terminated.
    # Any channel in agent states need to get a value in runtime or they won't exist.
    # Only channels in input_schema of agents will be updated in runtime and nothing else. Even if we provide them!
    agent_logger.log_task(user_prompt, title=agent.name)
    kernel_name = Path(os.path.dirname(args.kernel_path)).parts[-1]
    with tracer.start_as_current_span(kernel_name):
        try:
            for namespace, step in agent.stream(  
                {"messages": {"role": "user", "content": user_prompt}},
                config,
                context={"agent": agent.name.lower(),
                        "recursion_limit": agent_cls.recursion_limit,
                        "time_limit": agent_cls.time_limit
                        },
                subgraphs=True,
                stream_mode="updates"
                ):
                for node_name, update in step.items():
                    if node_name in ['Trimming.before_model']:
                        continue
                    if update:
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage):
                                usage_metadata = message.usage_metadata
                                agent_logger.log_ai_messages(
                                    message.pretty_repr(),
                                    usage_metadata,
                                    level=LogLevel.INFO,
                                )
                            elif isinstance(message, ToolMessage):
                                agent_logger.log_tool_messages(
                                    message.pretty_repr(),
                                    level=LogLevel.INFO,
                                )
                            elif isinstance(message, HumanMessage):
                                agent_logger.log_human_messages(
                                    message.pretty_repr(),
                                    level=LogLevel.INFO,
                                )
                            else:
                                pass
                                # agent_logger.log(
                                #     message,
                                #     level=LogLevel.INFO,
                                # )
        except GraphRecursionError:
            logger.error('Reached max steps in the manager agent!')   
        except TaskFailedError as e:
            logger.error(e)

    logger.info('Running agent successfully completed.')   

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel_path', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment.")
    parser.add_argument('--prohibited_kernels', nargs='*', type=str, default=[], help="List of prohibited kernels to not include in RAG databases.")
    args = parser.parse_args()

    main(args)
