import tempfile
import shutil
from kernel_mas_langgraph.src.utils import TaskFailedError
from langgraph.errors import GraphRecursionError
from kernel_mas_langgraph.flow.run_create_db import FilesDataBase, StoreDataBase
import uuid
from pathlib import Path
from jinja2 import Template
import logging
from kernel_mas_langgraph import DATASET_PATH, CONFIG_PATH, RECURSION_LIMIT, OUTPUT_PATH
from opentelemetry import trace
from phoenix.otel import register
import json
from argparse import ArgumentParser
from langchain_core.runnables import RunnableConfig
from kernel_mas_langgraph.src.register import AgentFactory
from kernel_mas_langgraph.src.utils import set_logger, check_env, check_config, get_logger, read_kernel, AgentLogger
import os
import contextlib


logger = get_logger(__name__, enable_console=True)


def main(kernel_path: str, experiment: str, config: str,
         resume: bool, dsl: str, prohibited_kernels: list[str]):
    # Configure root logger
    kernel_dir = os.path.dirname(kernel_path)
    set_logger(dirname=os.path.join(experiment, kernel_dir),
               name='log', level=logging.INFO)
    agent_logger = AgentLogger()

    # Check enironment variables
    check_env()

    # Read config file
    _, ext = os.path.splitext(config)
    config_file = f'{config}.json' if ext == '' else config
    with open(os.path.join(CONFIG_PATH, config_file), 'r') as f:
        config = json.load(f)
    globals = config.pop("globals", None)
    safe_globals = {}
    if globals:
        safe_globals = {
            k: json.dumps(v) if not isinstance(v, str) else v
            for k, v in globals.items()
        }
    safe_args = {
                    "resume": resume if isinstance(resume, str) else json.dumps(resume),
                    "kernel_path": kernel_path if isinstance(kernel_path, str) else json.dumps(kernel_path),
                    "experiment": experiment if isinstance(experiment, str) else json.dumps(experiment),
                    "dsl": dsl if isinstance(dsl, str) else json.dumps(dsl),
                }
    safe_globals.update(safe_args)
    config = json.dumps(config).replace('"{{', "{{").replace('}}"', "}}")
    tpl = Template(config)
    rendered = tpl.render(**safe_globals)
    config = json.loads(rendered)

    # Check config file
    check_config(config)

    # Setup opentelemetry
    no_tracing = bool(os.getenv("NO_TRACING", False))
    tracer = None
    if not no_tracing:
        _ = register(
            project_name="kernel_mas",
            auto_instrument=True
        )
        tracer = trace.get_tracer(__name__)

    # Update RAG database:
    store_config = globals.get('store', {})
    store_class = store_config.get('class', None)
    if store_class == 'DataBase':
        db_updater = StoreDataBase(
            store_config=store_config, dsl=dsl, prohibited_kernels=prohibited_kernels)
        db_updater.update()
    file_updater = FilesDataBase(
        dsl=dsl, prohibited_kernels=prohibited_kernels)
    file_updater.update()

    # Create MAS
    factory = AgentFactory()
    graph = agent_logger.visualize_agent_system(config)
    graph.render("multi_agent_graph", format="png")
    agent_cls, agent, user_prompt = factory.create_agent(config)

    # read kernel
    kernel_code, file_extension = read_kernel(kernel_path)

    # Run the MAS
    user_prompt = user_prompt.replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the core agent:')
    logger.info(user_prompt)
    logger.info('Running agent...')
    config: RunnableConfig = {"recursion_limit": RECURSION_LIMIT, "configurable": {
        "thread_id": str(uuid.uuid4())}}
    # If the subagents don't call any tools the run is terminated.
    # Any channel in agent states need to get a value in runtime or they won't exist.
    # Only channels in input_schema of agents will be updated in runtime and nothing else. Even if we provide them!
    kernel_name = Path(os.path.dirname(kernel_path)).parts[-1]
    with (tracer.start_as_current_span(kernel_name) if tracer is not None
            else contextlib.nullcontext()):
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


def main_wrapper(kernel_path: str, experiment: str, config: str,
                 resume: bool, dsl: str, prohibited_kernels):
    kernel_dir = os.path.dirname(kernel_path)
    kernel_dir_full = os.path.join(DATASET_PATH, kernel_dir)
    experiment_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)
    basename = os.path.basename(kernel_path)
    kernel_name = basename.split('.')[0]
    with tempfile.TemporaryDirectory(prefix=f"{kernel_name}_copy_", dir=DATASET_PATH) as temp_path:
        shutil.copytree(kernel_dir_full, temp_path, dirs_exist_ok=True)
        relative_temp_path = str(Path(temp_path).relative_to(DATASET_PATH))
        temp_experiment_dir = os.path.join(OUTPUT_PATH, experiment, relative_temp_path)
        if resume and os.path.exists(experiment_dir):
            shutil.copytree(experiment_dir,
                            temp_experiment_dir, dirs_exist_ok=True)
        kernel_path = os.path.join(relative_temp_path, basename)
        try:
            main(kernel_path, experiment, config, resume, dsl, prohibited_kernels)
        except Exception as e:
            logger.error(str(e))
        finally:  # Covers keyboard interrupts and all other exceptions
            if os.path.exists(temp_experiment_dir):
                shutil.copytree(temp_experiment_dir,
                                experiment_dir, dirs_exist_ok=True)
                shutil.rmtree(temp_experiment_dir)


if __name__ == "__main__":
    parser = ArgumentParser(
        description='Multi-Agent System CCE Kernel Generation')
    parser.add_argument('--config', required=True, type=str,
                        help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel_path', required=True, type=str,
                        help=("Path to the Triton kernel source code in the datasets folder "
                              "(e.g. Triton_kernels/vector-add_kernel.py)."))
    parser.add_argument('--experiment', required=True,
                        type=str, help="Name of the experiment.")
    parser.add_argument('--dsl', required=True, type=str, help="Target dsl.")
    parser.add_argument('--resume', action='store_true',
                        help="Resume an unfinished run of a kernel")
    parser.add_argument('--prohibited_kernels', nargs='*', type=str, default=[],
                        help="List of prohibited kernels to not include in RAG databases.")
    args = parser.parse_args()

    main_wrapper(args.kernel_path, args.experiment,
                 args.config, args.resume,
                 args.dsl, args.prohibited_kernels)
