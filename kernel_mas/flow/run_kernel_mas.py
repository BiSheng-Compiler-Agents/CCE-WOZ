import os

cwd = os.getcwd()
assert 'kernel_mas' in os.listdir(cwd), "Please run the tool from project root directory!"

# assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from kernel_mas.src.utils import set_logger, check_env, check_config, get_logger, read_kernel
from kernel_mas.src.register import register_telemetry, register_agent
from argparse import ArgumentParser
import json
from kernel_mas import DATASET_PATH, CONFIG_PATH
import logging
from jinja2 import Template
from pathlib import Path
import shutil 

logger = get_logger(__name__, enable_console=True)

def main(args):
    # Configure root logger 
    kernel_dir = os.path.dirname(args.kernel)
    set_logger(dirname=os.path.join(args.experiment, kernel_dir), name='log', level=logging.INFO)

    # Check enironment variables
    check_env()

    # Clear temp folder
    temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
    if os.path.exists(temp_path):
        shutil.rmtree(temp_path)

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

    config = json.loads(os.path.expandvars(json.dumps(config)))

    # Check config file
    check_config(config)
    
    # Register telemetry
    register_telemetry(config)

    # Register MAS
    agent, user_prompt = register_agent(config, args)
    logger.info('Content of system prompt to the core agent:')
    logger.info(agent.system_prompt)

    # read kernel
    kernel_code = read_kernel(args.kernel)
    logger.info('Provided Triton kernel to translate:')
    logger.info(kernel_code)

    # Run the MAS 
    user_prompt = user_prompt.replace('{ORIGINAL}', kernel_code)
    logger.info('Content of user prompt to the core agent:')
    logger.info(user_prompt)

    logger.info('Running agent...')   
    agent.run(user_prompt)
    logger.info('Running agent successfully completed.')   

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation')
    parser.add_argument('--config', required=True, type=str, help="Name of the config file in configs folder to use for the translation.")
    parser.add_argument('--kernel', required=True, type=str, help="Path to the Triton kernel source code in the datasets folder (e.g. Triton_kernels/vector-add_kernel.py).")
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment.")
    args = parser.parse_args()

    main(args)
