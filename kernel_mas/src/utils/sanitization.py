import sys 
sys.path.insert(0, '.')

from dotenv import find_dotenv, load_dotenv
import os
from typing import *
from kernel_mas.src.utils import get_logger
import json
from pathlib import Path
from jsonschema import validate
from kernel_mas import DATASET_PATH

logger = get_logger(__name__, enable_console=True)

def check_env(working_dir : str = None) -> None:
    """
    Check environment variables are provided
    
    """
    logger.info("Checking environment variables...")
    env_file = Path(__file__).parent.parent.parent / 'flow/.env'
    dirname = os.path.dirname(env_file)
    if not load_dotenv(env_file):
        raise Exception(f'Could not find .env file! Please create a .env file with all environment variables in the {dirname} directory.')
    try: 
        _ = os.environ['SSH_HOSTIP']
        _ = os.environ['CANN_PATH']    
        _ = os.environ['SSH_USERNAME']
        _ = os.environ['SSH_PASSWORD']
    except KeyError:
        raise Exception('Please set SSH_HOSTIP, CANN_PATH, SSH_USERNAME, and SSH_PASSWORD in the .env file!')

    # Write/Overwrite new variables into the .env file
    with open(env_file, 'r') as f:
        existing_lines = f.readlines()

    logger.info("Checking environment variables successfully completed!")
    logger.info("Conent of .env file:")
    logger.info(''.join(existing_lines))

def check_config(config: Dict) -> None:
    """
    Check necessary config options are provided.

    """
    logger.info("Checking config items...")

    schema = {
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "class": { "type": "string" },
            "params": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "class": { "type": "string" },
                            "params": { "type": "object", "default": "Make sure to provide at least the api server and model id." }
                            },
                        "required": ["name", "class", "params"]
                        },
                    "tools": {
                        "type": "array",
                        "default": [],
                        "items": { 
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "class": { "type": "string" },
                                "params": { "type": "object", "default": {} }
                                },
                            "required": ["name", "class", "params"]
                            }
                        },
                    "managed_agents": {
                        "type": "array",
                        "default": [],
                        "items": { "$ref": "#" }
                        },
                    "final_answer_checks": {
                        "type": "array",
                        "default": [],
                        "items": { 
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "function": { "type": "string" },
                                "params": { "type": "object", "default": {} }
                                },
                            "required": ["name", "function", "params"]
                            }
                        },
                    "prompt": { "type": "string", "default": "base" },
                    "name": { "type":  ["string", "null"], "default": "Must be initialized for managed agents. Set to null for core agent." },
                    "description": { "type": ["string", "null"], "default": "Must be initialized for managed agents. Set to null for core agent." }
                    },
                "required": ["model", "tools", "managed_agents", "final_answer_checks", "prompt", "name", "description"]
                }
            },
        "required": ["name", "class", "params"]
        }
    
    validate(config, schema)
    logger.info("Checking config items successfully completed!")
    logger.info("Conent of config file:")
    logger.info(json.dumps(config, indent=4))

def read_kernel(kernel_path: str) -> str:
    """
    Reads Triton kernel file and checks for validity of the specified path
    """
    _, ext = os.path.splitext(kernel_path)
    if ext != '.py':
        raise Exception("Invalid argument for kernel! Triton kernel file must be a python file.")
    complete_path = os.path.join(DATASET_PATH, kernel_path)
    if os.path.exists(complete_path):
        with open(complete_path, 'r') as file:
            kernel_code = file.read()    
    else:
        raise Exception(f"Could not find the specified Triton kernel file in {complete_path}.")
    
    return kernel_code
