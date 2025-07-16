import sys 
sys.path.insert(0, '.')

from dotenv import find_dotenv, load_dotenv
import os
import subprocess
import logging
from typing import *
from kernel_mas.src.utils import get_logger
import json
from pathlib import Path
from jsonschema import validate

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
        _ = os.environ['SSH_USERNAME']
        _ = os.environ['SSH_PASSWORD']
    except KeyError:
        raise Exception('Please set SSH_HOSTIP, SSH_USERNAME, and SSH_PASSWORD in the .env file!')
    
    # Read username and machine name in the current server
    process = subprocess.run("echo $USER", capture_output=True, shell=True, text=True)
    if process.returncode != 0:
        raise Exception(process.stderr)
    username = process.stdout.strip()
    process = subprocess.run("uname -n", capture_output=True, shell=True, text=True)
    if process.returncode != 0:
        raise Exception(process.stderr)
    machine_name = process.stdout.strip()

    # Write/Overwrite new variables into the .env file
    with open(env_file, 'r') as f:
        existing_lines = f.readlines()
    env_variables = [l.split('=')[0].strip() for l in existing_lines]
    lines = [f"USERNAME = {username}\n", f"MACHINE_NAME = {machine_name}\n"]
    for l in lines:
        current_env_var = l.split('=')[0].strip()
        if current_env_var not in env_variables:
            existing_lines.append(l)
        else:
            existing_lines[env_variables.index(current_env_var)] = l
    with open(env_file, 'w') as f:
        f.writelines(existing_lines)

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
