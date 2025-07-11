import sys 
sys.path.insert(0, '.')

from dotenv import find_dotenv, load_dotenv
import os
import subprocess
import logging
from typing import *
from kernel_mas.src.utils import get_logger
import json

logger = get_logger(__name__, enable_console=True)

def check_env() -> None:
    """
    Check environment variables are provided
    
    """
    logger.info("Checking environment variables...")
    env_file = find_dotenv()
    if not load_dotenv(env_file):
        raise Exception('Could not find .env file! Please create a .env file with all environment variables.')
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
    Check necessary config options are provided. If not set to default value with warnings.

    """
    logger.info("Checking config items...")
    if "cce_compiler" not in config.keys():
        logger.warning("cce_compiler item was not found in the config file!" \
        " Setting it to None.")
        config["cce_compiler"] = None
    if "gpp_compiler" not in config.keys():
        logger.warning("gpp_compiler item was not found in the config file!" \
        " Setting it to None.")
        config["gpp_compiler"] = None
    if "generator_agent" not in config.keys():
        raise Exception("generator_agent item was not found in the config file!" \
        " You must at least specify the model_id and api_base in the generator_agent dict.")
    if "generator_agent_prompt" not in config.keys():
        logger.warning("generator_agent_prompt item was not found in the config file!" \
        " Base prompt will be used.")
        config["generator_agent_prompt"] = 'base'
    if "check_correctness" not in config.keys():
        logger.warning("check_correctness item was not found in the config file!" \
        " Setting it to True.")
        config["check_correctness"] = True
    logger.info("Checking config items successfully completed!")
    logger.info("Conent of config file:")
    logger.info(json.dumps(config, indent=4))
