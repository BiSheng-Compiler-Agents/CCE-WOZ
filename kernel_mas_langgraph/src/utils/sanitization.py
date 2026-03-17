import sys 
sys.path.insert(0, '.')

from dotenv import find_dotenv, load_dotenv
import os
from typing import *
from kernel_mas.src.utils import get_logger
import json
from pathlib import Path
from jsonschema import validate
from kernel_mas_langgraph import DATASET_PATH
import shutil
import inspect
import triton
import importlib

logger = get_logger(__name__, enable_console=True)

def check_env() -> None:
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
        _ = os.environ['REMOTE_ENV_BASH']
    except KeyError:
        raise Exception('Please set REMOTE_ENV_BASH, SSH_HOSTIP, CANN_PATH, SSH_USERNAME, and SSH_PASSWORD in the .env file!')
    
    # Check for ccec compiler
    ccec_path = shutil.which('ccec')
    ccec_not_found = True
    if ccec_path:
        ccec_not_found = False
        logger.info("Using the ccec in PATH...")
    else:
        if 'CCEC_PATH' in os.environ:
            ccec_path = os.environ['CCEC_PATH']
            if not ccec_path.endswith("ccec"):
                ccec_path = os.path.join(ccec_path, 'ccec')
            if os.path.exists(ccec_path):
                ccec_path = ccec_path.split('ccec')[0]
                os.environ["PATH"] = ccec_path + ":" + os.environ["PATH"]
                ccec_not_found = False
                logger.info("Using the ccec in CCEC_PATH...")

    if ccec_not_found:
        raise Exception('Could not find ccec compiler. Please provide its path in PATH or CCEC_PATH!')
    

    # Check for bishengir compiler
    bishengir_path = shutil.which('bishengir-compile')
    bishengir_not_found = True
    if bishengir_path:
        bishengir_not_found = False
        logger.info("Using the bishengir in PATH...")
    else:
        if 'BISHENGIR_PATH' in os.environ:
            bishengir_path = os.environ['BISHENGIR_PATH']
            if not bishengir_path.endswith("bishengir-compile"):
                bishengir_path = os.path.join(bishengir_path, 'bishengir-compile')
            if os.path.exists(bishengir_path):
                bishengir_path = bishengir_path.split('bishengir-compile')[0]
                os.environ["PATH"] = bishengir_path + ":" + os.environ["PATH"]
                bishengir_not_found = False
                logger.info("Using the bishengir in BISHENGIR_PATH...")

    if bishengir_not_found:
        raise Exception('Could not find bishengir compiler. Please provide its path in PATH or BISHENGIR_PATH!')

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
                                "class": { "type": "string" },
                                "params": { "type": "object", "default": {} }
                                },
                            "required": ["class", "params"]
                            }
                        },
                    "middlewares": {
                        "type": "array",
                        "default": [],
                        "items": { 
                            "type": "object",
                            "properties": {
                                "class": { "type": "string" },
                                "params": { "type": "object", "default": {} }
                                },
                            "required": ["class", "params"]
                            }
                        },
                    "managed_agents": {
                        "type": "array",
                        "default": [],
                        "items": { "$ref": "#" }
                        },
                    "prompt": { "type": "string", "default": "base" },
                    },
                "required": ["model", "tools", "middlewares", "managed_agents", "prompt"]
                }
            },
        "required": ["name", "class", "params"]
        }
    
    validate(config, schema)
    logger.info("Checking config items successfully completed!")
    logger.info("Conent of config file:")
    logger.info(json.dumps(config, indent=4))

def read_kernel(kernel_path: str) -> Tuple[str, str]:
    """
    Reads Triton kernel file and checks for validity of the specified path
    """
    _, ext = os.path.splitext(kernel_path)
    if ext not in ['.py', '.cce']:
        raise Exception("Invalid value for argument kernel! Kernel files must be a python file or cce file.")
    complete_path = os.path.join(DATASET_PATH, kernel_path)
    if os.path.exists(complete_path):
        with open(complete_path, 'r') as file:
            kernel_code = file.read()    
    else:
        raise Exception(f"Could not find the specified kernel file in {complete_path}.")
    
    # TODO
    # kernel_arguments that are arrays must have ptr in their names otherwise they will be treated as scalar in syntax verifier
    # Rules in input triton kernels:
    # 1- arrays must have ptr in their names
    if ext == '.py':
        kernel_module = os.path.basename(kernel_path).split('.')[0]
        spec = importlib.util.spec_from_file_location("temp_mod", os.path.join(DATASET_PATH, kernel_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernels_list = list(filter(lambda x: isinstance(x[1], triton.JITFunction), inspect.getmembers(module)))
        if len(kernels_list) != 1:
            raise Exception(f"Found zero or more than one jitted kernel in {kernel_module}!")
        kernel = kernels_list[0][1]
        previous_const_expre = False
        for param in kernel.params:
            is_constexpr = param.is_constexpr
            if previous_const_expre and not is_constexpr:
                raise ValueError("All tl.constexpr variables must be after non tl.constepxr variables!")
            if is_constexpr:
                previous_const_expre = True
            
    return kernel_code, ext
