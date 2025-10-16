import shutil
from kernel_mas_langgraph import DATASET_PATH
from jsonschema import validate
from pathlib import Path
import json
from kernel_mas_langgraph.src.utils import get_logger, parse_cce_kernel, parse_triton_kernel, KernelParseError
from typing import Tuple, Dict
import os
from dotenv import load_dotenv
import sys
sys.path.insert(0, '.')


logger = get_logger(__name__, enable_console=True)


def check_env() -> None:
    """
    Check environment variables are provided

    """
    logger.info("Checking environment variables...")
    env_file = Path(__file__).parent.parent.parent / 'flow/.env'
    dirname = os.path.dirname(env_file)
    if not load_dotenv(env_file):
        raise Exception(
            ("Could not find .env file! Please create a .env file with all "
             f"environment variables in the {dirname} directory."))
    try:
        _ = os.environ['SSH_HOSTIP']
        _ = os.environ['CANN_PATH']
        _ = os.environ['SSH_USERNAME']
        _ = os.environ['SSH_PASSWORD']
        _ = os.environ['REMOTE_ENV_BASH']
    except KeyError:
        raise Exception(
            'Please set REMOTE_ENV_BASH, SSH_HOSTIP, CANN_PATH, SSH_USERNAME, and SSH_PASSWORD in the .env file!')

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
        raise Exception(
            'Could not find ccec compiler. Please provide its path in PATH or CCEC_PATH!')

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
                bishengir_path = os.path.join(
                    bishengir_path, 'bishengir-compile')
            if os.path.exists(bishengir_path):
                bishengir_path = bishengir_path.split('bishengir-compile')[0]
                os.environ["PATH"] = bishengir_path + ":" + os.environ["PATH"]
                bishengir_not_found = False
                logger.info("Using the bishengir in BISHENGIR_PATH...")

    if bishengir_not_found:
        raise Exception(
            'Could not find bishengir compiler. Please provide its path in PATH or BISHENGIR_PATH!')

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
            "name": {"type": "string"},
            "class": {"type": "string"},
            "params": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "class": {"type": "string"},
                            "params": {"type": "object", "default": "Make sure to provide at least the "
                                       "api server and model id."}
                        },
                        "required": ["name", "class", "params"]
                    },
                    "tools": {
                        "type": "array",
                        "default": [],
                        "items": {
                            "type": "object",
                            "properties": {
                                "class": {"type": "string"},
                                "params": {"type": "object", "default": {}}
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
                                "class": {"type": "string"},
                                "params": {"type": "object", "default": {}}
                            },
                            "required": ["class", "params"]
                        }
                    },
                    "managed_agents": {
                        "type": "array",
                        "default": [],
                        "items": {"$ref": "#"}
                    },
                    "prompt": {"type": "string", "default": "base"},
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
        raise Exception(
            "Invalid value for argument kernel! Kernel files must be a python file or cce file.")
    complete_path = os.path.join(DATASET_PATH, kernel_path)
    if os.path.exists(complete_path):
        with open(complete_path, 'r') as file:
            kernel_code = file.read()
    else:
        raise Exception(
            f"Could not find the specified kernel file in {complete_path}.")

    # TODO
    # kernel_arguments that are arrays must have ptr in their names otherwise
    # they will be treated as scalar in syntax verifier
    # Rules in input triton kernels:
    # 1- arrays must have ptr in their names
    try:
        if ext == '.py':
            parsed_kernel_code, _, _, _ = parse_triton_kernel(kernel_code)
        elif ext == '.cce':
            parsed_kernel_code, _, _ = parse_cce_kernel(kernel_code)
    except KernelParseError as e:
        raise Exception(e)

    return parsed_kernel_code, ext
