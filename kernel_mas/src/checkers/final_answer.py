import sys
sys.path.insert(0, '.')

from kernel_mas.src.tools import CCECTool, CorrectnessTool
import os
from kernel_mas.src.utils import check_env, find_host_code, get_logger
from pathlib import Path
import kernel_mas
from kernel_mas import OUTPUT_PATH, DATASET_PATH
import shutil
from typing import *
import re

logger = get_logger(__name__, enable_console=True)

def is_compilable(cce_file: str, cce_flags: Dict) -> bool:
    logger.info("Checking compilation of final answer...")
    compile_result = CCECTool.compile(cce_file, **(cce_flags or {}))
    if not compile_result['status']:
        # raise compiler error instead of returning False for additional info
        logger.error(compile_result['compiler_stderr'])
        raise Exception(compile_result['compiler_stderr']) # logging does not send error to the LLM. Must raise an error
    
    logger.info("Checking compilation of final answer successfully completed.")
    
    return True

def is_correct(output_dir: str,
                experiment: str, gpp_flags: Dict,
                host_code_compile_only: bool 
                ) -> Tuple[bool, float]:
    logger.info("Checking correctness of final answer...")

    # Find host code
    host_file = find_host_code(output_dir)
    host_compilation_result, correctness_result = CorrectnessTool.verify(host_file, output_dir,
                                                                        experiment, host_code_compile_only,
                                                                        **gpp_flags)

    if not host_compilation_result['status']:
        message = f'''
        The host code cannot be compiled due to following errors:
        {host_compilation_result['compiler_stderr']}
        ''' 
        logger.error(message)
        raise Exception(message)
    logger.info("Code is compiled!")

    execution_time = 0.0
    if not host_code_compile_only:
        host_code_log = correctness_result['correctness_stdout']
        error_log = correctness_result['correctness_stderr']
        if not correctness_result["status"]:
            logger.error(error_log)
            raise Exception(error_log)

        # Check if CCE kernel output matches Triton kernel output
        result = re.findall("❌ Output mismatch.", host_code_log)
        if result != []:
            logger.error(host_code_log)
            raise Exception(host_code_log)

        logger.info(host_code_log)
        execution_time = correctness_result['execution_time']
    logger.info("Checking correctness of final answer successfully completed.")

    return True, execution_time

    
# Order of arguments matter in this function. final_answer and agent_memory should always be first and second argument. 
def is_compiled_correct(final_answer: str, agent_memory,
                        cce_flags: Dict, gpp_flags: Dict,
                        kernel_path: str, experiment: str,
                        check_correctness: bool = True,
                        agent: str = None,
                        ) -> bool:

    logger.info("Checking compilation and correctness of final answer...")
    logger.info("Final answer provided by the agent:")
    logger.info(final_answer)

    if agent == "optimizer": 
        match = re.search(r"__VEC_SCOPE__", final_answer)
        if not match:
            message = '''The code in your final answer is not optimized!
            Make sure to optimize the cce code using vector instructions such as `vlds` before outputing your final answer.
            '''
            logger.error(message)
            raise Exception(message)

    kernel_name = os.path.basename(kernel_path).split('.')[0]
    kernel_dir = os.path.dirname(kernel_path)
    output_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)
    os.makedirs(output_dir, exist_ok=True)

    temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
    os.makedirs(temp_path, exist_ok=True)

    # Copy host code and golden data for the kernel into the temp directory 
    shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), temp_path, dirs_exist_ok=True)

    # Write final anaswer (cce kernel) to the output directory
    cce_file_output = os.path.join(temp_path, f'{kernel_name}.cce')
    with open(cce_file_output, 'w') as f:
        f.write(final_answer)
        
    try:
        # Check if cce kernel code can be compiled
        is_compilable(cce_file_output, cce_flags)
        logger.info("Code is compiled!")

        # Check if kernel code output is correct 
        if check_correctness:
            is_correct(temp_path,
                    experiment, gpp_flags, 
                    False)
            logger.info("Code is compiled and its output is correct!")
    except Exception as e:
        raise Exception(e)
    finally:
        # clean up temp directory
        shutil.rmtree(temp_path)

    # Write agent's response to the output directroy if checks pass (for RAG database)
    # if code is compiled and correct, the flow should move to the next partition so we increase partition number
    # This won't work if the agent cheats and outputs a simple code instead of actual translated code
    file_name = f'{kernel_name}_{agent}.cce'
    cce_file = os.path.join(output_dir, file_name)
    with open(cce_file, 'w') as f:
        f.write(final_answer)

    logger.info("Checking compilation and correctness of final answer successfully completed.")

    return True

if __name__ == "__main__":
    # FOR DEBUGGING
    import json 
    with open('./kernel_mas/src/checkers/kernel.cce', 'r') as f:
        kernel = f.read()
    with open(os.path.join('./kernel_mas/configs/base.json'), 'r') as f:
        config = json.load(f)
    check_env()
    # check if kernel code compiles
    is_compiled_correct(kernel, agent_memory=None, cce_flags=config['cce_compiler'], gpp_flags=config['gpp_compiler'], kernel_path='Triton_kernels/11-conv2d/11-conv2d-kernel.py')
