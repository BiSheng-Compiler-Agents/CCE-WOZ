import sys
sys.path.insert(0, '.')

from kernel_mas_langgraph.src.tools import CCECTool, CorrectnessTool, ConstructorTool
import os
from kernel_mas_langgraph.src.utils import check_env, find_host_code, get_logger
from pathlib import Path
from kernel_mas_langgraph import OUTPUT_PATH, DATASET_PATH, PARTITION, STATE_TRACKER
import shutil
from typing import *
import re
from textwrap import dedent
import tempfile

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

def is_correct(debug: bool, output_dir: str,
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
    logger.info("Host code is compiled!")

    execution_time = 0.0
    if not host_code_compile_only:
        host_code_log = correctness_result['correctness_stdout']
        error_log = correctness_result['correctness_stderr']
        if not correctness_result["status"]:
            if debug:
                error_log += "Kernel failed correctness check. Ask for help from the debugger agent to debug the kernel."
            logger.error(error_log)
            raise Exception(error_log)

        # Check if CCE kernel output matches Triton kernel output
        result = re.findall("❌ Output mismatch.", host_code_log)
        if result != []:
            if debug:
                host_code_log += "Kernel failed correctness check. Ask for help from the debugger agent to debug the kernel."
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
                        partition: bool = False,
                        debug: bool = False,
                        agent: str = None,
                        ) -> bool:

    logger.info("Checking compilation and correctness of final answer...")
    logger.info("Final answer provided by the agent:")
    logger.info(final_answer)

    kernel_name = os.path.basename(kernel_path).split('.')[0]
    kernel_dir = os.path.dirname(kernel_path)
    output_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)
    os.makedirs(output_dir, exist_ok=True)

    temp_path = tempfile.mkdtemp(prefix="is_compiled_correct_", dir="/tmp")
    os.makedirs(temp_path, exist_ok=True)

    # Copy host code and golden data for the kernel into the temp directory 
    if partition:
        value = PARTITION[agent]
        host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{value}_host_{agent}.cpp')
        if not os.path.exists(host_file_output):
            message = dedent('''
            Host code for correctness checking could not be found!
            Please call the 'debugger' agent before calling the 'final_answer' tool.
            ''').strip()
            shutil.rmtree(temp_path)
            logger.error(message)
            raise Exception(message)
        shutil.copy(host_file_output, temp_path)
    else:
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
            is_correct(debug, temp_path,
                    experiment, gpp_flags, 
                    False)
            logger.info("Code is compiled and its output is correct!")
    except Exception as e:
        raise Exception(e)
    finally:
        # clean up temp directory
        shutil.rmtree(temp_path)

    if agent == "optimizer": 
        match = re.search(r"__VEC_SCOPE__", final_answer)
        if not match:
            message = '''The code in your final answer is not optimized!
            Make sure to optimize the cce code using vector instructions such as `vlds` before outputing your final answer.
            '''
            STATE_TRACKER[agent] = -1
            logger.error(message)
            raise Exception(message)

    # Write agent's response to the output directroy if checks pass (for RAG database)
    # if code is compiled and correct, the flow should move to the next partition so we increase partition number
    # This won't work if the agent cheats and outputs a simple code instead of actual translated code
    file_name = f'{kernel_name}_partition_{value}_{agent}.cce' \
        if partition else \
            f'{kernel_name}_{agent}.cce'
    cce_file = os.path.join(output_dir, file_name)
    with open(cce_file, 'w') as f:
        f.write(final_answer)

    PARTITION[agent] += 1
    logger.info("Checking compilation and correctness of final answer successfully completed.")

    return True

def debugger_final_answer(final_answer: str, agent_memory,
                        gpp_flags: Dict,
                        cce_flags: Dict,
                        kernel_path: str, experiment: str,
                        manager_agent: str,
                        ) -> bool:
    #TODO remove host code from final answer of debugger agent
    logger.info("Checking compilation and correctness of final answer...")
    logger.info("Final answer provided by the agent:")
    logger.info(final_answer)

    match = re.search(r"```cpp([\s\S]*?)```", final_answer)
    if match:
        host_code = match.group(1)
    else:
        message = dedent('''
        Cannot extract host code from your final answer!
        Wrap your host code in between ```cpp and ```.
        ''').strip() 
        logger.error(message)
        raise Exception(message)
    
    if os.path.splitext(host_code)[-1] == '.cpp':
        kernel_path = os.path.dirname(kernel_path)
        host_path = os.path.join(OUTPUT_PATH, experiment, kernel_path, host_code)
        if not os.path.exists(host_path):
            raise Exception(f'The provided path for host code {host_code} does not exist!')
        with open(host_path, 'r') as file:
            host_code = file.read()

    match = re.search(r"```cce([\s\S]*?)```", final_answer)
    if match:
        cce_code = match.group(1)
    else:
        message = dedent('''
        Cannot extract cce code from your final answer!
        Wrap your cce code in between ```cce and ```.
        ''').strip() 
        logger.error(message)
        raise Exception(message)

    # Check that debugger has not simplified the code in the final answer
    if manager_agent == 'optimizer':
        match = re.search(r"__VEC_SCOPE__", cce_code)
        if not match:
            message = dedent('''The cce code in your final answer is simplified and does not have any vector operations!
            Make sure to debug the original and non-simplified cce code before outputing your final answer.
            ''').strip()
            logger.error(message)
            raise Exception(message)
            
    # preprocess host code
    kernel_name = os.path.basename(kernel_path).split('.')[0]   
    constructor = ConstructorTool(host_code=host_code,
                                  cce_code=cce_code,
                                  kernel_path=kernel_path
                                  )
    try:
        host_code = constructor.construct()
    except Exception as e:
        raise Exception(e)
    logger.info(f'Generated host code:\n{host_code}')

    # Write final answer (host code) to the output directory
    value = PARTITION[manager_agent]
    file_name = f'{kernel_name}_partition_{value}_host_{manager_agent}.cpp'
    temp_path = tempfile.mkdtemp(prefix="debugger_final_answer_", dir="/tmp")
    os.makedirs(temp_path, exist_ok=True)
    host_file_output = os.path.join(temp_path, file_name)
    cce_file_temp = os.path.join(temp_path, f'{kernel_name}.cce')
    with open(host_file_output, 'w') as f:
        f.write(host_code)
    with open(cce_file_temp, 'w') as f:
        f.write(cce_code)

    try:
        is_compilable(cce_file_temp, cce_flags)
        logger.info("CCE Code is compiled!")

        # Check generated host code compiles and if cce code is correct
        is_correct(False, temp_path,
                experiment, gpp_flags, 
                False)
        logger.info("Host Code is compiled and CCE kernel output is correct!")
    except Exception as e:
        raise Exception(e)
    finally:
        # clean up temp directory
        shutil.rmtree(temp_path)

    # Write agent's response to the output directory if checks pass (for use in correctness checking)
    kernel_dir = os.path.dirname(kernel_path)
    output_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)
    os.makedirs(output_dir, exist_ok=True)
    host_file_output = os.path.join(output_dir, file_name)
    with open(host_file_output, 'w') as f:
        f.write(host_code)

    cce_file_path = os.path.join(output_dir, 'kernel_debug.cce')
    if os.path.exists(cce_file_path):
        os.remove(cce_file_path)

    logger.info("Checking compilation and correctness of final answer successfully completed.")

    return True

def debugger_final_answer_fsm(final_answer: str, agent_memory,
                        gpp_flags: Dict,
                        cce_flags: Dict,
                        kernel_path: str, experiment: str,
                        manager_agent: str,
                        ) -> bool:
    logger.info("Checking compilation and correctness of final answer...")
    logger.info("Final answer provided by the agent:")
    logger.info(final_answer)

    kernel_name = os.path.basename(kernel_path).split('.')[0]   
    kernel_dir = os.path.dirname(kernel_path)
    output_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)
    os.makedirs(output_dir, exist_ok=True)
    value = PARTITION[manager_agent]
    file_name = f'{kernel_name}_partition_{value}_host_{manager_agent}.cpp'
    host_path = os.path.join(output_dir, file_name)
    with open(host_path, 'r') as file:
        host_code = file.read()
        
    # Write final answer (host code) to the output directory
    temp_path = tempfile.mkdtemp(prefix="debugger_final_answer_", dir="/tmp")
    os.makedirs(temp_path, exist_ok=True)
    host_file_output = os.path.join(temp_path, file_name)
    cce_file_temp = os.path.join(temp_path, f'{kernel_name}.cce')
    with open(host_file_output, 'w') as f:
        f.write(host_code)
    with open(cce_file_temp, 'w') as f:
        f.write(final_answer)

    try:
        is_compilable(cce_file_temp, cce_flags)
        logger.info("CCE Code is compiled!")

        # Check generated host code compiles and if cce code is correct
        is_correct(False, temp_path,
                experiment, gpp_flags, 
                False)
        logger.info("Host Code is compiled and CCE kernel output is correct!")
    except Exception as e:
        raise Exception(e)
    finally:
        # clean up temp directory
        shutil.rmtree(temp_path)

    # Check that debugger has not simplified the code in the final answer
    if manager_agent == 'optimizer':
        match = re.search(r"__VEC_SCOPE__", final_answer)
        if not match:
            message = dedent('''The cce code in your final answer is simplified and does not have any vector operations!
            Make sure to debug the original and non-simplified cce code before outputing your final answer.
            ''').strip()
            STATE_TRACKER["debugger"] = -1
            logger.error(message)
            raise Exception(message)

    # debugging has been successful so we move manager agent to next state
    STATE_TRACKER[manager_agent] = 1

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
