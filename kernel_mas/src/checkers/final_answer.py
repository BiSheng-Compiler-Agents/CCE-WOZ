import sys
sys.path.insert(0, '.')

import textwrap
from kernel_mas.src.tools import CCECTool
import logging
import paramiko
import os
from kernel_mas.src.utils import check_env, sftp_file_transfer, find_host_code, get_logger
from pathlib import Path
from kernel_mas import OUTPUT_PATH, DATASET_PATH
import shutil
from typing import *
import time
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

def is_correct(output_dir: str, experiment: str, gpp_flags: Dict) -> Tuple[bool, float]:
    logger.info("Checking correctness of final answer...")

    # Check for experiment name existing
    if len(experiment) == 0:
        logger.error(f'Experiment name cannot be empty');
        raise Exception('Experiment name cannot be empty!')

    # Set up ssh client to the Davinci board
    logger.info("Connecting to the Davinci board...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(os.environ['SSH_HOSTIP'], username=os.environ['SSH_USERNAME'], password=os.environ['SSH_PASSWORD'])
    logger.info("Connecting to the Davinci board successfully completed.")

    # Set up sftp client for transfering files to Davinci board
    logger.info(f"Transfering files at {output_dir} to the Davinci board...")

    # Now enter experiment folder.
    try:
        command = f'ls Kernel_MAS/{experiment}'
        stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
        exit_status = stdout.channel.recv_exit_status()
        error = stderr.read().decode().strip()
        host_code_log = stdout.read().decode().strip() 
        logger.info("Folder check response...\n")
        if exit_status == 0:
            rmdir_command = f'rm -rf Kernel_MAS/{experiment}';
            logger.info(f'Deleting directory Kernel_MAS/{experiment}')
            stdin, stdout, stderr = ssh.exec_command(rmdir_command, timeout=60)
        mkdir_command = f'mkdir Kernel_MAS/{experiment}';
        logger.info(f'Creating directory Kernel_MAS/{experiment}')
        stdin, stdout, stderr = ssh.exec_command(mkdir_command, timeout=60)
        
    except TimeoutError:
        logger.error('Command execution took longer than 60s!')
        raise Exception('Command execution took longer than 60s!')

    sftp = ssh.open_sftp()
    try:
        epath = f'Kernel_MAS/{experiment}'
        logger.info(f'Entering folder {epath}')
        sftp.chdir(os.path.join(f'Kernel_MAS/{experiment}'))
    except IOError:
        logger.error('Experiment directory did not exist!')
        raise Exception('Experiment directory did not exist or failed to be created!')
        
    sftp_file_transfer(sftp, output_dir)
    sftp.close()
    logger.info(f"Transfering files at {output_dir} to the Davinci board successfully completed.")

    # Find host code
    host_code = find_host_code(output_dir)

    # Prepare g++ compiler command 
    flags = gpp_flags.get('compiler_flags', None)
    macros = gpp_flags.get('macros', None) 
    includes = gpp_flags.get('includes', None)
    lib_paths = gpp_flags.get('lib_paths', None)
    libs = gpp_flags.get('libs', None)
    source_file = [host_code]
    gpp_command = ['g++']
    if flags is not None:
        gpp_command.extend(flags)
    if macros is not None:
        for macro in macros:
            gpp_command.extend(['-D', macro])
    if includes is not None:
        for inc in includes:
            gpp_command.extend(['-I', inc])
    gpp_command.extend(source_file)
    if lib_paths is not None:
        for lib in lib_paths:
            gpp_command.extend(['-L', lib])
    if libs is not None:
        gpp_command.extend(libs)
    gpp_command = ' '.join(gpp_command)

    bash_path = os.path.join(os.environ['CANN_PATH'], 'latest/bin/setenv.bash')
    command = f'source {bash_path} && cd Kernel_MAS/{experiment} && {gpp_command} && ./a.out'
    logger.info("Executing command in the Davinci board...")
    logger.info("Content of the command:")
    logger.info(command)

    # Compile host code and execute binary to get results 
    try:
        stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
        exit_status = stdout.channel.recv_exit_status()
        error = stderr.read().decode().strip()
        host_code_log = stdout.read().decode().strip() # make sure host code logs useful information cause it will be used by the agents!
        ssh.close() 
        # raise error if kernel launch resulted in any errors
        if exit_status != 0:
            logger.error(error)
            raise Exception(error)
    # raise error if kernel launch took too long
    except TimeoutError:
        logger.error('Kernel execution took longer than 60s!')
        raise Exception('Kernel execution took longer than 60s!')
    
    logger.info("Executing command in the Davinci board successfully completed.")

    # Check if CCE kernel output matches Triton kernel output
    result = re.findall("❌ Output mismatch.", host_code_log)
    if result != []:
        logger.error(host_code_log)
        raise Exception(host_code_log)

    try:
        execution_time_str = re.findall("Elapsed time: (.*?) seconds", host_code_log)[0]
        execution_time = float(execution_time_str)
    except IndexError:
        execution_time = 0.0
        logger.warning("The host code does not print 'Elapsed time: xxx seconds'")

    logger.info(host_code_log)
    logger.info("Checking correctness of final answer successfully completed.")

    return True, execution_time

    
# Order of arguments matter in this function. final_answer and agent_memory should always be first and second argument. 
def is_compiled_correct(final_answer: str, agent_memory,
                        cce_flags: Dict, gpp_flags: Dict,
                        kernel_path: str, experiment: str,
                        check_correctness: bool = True,
                        agent: str = None) -> bool:
    logger.info("Checking compilation and correctness of final answer...")
    logger.info("Final answer provided by the agent:")
    logger.info(final_answer)

    kernel_name = os.path.basename(kernel_path).split('.')[0]
    kernel_dir = os.path.dirname(kernel_path)
    output_dir = os.path.join(OUTPUT_PATH, experiment, kernel_dir)

    # Write final anaswer (cce kernel) to the output directory
    cce_file_output = os.path.join(output_dir, f'{kernel_name}.cce')
    os.makedirs(output_dir, exist_ok=True)
    with open(cce_file_output, 'w') as f:
        f.write(final_answer)

    # Copy host code and golden data for the kernel into the temp directory
    temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
    os.makedirs(temp_path, exist_ok=True)
    shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), temp_path, dirs_exist_ok=True)
    shutil.copy(cce_file_output, temp_path)
    cce_file_temp = os.path.join(temp_path, os.path.basename(cce_file_output))
    try:
        # Check if cce kernel code can be compiled
        is_compilable(cce_file_temp, cce_flags)
        logger.info("Code is compiled!")

        # Check if kernel code output is correct 
        if check_correctness:
            is_correct(temp_path, experiment, gpp_flags)
            logger.info("Code is compiled and its output is correct!")
    except Exception as e:
        raise Exception(e)
    finally:
        # clean up temp directory
        shutil.rmtree(temp_path)

    # Write agent's response to the output directroy if checks pass (for RAG database)
    if agent:
        cce_file = os.path.join(output_dir, f'{kernel_name}_{agent}.cce')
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

