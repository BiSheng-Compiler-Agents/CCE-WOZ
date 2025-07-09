import sys
sys.path.insert(0, '.')

import textwrap
from kernel_mas.src.tools import SyntaxVerifier
import logging
import paramiko
import os
from kernel_mas.src.utils import check_env, sftp_file_transfer, find_host_code
from pathlib import Path
from kernel_mas import OUTPUT_PATH, DATASET_PATH
import shutil
from typing import *
import re

logger = logging.getLogger(__name__)

def is_compilable(cce_file: str, cce_flags: Dict) -> bool:
    compile_result = SyntaxVerifier.compile(cce_file, **cce_flags)
    if not compile_result['status']:
        # raise compiler error instead of returning False for additional info
        logger.error(compile_result['compiler_stderr'])
        raise Exception(compile_result['compiler_stderr']) # logging does not send error to the LLM. Must raise an error
    
    return True

def is_correct(output_dir: str, gpp_flags: Dict) -> bool:
    # Set up ssh client to the Davinci board
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(os.environ['SSH_HOSTIP'], username=os.environ['SSH_USERNAME'], password=os.environ['SSH_PASSWORD'])

    # Set up sftp client for transfering files to Davinci board
    sftp = ssh.open_sftp()
    try:
        sftp.chdir(os.path.join('Kernel_MAS'))
    except IOError:
        sftp.mkdir(os.path.join('Kernel_MAS'))
        sftp.chdir(os.path.join('Kernel_MAS'))
    sftp_file_transfer(sftp, output_dir)
    sftp.close()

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

    # Compile host code and execute binary to get results 
    try:
        stdin, stdout, stderr = ssh.exec_command(f'source ~/cann_install/latest/bin/setenv.bash && cd Kernel_MAS && {gpp_command} && ./a.out', timeout=60)
        exit_status = stdout.channel.recv_exit_status()
        error =  stderr.read().decode().strip()
        host_code_log = stdout.read().decode().strip() # make sure host code logs useful information cause it will be used by the agents!
        ssh.close() 
        # raise error if kernel launch resulted in any errors
        if exit_status != 0:
            raise Exception(error)
    # raise error if kernel launch took too long
    except TimeoutError:
        raise Exception('Kernel execution took longer than 60s!')
    
    # Check if CCE kernel output matches Triton kernel output
    logger.info(host_code_log)
    result = re.findall("❌ Output mismatch.", host_code_log)
    if result == []:
        return True
    else:
        raise Exception(host_code_log)
    
# Order of arguments matter in this function. final_answer and agent_memory should always be first and second argument. 
def is_compiled_correct(final_answer: str, agent_memory,
                        cce_flags: Dict, gpp_flags: Dict,
                        kernel_path: str,
                        check_correctness: bool = True) -> bool:
    # Copy host code and golden data for the kernel into the outputs directory
    kernel_dir = os.path.dirname(kernel_path)
    kernel_name = os.path.basename(kernel_path).split('.')[0]
    output_dir = os.path.join(OUTPUT_PATH, kernel_dir)
    shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), output_dir, dirs_exist_ok=True)
    cce_file = os.path.join(output_dir, f'{kernel_name}.cce')
    with open(cce_file, 'w') as f:
        f.write(final_answer)
    # Check if cce kernel code can be compiled
    is_compilable(cce_file, cce_flags)
    logger.info("Your code is compiled!")
    # Check if kernel code output is correct 
    if check_correctness:
        is_correct(output_dir, gpp_flags)
        logger.info("Your code is compiled and it is correct!")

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

