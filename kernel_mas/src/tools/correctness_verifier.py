import sys
from pathlib import Path
sys.path.insert(0, '.')
from smolagents import Tool
import os
import time
import shutil
import subprocess
from typing import * 
import logging
import textwrap
import shutil
from kernel_mas.src.tools import CCECTool
from kernel_mas.src.utils import get_logger, sftp_file_transfer
from kernel_mas import OUTPUT_PATH
import paramiko
import re

logger = get_logger(__name__, enable_console=True)

class CorrectnessTool(Tool):
    name = "correctness_verifier_tool"
    description = """
    This is a tool that compiles a given host code and cce kernel code and runs the host code to verify correctness of the cce kernel.
    """
    inputs = {
        "host_code": {
            "type": "string",
            "description": "The generated host code to test the cce kernel."
        },
        "cce_code": {
            "type": "string",
            "description": "CCE kernel code."
        }
    }
    output_type = "string"
    def __init__(self, cce_flags: Dict,
                gpp_flags: Dict,
                experiment: str, 
                kernel_path: str,
                **kwargs):
        super().__init__(**kwargs)
        logger.info("Initializing correctness verifier tool...")

        self.compiler_path = shutil.which('g++')
        if self.compiler_path is None:
            raise Exception(f"Cannot find g++! Please build it and add it to the PATH.")
        
        self.cce_flags = cce_flags
        self.gpp_flags = gpp_flags
        self.experiment = experiment 
        self.kernel_path = kernel_path

        logger.info("Initializing correctness verifier tool successfully completed.")

    def forward(self, host_code: str, cce_code: str) -> str:
        logger.info(f'Invoking the correctness verifier tool...')
        logger.info(f'Generated host code:\n{host_code}')
        logger.info(f'Generated cce code:\n{cce_code}')

        # Write code into a cce file in a temporary directory
        temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
        os.makedirs(temp_path, exist_ok=True)
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        host_file = os.path.join(temp_path, 'correctness_check_host.cpp')
        cce_file = os.path.join(temp_path, f'{kernel_name}.cce')
        with open(host_file, 'w') as file:
            file.write(host_code)
        with open(cce_file, 'w') as file:
            file.write(cce_code)
        
        # Compile the cce file
        compilation_result = CCECTool.compile(cce_file, **(self.cce_flags or {}))
        if not compilation_result['status']:
            message = f'''
            The cce kernel cannot be compiled due to following errors:
            {compilation_result['compiler_stderr']}
            ''' 
            logger.error(message)

            # Clean up
            shutil.rmtree(temp_path)

            return message
        
        # Compile host code and verify correctness
        host_compilation_result, correctness_result = CorrectnessTool.verify('correctness_check_host.cpp',
                                                    temp_path,
                                                    self.experiment,
                                                    False,
                                                    **(self.gpp_flags or {}))

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(f'Invoking the correctness verifier tool successfully completed.')
        if not host_compilation_result['status']:
            message = f'''
            The host code cannot be compiled due to following errors:
            {host_compilation_result['compiler_stderr']}
            ''' 
            logger.error(message)

            return message
        
        if not correctness_result:
            message = f'''
            Congratualtions! Your host code is compiled without any errors.'
            ''' 
            logger.info(message)

            return message

        if correctness_result['status']:
            logger.info(correctness_result['correctness_stdout'])
            return correctness_result['correctness_stdout']
        else:
            logger.info(correctness_result['correctness_stderr'])
            return correctness_result['correctness_stderr']
                
    @staticmethod
    def verify(host_file: str, output_dir: str,
                experiment: str, compile_only: bool,
                **kwargs) -> Dict:
        logger.info("Checking correctness of kernel...")

        # Set up ssh client to the Davinci board
        logger.info("Connecting to the Davinci board...")
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(os.environ['SSH_HOSTIP'], username=os.environ['SSH_USERNAME'], password=os.environ['SSH_PASSWORD'])
        logger.info("Connecting to the Davinci board successfully completed.")

        # Set up sftp client for transfering files to Davinci board
        logger.info(f"Transfering files at {output_dir} to the Davinci board...")
        # Now enter experiment folder.
        for _ in range(3):
            try:
                command = f'ls Kernel_MAS/{experiment}'
                stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
                exit_status = stdout.channel.recv_exit_status()
                error = stderr.read().decode().strip()
                host_code_log = stdout.read().decode().strip() 
                logger.info("Folder check response...\n")
                if exit_status == 0:
                    rmdir_command = f'rm -rf Kernel_MAS/{experiment}'
                    logger.info(f'Deleting directory Kernel_MAS/{experiment}')
                    stdin, stdout, stderr = ssh.exec_command(rmdir_command, timeout=60)
                mkdir_command = f'mkdir Kernel_MAS/{experiment}'
                logger.info(f'Creating directory Kernel_MAS/{experiment}')
                stdin, stdout, stderr = ssh.exec_command(mkdir_command, timeout=60)
            except TimeoutError:
                logger.error('Command execution took longer than 60s! Trying again...')
                time.sleep(1) # 1 second delay
            sftp = ssh.open_sftp()
            try:
                epath = f'Kernel_MAS/{experiment}'
                logger.info(f'Entering folder {epath}')
                sftp.chdir(os.path.join(f'Kernel_MAS/{experiment}'))
                sftp_file_transfer(sftp, output_dir)
                break
            except IOError:
                logger.error('Experiment directory did not exist! Trying again...')
                time.sleep(1) # 1 second delay
            finally:
                sftp.close()
        logger.info(f"Transfering files at {output_dir} to the Davinci board successfully completed.")

        # Prepare g++ compiler command 
        flags = kwargs.get('compiler_flags', None)
        macros = kwargs.get('macros', None) 
        includes = kwargs.get('includes', None)
        lib_paths = kwargs.get('lib_paths', None)
        libs = kwargs.get('libs', None)
        source_file = [host_file]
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
        command = f'source {bash_path} && cd Kernel_MAS/{experiment} && {gpp_command}'
        logger.info("Compiling host code in the Davinci board...")
        logger.info("Content of the command:")
        logger.info(command)
        # Compile host code and execute binary to get results 
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            error = stderr.read().decode().strip()
            host_code_log = stdout.read().decode().strip() # make sure host code logs useful information cause it will be used by the agents!
        # raise error if kernel launch took too long
        except TimeoutError:
            logger.error('Compiling host code took longer than 60s!')
            raise Exception('Compiling host code took longer than 60s!')
        logger.info("Compiling host code in the Davinci board successfully completed.")

        host_compilation_result = {
            'status': exit_status == 0,
            'compiler_stdout': host_code_log,
            'compiler_stderr': error,
        }

        if not host_compilation_result['status'] or compile_only:
            return host_compilation_result, None

        command = f'source {bash_path} && cd Kernel_MAS/{experiment} && ./a.out'
        logger.info("Running host binary in the Davinci board...")
        logger.info("Content of the command:")
        logger.info(command)
        # Compile host code and execute binary to get results 
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            error = stderr.read().decode().strip()
            host_code_log = stdout.read().decode().strip() # make sure host code logs useful information cause it will be used by the agents!
        # raise error if kernel launch took too long
        except TimeoutError:
            logger.error('Running host binary took longer than 60s!')
            raise Exception('Running host binary took longer than 60s!')
        finally: 
            ssh.close() 
            
        logger.info("Running host binary in the Davinci board successfully completed.")
        
        try:
            execution_time_str = re.findall("Elapsed time: (.*?) seconds", host_code_log)[0]
            execution_time = float(execution_time_str)
        except IndexError:
            execution_time = 0.0
            logger.warning("The host code does not print 'Elapsed time: xxx seconds'")

        logger.info("Checking correctness of kernel successfully completed.")

        correctness_result = {
            'status': exit_status == 0,
            'correctness_stdout': host_code_log,
            'correctness_stderr': error,
            'execution_time': execution_time
        }

        return host_compilation_result, correctness_result
