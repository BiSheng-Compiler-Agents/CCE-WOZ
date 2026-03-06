import sys
from pathlib import Path
sys.path.insert(0, '.')
import os
import time
import shutil
import subprocess
from typing import * 
import logging
from textwrap import dedent
import shutil
from kernel_mas_langgraph.src.tools import CCECTool
from kernel_mas_langgraph.src.utils import get_logger, sftp_file_transfer, AscendHostConstructorTool, CudaHostConstructorTool
from kernel_mas_langgraph import OUTPUT_PATH
import paramiko
import re
import tempfile
from langchain.tools import tool
from kernel_mas_langgraph.src.tools import BaseTool
from pydantic import BaseModel, Field
from langgraph.types import Command
from langchain.tools import InjectedToolCallId
from typing import Annotated
from langchain.messages import ToolMessage

class ArgsSchema(BaseModel):
    host_code: str = Field(..., description='The generated host code to test the cce kernel. It can also be the file name of the saved host code')
    code: str = Field(..., description='kernel code to test. It can also be the file name of the saved kernel code') 

logger = get_logger(__name__, enable_console=True)

class CCECorrectnessTool(BaseTool):
    def __init__(self,
                cce_flags: Dict,
                gpp_flags: Dict,
                experiment: str, 
                kernel_path: str,
                epsilon: float = 1e-4,
                **kwargs):
        logger.info("Initializing correctness verifier tool...")
        
        self.cce_flags = cce_flags
        self.gpp_flags = gpp_flags
        self.experiment = experiment 
        self.kernel_path = kernel_path
        self.epsilon = epsilon
        self._register_compiler()

        logger.info("Initializing correctness verifier tool successfully completed.")

    def _register_compiler(self):
        self.compiler = CCECTool(self.cce_flags)

    def run(self, minimal_host_code: str, cce_code: str) -> Tuple[bool, str, bool, str]:

        logger.info(f'Invoking the correctness verifier tool...')
        logger.info(f'Generated cce code:\n{cce_code}')

        if os.path.splitext(minimal_host_code)[-1] == '.cpp':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, minimal_host_code)
            if not os.path.exists(host_path):
                raise Exception(f'The provided path for host code {minimal_host_code} does not exist!')
            with open(host_path, 'r') as file:
                minimal_host_code = file.read()

        if os.path.splitext(cce_code)[-1] == '.cce':
            kernel_path = os.path.dirname(self.kernel_path)
            cce_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, cce_code)
            if not os.path.exists(cce_path):
                raise Exception(f'The provided path for cce code {cce_code} does not exist!')
            with open(cce_path, 'r') as file:
                cce_code = file.read()

        # Preprocess host code
        constructor = AscendHostConstructorTool(kernel_path=self.kernel_path, epsilon=self.epsilon, agent_use=True)
        try:
            host_code = constructor.construct(minimal_host_code=minimal_host_code, kernel_code=cce_code)
        except Exception as e:
            return False, None, False, e
        
        logger.info(f'Generated host code:\n{host_code}')

        # Write code into a cce file in a temporary directory
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        temp_path = tempfile.mkdtemp(prefix="correctness_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        host_file = os.path.join(temp_path, 'correctness_check_host.cpp')
        cce_file = os.path.join(temp_path, f'{kernel_name}.cce')
        with open(host_file, 'w') as file:
            file.write(host_code)
        with open(cce_file, 'w') as file:
            file.write(cce_code)
        
        # Compile the cce file
        compilation_result = self.compiler.compile(cce_file)
        if not compilation_result['status']:
            message = dedent(f'''
            The cce kernel cannot be compiled due to following errors:
            ''')
            message += compilation_result['compiler_stderr']

            # Clean up
            shutil.rmtree(temp_path)

            return False, None, False, message
        
        # Compile host code and verify correctness
        host_compilation_result, correctness_result = self.verify('correctness_check_host.cpp',
                                                                  temp_path,
                                                                  False)

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(f'Invoking the correctness verifier tool successfully completed.')
        if not host_compilation_result['status']:
            message = dedent(f'''
            The host code cannot be compiled due to following errors:
            ''').strip()
            message += host_compilation_result['compiler_stderr']

            return False, None, False, message

        if correctness_result['status']:
            message = dedent(f'''
                            The provided cce kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            return True, host_code, True, message
        else:
            return True, host_code, False, correctness_result['correctness_stderr']
 
    def verify(self, host_file: str, output_dir: str, compile_only: bool) -> Dict:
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
                command = f'ls Kernel_MAS/{self.experiment}'
                stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
                exit_status = stdout.channel.recv_exit_status()
                error = stderr.read().decode().strip()
                host_code_log = stdout.read().decode().strip() 
                logger.info("Folder check response...\n")
                if exit_status == 0:
                    rmdir_command = f'rm -rf Kernel_MAS/{self.experiment}'
                    logger.info(f'Deleting directory Kernel_MAS/{self.experiment}')
                    stdin, stdout, stderr = ssh.exec_command(rmdir_command, timeout=60)
                mkdir_command = f'mkdir -p Kernel_MAS/{self.experiment}'
                logger.info(f'Creating directory Kernel_MAS/{self.experiment}')
                stdin, stdout, stderr = ssh.exec_command(mkdir_command, timeout=60)
            except TimeoutError:
                logger.error('Command execution took longer than 60s! Trying again...')
                time.sleep(1) # 1 second delay
            sftp = ssh.open_sftp()
            try:
                epath = f'Kernel_MAS/{self.experiment}'
                logger.info(f'Entering folder {epath}')
                sftp.chdir(os.path.join(f'Kernel_MAS/{self.experiment}'))
                sftp_file_transfer(sftp, output_dir)
                break
            except IOError:
                logger.error('Experiment directory did not exist! Trying again...')
                time.sleep(1) # 1 second delay
            finally:
                sftp.close()
        else:
            raise Exception('Could not transfer files to the remote machine!')
        
        logger.info(f"Transfering files at {output_dir} to the Davinci board successfully completed.")

        # Prepare g++ compiler command 
        flags = self.gpp_flags.get('compiler_flags', None)
        macros = self.gpp_flags.get('macros', None) 
        includes = self.gpp_flags.get('includes', None)
        lib_paths = self.gpp_flags.get('lib_paths', None)
        libs = self.gpp_flags.get('libs', None)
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
        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && {gpp_command}'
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
            raise Exception('Compiling host code took longer than 60s!')
        logger.info("Compiling host code in the Davinci board successfully completed.")

        host_compilation_result = {
            'status': exit_status == 0,
            'compiler_stdout': host_code_log,
            'compiler_stderr': error,
        }

        if not host_compilation_result['status'] or compile_only:
            return host_compilation_result, None

        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && ./a.out'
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
    
    @property
    def tool_call(self):
        @tool(name_or_callable='correctness_verifier', args_schema=ArgsSchema)
        def wrapped_tool_call(host_code: str, code: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and runs the host code to verify correctness of the cce kernel.

            """

            status, host_code_full, correct, message = self.run(host_code, code)

            if status: 
                combined_message = f'Test result:\n{message}\nTested with:\n{host_code}'
                return Command(update={
                        "messages": [
                            ToolMessage(
                                content=combined_message,
                                tool_call_id=tool_call_id
                                )
                            ],
                        "host_code": host_code_full,
                        "correct": correct,
                        "is_final_answer": True,
                        })

            # return error message to tester
            return message

        return wrapped_tool_call
    
class TritonCorrectnessTool(BaseTool):
    def __init__(self,
                experiment: str, 
                kernel_path: str,
                epsilon: float = 1e-4,
                **kwargs):
        logger.info("Initializing correctness verifier tool...")
        
        self.experiment = experiment 
        self.kernel_path = kernel_path
        self.epsilon = epsilon

        logger.info("Initializing correctness verifier tool successfully completed.")

    def run(self, minimal_host_code: str, triton_code: str) -> Tuple[bool, str, bool, str]:

        logger.info(f'Invoking the correctness verifier tool...')
        logger.info(f'Generated triton code:\n{triton_code}')

        if os.path.splitext(minimal_host_code)[-1] == '.py':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, minimal_host_code)
            if not os.path.exists(host_path):
                raise Exception(f'The provided path for host code {minimal_host_code} does not exist!')
            with open(host_path, 'r') as file:
                minimal_host_code = file.read()

        if os.path.splitext(triton_code)[-1] == '.py':
            kernel_path = os.path.dirname(self.kernel_path)
            triton_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, triton_code)
            if not os.path.exists(triton_path):
                raise Exception(f'The provided path for triton code {triton_code} does not exist!')
            with open(triton_path, 'r') as file:
                triton_code = file.read()

        # Preprocess host code
        constructor = CudaHostConstructorTool(kernel_path=self.kernel_path, epsilon=self.epsilon)
        try:
            host_code = constructor.construct(minimal_host_code=minimal_host_code, kernel_code=triton_code)
        except Exception as e:
            return False, None, False, e
        
        logger.info(f'Generated host code:\n{host_code}')

        # Write code into a cce file in a temporary directory
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        temp_path = tempfile.mkdtemp(prefix="correctness_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        host_file = os.path.join(temp_path, 'correctness_check_host.py')
        triton_file = os.path.join(temp_path, f'{kernel_name}.py')
        with open(host_file, 'w') as file:
            file.write(host_code)
        with open(triton_file, 'w') as file:
            file.write(triton_code)
        
        # Compile host code and verify correctness
        host_compilation_result, correctness_result = self.verify('correctness_check_host.py', temp_path)

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(f'Invoking the correctness verifier tool successfully completed.')
        if not host_compilation_result['status']:
            message = dedent(f'''
            The host code cannot be compiled due to following errors:
            ''').strip()
            message += host_compilation_result['compiler_stderr']

            return False, None, False, message

        if correctness_result['status']:
            message = dedent(f'''
                            The provided kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            return True, host_code, True, message
        else:
            return True, host_code, False, correctness_result['correctness_stderr']
 
    def verify(self, host_file: str, output_dir: str) -> Dict:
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
                command = f'ls Kernel_MAS/{self.experiment}'
                stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
                exit_status = stdout.channel.recv_exit_status()
                error = stderr.read().decode().strip()
                host_code_log = stdout.read().decode().strip() 
                logger.info("Folder check response...\n")
                if exit_status == 0:
                    rmdir_command = f'rm -rf Kernel_MAS/{self.experiment}'
                    logger.info(f'Deleting directory Kernel_MAS/{self.experiment}')
                    stdin, stdout, stderr = ssh.exec_command(rmdir_command, timeout=60)
                mkdir_command = f'mkdir -p Kernel_MAS/{self.experiment}'
                logger.info(f'Creating directory Kernel_MAS/{self.experiment}')
                stdin, stdout, stderr = ssh.exec_command(mkdir_command, timeout=60)
            except TimeoutError:
                logger.error('Command execution took longer than 60s! Trying again...')
                time.sleep(1) # 1 second delay
            sftp = ssh.open_sftp()
            try:
                epath = f'Kernel_MAS/{self.experiment}'
                logger.info(f'Entering folder {epath}')
                sftp.chdir(os.path.join(f'Kernel_MAS/{self.experiment}'))
                sftp_file_transfer(sftp, output_dir)
                break
            except IOError:
                logger.error('Experiment directory did not exist! Trying again...')
                time.sleep(1) # 1 second delay
            finally:
                sftp.close()
        else:
            raise Exception('Could not transfer files to the remote machine!')

        bash_path = os.environ['REMOTE_ENV_BASH']
        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && python {host_file}'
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
            raise Exception('Compiling host code took longer than 60s!')
        logger.info("Compiling host code in the Davinci board successfully completed.")

        if error and "MisMatchError" in error:
            exit_status = 0

        host_compilation_result = {
            'status': exit_status == 0,
            'compiler_stdout': host_code_log,
            'compiler_stderr': error,
        }

        if not host_compilation_result['status']:
            return host_compilation_result, None
        
        logger.info(f"Transfering files at {output_dir} to the Davinci board successfully completed.")

        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && python {host_file}'
        logger.info("Running host binary in the Davinci board...")
        logger.info("Content of the command:")
        logger.info(command)
        # Run python host code and execute binary to get results 
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            error = stderr.read().decode().strip()
            host_code_log = stdout.read().decode().strip() # make sure host code logs useful information cause it will be used by the agents!
        # raise error if kernel launch took too long
        except TimeoutError:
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
    
    @property
    def tool_call(self):
        @tool(name_or_callable='correctness_verifier', args_schema=ArgsSchema)
        def wrapped_tool_call(host_code: str, code: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and runs the host code to verify correctness of the cce kernel.

            """

            status, host_code_full, correct, message = self.run(host_code, code)

            if status: 
                combined_message = f'Test result:\n{message}\nTested with:\n{host_code}'
                return Command(update={
                        "messages": [
                            ToolMessage(
                                content=combined_message,
                                tool_call_id=tool_call_id
                                )
                            ],
                        "host_code": host_code_full,
                        "correct": correct,
                        "is_final_answer": True,
                        })

            # return error message to tester
            return message

        return wrapped_tool_call


if __name__ == "__main__":
    from pathlib import Path

    bishengir_flags = {
            "flags": [
                "-enable-lir-compile=false",
                "-pure-simt=true",
                "-target=Ascend910_9589",
                "--enable-triton-ir-compile",
                "--num-warps=32",
                "--threads-per-warp=32"
            ]
        }
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + ":" + os.environ["PATH"]
    os.environ["SSH_USERNAME"] = "s00929845"
    os.environ["SSH_HOSTIP"] = "ptlabcy01.huawei.com"
    os.environ["SSH_PASSWORD"]="$JAYcutler76"
    os.environ["REMOTE_ENV_BASH"]="/home/s00929845/setenv.sh"
    verifier = TritonCorrectnessTool(experiment='debug_partition1', kernel_path='Triton_kernels/vector_add/vector_add_kernel.py')
    host_code = r'''
import torch
import triton
import triton.language as tl

def initialize():
    # Initialize input and output tensors
    n_rows = 64
    input_row_stride = 10  # Example stride
    output_row_stride = 10  # Example stride
    num_stages = 4  # Example value for num_stages
    
    # Create input tensor with some test data
    input_tensor = torch.randn(n_rows, input_row_stride, dtype=torch.float32, device='cuda')
    
    # Create output tensor
    output_tensor = torch.zeros(n_rows, output_row_stride, dtype=torch.float32, device='cuda')
    
    # Return the actual data pointers as required by the kernel
    input_ptr = input_tensor
    output_ptr = output_tensor
    
    return (input_ptr, output_ptr, n_rows, input_row_stride, output_row_stride, num_stages)

def cpu_reference(input_ptr, output_ptr, n_rows, input_row_stride, output_row_stride, num_stages):
    # CPU reference implementation that mirrors the kernel logic
    # Create temporary tensors to work with the memory addresses
    
    # This is a simplified reference - actual implementation would be complex
    # For now, let's just verify the basic functionality works
    return output_ptr

# Test with grid dimension 1
GRID_DIM = (1,)
    '''
    triton_code = r'''
import triton
import triton.language as tl

@triton.jit
def partition_kernel(
    input_ptr,
    output_ptr,
    n_rows,
    input_row_stride,
    output_row_stride,
    num_stages: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # Placeholder operation - just copying data for demonstration
        tl.store(output_ptr + row_idx * output_row_stride, tl.load(row_start_ptr))

'''

    status, host_code_full, correct, message = verifier.run(host_code, triton_code)
    print(message)