from typing import Dict, Tuple
from langchain.messages import ToolMessage
from typing import Annotated
from langchain.tools import InjectedToolCallId
from langgraph.types import Command
from pydantic import BaseModel, Field
from kernel_mas_langgraph.src.tools import BaseTool
from langchain.tools import tool
import tempfile
import re
import paramiko
from kernel_mas_langgraph import OUTPUT_PATH
from kernel_mas_langgraph.src.utils import (
    get_logger,
    AscendHostConstructorTool,
    CudaHostConstructorTool,
    transfer_to_remote
)
from kernel_mas_langgraph.src.tools import CCECTool
from textwrap import dedent
import shutil
import os


class ArgsSchema(BaseModel):
    host_code: str = Field(
        ...,
        description=("The generated host code to test the cce kernel. "
                     "It can also be the file name of the saved host code"))
    code: str = Field(...,
                      description='kernel code to test. It can also be the file name of the saved kernel code')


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

        logger.info(
            "Initializing correctness verifier tool successfully completed.")

    def _register_compiler(self):
        self.compiler = CCECTool(self.cce_flags)

    def run(self, minimal_host_code: str,
            cce_code: str) -> Tuple[bool, str, bool, str]:

        logger.info('Invoking the correctness verifier tool...')
        logger.info(f'Generated cce code:\n{cce_code}')

        if os.path.splitext(minimal_host_code)[-1] == '.cpp':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(
                OUTPUT_PATH, self.experiment, kernel_path, minimal_host_code)
            if not os.path.exists(host_path):
                raise Exception(
                    f'The provided path for host code {minimal_host_code} does not exist!')
            with open(host_path, 'r') as file:
                minimal_host_code = file.read()

        if os.path.splitext(cce_code)[-1] == '.cce':
            kernel_path = os.path.dirname(self.kernel_path)
            cce_path = os.path.join(
                OUTPUT_PATH, self.experiment, kernel_path, cce_code)
            if not os.path.exists(cce_path):
                raise Exception(
                    f'The provided path for cce code {cce_code} does not exist!')
            with open(cce_path, 'r') as file:
                cce_code = file.read()

        # Preprocess host code
        constructor = AscendHostConstructorTool(
            kernel_path=self.kernel_path, epsilon=self.epsilon, agent_use=True)
        try:
            host_code = constructor.construct(
                minimal_host_code=minimal_host_code, kernel_code=cce_code)
        except Exception as e:
            return False, None, False, e

        logger.info(f'Generated host code:\n{host_code}')

        # Write code into a cce file in a temporary directory
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        temp_path = tempfile.mkdtemp(
            prefix="correctness_verifier_", dir="/tmp")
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
            message = dedent('''
            The cce kernel cannot be compiled due to following errors:
            ''')
            message += compilation_result['compiler_stderr']

            # Clean up
            shutil.rmtree(temp_path)

            return False, None, False, message

        # Compile host code and verify correctness
        host_compilation_result, correctness_result = self.verify(
            'correctness_check_host.cpp', temp_path, False)

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(
            'Invoking the correctness verifier tool successfully completed.')
        if not host_compilation_result['status']:
            message = dedent('''
            The host code cannot be compiled due to following errors:
            ''').strip()
            message += host_compilation_result['compiler_stderr']

            return False, None, False, message

        if correctness_result['status']:
            message = dedent('''
                            The provided cce kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            return True, host_code, True, message
        else:
            return True, host_code, False, correctness_result['correctness_stderr']

    def verify(self, host_file: str, output_dir: str,
               compile_only: bool) -> Dict:
        logger.info("Checking correctness of kernel...")

        # Transfer files to the remote machine
        transfer_to_remote(output_dir, self.experiment, os.environ['CCE_SSH_HOSTIP'],
                           os.environ['CCE_SSH_USERNAME'], os.environ['CCE_SSH_PASSWORD'])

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

        # Set up ssh client to the Davinci board
        logger.info("Connecting to the Davinci board...")
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(
            os.environ['CCE_SSH_HOSTIP'],
            username=os.environ['CCE_SSH_USERNAME'],
            password=os.environ['CCE_SSH_PASSWORD'])
        logger.info("Connecting to the Davinci board successfully completed.")

        bash_path = os.path.join(
            os.environ['CANN_PATH'], 'latest/bin/setenv.bash')
        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && {gpp_command}'
        logger.info("Compiling host code in the Davinci board...")
        logger.info("Content of the command:")
        logger.info(command)
        # Compile host code and execute binary to get results
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            error = stderr.read().decode().strip()
            # make sure host code logs useful information cause it will be used
            # by the agents!
            host_code_log = stdout.read().decode().strip()
        # raise error if kernel launch took too long
        except TimeoutError:
            ssh.close()
            raise Exception('Compiling host code took longer than 60s!')

        logger.info(
            "Compiling host code in the Davinci board successfully completed.")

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
            # make sure host code logs useful information cause it will be used
            # by the agents!
            host_code_log = stdout.read().decode().strip()
        # raise error if kernel launch took too long
        except TimeoutError:
            raise Exception('Running host binary took longer than 60s!')
        finally:
            ssh.close()

        logger.info(
            "Running host binary in the Davinci board successfully completed.")

        try:
            execution_time_str = re.findall(
                "Elapsed time: (.*?) seconds", host_code_log)[0]
            execution_time = float(execution_time_str)
        except IndexError:
            execution_time = 0.0
            logger.warning(
                "The host code does not print 'Elapsed time: xxx seconds'")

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
        def wrapped_tool_call(host_code: str,
                              code: str,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and \
            runs the host code to verify correctness of the cce kernel.

            """

            status, host_code_full, correct, message = self.run(
                host_code, code)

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

        logger.info(
            "Initializing correctness verifier tool successfully completed.")

    def run(self, minimal_host_code: str,
            triton_code: str) -> Tuple[bool, str, bool, str]:

        logger.info('Invoking the correctness verifier tool...')
        logger.info(f'Generated triton code:\n{triton_code}')

        if os.path.splitext(minimal_host_code)[-1] == '.py':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(
                OUTPUT_PATH, self.experiment, kernel_path, minimal_host_code)
            if not os.path.exists(host_path):
                raise Exception(
                    f'The provided path for host code {minimal_host_code} does not exist!')
            with open(host_path, 'r') as file:
                minimal_host_code = file.read()

        if os.path.splitext(triton_code)[-1] == '.py':
            kernel_path = os.path.dirname(self.kernel_path)
            triton_path = os.path.join(
                OUTPUT_PATH, self.experiment, kernel_path, triton_code)
            if not os.path.exists(triton_path):
                raise Exception(
                    f'The provided path for triton code {triton_code} does not exist!')
            with open(triton_path, 'r') as file:
                triton_code = file.read()

        # Preprocess host code
        constructor = CudaHostConstructorTool(
            kernel_path=self.kernel_path, epsilon=self.epsilon)
        try:
            host_code = constructor.construct(
                minimal_host_code=minimal_host_code, kernel_code=triton_code)
        except Exception as e:
            return False, None, False, e

        logger.info(f'Generated host code:\n{host_code}')

        # Write code into a cce file in a temporary directory
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        temp_path = tempfile.mkdtemp(
            prefix="correctness_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        host_file = os.path.join(temp_path, 'correctness_check_host.py')
        triton_file = os.path.join(temp_path, f'{kernel_name}.py')
        with open(host_file, 'w') as file:
            file.write(host_code)
        with open(triton_file, 'w') as file:
            file.write(triton_code)

        # Compile host code and verify correctness
        host_compilation_result, correctness_result = self.verify(
            'correctness_check_host.py', temp_path)

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(
            'Invoking the correctness verifier tool successfully completed.')
        if not host_compilation_result['status']:
            message = dedent('''
            The host code cannot be compiled due to following errors:
            ''').strip()
            message += host_compilation_result['compiler_stderr']

            return False, None, False, message

        if correctness_result['status']:
            message = dedent('''
                            The provided kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            return True, host_code, True, message
        else:
            return True, host_code, False, correctness_result['correctness_stderr']

    def verify(self, host_file: str,
               output_dir: str) -> Tuple[Dict, Dict | None]:
        logger.info("Checking correctness of kernel...")

        # Transfer iles to the remote machine
        transfer_to_remote(output_dir, self.experiment, os.environ['TRITON_SSH_HOSTIP'],
                           os.environ['TRITON_SSH_USERNAME'], os.environ['TRITON_SSH_PASSWORD'])

        # Set up ssh client to the Davinci board
        logger.info("Connecting to the Davinci board...")
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(
            os.environ['TRITON_SSH_HOSTIP'],
            username=os.environ['TRITON_SSH_USERNAME'],
            password=os.environ['TRITON_SSH_PASSWORD'])
        logger.info("Connecting to the Davinci board successfully completed.")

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
            # make sure host code logs useful information cause it will be used
            # by the agents!
            host_code_log = stdout.read().decode().strip()
        # raise error if kernel launch took too long
        except TimeoutError:
            ssh.close()
            raise Exception('Compiling host code took longer than 60s!')

        logger.info(
            "Compiling host code in the Davinci board successfully completed.")

        if error and "MisMatchError" in error:
            exit_status = 0

        host_compilation_result = {
            'status': exit_status == 0,
            'compiler_stdout': host_code_log,
            'compiler_stderr': error,
        }

        if not host_compilation_result['status']:
            return host_compilation_result, None

        logger.info(
            f"Transfering files at {output_dir} to the Davinci board successfully completed.")

        command = f'source {bash_path} && cd Kernel_MAS/{self.experiment} && python {host_file}'
        logger.info("Running host binary in the Davinci board...")
        logger.info("Content of the command:")
        logger.info(command)
        # Run python host code and execute binary to get results
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            error = stderr.read().decode().strip()
            # make sure host code logs useful information cause it will be used
            # by the agents!
            host_code_log = stdout.read().decode().strip()
        # raise error if kernel launch took too long
        except TimeoutError:
            raise Exception('Running host binary took longer than 60s!')
        finally:
            ssh.close()

        logger.info(
            "Running host binary in the Davinci board successfully completed.")

        try:
            execution_time_str = re.findall(
                "Elapsed time: (.*?) seconds", host_code_log)[0]
            execution_time = float(execution_time_str)
        except IndexError:
            execution_time = 0.0
            logger.warning(
                "The host code does not print 'Elapsed time: xxx seconds'")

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
        def wrapped_tool_call(host_code: str,
                              code: str,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and \
            runs the host code to verify correctness of the cce kernel.

            """

            status, host_code_full, correct, message = self.run(
                host_code, code)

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
