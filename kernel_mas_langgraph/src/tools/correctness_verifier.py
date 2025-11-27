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
from kernel_mas_langgraph.src.tools import CCECTool, ConstructorTool
from kernel_mas_langgraph.src.utils import get_logger, sftp_file_transfer
from kernel_mas_langgraph import OUTPUT_PATH, STATE_TRACKER, STATES, PARTITION, AgentState
import paramiko
import re
import tempfile
from langchain.tools import tool
from kernel_mas_langgraph.src.tools import BaseTool

logger = get_logger(__name__, enable_console=True)

class CorrectnessTool(BaseTool):
    def __init__(self, cce_flags: Dict,
                gpp_flags: Dict,
                experiment: str, 
                kernel_path: str,
                epsilon: float = 1e-4,
                **kwargs):
        logger.info("Initializing correctness verifier tool...")

        self.compiler_path = shutil.which('g++')
        if self.compiler_path is None:
            raise Exception(f"Cannot find g++! Please build it and add it to the PATH.")
        
        self.cce_flags = cce_flags
        self.gpp_flags = gpp_flags
        self.experiment = experiment 
        self.kernel_path = kernel_path
        self.epsilon = epsilon

        logger.info("Initializing correctness verifier tool successfully completed.")

    def _run_verify(self, host_code: str, cce_code: str) -> str:

        logger.info(f'Invoking the correctness verifier tool...')
        logger.info(f'Generated cce code:\n{cce_code}')

        if os.path.splitext(host_code)[-1] == '.cpp':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, host_code)
            if not os.path.exists(host_path):
                raise Exception(f'The provided path for host code {host_code} does not exist!')
            with open(host_path, 'r') as file:
                host_code = file.read()

        # Preprocess host code
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        constructor = ConstructorTool(host_code=host_code,
                                      cce_code=cce_code,
                                      kernel_path=self.kernel_path,
                                      epsilon=self.epsilon)
        try:
            host_code = constructor.construct()
        except Exception as e:
            logger.error(e)
            return e
        
        logger.info(f'Generated host code:\n{host_code}')

        # Write code into a cce file in a temporary directory
        temp_path = tempfile.mkdtemp(prefix="correctness_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        host_file = os.path.join(temp_path, 'correctness_check_host.cpp')
        cce_file = os.path.join(temp_path, f'{kernel_name}.cce')
        with open(host_file, 'w') as file:
            file.write(host_code)
        with open(cce_file, 'w') as file:
            file.write(cce_code)
        
        # Compile the cce file
        compilation_result = CCECTool.compile(cce_file, **(self.cce_flags or {}))
        if not compilation_result['status']:
            message = dedent(f'''
            The cce kernel cannot be compiled due to following errors:
            ''')
            message += compilation_result['compiler_stderr']
            logger.error(message)

            # Clean up
            shutil.rmtree(temp_path)

            return message
        
        if STATES["debugger"] == AgentState.INIT:
            temp_path2 = tempfile.mkdtemp(prefix="correctness_verifier_", dir="/tmp")
            os.makedirs(temp_path2, exist_ok=True)

            kernel_name = os.path.basename(self.kernel_path).split('.')[0]  
            kernel_dir = os.path.dirname(self.kernel_path)
            output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
            os.makedirs(output_dir, exist_ok=True)
            value = PARTITION["optimizer"]
            file_name = f'{kernel_name}_partition_{value}_host_optimizer.cpp'
            host_path = os.path.join(output_dir, file_name)
            with open(host_path, 'w') as file:
                file.write(host_code)

            shutil.copy(host_path, temp_path2)

            # copy cce code to another temp directory
            cce_file = os.path.join(temp_path, f'{kernel_name}.o')
            shutil.copy(cce_file, temp_path2)

            # Compile host code and verify correctness
            _, correctness_result = CorrectnessTool.verify(file_name,
                                                        temp_path2,
                                                        self.experiment,
                                                        False,
                                                        **(self.gpp_flags or {}))

            shutil.rmtree(temp_path2)

            if correctness_result and correctness_result['status']:
                STATE_TRACKER["debugger"] = 2
                STATE_TRACKER["tester"] = 1
                message = dedent(f'''
                            Congratulations! The cce kenel is correct.'
                            ''').strip()
                message += correctness_result['correctness_stdout']
                logger.info(message)
                return message
        elif STATES["debugger"] == AgentState.DEBUGGING:
            temp_path2 = tempfile.mkdtemp(prefix="correctness_verifier_", dir="/tmp")
            os.makedirs(temp_path2, exist_ok=True)

            # copy initial host code to another temp directory
            kernel_name = os.path.basename(self.kernel_path).split('.')[0]  
            kernel_dir = os.path.dirname(self.kernel_path)
            output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
            os.makedirs(output_dir, exist_ok=True)
            value = PARTITION["optimizer"]
            file_name = f'{kernel_name}_partition_{value}_host_optimizer.cpp'
            host_path = os.path.join(output_dir, file_name)
            shutil.copy(host_path, temp_path2)

            # copy cce code to another temp directory
            cce_file = os.path.join(temp_path, f'{kernel_name}.o')
            shutil.copy(cce_file, temp_path2)

            # Compile host code and verify correctness
            _, correctness_result = CorrectnessTool.verify(file_name,
                                                        temp_path2,
                                                        self.experiment,
                                                        False,
                                                        **(self.gpp_flags or {}))
            shutil.rmtree(temp_path2)

            if correctness_result and correctness_result['status']:
                STATE_TRACKER["debugger"] = 1
                STATE_TRACKER["tester"] = 1
                message = dedent(f'''
                            Congratulations! The cce kenel is correct.'
                            ''').strip()
                message += correctness_result['correctness_stdout']
                logger.info(message)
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
            message = dedent(f'''
            The host code cannot be compiled due to following errors:
            ''').strip()
            message += host_compilation_result['compiler_stderr']
            logger.error(message)

            return message
        
        # No host code errors
        STATE_TRACKER["tester"] = 1
        
        if not correctness_result:
            message = dedent(f'''
            Congratulations! Your host code is compiled without any errors.'
            ''').strip()
            logger.info(message)

            return message

        if correctness_result['status']:
            message = dedent(f'''
                            The provided cce kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            logger.info(message)
            return message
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
    
    @property
    def tool_call(self):
        @tool(name_or_callable='correctness_verifier', parse_docstring=True)
        def wrapped_tool_call(host_code: str, cce_code: str) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and runs the host code to verify correctness of the cce kernel.

            Args:
                host_code: The generated host code to test the cce kernel. It can also be the file name of the saved host code
                cce_code: CCE kernel code
            """
        
            return self._run_verify(host_code, cce_code)

        return wrapped_tool_call


if __name__ == "__main__":
    from pathlib import Path

    cce_flags = {
        "compiler_flags": ["-c", "--cce-aicore-only", "-O2", "-std=c++17",
        "--cce-aicore-arch=dav-m300",
        "-mllvm", "-cce-aicore-function-stack-size=16000",
        "-mllvm", "-cce-aicore-fp-ceiling=2",
        "-mllvm", "-cce-aicore-record-overflow=false",
        "--cce-auto-sync",
        "-mllvm", "-api-deps-filter"],
        "includes": ["/usr/include/c++/12",
        "/usr/include/x86_64-linux-gnu/c++/12"],
        "custom_includes": ["scalar_cce_kernels/expf.cce",
        "scalar_cce_kernels/exp2f.cce",
        "scalar_cce_kernels/logf.cce"]
    }
    gpp_flags = {
        "compiler_flags": ["-O2"],
        "includes": ["/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/runtime",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/msprof"],
        "lib_paths": ["/home/HwHiAiUser/cann_install/CANN-7.3/runtime/lib64",
        "/home/HwHiAiUser/cann_install/CANN7.3/aarch64-linux/devlib/linux/aarch64",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/lib64/"],
        "libs": ["-lerror_manager", "-lascend_trace", "-lruntime", "-lascendcl", "-lacl_op_compiler"]
    }
    host_code = 'host_template.cpp'
    cce_code = '''
    #define VL_t (256/sizeof(float))

    extern "C" __global__ [aicore] void add_kernel(__gm__ float* x_ptr, __gm__ float* y_ptr, __gm__ float* output_ptr, uint64_t n_elements, uint64_t BLOCK_SIZE){
        uint64_t pid = block_idx;
        uint64_t block_start = pid * BLOCK_SIZE;
        uint64_t num_elements_to_process = min(BLOCK_SIZE, n_elements - block_start);

        __ubuf__ float* x_ubuf = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* y_ubuf = (__ubuf__ float*)get_imm(BLOCK_SIZE * sizeof(float));
        __ubuf__ float* output_ubuf = (__ubuf__ float*)get_imm(2 * BLOCK_SIZE * sizeof(float));

        copy_gm_to_ubuf(x_ubuf, x_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);
        copy_gm_to_ubuf(y_ubuf, y_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        uint16_t inner_loopcount = (num_elements_to_process + VL_t - 1) / VL_t;

        __VEC_SCOPE__{
            vector_bool preg_all = pset_b32(PAT_ALL);

            for (uint16_t j = 0; j < inner_loopcount; ++j)
            {
                vector_f32 vreg_x;
                vector_f32 vreg_y;
                vector_f32 vreg_result;
                uint32_t offset = j * VL_t;

                vlds(vreg_x, x_ubuf, offset, NORM);
                vlds(vreg_y, y_ubuf, offset, NORM);
                vadd(vreg_result, vreg_x, vreg_y, preg_all, MODE_ZEROING);
                vsts(vreg_result, output_ubuf, offset, NORM_B32, preg_all);
            }
        }

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm(output_ptr + block_start, output_ubuf, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    '''
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + ":" + os.environ["PATH"]
    os.environ["SSH_USERNAME"] = "HwHiAiUser"
    os.environ["SSH_HOSTIP"] = "10.123.165.50"
    os.environ["SSH_PASSWORD"]="Mind@123"
    os.environ["CANN_PATH"] = "/home/HwHiAiUser/cann_install/"
    verifier = CorrectnessTool(cce_flags, gpp_flags, experiment='debug_partition1',
                               kernel_path='flash_attention/add.cce'
                               )
    message = verifier.forward(host_code, cce_code)
    print(message)