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
    cce_code: str = Field(..., description='CCE kernel code to test. It can also be the file name of the saved cce code') 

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

    def _run_verify(self, host_code: str, cce_code: str) -> Tuple[bool, str, bool, str]:

        logger.info(f'Invoking the correctness verifier tool...')
        logger.info(f'Generated cce code:\n{cce_code}')

        if os.path.splitext(host_code)[-1] == '.cpp':
            kernel_path = os.path.dirname(self.kernel_path)
            host_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, host_code)
            if not os.path.exists(host_path):
                raise Exception(f'The provided path for host code {host_code} does not exist!')
            with open(host_path, 'r') as file:
                host_code = file.read()

        if os.path.splitext(cce_code)[-1] == '.cce':
            kernel_path = os.path.dirname(self.kernel_path)
            cce_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, cce_code)
            if not os.path.exists(cce_path):
                raise Exception(f'The provided path for cce code {cce_code} does not exist!')
            with open(cce_path, 'r') as file:
                cce_code = file.read()

        # Preprocess host code
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        constructor = ConstructorTool(kernel_path=self.kernel_path,
                                      epsilon=self.epsilon)
        try:
            host_code = constructor.construct(host_code=host_code, cce_code=cce_code)
        except Exception as e:
            return False, None, False, e
        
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

            # Clean up
            shutil.rmtree(temp_path)

            return False, None, False, message
        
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

            return False, None, False, message

        if correctness_result['status']:
            message = dedent(f'''
                            The provided cce kernel outputs match the cpu_reference function outputs.'
                            ''').strip()
            message += correctness_result['correctness_stdout']
            return True, host_code, True, message
        else:
            return True, host_code, False, correctness_result['correctness_stderr']
 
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
        def wrapped_tool_call(host_code: str, cce_code: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
            """
            This is a tool that compiles a given host code and cce kernel code and runs the host code to verify correctness of the cce kernel.

            """

            status, host_code_full, correct, message = self._run_verify(host_code, cce_code)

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
    host_code = dedent('''
        #include <random>
        #include <vector>
        #include <algorithm>
        #include <cmath>

        // define grid_dim
        #define grid_dim 1

        // initialize function
        std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, std::vector<float>, uint32_t> initialize()
        {
            uint32_t n_cols = 64;
            std::vector<float> output_ptr(n_cols);
            std::vector<float> input_ptr(n_cols);
            std::vector<float> max_val_ptr(1);
            std::vector<float> sum_val_ptr(1);
            
            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);

            // Initialize input array with random values
            for (uint32_t i = 0; i < n_cols; i++) {
                input_ptr[i] = dist(rng);
            }
            
            // Initialize max_val and sum_val with some values
            max_val_ptr[0] = 1.0f;
            sum_val_ptr[0] = 1.0f;

            return std::make_tuple(output_ptr, input_ptr, max_val_ptr, sum_val_ptr, n_cols);
        }

        // cpu_reference function
        void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, std::vector<float>& max_val_ptr, std::vector<float>& sum_val_ptr, uint32_t n_cols)
        {
            float max_val = max_val_ptr[0];
            float sum_val = sum_val_ptr[0];
            
            // Perform softmax operation on CPU
            for (uint32_t i = 0; i < n_cols; i++) {
                float diff = input_ptr[i] - max_val;
                float numerator = std::exp(diff);
                float softmax_output = numerator / sum_val;
                output_ptr[i] = softmax_output;
            }
        }
    ''')
    cce_code = dedent('''
        #ifndef DT
        #define DT float
        #endif

        #ifndef VL_T
        #define VL_T (256/sizeof(DT))
        #endif

        extern "C" __global__ [aicore] void partition_3(__gm__ float* output_ptr, __gm__ float* input_ptr, __gm__ float* max_val_ptr, __gm__ float* sum_val_ptr, uint64_t n_cols) {
            // Allocate unified buffer memory for our operations
            __ubuf__ float* ubuf_data = (__ubuf__ float*)get_imm(0);
            __ubuf__ float* ubuf_max = (__ubuf__ float*)get_imm(n_cols * sizeof(float));
            __ubuf__ float* ubuf_sum = (__ubuf__ float*)get_imm(2 * n_cols * sizeof(float));
            __ubuf__ float* ubuf_result = (__ubuf__ float*)get_imm(3 * n_cols * sizeof(float));
            
            // Copy data from global memory to unified buffer
            copy_gm_to_ubuf(ubuf_data, input_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
            copy_gm_to_ubuf(ubuf_max, max_val_ptr, 0, 1, 1, 0, 0);
            copy_gm_to_ubuf(ubuf_sum, sum_val_ptr, 0, 1, 1, 0, 0);
            
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            
            // Get the scalar values from unified buffer
            float max_val = ubuf_max[0];
            float sum_val = ubuf_sum[0];
            
            __VEC_SCOPE__ {
                vector_bool pred_all = pset_b32(PAT_ALL);
                vector_f32 vreg_diff;
                vector_f32 vreg_numerator;
                vector_f32 vreg_softmax_output;
                
                uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;
                
                for (uint16_t j = 0; j < loop_count; ++j) {
                    uint32_t elements_to_process = min(VL_T, n_cols - j * VL_T);
                    vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                    
                    // Load data
                    vlds(vreg_diff, ubuf_data + j * VL_T, 0, NORM);
                    
                    // Subtract max_val from each element (broadcast scalar)
                    vector_f32 vreg_max;
                    vbr(vreg_max, max_val);
                    vsub(vreg_diff, vreg_diff, vreg_max, pred, MODE_ZEROING);
                    
                    // Calculate exponential
                    vexp(vreg_numerator, vreg_diff, pred);
                    
                    // Divide by sum_val (broadcast scalar)
                    vector_f32 vreg_sum;
                    vbr(vreg_sum, sum_val);
                    vdiv(vreg_softmax_output, vreg_numerator, vreg_sum, pred, MODE_ZEROING);
                    
                    // Store result to unified buffer
                    vsts(vreg_softmax_output, ubuf_result + j * VL_T, 0, NORM_B32, pred);
                }
            }
            
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            
            // Copy result back to global memory
            copy_ubuf_to_gm(output_ptr, ubuf_result, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
        }
    ''')
    temp_path = tempfile.mkdtemp(prefix="tester_", dir="/tmp")
    test_file = os.path.join(temp_path, 'cce_kernel_test.cce')
    with open(test_file, 'w') as f:
        f.write(cce_code)
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + ":" + os.environ["PATH"]
    os.environ["SSH_USERNAME"] = "HwHiAiUser"
    os.environ["SSH_HOSTIP"] = "10.123.165.50"
    os.environ["SSH_PASSWORD"]="Mind@123"
    os.environ["CANN_PATH"] = "/home/HwHiAiUser/cann_install/"
    verifier = CorrectnessTool(cce_flags, gpp_flags, experiment='debug_partition1',
                               kernel_path='flash_attention/add.cce'
                               )
    status, host_code_full, correct, message = verifier._run_verify(host_code, test_file)
    print(message)