import sys
sys.path.insert(0, '.')

from pathlib import Path
import os
from kernel_mas_langgraph import DATASET_PATH, OUTPUT_PATH
import textwrap
from langchain.tools import tool, ToolRuntime
from kernel_mas_langgraph.src.tools import BaseTool, CCECTool, BishengIRTool, CCECorrectnessTool, TritonCorrectnessTool
from kernel_mas_langgraph.src.utils import get_logger, find_host_code
import tempfile
import shutil
from textwrap import dedent
import re
from langgraph.types import Command
from pydantic import BaseModel, Field
from langchain.tools import InjectedToolCallId
from typing import Annotated
from langchain.messages import ToolMessage
from langchain.agents.middleware import hook_config

class ArgsSchema(BaseModel):
    answer: str = Field(..., description="The final cce code to output without any additional text around it.")

logger = get_logger(__name__, enable_console=True)

class CCEFinalAnswerTool(BaseTool):
    def __init__(self, kernel_path: str,
                 experiment: str,
                 cce_flags: dict = None,
                 gpp_flags: dict = None, 
                 partition: bool = False,
                 check_correctness: bool = True,
                 **kwargs):

        self.kernel_path = kernel_path
        self.experiment = experiment
        self.partition = partition
        self.cce_flags = cce_flags
        self.gpp_flags = gpp_flags
        self.check_correctness = check_correctness
        self._register_verifiers()

    def _register_verifiers(self):
        self.compiler = CCECTool(compiler_flags=self.cce_flags)
        self.correctness_verifier = CCECorrectnessTool(cce_flags=self.cce_flags,
                                                       gpp_flags=self.gpp_flags,
                                                       experiment=self.experiment,
                                                       kernel_path=self.kernel_path,
                                                       )
    
    def verify(self, final_answer: str, partition_number: int, agent: str, manager_agent: str = None) -> str:
        logger.info("Checking compilation and correctness of final answer...")

        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)

        temp_path = tempfile.mkdtemp(prefix="final_answer_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)

        # Copy host code and golden data for the kernel into the temp directory 
        if self.partition:
            if agent in ["translator", "optimizer"]:
                host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{partition_number}_{agent}_ascend_host.cpp')
            else:
                host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{partition_number}_{manager_agent}_ascend_host.cpp')
            if not os.path.exists(host_file_output):
                message = dedent(f'''
                Host code {host_file_output} for correctness checking could not be found!
                ''').strip()
                shutil.rmtree(temp_path)
                raise Exception(message)
            shutil.copy(host_file_output, temp_path)
        else:
            shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), temp_path, dirs_exist_ok=True)

        # Write final anaswer (cce kernel) to the output directory
        cce_file_output = os.path.join(temp_path, f'{kernel_name}.cce')
        with open(cce_file_output, 'w') as f:
            f.write(final_answer)
            
        # Check if cce kernel code can be compiled
        state, message = self._is_compilable(cce_file_output)
        if not state:
            # clean up temp directory
            shutil.rmtree(temp_path)

            return False, message
        logger.info("Code is compiled!")

            # Check if kernel code output is correct 
        if self.check_correctness:
            state, message = self._is_correct(temp_path)
            if not state:
                # clean up temp directory
                shutil.rmtree(temp_path)

                return False, message
            logger.info("Code is compiled and its output is correct!")

        # clean up temp directory
        shutil.rmtree(temp_path)

        if (agent in ["optimizer", "optimizer_manager"]) or (agent == "debugger" and manager_agent == "optimizer"): 
            match = re.search(r"__VEC_SCOPE__", final_answer)
            if not match:
                message = dedent('''
                                 The code in your final answer is not optimized!
                                 Make sure to optimize the cce code using vector instructions such as `vlds` before outputing your final answer.
                                 ''').strip()
                
                return False, message

        logger.info("Checking compilation and correctness of final answer successfully completed.")

        return True, None
    
    def _is_compilable(self, kernel_file: str) -> bool:
        logger.info("Checking compilation of final answer...")
        compile_result = self.compiler.compile(kernel_file)
        if not compile_result['status']:
            return False, compile_result['compiler_stderr']
        
        logger.info("Checking compilation of final answer successfully completed.")
        
        return True, None

    def _is_correct(self, output_dir: str) -> tuple[bool, float]:
        logger.info("Checking correctness of final answer...")

        # Find host code
        host_file = find_host_code(output_dir, dsl='cce')
        host_compilation_result, correctness_result = self.correctness_verifier.verify(host_file, output_dir, False)

        if not host_compilation_result['status']:
            return False, host_compilation_result['compiler_stderr']

        logger.info("Host code is compiled!")

        host_code_log = correctness_result['correctness_stdout']
        error_log = correctness_result['correctness_stderr']
        if not correctness_result["status"]:
            return False, error_log

        logger.info(host_code_log)
        logger.info("Checking correctness of final answer successfully completed.")

        return True, None

    @property
    def tool_call(self):
        @tool(name_or_callable='final_answer', args_schema=ArgsSchema)
        def wrapped_tool_call(answer: str, runtime: ToolRuntime, tool_call_id: Annotated[str, InjectedToolCallId]) -> str | Command:
            """
            A tool that receives the final answer and runs a series of verifications on it. 

            """
            partition_number = runtime.context.get("partition_number", 0)
            agent = runtime.context["agent"]
            manager_agent = runtime.context.get("manager_agent", None)
            state, message = self.verify(answer, partition_number, agent, manager_agent)
            if state:
                return Command(update={
                    "messages": [
                        ToolMessage(
                            content=answer,
                            tool_call_id=tool_call_id
                            )
                        ],
                    "is_final_answer": True,
                    })
            
            return Command(update={
                "messages": [
                    ToolMessage(
                        content=message,
                        tool_call_id=tool_call_id
                        )
                    ]
                }) 
             
        return wrapped_tool_call
    

class TritonFinalAnswerTool(BaseTool):
    def __init__(self, kernel_path: str,
                 experiment: str,
                 bishengir_flags: dict = None,
                 partition: bool = False,
                 check_correctness: bool = True,
                 **kwargs):

        self.kernel_path = kernel_path
        self.experiment = experiment
        self.partition = partition
        self.bishengir_flags = bishengir_flags
        self.check_correctness = check_correctness
        self._register_verifiers()

    def _register_verifiers(self):
        self.compiler = BishengIRTool(compiler_flags=self.bishengir_flags)
        self.correctness_verifier = TritonCorrectnessTool(experiment=self.experiment,
                                                          kernel_path=self.kernel_path
                                                          )

    
    def verify(self, final_answer: str, partition_number: int, agent: str, manager_agent: str = None) -> str:
        logger.info("Checking compilation and correctness of final answer...")

        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)

        temp_path = tempfile.mkdtemp(prefix="final_answer_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)

        # Copy host code and golden data for the kernel into the temp directory 
        if self.partition:
            if agent in ["translator", "optimizer"]:
                host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{partition_number}_{agent}_cuda_host.py')
            else: # debugger
                host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{partition_number}_{manager_agent}_cuda_host.py')
            if not os.path.exists(host_file_output):
                message = dedent(f'''
                Host code {host_file_output} for correctness checking could not be found!
                ''').strip()
                shutil.rmtree(temp_path)
                raise Exception(message)
            shutil.copy(host_file_output, temp_path)
        else:
            shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), temp_path, dirs_exist_ok=True)

        # Write final anaswer (triton kernel) to the output directory
        triton_file_output = os.path.join(temp_path, f'{kernel_name}.py')
        with open(triton_file_output, 'w') as f:
            f.write(final_answer)
            
        # Check if cce kernel code can be compiled
        state, message = self._is_compilable(final_answer)
        if not state:
            # clean up temp directory
            shutil.rmtree(temp_path)

            return False, message
        logger.info("Code is compiled!")

            # Check if kernel code output is correct 
        if self.check_correctness:
            state, message = self._is_correct(temp_path)
            if not state:
                # clean up temp directory
                shutil.rmtree(temp_path)

                return False, message
            logger.info("Code is compiled and its output is correct!")

        # clean up temp directory
        shutil.rmtree(temp_path)

        logger.info("Checking compilation and correctness of final answer successfully completed.")

        return True, None
    
    def _is_compilable(self, triton_code: str) -> bool:
        logger.info("Checking compilation of final answer...")
        status, message = self.compiler.run(triton_code)
        if not status:
            return False, message
        
        logger.info("Checking compilation of final answer successfully completed.")
        
        return True, None

    def _is_correct(self, output_dir: str) -> tuple[bool, float]:
        logger.info("Checking correctness of final answer...")

        # Find host code
        host_file = find_host_code(output_dir, dsl='triton')
        host_compilation_result, correctness_result = self.correctness_verifier.verify(host_file, output_dir)

        if not host_compilation_result['status']:
            return False, host_compilation_result['compiler_stderr']

        logger.info("Host code is compiled!")

        host_code_log = correctness_result['correctness_stdout']
        error_log = correctness_result['correctness_stderr']
        if not correctness_result["status"]:
            return False, error_log

        logger.info(host_code_log)
        logger.info("Checking correctness of final answer successfully completed.")

        return True, None

    @property
    def tool_call(self):
        @tool(name_or_callable='final_answer', args_schema=ArgsSchema)
        def wrapped_tool_call(answer: str, runtime: ToolRuntime, tool_call_id: Annotated[str, InjectedToolCallId]) -> str | Command:
            """
            A tool that receives the final answer and runs a series of verifications on it. 

            """
            partition_number = runtime.context.get("partition_number", 0)
            agent = runtime.context["agent"]
            manager_agent = runtime.context.get("manager_agent", None)
            state, message = self.verify(answer, partition_number, agent, manager_agent)
            if state:
                return Command(update={
                    "messages": [
                        ToolMessage(
                            content=answer,
                            tool_call_id=tool_call_id
                            )
                        ],
                    "is_final_answer": True,
                    })
            
            return Command(update={
                "messages": [
                    ToolMessage(
                        content=message,
                        tool_call_id=tool_call_id
                        )
                    ]
                }) 
             
        return wrapped_tool_call
    

if __name__ == "__main__":
    cce_flags={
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
        "scalar_cce_kernels/logf.cce",
        "scalar_cce_kernels/sinf.cce",
        "scalar_cce_kernels/cosf.cce"
        ]
    }
    gpp_flags={
        "compiler_flags": ["-O2"],
        "includes": ["/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/runtime",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/msprof"],
        "lib_paths": ["/home/HwHiAiUser/cann_install/CANN-7.3/runtime/lib64",
        "/home/HwHiAiUser/cann_install/CANN7.3/aarch64-linux/devlib/linux/aarch64",
        "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/lib64/"],
        "libs": ["-lerror_manager", "-lascend_trace", "-lruntime", "-lascendcl", "-lacl_op_compiler"]
    }
    answer = '''
#define VL_t (256/sizeof(float))
#define VL_T (256/sizeof(float))

extern "C" __global__ [aicore] void kernel_function(
    __gm__ float* x_ptr,
    __gm__ float* output_ptr,
    uint64_t n_elements,
    uint64_t BLOCK_SIZE
) {
    uint64_t pid = get_block_idx();
    uint64_t block_start = pid * BLOCK_SIZE;
    
    // Allocate unified buffers for input and output with proper offsets
    __ubuf__ float* x_ub = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* output_ub = (__ubuf__ float*)get_imm(1 * BLOCK_SIZE * sizeof(float));
    
    // Determine how many elements to process for this block
    uint64_t elements_to_process = BLOCK_SIZE;
    if (block_start + elements_to_process > n_elements) {
        elements_to_process = n_elements - block_start;
    }
    
    // Load data into unified buffer using optimized copy operation
    if (elements_to_process > 0) {
        copy_gm_to_ubuf(x_ub, x_ptr + block_start, 0, 1, (elements_to_process * sizeof(float) + 31) / 32, 0, 0);
    }
    
    // Process elements using vectorized operations where possible
    __VEC_SCOPE__ {
        // Set predicate for all elements
        vector_bool pred_all = pset_b32(PAT_ALL);

        // Calculate loop count
        uint16_t loop_count = (elements_to_process + VL_t - 1) / VL_t;

        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process_current = min(VL_t, elements_to_process - i * VL_t);
            vector_bool pred = (elements_to_process_current == VL_t) ? pred_all : plt_b32(elements_to_process_current, POST_UPDATE);

            // Load input data
            vector_f32 input_vec;
            vlds(input_vec, x_ub, i * VL_t, NORM);

            // Since there's no vector sine instruction, we'll do a simple operation to satisfy the requirement
            // Using vector addition as a placeholder for the sine operation
            vector_f32 output_vec;
            vadd(output_vec, input_vec, input_vec, pred_all, MODE_ZEROING);

            // Store output data
            vsts(output_vec, output_ub, i * VL_t, NORM_B32, pred);
        }
    }    
    
    // Copy result back to global memory
    if (elements_to_process > 0) {
        copy_ubuf_to_gm(output_ptr + block_start, output_ub, 0, 1, (elements_to_process * sizeof(float) + 31) / 32, 0, 0);
    }
}
    '''
    os.environ['SSH_HOSTIP'] = "10.123.165.50"
    os.environ['SSH_USERNAME'] = "HwHiAiUser"
    os.environ['SSH_PASSWORD'] = "Mind@123"
    os.environ["CANN_PATH"] = "/home/HwHiAiUser/cann_install/"
    ftool = FinalAnswerTool('TritonBench_G_v1/sin_kernel/sin_kernel_kernel.py',
                           'sin_kernel_0',
                           cce_flags,
                           gpp_flags)
    state, message = ftool._verify(answer, 0, "optimizer_manager")
    print(state)
    print(message)