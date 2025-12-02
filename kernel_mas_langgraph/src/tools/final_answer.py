import sys
sys.path.insert(0, '.')

from pathlib import Path
import os
from kernel_mas_langgraph import DATASET_PATH, OUTPUT_PATH
import textwrap
from langchain.tools import tool, ToolRuntime
from kernel_mas_langgraph.src.tools import BaseTool, CCECTool, CorrectnessTool
from kernel_mas_langgraph.src.utils import get_logger, find_host_code
import tempfile
import shutil
from textwrap import dedent
import re
from langgraph.types import Command
from pydantic import BaseModel, Field
from kernel_mas_langgraph.src.states import TranslatorFSM
from langchain.tools import InjectedToolCallId
from typing import Annotated
from langchain.messages import ToolMessage
from langchain.agents.middleware import hook_config

class ArgsSchema(BaseModel):
    answer: str = Field(..., description="The final answer to output")

logger = get_logger(__name__, enable_console=True)

class FinalAnswerTool(BaseTool):
    def __init__(self, kernel_path: str, experiment: str, 
                 cce_flags: dict, gpp_flags: dict, 
                 partition: bool = False, check_correctness: bool = True,
                 **kwargs):

        self.kernel_path = kernel_path
        self.experiment = experiment
        self.partition = partition
        self.cce_flags = cce_flags
        self.gpp_flags = gpp_flags
        self.check_correctness = check_correctness

    def _verify(self, final_answer: str, partition_number: int, agent: str) -> str:
        logger.info("Checking compilation and correctness of final answer...")

        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)

        temp_path = tempfile.mkdtemp(prefix="final_answer_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)

        # Copy host code and golden data for the kernel into the temp directory 
        if self.partition:
            host_file_output = os.path.join(output_dir, f'{kernel_name}_partition_{partition_number}_host_{agent}.cpp')
            if not os.path.exists(host_file_output):
                message = dedent('''
                Host code for correctness checking could not be found!
                Please call the 'debugger' agent before calling the 'final_answer' tool.
                ''').strip()
                shutil.rmtree(temp_path)
                return False, message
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

        if agent in ["optimizer", "optimizer_manager"]: 
            match = re.search(r"__VEC_SCOPE__", final_answer)
            if not match:
                message = dedent('''
                                 The code in your final answer is not optimized!
                                 Make sure to optimize the cce code using vector instructions such as `vlds` before outputing your final answer.
                                 ''').strip()
                
                return False, message

        logger.info("Checking compilation and correctness of final answer successfully completed.")

        return True, None
    
    def _is_compilable(self, cce_file: str) -> bool:
        logger.info("Checking compilation of final answer...")
        compile_result = CCECTool.compile(cce_file, **(self.cce_flags or {}))
        if not compile_result['status']:
            # raise compiler error instead of returning False for additional info
            return False, compile_result['compiler_stderr']
        
        logger.info("Checking compilation of final answer successfully completed.")
        
        return True, None

    def _is_correct(self, output_dir: str) -> tuple[bool, float]:
        logger.info("Checking correctness of final answer...")

        # Find host code
        host_file = find_host_code(output_dir)
        host_compilation_result, correctness_result = CorrectnessTool.verify(host_file, output_dir,
                                                                            self.experiment, False,
                                                                            **(self.gpp_flags or {}))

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
            state, message = self._verify(answer, partition_number, agent)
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
                    ],
                "fsm_state_transition": -1
                }) 
             
        return wrapped_tool_call