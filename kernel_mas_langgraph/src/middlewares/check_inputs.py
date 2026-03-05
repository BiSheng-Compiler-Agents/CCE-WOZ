import sys
from pathlib import Path
sys.path.insert(0, '.')

from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain.messages import ToolMessage
from langgraph.types import Command
from typing import Callable
import tempfile
from kernel_mas_langgraph.src.tools import CCECTool
from langchain.agents.middleware.types import AgentMiddleware, AgentState
import os
import shutil
from textwrap import dedent
import re
from kernel_mas_langgraph import OUTPUT_PATH
import json

class InputChecker(AgentMiddleware):
    """Middleware that checks if input of agents are valid

    """
    
    def __init__(
        self,
        *,
        cce_flags: dict,
        kernel_path: str,
        experiment: str,
        **kwargs
    ) -> None:
        super().__init__()

        self.cce_flags = cce_flags
        self.kernel_path = kernel_path
        self.experiment = experiment

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        
        if request.tool_call['name'] == "tester":
            # check if there are compilation errors
            # tester agent should not deal with compilation issues
            temp_path = tempfile.mkdtemp(prefix="check_inputs_", dir="/tmp")
            cce_file_temp = os.path.join(temp_path, 'kernel_debug.cce')
            args = request.tool_call['args']
            cce_code = args.get('cce_code', None)
            if not cce_code:
                return ToolMessage(
                    content="cce_code is a required field and connot be empty when calling tester!",
                    tool_call_id=request.tool_call['id']
                    )

            with open(cce_file_temp, 'w') as f:
                f.write(cce_code)

            compiler_result = CCECTool.compile(cce_file_temp, **(self.cce_flags or {}))
            shutil.rmtree(temp_path)
            if not compiler_result['status']:
                message = dedent(f'''The code you tried to provide to the tester agent cannot be compiled due to following errors:
                {compiler_result['compiler_stderr']}
                ''').strip()
                return Command(update={
                        "messages": [
                            ToolMessage(
                                content=message,
                                tool_call_id=request.tool_call['id'],
                                name=request.tool_call['name'],
                                status="error"
                                )
                            ],
                        "fsm_state_transition": -1 # for optimizer
                        }) 
            
            # Check entry function is in the cce code
            pat = re.compile(
                r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*',
                re.DOTALL
                )
            match = pat.search(cce_code)
            if not match:
                return Command(update={
                        "messages": [
                            ToolMessage(
                                content="Entry function is missing from the cce code!",
                                tool_call_id=request.tool_call['id'],
                                name=request.tool_call['name'],
                                status="error"
                                )
                            ],
                        "fsm_state_transition": -1
                        })
            
            # Overwrite the task
            task = dedent(f'''
                          You have been given a cce kernel which you should test with the provided input size and grid dim values.
                          The cpu_reference function logic must comply with the provided cce kernel.
                          ''').strip()
                        
            # Optimizer is not allowed to simplify code to tester
            if request.runtime.context["agent"] == "optimizer":
                match = re.search(r"__VEC_SCOPE__", cce_code)
                if not match:
                    message = dedent('''
                                    The code provided to the tester is not optimized!
                                    Make sure to optimize the cce code using vector instructions such as `vlds` before outputing your final answer.
                                    ''').strip()
                    
                    return Command(update={
                        "messages": [
                            ToolMessage(
                                content=message,
                                tool_call_id=request.tool_call['id'],
                                name=request.tool_call['name'],
                                status="error"
                                )
                            ],
                        "fsm_state_transition": -1
                        }) 
                
                # Overwrite the task
                partition_number = request.runtime.context.get("partition_number", 0)
                task = dedent(f'''
                            You have been given a cce kernel which you should test with the provided input sizes and grid dim values.
                            The cpu_reference function logic MUST comply with the cce kernel stored in partition_optimizer_manager_{partition_number}.txt.
                            ''').strip()    
                
            if request.runtime.context["agent"] == "translator":
                # Overwrite the task
                partition_number = request.runtime.context.get("partition_number", 0)
                task = dedent(f'''
                            You have been given a cce kernel which you should test with the provided input sizes and grid dim values.
                            The cpu_reference function logic MUST comply with the triton kernel stored in partition_translator_manager_{partition_number}.txt.
                            ''').strip()
                
            grid_dim = 1
            inputs_size = 64
            if 'grid_dim' in args:
                grid_dim = args['grid_dim']
            if 'inputs_size' in args:
                inputs_size = args['inputs_size']
            
            modified_call = {**request.tool_call, "args": {"task": task, "cce_code": cce_code, 'grid_dim': grid_dim, "inputs_size": inputs_size}}
            request = request.override(tool_call=modified_call)
                
        elif request.tool_call['name'] == "debugger":
            # check if there are compilation errors
            # debugger agent input should be compilable
            temp_path = tempfile.mkdtemp(prefix="check_inputs_", dir="/tmp")
            cce_file_temp = os.path.join(temp_path, 'kernel_debug.cce')
            args = request.tool_call['args']
            cce_code = args.get('cce_code', None)
            if not cce_code:
                return ToolMessage(
                    content="cce_code is a required field and connot be empty when calling debugger!",
                    tool_call_id=request.tool_call['id'],
                    name=request.tool_call['name'],
                    status="error"
                    )

            with open(cce_file_temp, 'w') as f:
                f.write(cce_code)

            compiler_result = CCECTool.compile(cce_file_temp, **(self.cce_flags or {}))
            shutil.rmtree(temp_path)
            if not compiler_result['status']:
                message = dedent(f'''The code you tried to provide to the debugger agent cannot be compiled due to following errors:
                {compiler_result['compiler_stderr']}
                ''').strip()

                return ToolMessage(
                    content=message,
                    tool_call_id=request.tool_call['id'],
                    name=request.tool_call['name'],
                    status="error"
                    )
            
            # Check entry function is in the cce code
            pat = re.compile(
                r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+(\S+)\s*\((.*?)\)\s*',
                re.DOTALL
                )
            match = pat.search(cce_code)
            if not match:
                return ToolMessage(
                        content="Entry function is missing from the cce code!",
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )

            # If the optimizer agent is trying to call debugger, make sure it has optimized the code 
            if request.runtime.context["agent"] == "optimizer": 
                match = re.search(r"__VEC_SCOPE__", cce_code)
                if not match:
                    message = ('''The code you tried to provide to the debugger agent is not optimized!
                    Make sure to optimize the cce code using vector instructions such as `vlds` before giving it to the debugger agent.
                    ''').strip()
                    
                    return ToolMessage(
                        content=message,
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )
                
            # Overwrite the task
            partition_number = request.runtime.context.get("partition_number", 0)
            task = dedent(f'''
                          You have been given a faulty cce kernel which is not correct. Please debug the kernel to ensure its correctness.
                          The debugged kernel must use vector instructions to implement the logic in the original correct cce kernel.
                          The original correct cce kernel is stored in file partition_optimizer_manager_{partition_number}.txt.''').strip()
            modified_call = {**request.tool_call, "args": {"task": task, "cce_code": cce_code}}
            request = request.override(tool_call=modified_call)
                
        elif request.runtime.context["agent"] == "optimizer_manager" and request.tool_call['name'] == "optimizer":
            kernel_path = os.path.dirname(self.kernel_path)
            metadata_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, 'metadata_optimizer_manager.json')
            if not os.path.exists(metadata_path):
                return ToolMessage(
                        content="You must call the partitioner tool before calling optimizer!",
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )

            with open(metadata_path, 'r') as f:
               metadata = json.load(f)
            
            total_partitions = len(metadata)
            partition_number = request.state.get("partition_number", 0)
            if partition_number >= total_partitions:
                return ToolMessage(
                        content="All of the partitions have been optimized you should call combiner tool now!",
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )

            args = request.tool_call['args']
            # Overwrite the task
            task = dedent(f'''
                          Optimize the cce code stored in the given file.''').strip()
            modified_call = {**request.tool_call, "args": {"task": task, "cce_code": f'partition_optimizer_manager_{partition_number}.txt'}}
            request = request.override(tool_call=modified_call)

        elif request.runtime.context["agent"] == "translator_manager" and request.tool_call['name'] == "translator":
            kernel_path = os.path.dirname(self.kernel_path)
            metadata_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path, 'metadata_translator_manager.json')
            if not os.path.exists(metadata_path):
                return ToolMessage(
                        content="You must call the partitioner tool before calling translator!",
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )

            with open(metadata_path, 'r') as f:
               metadata = json.load(f)
            
            total_partitions = len(metadata)
            partition_number = request.state.get("partition_number", 0)
            if partition_number >= total_partitions:
                return ToolMessage(
                        content="All of the partitions have been translated you should call combiner tool now!",
                        tool_call_id=request.tool_call['id'],
                        name=request.tool_call['name'],
                        status="error"
                        )

            args = request.tool_call['args']
            # Overwrite the task
            task = dedent(f'''
                          Translate the partial Triton code stored in the given file.''').strip()
            modified_call = {**request.tool_call, "args": {"task": task, "triton_code": f'partition_translator_manager_{partition_number}.txt'}}
            request = request.override(tool_call=modified_call)

        elif request.runtime.context["agent"] == "tester" and request.tool_call['name'] == "correctness_verifier":
            args = request.tool_call['args']
            host_code = args.get('host_code', None)
            if not host_code:
                return ToolMessage(
                    content="host_code is a required field and cannot be empty when calling correctness_verifier!",
                    tool_call_id=request.tool_call['id'],
                    name=request.tool_call['name'],
                    status="error"
                    )
            
            modified_call = {**request.tool_call, "args": {"host_code": host_code, "cce_code": request.runtime.context['test_file']}}
            request = request.override(tool_call=modified_call)

        return handler(request)