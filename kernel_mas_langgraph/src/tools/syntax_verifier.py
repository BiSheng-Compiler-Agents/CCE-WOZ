import sys
from pathlib import Path
sys.path.insert(0, '.')

import os
import time
import shutil
import subprocess
from typing import * 
import logging
import textwrap
import shutil
from kernel_mas_langgraph.src.utils import get_logger
from kernel_mas_langgraph import KERNEL_PATH
import tempfile
from langchain.tools import tool, ToolRuntime
from kernel_mas_langgraph.src.tools import BaseTool
from langgraph.types import Command
from langchain.tools import InjectedToolCallId
from pydantic import BaseModel, Field
from langchain.messages import ToolMessage

class ArgsSchema(BaseModel):
    code: str = Field(..., description="The generated CCE kernel code which should be compiled by the CCE compiler.")

logger = get_logger(__name__, enable_console=True)

class CCECTool(BaseTool):
    def __init__(self, compiler_options: Dict, **kwargs):
        logger.info("Initializing CCEC syntax verifier tool...")

        self.compiler_path = shutil.which('ccec')
        if self.compiler_path is None:
            raise Exception(f"Cannot find ccec! Please build it and add it to the PATH.")
        
        self.compiler_options = compiler_options
        logger.info("Initializing CCEC syntax verifier tool successfully completed.")

    def _run_compile(self, code: str) -> str:
        # Write code into a cce file in a temporary directory
        temp_path = tempfile.mkdtemp(prefix="syntax_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        cce_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(cce_file, 'w') as file:
            file.write(code)

        # Compile the file
        compile_result = CCECTool.compile(cce_file=cce_file,
                                        **(self.compiler_options or {}))

        # Clean up
        shutil.rmtree(temp_path)

        if compile_result['status']:
            message = 'Congratulations! Your code is compiled without any errors.'
            return True, message
        
        return False, compile_result['compiler_stderr']
                
    @staticmethod
    def compile(cce_file: str, **kwargs) -> Dict:
        logger.info(f'Compiling file: {cce_file}...')

        cce_code = ""
        with open(cce_file, 'r') as f:
            main_cce_code = f.read()

        # --------- Prepare the compiler command ---------
        command = ['ccec'] 
        flags = kwargs.get('compiler_flags', None)
        macros = kwargs.get('macros', None) 
        includes = kwargs.get('includes', None)
        custom_includes = kwargs.get('custom_includes', None)
        source_file = [cce_file]
        output_file = cce_file.replace('.cce', '.o')
        if flags is not None:
            command.extend(flags)
        if macros is not None:
            for macro in macros:
                command.extend(['-D', macro])
        if includes is not None:
            for inc in includes:
                command.extend(['-I', inc])
        if custom_includes is not None:
            for cinc in custom_includes:
                cinc_path = os.path.join(KERNEL_PATH, cinc)
                with open(cinc_path, 'r') as f:
                    custom_code = f.read()
                cce_code += custom_code + "\n"
        cce_code += main_cce_code

        with open(cce_file, 'w') as f:
            f.write(cce_code)
                        
        command.extend(source_file)
        command.extend(['-o', output_file])

        # --------- Invoke the compiler with the command prepared above ---------
        logger.info(f"Compiling with command: {' '.join(command)}")
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=240)
            status = process.returncode == 0
            compiler_stdout = process.stdout
            compiler_stderr = process.stderr
        except subprocess.TimeoutExpired as e:
            status = False
            compiler_stdout = ""
            compiler_stderr = "Compiler invocation timed out after 240 seconds"

        lines = compiler_stderr.splitlines()
        result = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if any(tag in line for tag in ('note:', 'warning:', 'error:')):
                block = [line]
                i += 1
                # collect following lines that do NOT contain these tags
                while i < len(lines) and not any(tag in lines[i] for tag in ('note:', 'warning:', 'error:')):
                    block.append(lines[i])
                    i += 1
                string_block = '\n'.join(block)
                if string_block not in result:
                    result.append(string_block)
            else:
                i += 1

        compiler_stderr = '\n'.join(result)

        # --------- Prepare the compilation result ---------
        compile_result = {
            'status': status,
            'compiler_stdout': compiler_stdout,
            'compiler_stderr': compiler_stderr
        }

        logger.info(f'Compiling file: {cce_file} successfully completed.')

        return compile_result
    
    @property
    def tool_call(self):
        @tool(name_or_callable="syntax_verifier", args_schema=ArgsSchema)
        def wrapped_tool_call(code: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str | Command:
            """This is a tool that uses CCE compiler to check for any compilation errors.

            """
            status, message = self._run_compile(code)

            # Must wrap message with ToolMessage when using Command
            if status:
                return Command(update={
                    "messages": [
                        ToolMessage(
                            content=message,
                            tool_call_id=tool_call_id
                            )
                        ],
                    "fsm_state_transition": 1,
                    })
            
            return message

        return wrapped_tool_call

if __name__ == "__main__":
    cce_flags = {
        "compiler_flags": ["-v", "-c", "--cce-aicore-only", "-O2", "-std=c++17",
        "--cce-aicore-arch=dav-m300",
        "-mllvm", "-cce-aicore-function-stack-size=16000",
        "-mllvm", "-cce-aicore-fp-ceiling=2",
        "-mllvm", "-cce-aicore-record-overflow=false",
        "--cce-auto-sync",
        "-mllvm", "-api-deps-filter"],
        "includes": ["/usr/include/c++/12",
        "/usr/include/x86_64-linux-gnu/c++/12"],
    }
    code = Path(__file__).parent / 'test.cce'
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + ":" + os.environ["PATH"]
    compile_result = CCECTool.compile(cce_file=str(code), suppress_notes=True, **cce_flags)
    print(compile_result['compiler_stderr'])
    print(compile_result['compiler_stdout'])

