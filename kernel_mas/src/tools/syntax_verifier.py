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

logger = logging.getLogger(__name__)

class SyntaxVerifier(Tool):
    name = "syntax_verifier_tool"
    description = """
    This is a tool that uses CCE compiler to check for any compilation errors.
    """
    inputs = {
        "code": {
            "type": "string",
            "description": "The generated CCE kernel code which should be compiled by the CCE compiler."
        }
    }
    output_type = "string"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compiler_path = shutil.which('ccec')
        self.compiler_flags = None
        if self.compiler_path is None:
            raise Exception(f"Cannot find the path to ccec!")

    def forward(self, code: str) -> str:
        syntax_check_requirements = self._get_compiler_flags()
        compile_result = SyntaxVerifier.compile(code, **syntax_check_requirements)

        if compile_result['compiler_stderr'] == '':
            message = 'Congratulations! Your code is compiled without any errors.'
            logger.info(message)
            return message
        
        logger.error(compile_result['compiler_stderr'])
        return compile_result['compiler_stderr']
        
    def _get_compiler_flags(self) -> Dict:
        if self.compiler_flags is None:
            message = textwrap.dedent(
                "Compiler flags have not been set! " \
                "Initialize the compiler flags by invoking set_compiler_flags and set the macros, includes, and flags."
                ).strip()
            logger.error(message)
            raise Exception(message)
        
        return self.compiler_flags
    
    def set_compiler_flags(self, flags: Dict) -> None:

        self.compiler_flags = flags
                
    @staticmethod
    def compile(code: str, **kwargs) -> Dict:
        # Write code into a cce file in a temporary directory
        temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
        os.makedirs(temp_path, exist_ok=True)
        target_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(target_file, 'w') as file:
            file.write(code)
        logger.info(f'Invoking the syntax check compilation. syntax_check_file: {target_file}')
        # --------- Prepare the compiler command ---------
        command = ['ccec']   # Base compiler command (ccec)
        source_files = [target_file]
        includes = kwargs.get('includes', None)
        macros = kwargs.get('macros', None)
        flags = kwargs.get('flags', None)
        output_file = target_file.replace('.cce', '.o')
        if includes is not None:
            for inc in includes:
                command.extend(['-I', inc])
        if flags is not None:
            command.extend(flags)
        if macros is not None:
            for macro in macros:
                command.extend(['-D', macro])
        command.extend(source_files)
        command.extend(['-o', output_file])

        # --------- Invoke the compiler with the command prepared above ---------
        logger.info(f"Compiling with command: {command}")
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=10)
            status = process.returncode == 0
            compiler_stdout = process.stdout
            compiler_stderr = process.stderr
        except subprocess.TimeoutExpired as e:
            status = False
            compiler_stdout = ""
            compiler_stderr = "Compiler invocation timed out after 10 seconds"

        # --------- Prepare the compilation result ---------
        compile_result = {
            'status': status,
            'compiler_stdout': compiler_stdout,
            'compiler_stderr': compiler_stderr
        }

        # Clean up
        shutil.rmtree(temp_path)

        return compile_result
