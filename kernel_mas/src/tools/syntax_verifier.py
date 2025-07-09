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
    def __init__(self, compiler_options: Dict, **kwargs):
        super().__init__(**kwargs)
        self.compiler_path = shutil.which('ccec')
        if self.compiler_path is None:
            raise Exception(f"Cannot find the path to ccec!")
        if compiler_options is None:
            message = textwrap.dedent(
                "Compiler flags have not been set! " \
                "Initialize the CCE compiler options in the json config file."
                ).strip()
            logger.error(message)
            raise Exception(message)
        self.compiler_options = compiler_options

    def forward(self, code: str) -> str:
        # Write code into a cce file in a temporary directory
        temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
        os.makedirs(temp_path, exist_ok=True)
        cce_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(cce_file, 'w') as file:
            file.write(code)
        # compile the file
        compile_result = SyntaxVerifier.compile(cce_file, **self.compiler_options)

        # Clean up
        shutil.rmtree(temp_path)

        if compile_result['compiler_stderr'] == '':
            message = 'Congratulations! Your code is compiled without any errors.'
            logger.info(message)
            return message
        
        logger.error(compile_result['compiler_stderr'])
        return compile_result['compiler_stderr']
                
    @staticmethod
    def compile(cce_file: str, **kwargs) -> Dict:
        logger.info(f'Invoking the CCE compiler. syntax_check_file: {cce_file}')
        # --------- Prepare the compiler command ---------
        command = ['ccec']   # Base compiler command (ccec)
        flags = kwargs.get('compiler_flags', None)
        macros = kwargs.get('macros', None) 
        includes = kwargs.get('includes', None)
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
        command.extend(source_file)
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

        return compile_result
