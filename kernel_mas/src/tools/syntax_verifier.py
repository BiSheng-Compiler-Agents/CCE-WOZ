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
from kernel_mas.src.utils import get_logger
from kernel_mas import KERNEL_PATH

logger = get_logger(__name__, enable_console=True)

class CCECTool(Tool):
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
    def __init__(self, compiler_options: Dict, suppress_notes: bool = False, **kwargs):
        super().__init__(**kwargs)
        logger.info("Initializing CCEC syntax verifier tool...")

        self.compiler_path = shutil.which('ccec')
        if self.compiler_path is None:
            raise Exception(f"Cannot find ccec! Please build it and add it to the PATH.")
        
        self.compiler_options = compiler_options
        self.suppress_notes = suppress_notes
        logger.info("Initializing CCEC syntax verifier tool successfully completed.")

    def forward(self, code: str) -> str:
        logger.info(f'Invoking the CCEC syntax verifier tool...')

        # Write code into a cce file in a temporary directory
        temp_path = os.path.join(Path(__file__).parent.parent.parent, 'temp')
        os.makedirs(temp_path, exist_ok=True)
        cce_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(cce_file, 'w') as file:
            file.write(code)

        # Compile the file
        compile_result = CCECTool.compile(cce_file=cce_file,
                                        suppress_notes=self.suppress_notes,
                                        **(self.compiler_options or {}))

        # Clean up
        shutil.rmtree(temp_path)

        logger.info(f'Invoking the CCEC syntax verifier tool successfully completed.')

        if compile_result['status']:
            message = 'Congratulations! Your code is compiled without any errors.'
            logger.info(message)
            return message
        
        logger.error(compile_result['compiler_stderr'])

        return compile_result['compiler_stderr']
                
    @staticmethod
    def compile(cce_file: str, suppress_notes: bool = False, **kwargs) -> Dict:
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

        if suppress_notes:
            lines = compiler_stderr.splitlines()
            result = []
            skip = False
            for line in lines:
                if 'note:' in line:
                    skip = True
                    continue 
                if skip:
                    if 'error:' in line or 'warning:' in line:
                        skip = False  
                        result.append(line)
                else:
                    result.append(line)
            compiler_stderr = '\n'.join(result)

        # --------- Prepare the compilation result ---------
        compile_result = {
            'status': status,
            'compiler_stdout': compiler_stdout,
            'compiler_stderr': compiler_stderr
        }

        logger.info(f'Compiling file: {cce_file} successfully completed.')

        return compile_result

