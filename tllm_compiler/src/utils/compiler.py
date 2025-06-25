import shutil
import subprocess
import os
import time
from typing import Dict
from utils.logger import Logger, LogLevel
from enum import Enum


class USAGE_MODE(Enum):
    SYNTAX_CHECK = 0
    COMPILE = 1
    RUN = 2


class Compiler:
    """
    Class to compile Polybench source files within the Polybench code directory
    """

    def __init__(self, logger: Logger, compile_command: str) -> None:
        self.logger = logger
        self.compile_command = compile_command
        self.compiler_path = shutil.which(compile_command)

        if compile_command not in ['gcc', 'clang', 'ccec']:
            raise Exception(f"Unsupported compile command: {compile_command}")
        if self.compiler_path is None:
            raise Exception(f"Cannot find path to compile command: {compile_command}")
        self.logger.log(f"compiler_command: {compile_command}, compiler_path: {self.compiler_path}")

    def compile(self, usage_mode: USAGE_MODE, target_file, **kwargs) -> Dict:
        # Example of actual compile command below (compile with execution time reporting)
        # gcc -O3 -I utilities -I linear-algebra/kernels/atax utilities/polybench.c linear-algebra/kernels/atax/atax.c -DPOLYBENCH_TIME -o atax_time

        # --------- Prepare the compiler command ---------
        command = [self.compile_command]   # Base compiler command (gcc or clang)
        project_dir = kwargs.get('project_dir')
        source_files = [target_file] + kwargs.get('source_files', [])
        includes = kwargs.get('includes', None)
        macros = kwargs.get('macros', None)
        flags = kwargs.get('flags', None)
        linker_flags = kwargs.get('linker_flags', None)
        file_format = os.path.basename(source_files[0]).split('.')[-1]
        output_file = kwargs.get('output_file', os.path.basename(source_files[0]).replace(f'.{file_format}', ''))

        if includes is not None:
            for inc in includes:
                command.extend(['-I', inc])
        if flags is not None:
            command.extend(flags)
        if macros is not None:
            for macro in macros:
                command.extend(['-D', macro])
        command.extend(source_files)

        if linker_flags:
            command.extend(linker_flags)
        if usage_mode == USAGE_MODE.RUN:
            command.extend(['-o', output_file])

        # --------- Invoke the compiler with the command prepared above ---------
        os.chdir(project_dir)  # Go into the project root directory
        self.logger.log(f"Compiling in project directory: {project_dir}", LogLevel.INFO)
        self.logger.log(f"Compiling with command: {command}", LogLevel.INFO)
        compile_start_time = time.time()
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=10)
            status = process.returncode == 0
            compiler_stdout = process.stdout
            compiler_stderr = process.stderr
        except subprocess.TimeoutExpired as e:
            status = False
            compiler_stdout = ""
            compiler_stderr = "Compiler invocation timed out after 10 seconds"
            self.logger.log(compiler_stderr, LogLevel.ERROR)
        compile_end_time = time.time()

        # --------- Prepare the compilation result ---------
        if status:
            output_filepath = os.path.join(project_dir, output_file)
        else:
            output_filepath = None
            output_file = None

        compile_result = {
            'compile_time_secs': compile_end_time - compile_start_time,
            'status': status,
            'output_filename': output_file,
            'compiler_stdout': compiler_stdout,
            'output_filepath': output_filepath,
            'compiler_stderr': compiler_stderr
        }
        return compile_result
