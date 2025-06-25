import os
from typing import Dict
from utils.compiler import Compiler, USAGE_MODE
from utils.logger import Logger, LogLevel
import time


class SyntaxVerifier:
    def __init__(self, compiler: Compiler, logger: Logger):
        self.compiler = compiler
        self.logger = logger

    def verify(self, original_full_code: str, transformed_code: str, segment_start: int, segment_end: int, file_dir: str, syntax_check_requirements: Dict) -> Dict:
        # Replace the original segment (kernel) with the transformed segment,
        # and write it to a temporary file to do invoke compiler with syntax check flags
        replaced_code = original_full_code[:segment_start] + transformed_code + original_full_code[segment_end:]
        if self.compiler.compile_command == 'ccec':
            syntax_check_file = os.path.join(file_dir, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        elif self.compiler.compile_command in ['gcc', 'clang']:
            syntax_check_file = os.path.join(file_dir, f'syntax_check_{int(time.time())}_{os.getpid()}.c')
        else:
            raise NotImplementedError
        with open(syntax_check_file, 'w') as file:
            file.write(replaced_code)
        self.logger.log(f'SyntaxVerifier. Invoking the syntax check compilation. syntax_check_file: {syntax_check_file}', LogLevel.INFO)
        try:
            compile_result = self.compiler.compile(USAGE_MODE.SYNTAX_CHECK, syntax_check_file, **syntax_check_requirements)
        finally:
            os.remove(syntax_check_file)    # Remove the temporary file after doing the syntax check
            syntax_check_result = {
                'status': compile_result['status'],
                'compiler_stderr': compile_result['compiler_stderr']
            }
            return syntax_check_result
