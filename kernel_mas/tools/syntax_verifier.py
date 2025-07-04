import sys
from pathlib import Path
sys.path.insert(0, '.')
from smolagents import Tool
import os
import time
import shutil
import subprocess
from typing import * 
from kernel_mas.utils import set_logger
import logging
import yaml
from functools import partial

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
            raise Exception(f"Cannot find the path to ccec")

    def forward(self, code: str) -> str:
        syntax_check_requirements = self._get_compiler_flags()
        compile_result = SyntaxVerifier.compile(code, **syntax_check_requirements)

        return compile_result['compiler_stderr']
        
    def _get_compiler_flags(self) -> Dict:
        if self.compiler_flags is None:
            raise Exception("Compiler flags have not been set!\nInitialize the compiler flags by invoking set_compiler_flags and set the macros, includes, and flags.")
        
        return self.compiler_flags
    
    def set_compiler_flags(self, flags: Dict) -> None:

        self.compiler_flags = flags
                
    @staticmethod
    def compile(code: str, **kwargs) -> Dict:
        # Write code into a cce file in a temporary directory
        temp_path = os.path.join(Path(__file__).parent.parent, 'temp')
        os.makedirs(temp_path, exist_ok=True)
        target_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(target_file, 'w') as file:
            file.write(code)
        logger.info(f'SyntaxVerifier. Invoking the syntax check compilation. syntax_check_file: {target_file}')
        # --------- Prepare the compiler command ---------
        command = ['ccec']   # Base compiler command (ccec)
        source_files = [target_file]
        includes = kwargs.get('includes', None)
        macros = kwargs.get('macros', None)
        flags = kwargs.get('flags', None)
        if includes is not None:
            for inc in includes:
                command.extend(['-I', inc])
        if flags is not None:
            command.extend(flags)
        if macros is not None:
            for macro in macros:
                command.extend(['-D', macro])
        command.extend(source_files)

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
        os.remove(target_file)
        os.removedirs(temp_path)

        return compile_result
    

def is_compilable(final_answer: str, agent_memory=None) -> bool:
    flags = {}
    flags['includes'] = ['/usr/include/c++/12', '/usr/include/x86_64-linux-gnu/c++/12']
    flags['flags'] = ['-c', '--cce-aicore-only', '-O2', '-std=c++17',
                            '--cce-aicore-arch=dav-m300', '-mllvm', '-cce-aicore-function-stack-size=16000',
                            '-mllvm', '-cce-aicore-fp-ceiling=2', '-mllvm', '-cce-aicore-record-overflow=false',
                            '--cce-auto-sync', '-mllvm', '-api-deps-filter']  
    compile_result = SyntaxVerifier.compile(final_answer, **flags)
    if compile_result['status']:
        return True
    else:
        raise Exception(compile_result['compiler_stderr']) # logging does no send error to the LLM. Must raise an error

if __name__ == "__main__":
    from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, ActionStep
    from phoenix.otel import register
    from openinference.instrumentation.smolagents import SmolagentsInstrumentor

    set_logger()

    flags = {}
    flags['includes'] = ['/usr/include/c++/12', '/usr/include/x86_64-linux-gnu/c++/12']
    flags['flags'] = ['-c', '--cce-aicore-only', '-O2', '-std=c++17',
                            '--cce-aicore-arch=dav-m300', '-mllvm', '-cce-aicore-function-stack-size=16000',
                            '-mllvm', '-cce-aicore-fp-ceiling=2', '-mllvm', '-cce-aicore-record-overflow=false',
                            '--cce-auto-sync', '-mllvm', '-api-deps-filter']  
    syntax_verifier = SyntaxVerifier()
    syntax_verifier.set_compiler_flags(flags)

    register()
    SmolagentsInstrumentor().instrument()
    model = LiteLLMModel(
        model_id="ollama_chat/qwen2.5-coder:32b-instruct-q8_0", 
        api_base="http://localhost:5004", 
        num_ctx=8192,
        temperature=0.6,
        top_p=0.95 
    )    
    agent = ToolCallingAgent(tools=[syntax_verifier], model=model, final_answer_checks=[is_compilable]) # system prompt is initilized with tools cannot set it to null. 
    prompt = yaml.safe_load(open('./kernel_mas/prompts/generator/base.yaml'))['user']
    with open('./kernel_mas/datasets/Triton_kernels/01-vector-add/01-vector-add-kernel.py', 'r') as file:
        kernel_code = file.read()    
    agent.run(prompt.replace('{ORIGINAL}', kernel_code))

