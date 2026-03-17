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
from kernel_mas_langgraph.src.utils import get_logger, find_host_code
from kernel_mas_langgraph import LIB_PATH, DATASET_PATH, OUTPUT_PATH
import tempfile
from langchain.tools import tool, ToolRuntime
from kernel_mas_langgraph.src.tools import BaseTool
from langgraph.types import Command
from langchain.tools import InjectedToolCallId
from pydantic import BaseModel, Field
from langchain.messages import ToolMessage
import glob
import inspect
import triton
import importlib
from tree_sitter import Parser, Query, QueryCursor, Language
import tree_sitter_python

class ArgsSchema(BaseModel):
    code: str = Field(..., description="The generated CCE kernel code which should be compiled by the CCE compiler.")

logger = get_logger(__name__, enable_console=True)

class CCECTool(BaseTool):
    def __init__(self, compiler_flags: Dict, **kwargs):
        logger.info("Initializing CCEC syntax verifier tool...")

        self.compiler_path = shutil.which('ccec')
        if self.compiler_path is None:
            raise Exception(f"Cannot find ccec! Please build it and add it to the PATH.")
        
        self.compiler_flags = compiler_flags
        logger.info("Initializing CCEC syntax verifier tool successfully completed.")

    def run(self, code: str) -> Tuple[bool, str]:
        # Write code into a cce file in a temporary directory
        temp_path = tempfile.mkdtemp(prefix="syntax_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        cce_file = os.path.join(temp_path, f'syntax_check_{int(time.time())}_{os.getpid()}.cce')
        with open(cce_file, 'w') as file:
            file.write(code)

        # Compile the file
        compile_result = self.compile(cce_file=cce_file)

        # Clean up
        shutil.rmtree(temp_path)

        if compile_result['status']:
            message = 'Congratulations! Your code is compiled without any errors.'
            return True, message
        
        return False, compile_result['compiler_stderr']
                
    def compile(self, cce_file: str) -> Dict:
        logger.info(f'Compiling file: {cce_file}...')

        cce_code = ""
        with open(cce_file, 'r') as f:
            main_cce_code = f.read()

        # --------- Prepare the compiler command ---------
        command = ['ccec'] 
        flags = self.compiler_flags.get('compiler_flags', None)
        macros = self.compiler_flags.get('macros', None) 
        includes = self.compiler_flags.get('includes', None)
        custom_includes = self.compiler_flags.get('custom_includes', None)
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
                cinc_path = os.path.join(LIB_PATH, cinc)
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
            status, message = self.run(code)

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
    

class BishengIRTool(BaseTool):
    def __init__(self, compiler_flags: Dict, **kwargs):
        logger.info("Initializing BishengIR syntax verifier tool...")

        self.compiler_path = shutil.which('bishengir-compile')
        if self.compiler_path is None:
            raise Exception(f"Cannot find bishengir-compile! Please build it and add it to the PATH.")
        
        self.compiler_flags = compiler_flags
        logger.info("Initializing BishengIR syntax verifier tool successfully completed.")

    def run(self, code: str) -> Tuple[bool, str]:
        # Write code into a cce file in a temporary directory
        temp_path = tempfile.mkdtemp(prefix="syntax_verifier_", dir="/tmp")
        os.makedirs(temp_path, exist_ok=True)
        kernel_module = f'syntax_check_{int(time.time())}_{os.getpid()}'
        temp_file = os.path.join(temp_path, f'{kernel_module}.py')
        with open(temp_file, 'w') as file:
            file.write(code)

        status, host_code_message = self._generate_python_wrapper(kernel_module, code)
        if not status:
            # Clean up
            shutil.rmtree(temp_path)
            return False, host_code_message
        
        host_file_name = 'syntax_verifier_wrapper.py'
        host_file = os.path.join(temp_path, host_file_name)
        with open(host_file, 'w') as file:
            file.write(host_code_message)

        # Get IR files
        status, ttir_file_err_message = self._get_triton_ir(temp_path=temp_path, host_file_name=host_file_name)
        if not status:
            # Clean up
            shutil.rmtree(temp_path)
            return False, ttir_file_err_message

        # Compile the file
        compile_result = self.compile(ttir_file=ttir_file_err_message)

        # Clean up
        shutil.rmtree(temp_path)

        if compile_result['status']:
            message = 'Congratulations! Your code is compiled without any errors.'
            return True, message
        
        return False, compile_result['compiler_stderr']
    
    def _generate_python_wrapper(self, kernel_module: str, code: str) -> Tuple[bool, str]:
        language = Language(tree_sitter_python.language())
        code_bytes = bytes(code, "utf-8")
        tree = Parser(language).parse(code_bytes)
        query_text = b"""
        (
            decorated_definition
                (decorator) @function.decorator
                (
                    function_definition
                        (identifier) @function.name 
                        (parameters) @function.parameters
                ) @function
                (#eq? @function.decorator "@triton.jit")
        )

        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns or len(patterns['function.parameters']) != 1:
            return False, f"Found zero or more than one jitted kernel!"
        
        kernel_params = patterns['function.parameters'][0]
        previous_const_expre = False
        for param in kernel_params.children:
            is_constexpr = param.type == "typed_parameter"
            is_nonconst_expr = param.type == "identifier"
            if previous_const_expre and is_nonconst_expr:
                return False, "All tl.constexpr variables must be after non tl.constepxr variables!"
            if is_constexpr:
                previous_const_expre = True

        args = []
        constexpr = []
        code = textwrap.dedent(f"""
                                import torch
                                import triton
                                from {kernel_module} import run_kernel
                                def main():
                                    n = 16
                                """)
        for param in kernel_params.children:
            is_constexpr = False
            if param.type == "typed_parameter":
                is_constexpr = True
                name = list(filter(lambda x: x.type == "identifier", param.children))[0].text.decode()
            elif param.type == "identifier":
                name = param.text.decode()
            else: 
                continue
            if is_constexpr:
                constexpr.append(f"{name}=16")
                continue
            if "ptr" in name:
                code += f"    {name} = torch.empty(n, device='cuda', dtype=torch.float32)\n"
                args.append(name)
            else:
                code += f"    {name} = n\n"
                args.append(name)

        arg_str = ", ".join(args)
        const_str = ", ".join(constexpr)
        code += textwrap.dedent(f"""
                                    run_kernel({arg_str}, {const_str})
                                    torch.cuda.synchronize()

                                if __name__ == "__main__":
                                    main()
                                """)
        
        return True, code
    
    def _get_triton_ir(self, temp_path: str, host_file_name: str) -> Tuple[bool, str]:
        logger.info(f'Dumping IR files for: {host_file_name}...')

        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = temp_path
        env["TRITON_DEBUG"] = "1"
        command = [sys.executable, host_file_name]
        try:
            process = subprocess.run(command, capture_output=True, cwd=temp_path, text=True, timeout=240, env=env)
            status = process.returncode == 0
            runtime_stderr = process.stderr
        except subprocess.TimeoutExpired as e:
            status = False
            runtime_stderr = "Running python file timed out after 240 seconds"
        if not status:
            return False, runtime_stderr 
        
        triton_ir_file = glob.glob(os.path.join(temp_path, '*/*.ttir'), recursive=True)
        if not triton_ir_file:
            raise RuntimeError(f"Could not find .ttir file in {temp_path}!")

        logger.info(f'Dumping IR files for: {host_file_name} successfully completed.')

        return True, triton_ir_file[0]

    def compile(self, ttir_file: str) -> Dict:
        logger.info(f'Compiling file: {ttir_file}...')

        # --------- Prepare the compiler command ---------
        command = ['bishengir-compile'] 
        flags = self.compiler_flags.get('flags', None)
        macros = self.compiler_flags.get('macros', None) 
        includes = self.compiler_flags.get('includes', None)
        source_file = [ttir_file]
        output_file = ttir_file.replace('.ttir', '.ll')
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

        # --------- Prepare the compilation result ---------
        compile_result = {
            'status': status,
            'compiler_stdout': compiler_stdout,
            'compiler_stderr': compiler_stderr
        }

        logger.info(f'Compiling file: {ttir_file} successfully completed.')

        return compile_result
    
    @property
    def tool_call(self):
        @tool(name_or_callable="syntax_verifier", args_schema=ArgsSchema)
        def wrapped_tool_call(code: str, runtime: ToolRuntime, tool_call_id: Annotated[str, InjectedToolCallId]) -> str | Command:
            """This is a tool that uses BishengIR compiler to check for any compilation errors.

            """
            status, message = self.run(code)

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
    bishengir_flags = {
            "flags": [
                "-enable-lir-compile=false",
                "-pure-simt=true",
                "-target=Ascend910_9589",
                "--enable-triton-ir-compile",
                "--num-warps=32",
                "--threads-per-warp=32"
            ]
    }
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + ":" + os.environ["PATH"]
    os.environ["PATH"] = "/home/s00929845/AscendNPU-IR/build/bin" + ":" + os.environ["PATH"]
    code = '''
import triton
import triton.language as tl

@triton.jit
def triton_unk_fused__softmax_add_mul_rsub_3(
    in_out_ptr0,
    in_ptr0,
    x1_numel,
    x0_numel,
    r2_numel,
    X1BLOCK: tl.constexpr,
    X0BLOCK: tl.constexpr,
    X0BLOCK_SUB: tl.constexpr,
):
    R2BLOCK_SUB: tl.constexpr = r2_numel
    x1_offset = tl.program_id(0) * X1BLOCK
    x0_offset = tl.program_id(1) * X0BLOCK
    base_x0 = tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r2 = tl.arange(0, R2BLOCK_SUB)
    
    for x1 in range(x1_offset, min(x1_offset + X1BLOCK, x1_numel)):
        for loop_x0 in range(loops_x0):
            x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:, None]
            x0_mask = x0 < min(X0BLOCK + x0_offset, x0_numel)
            r2 = base_r2[None, :]
            r2_mask = r2 < r2_numel
            
            # Load input data
            tmp0 = tl.load(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1),
                r2_mask & x0_mask,
                other=0.0,
            )
            
            # Simplified computation - remove redundant parts
            tmp1 = (r2 - x0) * ((r2 - x0) < 0)
            tmp2 = 16
            tmp3 = tmp1 < tmp2
            tmp4 = tmp1.to(tl.float32)
            tmp5 = 0.0625
            tmp6 = tmp4 * tmp5
            tmp7 = tl.log(tmp6)
            tmp8 = 0.48089834696298783
            tmp9 = tmp7 * tmp8
            tmp10 = 16.0
            tmp11 = tmp9 * tmp10
            tmp12 = tmp11.to(tl.int64)
            tmp13 = tmp12 + tmp2
            tmp14 = 31
            tmp15 = tl.minimum(tmp13, tmp14)
            tmp16 = tl.where(tmp3, tmp1, tmp15)
            
            # More efficient computation
            tmp17 = 32
            tmp18 = tmp16 + tmp17
            tmp19 = tmp16 < 0
            tmp20 = tl.where(tmp19, tmp18, tmp16)
            
            # Load from second input
            tmp22 = tl.load(in_ptr0 + (x1 + 8 * tmp20), r2_mask & x0_mask)
            tmp23 = r2
            tmp24 = x0
            tmp25 = tmp23 <= tmp24
            tmp26 = tmp25.to(tl.float32)
            tmp27 = 1.0
            tmp28 = tmp27 - tmp26
            tmp29 = -3.4028234663852886e38
            tmp30 = tmp28 * tmp29
            tmp31 = tmp22 + tmp30
            tmp32 = tmp0 + tmp31
            
            # Softmax computation
            tmp35 = tl.max(tmp32, 1).reshape(X0BLOCK_SUB, 1)
            tmp36 = tmp32 - tmp35
            tmp37 = tl.exp(tmp36)
            tmp39 = tl.sum(tmp37, 1).reshape(X0BLOCK_SUB, 1)
            tmp40 = tmp37 / tmp39
            
            # Store result
            tl.store(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1), tmp40, r2_mask & x0_mask
            )

def run_kernel(in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB):
    GRID = lambda meta: (
        triton.cdiv(x1_numel, meta['X1BLOCK']),
        triton.cdiv(x0_numel, meta['X0BLOCK']),
    )
    triton_unk_fused__softmax_add_mul_rsub_3[GRID](
        in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB
    )

'''
    compiler = BishengIRTool(bishengir_flags)
    _, compile_result = compiler.run(code)
    print(compile_result)

