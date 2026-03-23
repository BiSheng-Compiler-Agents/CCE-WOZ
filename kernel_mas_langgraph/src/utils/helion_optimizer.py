import shutil
import tempfile
import textwrap
import tree_sitter_python
from tree_sitter import Parser, Query, QueryCursor, Language, Node
import re
import paramiko
import os
from kernel_mas_langgraph import DATASET_PATH
from kernel_mas_langgraph.src.utils import (
    parse_helion_kernel,
    transfer_to_remote,
    find_host_code,
    parse_triton_kernel,
    check_env,
    CudaHostConstructorTool,
    extract_import_globals,
    get_logger
)

logger = get_logger(__name__, enable_console=True)


class Helion:
    def __init__(self, kernel_path: str, experiment: str,
                 helion_kernel_flags: dict, epsilon: float = 0.1):
        self.kernel_path = kernel_path
        self.experiment = experiment
        self.helion_kernel_flags = helion_kernel_flags
        self.epsilon = epsilon

    def _run_helion_optimizer(self, code: str) -> tuple[str, str]:
        temp_path = tempfile.mkdtemp(prefix="optimize_helion_", dir="/tmp")
        _, _, _, _, decorator_call_argument_list_node = parse_helion_kernel(
            code)
        start, end = decorator_call_argument_list_node.byte_range
        code_bytes = bytes(code, "utf-8")
        helion_config_kwargs = self.helion_kernel_flags.pop('config', {})
        helion_config = None
        if helion_config_kwargs:
            helion_config_kwargs_str = ", ".join(f"{k}={v!r}" for k,
                                                 v in helion_config_kwargs.items())
            helion_config = f'helion.Config({helion_config_kwargs_str})'
        helion_flags_str = '(' + ", ".join(f"{k}={v!r}" for k,
                                           v in self.helion_kernel_flags.items()) + \
                           f', config={helion_config}' + ')'
        helion_flags_bytes = bytes(helion_flags_str, "utf-8")
        code_bytes = code_bytes[:start] + helion_flags_bytes + code_bytes[end:]
        kernel_dir = os.path.dirname(self.kernel_path)
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        shutil.copytree(os.path.join(DATASET_PATH, kernel_dir),
                        temp_path, dirs_exist_ok=True)
        with open(os.path.join(temp_path, f'{kernel_name}.py'), 'w') as f:
            f.write(code_bytes.decode())

        host_file = find_host_code(temp_path, dsl='triton')
        transfer_to_remote(temp_path, self.experiment, os.environ['TRITON_SSH_HOSTIP'],
                           os.environ['TRITON_SSH_USERNAME'], os.environ['TRITON_SSH_PASSWORD'])

        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(
            os.environ['TRITON_SSH_HOSTIP'],
            username=os.environ['TRITON_SSH_USERNAME'],
            password=os.environ['TRITON_SSH_PASSWORD'])

        bash_path = os.environ['REMOTE_ENV_BASH']
        command = f'''source {bash_path} && cd Kernel_MAS/{self.experiment} && python {host_file} 2>&1 \
                      | grep ".*:\s*.*\\.py$" | awk -F": " '{{print $2}}' | xargs cat''' # noqa W605
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=600)
            _ = stderr.read().decode().strip()
            helion_logs = stdout.read().decode().strip()
        except TimeoutError:
            raise Exception('Running Helion kernel took longer than 600s!')
        finally:
            ssh.close()
            shutil.rmtree(temp_path)

        logger.info(helion_logs)
        print(helion_logs)

        return helion_logs, host_file

    def _parse_helion_host(self, log: str) -> Node:
        # Parse Helion host code
        language = Language(tree_sitter_python.language())
        error_bytes = bytes(log, "utf-8")
        tree = Parser(language).parse(error_bytes)
        query_text = b"""
        (
            call
                (identifier) @function.name
                (argument_list) @function.arguments
                (#eq? @function.name "_launcher")
        ) @launcher
        """
        query = Query(language, query_text)
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        if not patterns or len(patterns['function.arguments']) != 1:
            raise Exception(
                "Found zero or more than one _launcher function in Helion host code!")

        return patterns['function.arguments'][0]

    def _construct_init_function(
            self,
            triton_kernel_args_list: list[str],
            launcher_args_node: Node,
            log: str) -> str:
        # Construct new initialize function
        i = 0
        init_list = []
        for child in launcher_args_node.children[5:]:
            if child.type == 'identifier':
                arg = child.text.decode()
                pattern = re.compile(rf'{arg}(\s*=\s*)(.*)\n')
                match = pattern.search(log)
                if not match:
                    raise Exception(
                        f"Could not find value for argument {arg} in Helion host code!")
                elem = triton_kernel_args_list[i] + \
                    match.group(1) + match.group(2)
                if elem not in init_list:
                    init_list.append(elem)
                elem = match.group(0).strip()
                if elem not in init_list:
                    init_list.append(elem)
                i += 1
            elif child.type == 'call':
                elem = triton_kernel_args_list[i] + ' = ' + child.text.decode()
                if elem not in init_list:
                    init_list.append(elem)
                i += 1

        init_list_str = '\n'.join(init_list)
        triton_kernel_args_list_str = ', '.join(triton_kernel_args_list)
        new_init_function = textwrap.dedent(
            f'''
        def initialize():

            {textwrap.indent(init_list_str, " " * 12).strip()}

            return {triton_kernel_args_list_str}
        ''')

        return new_init_function

    def _construct_reference_function(
            self,
            triton_kernel: str,
            triton_kernel_name: str,
            triton_kernel_args_list: list[str],
            launcher_args_node: Node,
            log: str) -> str:
        # Parse triton kernel given by Helion
        triton_kernel_args_list_str = ', '.join(triton_kernel_args_list)

        # Construct reference function
        grid_dim_node = launcher_args_node.children[3]
        extra_statements = ""
        for child in grid_dim_node.children:
            if child.type == 'identifier':
                arg = child.text.decode()
                pattern = re.compile(rf'{arg}(\s*=\s*)(.*)\n')
                match = pattern.search(log)
                if not match:
                    raise Exception(
                        f"Could not find value for argument {arg} in Helion host code!")
                extra_statements += '\n' + match.group(0).strip() + '\n'
        grid_dim = grid_dim_node.text.decode()
        launch_str = triton_kernel_name + \
            f'[{grid_dim}]' + f'({triton_kernel_args_list_str})'
        new_reference_function = textwrap.dedent(
            f'''
        def cpu_reference({triton_kernel_args_list_str}):
            {textwrap.indent(triton_kernel, " " * 12).strip()}
            {textwrap.indent(extra_statements, " " * 12).strip()}
            {textwrap.indent(launch_str, " " * 12).strip()}
        ''')

        return new_reference_function

    def _construct_host_code(
            self,
            triton_kernel: str,
            init_function: str,
            reference_function: str,
            imports_globals: str) -> str:
        minimal_host_code = (
            f'{imports_globals}\n'
            f'{init_function}\n'
            f'{reference_function}\n'
        )

        constructor = CudaHostConstructorTool(
            kernel_path=self.kernel_path, epsilon=self.epsilon)
        host_code = constructor.construct(
            minimal_host_code=minimal_host_code, kernel_code=triton_kernel)

        return host_code

    def optimize(self, code: str) -> str:

        # Helion prints stuff to stderr
        stderr_log, host_file = self._run_helion_optimizer(code)

        # Parse triton kernel given by Helion
        triton_kernel, triton_kernel_name, triton_kernel_args_list, _ = parse_triton_kernel(
            stderr_log)

        # Parse Helion host to get launcher args
        launcher_args_node = self._parse_helion_host(stderr_log)

        # Construct new functions
        new_init_function = self._construct_init_function(
            triton_kernel_args_list, launcher_args_node, stderr_log)
        new_refernece_function = self._construct_reference_function(
            triton_kernel,
            triton_kernel_name,
            triton_kernel_args_list,
            launcher_args_node,
            stderr_log)

        # Extract imports
        imports_globals = extract_import_globals(stderr_log, language='python')

        # Construct and save new host code
        host_code = self._construct_host_code(
            triton_kernel,
            new_init_function,
            new_refernece_function,
            imports_globals)
        kernel_dir = os.path.dirname(self.kernel_path)
        with open(os.path.join(DATASET_PATH, kernel_dir, host_file), 'w') as f:
            f.write(host_code)

        return triton_kernel


if __name__ == "__main__":
    code = '''
import helion
import helion.language as hl
import torch

@helion.kernel(config=helion.Config(block_sizes=[1]))
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: hl.constexpr,
                   num_stages: hl.constexpr):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # For simplicity, we'll assume row-wise processing
        # Load data for this row using direct tensor access
        input_row = input_ptr[row_idx.index, :]

        # Compute softmax manually - this is simplified but functional
        # Find maximum value for numerical stability
        max_val = torch.amax(input_row, dim=1, keepdim=True)

        # Subtract max for stability
        stable_vals = input_row - max_val

        # Exponentiate
        exp_vals = torch.exp(stable_vals)

        # Sum for normalization
        exp_sum = torch.sum(exp_vals, dim=1, keepdim=True)

        # Final softmax
        softmax_vals = exp_vals / exp_sum

        # Store result
        output_ptr[row_idx.index, :] = softmax_vals

def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: hl.constexpr,
               num_stages: hl.constexpr):
    softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)
'''

    os.environ['CCEC_PATH'] = '/nfs/ptlaby32/home/s00929845/llvm-project/build/bin'
    os.environ['BISHENGIR_PATH'] = '/nfs/ptlaby32/home/s00929845/AscendNPU-IR/build/bin'
    check_env()
    flags = {
        "print_output_code": True,
        "force_autotune": True,
        "autotune_effort": 'full',
        "static_shapes": False,
    }
    helion_tool = Helion(
        'fused_softmax_copy/fused_softmax_kernel.py',
        'test',
        flags)
    optimized_triton_kernel = helion_tool.optimize(code)
    print(optimized_triton_kernel)
