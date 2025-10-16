from langchain.messages import ToolMessage
from pydantic import BaseModel, Field
from langchain.tools import InjectedToolCallId
from langgraph.types import Command
from kernel_mas_langgraph.src.tools import BaseTool
from langchain.tools import tool, ToolRuntime
import tempfile
import re
from enum import Enum
import tree_sitter_python
import tree_sitter_cpp
from tree_sitter import Language, Parser, QueryCursor, Query
import tree_sitter as ts
from typing import Annotated, Dict, List, Tuple
from collections import deque
import numpy as np
import json
from kernel_mas_langgraph import LIB_PATH, OUTPUT_PATH
from kernel_mas_langgraph.src.utils import get_logger
import textwrap
import subprocess
import shutil
import time
import os


class ArgsSchema(BaseModel):
    code: str = Field(...,
                      description="The long cce code which should be partitioned.")


logger = get_logger(__name__, enable_console=True)


class PartitionTool(BaseTool):
    def __init__(
            self,
            compiler_options: Dict,
            cover_mode: str,
            min_size: int = -1,
            kernel_path: str = None,
            experiment: str = None,
            kfold: int = 0,
            **kwargs):
        logger.info("Initializing the partitioning tool...")

        self.compiler_path = shutil.which('ccec')
        if self.compiler_path is None:
            raise Exception(
                "Cannot find ccec! Please build it and add it to the PATH.")

        self.compiler_options = compiler_options
        self.cover_mode = cover_mode
        self.kernel_path = kernel_path
        self.experiment = experiment
        self.min_size = min_size
        self.kfold = kfold
        self.tsp_tool = TSPTool(language='cpp',
                                partition_type="query",
                                query_type="function",
                                kernel_path=kernel_path,
                                experiment=experiment)

        logger.info("Initializing partitioning tool successfully completed.")

    def _run_partition(self, code: str, agent: str) -> str:
        logger.info('Invoking the partitioning tool...')

        # Write code into a cce file in a temporary directory
        temp_path = tempfile.mkdtemp(prefix="partitioner_", dir="/tmp")

        # Write code into a cce file in a temporary directory
        cce_file = os.path.join(
            temp_path, f'partition_{int(time.time())}_{os.getpid()}.cce')
        with open(cce_file, 'w') as file:
            file.write(code)

        code_bytes = bytes(code, "utf-8")
        functions = self.tsp_tool.extract_query_patterns(code_bytes)
        all_partitions = []
        partitions = []
        flag = False
        for f, s, e in functions:
            match = re.search(
                r"__attribute__\(\(always_inline\)\) inline \[aicore\]", f)
            if match:
                all_partitions.append(f)
                partitions.append((f, s, e))
            else:
                if flag:
                    return "More than one entry function found inside the code!"
                else:
                    flag = True

        # Compile the file
        try:
            partitions_global_temp, compiler_error = PartitionTool.partition(
                cce_file, self.cover_mode, self.kfold, **(self.compiler_options or {}))

            # compilation failed
            if compiler_error:
                return False, compiler_error

        except Exception as e:
            raise Exception(e)
        finally:
            # Clean up
            shutil.rmtree(temp_path)

        # filter
        filtered_partitions_global_temp = []
        for p, s, e, t, u, k in partitions_global_temp:
            if t != "Compute":
                filtered_partitions_global_temp.append((p, s, e))

        partitions_global = []
        if self.min_size != -1:
            while filtered_partitions_global_temp:
                temp_array = []
                len_elements = 0
                code, start, end = filtered_partitions_global_temp.pop()
                temp_array.append(code)
                len_elements += len(code)
                while filtered_partitions_global_temp and len_elements + \
                        len(filtered_partitions_global_temp[-1][0]) <= self.min_size:
                    code, s, e = filtered_partitions_global_temp.pop()
                    start = min(start, s)
                    end = max(end, e)
                    temp_array.append(code)
                    len_elements += len(code)
                partitions_global.append(
                    ("\n".join(list(reversed(temp_array))), start, end))
            partitions_global = list(reversed(partitions_global))
        else:
            partitions_global = filtered_partitions_global_temp

        partitions.extend(partitions_global)
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)

        if not partitions:
            return True, "No partitions are found!"

        messages = []
        metadata = {}
        for i, (p, s, e) in enumerate(partitions):
            file_name = f'partition_{agent}_{i}.txt'
            path = os.path.join(output_dir, file_name)
            with open(path, 'w') as f:
                f.write(p)
            metadata.update({f'Partition_{i}': {'startline': s, 'endline': e}})
            messages += [file_name]

        json_file = os.path.join(output_dir, f'metadata_{agent}.json')
        with open(json_file, 'w') as f:
            json.dump(metadata, f, indent=4)
        logger.info(
            'Invoking the the partitioning tool successfully completed.')

        message = "".join(
            [
                f"\n\n===== Saved partition {str(i)} at: =====\n" + m
                for i, m in enumerate(messages)
            ]
        )

        return True, message

    @staticmethod
    def _process_children(
            cce_code_lines: List[str],
            children,
            partition_json: Dict,
            offset: int):
        children_partitions = []
        for c in children:
            child_dict = partition_json.get(c)
            start_line = child_dict.get("startline")
            if start_line == 2147483647:
                continue
            end_line = child_dict.get("endline")
            type = child_dict.get("type")
            unit = child_dict.get("unit")
            children_children = child_dict.get("children", None)
            children_children_partitions = None
            if children_children:
                children_children_partitions = PartitionTool._process_children(
                    cce_code_lines, children_children, partition_json, offset)
            children_partitions.append(("".join(cce_code_lines[start_line - 1:end_line]),
                                        start_line - offset, end_line - offset, type, unit,
                                        children_children_partitions, c))

        return children_partitions

    @staticmethod
    def _max_partitions(partitions: list, end: int, kfold: int = 1):
        def unfold_nodes(node, kfold):
            if kfold == 0:
                return [(node[0], node[1], node[2], node[3], node[4], node[6])]

            result = [node].copy()
            for _ in range(kfold):
                new_result = []
                for node in result:
                    _, _, _, type, unit, children, _ = node
                    condition = any([c[3] == "Loop" for c in children] if children else [
                                    False])  # check if there is any children labeled loop
                    if children and condition:  # if children exist, replace node with children
                        new_result.extend(children)
                    else:
                        new_result.append(node)
                result = new_result
                # Stop early if no more children to unfold
                if all(not n[5] for n in result):
                    break

            return [(r[0], r[1], r[2], r[3], r[4], r[6]) for r in result]

        partitions = sorted(partitions, key=lambda x: (x[1], x[2]))
        _, current_start, current_end, _, _, children, _ = partitions[0]
        merged = unfold_nodes(partitions[0], kfold)
        for i, (_, s, e, _, _, _, _) in enumerate(partitions[1:]):
            # break if partitions cover the whole code
            if current_end == end:
                break

            # skip covered blocks
            if s >= current_start and e <= current_end:
                continue

            # finalize current block and start new one
            p = unfold_nodes(partitions[i + 1], kfold)
            merged.extend(p)
            current_start, current_end = min(
                current_start, s), max(current_end, e)

        return merged

    @staticmethod
    def _min_partitions(partitions, end):
        partitions = sorted(partitions, key=lambda x: (x[1], -x[2]))
        p, current_start, current_end, t, u, _, k = partitions[0]
        merged = [(p, current_start, current_end, t, u, k)]
        for p, s, e, t, u, _, k in partitions[1:]:
            # skip covered blocks
            if s >= current_start and e <= current_end:
                continue

            # break if partitions cover the whole code
            if current_end == end:
                break

            # finalize current block and start new one
            merged.append((p, s, e, t, u, k))
            current_start, current_end = min(
                current_start, s), max(current_end, e)

        return merged

    @staticmethod
    def process_partitions(partition_json: Dict,
                           cce_code_lines: List[str],
                           offset: int) -> Tuple[List,
                                                 int]:
        _ = partition_json.pop("num_partitions")
        temp_json = {}
        lines = []
        for key, value in partition_json.items():
            start_line, end_line = value.get("startline"), value.get("endline")
            if (start_line, end_line) not in lines and start_line != 2147483647:
                lines.append((start_line, end_line))
                temp_json.update({key: value})
        partition_json = temp_json

        # Update children
        for key, value in partition_json.items():
            if value.get("children", None):
                children = value.get("children", None).copy()
                for c in children:
                    if c not in partition_json.keys():
                        partition_json[key]['children'].remove(c)

        # Get corresponding source code for each partition
        partitions = []
        min_line = float('inf')
        max_line = float('-inf')
        for key, value in partition_json.items():
            start_line = value.get("startline")
            end_line = value.get("endline")
            type = value.get("type")
            unit = value.get("unit")
            children = value.get("children", None)
            children_partitions = None
            if children:
                # assuming last children is the body of loops and conditions
                children_partitions = PartitionTool._process_children(
                    cce_code_lines, children, partition_json, offset)
            min_line = min(min_line, start_line - offset)
            max_line = max(max_line, end_line - offset)
            partitions.append(("".join(cce_code_lines[start_line -
                                                      1:end_line]), start_line -
                               offset, end_line -
                               offset, type, unit, children_partitions, key))

        return partitions, max_line

    @staticmethod
    def partition(cce_file: str, cover_mode: str,
                  kfold: int, **kwargs) -> List[str]:

        logger.info(f'Compiling file: {cce_file}...')

        cce_code = ""
        with open(cce_file, 'r') as f:
            main_cce_code = f.read()
        json_path = os.path.join(os.path.dirname(cce_file), "partitions.json")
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
        command.extend(
            ["-mllvm", f"-cce-woz-print-partitions-file={json_path}"])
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
        command.extend(source_file)
        command.extend(['-o', output_file])

        offset = len(cce_code.splitlines())
        cce_code += main_cce_code
        with open(cce_file, 'w') as f:
            f.write(cce_code)

        # --------- Invoke the compiler with the command prepared above -------
        logger.info(f"Compiling with command: {command}")
        try:
            process = subprocess.run(
                command, capture_output=True, text=True, timeout=60)
            status = process.returncode == 0
            compiler_stdout = process.stdout
            compiler_stderr = process.stderr
        except subprocess.TimeoutExpired:
            status = False
            compiler_stdout = ""
            compiler_stderr = "Compiler invocation timed out after 60 seconds"

        # --------- Prepare the compilation result ---------
        compile_result = {
            'status': status,
            'compiler_stdout': compiler_stdout,
            'compiler_stderr': compiler_stderr
        }

        if not compile_result['status']:
            return None, compile_result['compiler_stderr']

        logger.info(f'Compiling file: {cce_file} successfully completed.')
        with open(json_path, 'r') as f:
            partition_json = json.load(f)
        with open(cce_file, 'r') as f:
            cce_code_lines = f.readlines()

        # Remove duplicate partitions and get source code for each partition
        partitions, max_line = PartitionTool.process_partitions(
            partition_json, cce_code_lines, offset)
        if partitions:
            if cover_mode == 'max':
                partitions = PartitionTool._max_partitions(
                    partitions, max_line, kfold)
            elif cover_mode == 'min':
                partitions = PartitionTool._min_partitions(
                    partitions, max_line)
            elif cover_mode == 'default':
                partitions = [p for p, _, _, _, _, _ in partitions]
            else:
                raise NotImplementedError

        return partitions, None

    @property
    def tool_call(self):
        @tool(name_or_callable='partitioner', args_schema=ArgsSchema)
        def wrapped_tool_call(code: str,
                              runtime: ToolRuntime,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that partitions long codes into smaller partitions.

            Args:
                code: The long cce code which should be partitioned.

            """
            agent = runtime.context["agent"]
            status, message = self._run_partition(code, agent)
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


class PARTITION_TYPE(Enum):
    MAXSIZE = "maxsize"
    QUERY = "query"

    @classmethod
    def keys(cls):
        keys = [p.value for p in cls]
        return keys


class TSPTool(BaseTool):
    QUERIES = {
        "function": """
        (function_definition) @function
        """,
        "forloop": """
        (for_statement) @forloop
        """,
        "function.body": """
        (
        function_definition
            body: (block) @function.body
        )
        """
    }
    LANGUAGES = {
        'cpp': Language(tree_sitter_cpp.language()),
        'python': Language(tree_sitter_python.language())
    }

    def __init__(self, language: str = 'cpp',
                 max_length: int = 500,
                 partition_type: str = 'maxsize',
                 query_type: str = "function",
                 kernel_path: str = None, experiment: str = None,
                 **kwargs):
        self.language = language
        self.max_length = max_length
        if query_type not in TSPTool.QUERIES.keys():
            available_keys = ", ".join(TSPTool.QUERIES.keys())
            raise Exception(
                f"Invalid query_type! Please select from: {available_keys}.")
        if partition_type not in PARTITION_TYPE.keys():
            available_keys = ", ".join(PARTITION_TYPE.keys())
            raise Exception(
                f"Invalid partition_type! Please select from: {available_keys}.")
        if language not in TSPTool.LANGUAGES.keys():
            available_keys = ", ".join(TSPTool.LANGUAGES.keys())
            raise Exception(
                f"Invalid language! Please select from: {available_keys}.")

        assert not (partition_type == PARTITION_TYPE.MAXSIZE.value and query_type !=
                    "function.body"), "For max size partition, query type must be function.body!"
        self.query_type = query_type
        self.partition_type = partition_type
        self.ts_language = TSPTool.LANGUAGES[language]
        self.kernel_path = kernel_path
        self.experiment = experiment

    def _create_ast(self, code: bytes) -> ts.Tree:
        tree = Parser(self.ts_language).parse(code)

        return tree

    def print_sexp(self, code: str):
        def sexp_children(node: ts.Node, indent: int = 0):
            sexp = '    ' * indent + node.type + '\n'
            for child in node.children:
                sexp += sexp_children(child, indent + 1)
            return sexp

        code = bytes(code, "utf-8")
        tree = self._create_ast(code)
        sexp = sexp_children(tree.root_node)
        print(sexp)

    def extract_query_patterns(
            self, code: bytes) -> List[Tuple[str, int, int]]:
        tree = self._create_ast(code)
        query = Query(self.ts_language, TSPTool.QUERIES[self.query_type])
        cursor = QueryCursor(query)
        patterns = cursor.captures(tree.root_node)
        code_partitions = []
        if patterns:
            code_partitions = [(textwrap.dedent(code[p.start_byte:p.end_byte].decode()), int(
                p.start_byte), int(p.end_byte)) for p in patterns[self.query_type]]

        return code_partitions

    def _calc_cost(self, code: bytes) -> List[int]:
        code_length = len(code)
        tree = self._create_ast(code)
        cost = [0] * code_length

        def traverse(node):
            start, end = node.byte_range
            for i in range(start, end - 1):
                cost[i] += 1
            for child in node.children:
                traverse(child)
        traverse(tree.root_node)

        return cost

    def _filter_code(self, code: bytes) -> bytes:
        code_partitions = self.extract_query_patterns(code)
        if len(code_partitions) > 1:
            raise Exception(
                "Found more than one function in the Triton kernel!")
        f_bytes = bytes(code_partitions[0][0], "utf-8")
        offset = code_partitions[0][1]

        return f_bytes, offset

    def _get_segments(self, code: bytes) -> Tuple[List[Tuple[int, int]], int]:
        # Implementation of algorithm in https://arxiv.org/abs/2401.03003
        # n: the length of the code file (number of tokens)
        # m: the max number of segments; approximately n / max_len
        cost = self._calc_cost(code)
        n = len(code)
        m = (n + self.max_length - 1) // self.max_length
        dp = np.full((m + 1, n + 1), float("inf"))
        prev = np.full((m + 1, n + 1), -1)
        dp[0, 0] = 0
        for k in range(1, m + 1):
            q = deque()  # double ended queue
            for i in range(1, n + 1):
                while len(q) != 0 and q[0] < i - self.max_length:
                    # pop indices before i - max_len
                    q.popleft()
                while len(q) != 0 and dp[k - 1, q[-1]] > dp[k - 1, i - 1]:
                    # maintain monotonicity of values
                    q.pop()
                q.append(i - 1)  # push i - 1
                best_j = q[0]
                # guaranteed to have the smallest value
                prev[k, i] = best_j
                dp[k, i] = cost[i - 1] + dp[k - 1, best_j]
        k_min = np.argmin(dp[:, -1])
        min_cost = dp[k_min, -1]
        # Half open intervals for segments: [s, e)
        segment_end = n
        segments = []
        k = k_min
        while k > 0:
            segment_start = prev[k, segment_end]
            segments.append((segment_start, segment_end))
            segment_end = segment_start
            k -= 1
        segments.reverse()

        return segments, min_cost

    def extract_ast_aware_partitions(
            self, code: bytes, offset: int) -> List[Tuple[str, int, int]]:
        segments, _ = self._get_segments(code)
        code_partitions = [(textwrap.dedent(code[s[0]: s[1]].decode()), int(
            s[0]) + offset, int(s[1]) + offset) for s in segments]

        return code_partitions

    def _partition(self, code: str, agent: str) -> Tuple[bool, str]:
        code = bytes(code, "utf-8")
        if self.partition_type == "maxsize":
            code, offset = self._filter_code(code)
            partitions = self.extract_ast_aware_partitions(code, offset)
        elif self.partition_type == "query":
            partitions = self.extract_query_patterns(code)

        if not partitions:
            return True, "No partitions are found!"

        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)

        metadata = {}
        messages = []
        for i, (p, s, e) in enumerate(partitions):
            file_name = f'partition_{agent}_{i}.txt'
            path = os.path.join(output_dir, file_name)
            with open(path, 'w') as f:
                f.write(p)
            metadata.update({f'Partition_{i}': {'startbyte': s, 'endbyte': e}})
            messages += [file_name]

        json_file = os.path.join(output_dir, f'metadata_{agent}.json')
        with open(json_file, 'w') as f:
            json.dump(metadata, f, indent=4)

        return True, "".join(
            [
                f"\n\n===== Saved partition {str(i)} at: =====\n" + m
                for i, m in enumerate(messages)
            ]
        )

    def ast_breaks(self, code: str) -> int:
        code = bytes(code, "utf-8")
        _, min_cost = self._get_segments(code)

        return min_cost

    @property
    def tool_call(self):
        @tool(name_or_callable='partitioner', args_schema=ArgsSchema)
        def wrapped_tool_call(code: str,
                              runtime: ToolRuntime,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that partitions long codes into smaller partitions.

            Args:
                code: The long cce code which should be partitioned.

            """
            agent = runtime.context["agent"]
            status, message = self._partition(code, agent)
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
    from argparse import ArgumentParser
    from kernel_mas_langgraph import DATASET_PATH
    parser = ArgumentParser()
    parser.add_argument(
        '--kernel',
        required=False,
        default="unknown_fused_softmax/unknown_fused_softmax_kernel_translator.cce",
        type=str,
        help="Path to the cce kernel source code to partition.")
    args = parser.parse_args()

    cce_flags = {
        "compiler_flags": ["-c", "--cce-aicore-only", "-O0", "-std=c++17",
                           "--cce-aicore-arch=dav-m300",
                           "-mllvm", "-cce-aicore-function-stack-size=16000",
                           "-mllvm", "-cce-aicore-fp-ceiling=2",
                           "-mllvm", "-cce-aicore-record-overflow=false",
                           "--cce-auto-sync",
                           "-mllvm", "-api-deps-filter"],
        "includes": ["/usr/include/c++/12",
                     "/usr/include/x86_64-linux-gnu/c++/12"],
        "custom_includes": ["scalar_cce_kernels/expf.cce",
                            "scalar_cce_kernels/exp2f.cce",
                            "scalar_cce_kernels/logf.cce"]
    }
    tsp = TSPTool(
        language='python',
        partition_type="maxsize",
        query_type="function.body",
        kernel_path=args.kernel,
        max_length=500,
        experiment='test_partition')

    with open(os.path.join(DATASET_PATH, args.kernel), 'r') as f:
        kernel = f.read()

    # tsp.print_sexp(kernel)
    # partitions = tsp._partition(kernel, agent='translator_manager')
    # print(partitions)
    os.environ["PATH"] = "/home/s00929845/llvm-project/build/bin" + \
        ":" + os.environ["PATH"]
    partitioner = PartitionTool(
        compiler_options=cce_flags,
        cover_mode='max',
        kfold=2,
        kernel_path=args.kernel,
        min_size=1,
        experiment='test3')
    _, partitions = partitioner._run_partition(
        kernel, agent='optimizer_manager')
    print(partitions)
