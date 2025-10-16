from typing import Annotated
import tree_sitter_python
from tree_sitter import Parser, Query, QueryCursor, Language
from langchain.tools import ToolRuntime
from langchain.messages import ToolMessage
from langchain.tools import InjectedToolCallId
from langgraph.types import Command
from kernel_mas_langgraph.src.tools import BaseTool
from langchain.tools import tool
import textwrap
import json
import glob
from kernel_mas_langgraph import OUTPUT_PATH, DATASET_PATH
import re
from textwrap import dedent
import os
from kernel_mas_langgraph.src.utils import get_logger
import sys
sys.path.insert(0, '.')


logger = get_logger(__name__, enable_console=True)


class CCECombinerTool(BaseTool):
    def __init__(self,
                 experiment: str,
                 kernel_path: str,
                 **kwargs
                 ):
        self.kernel_path = kernel_path
        self.experiment = experiment

    def _combine_optimized_partitions(self):
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_path = os.path.dirname(self.kernel_path)
        path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path)
        optimizer_file_names = f'{kernel_name}_partition_*_optimizer.cce'
        translator_file_name = f'{kernel_name}_memory_translator.cce'
        if not os.path.isfile(os.path.join(path, translator_file_name)):
            message = dedent(f'''
                             Could not find memory translator agent's output file with name {translator_file_name}!
                             ''')

            return False, message

        with open(os.path.join(path, translator_file_name), 'r') as f:
            scalar_code = f.readlines()

        metadata_file = 'metadata_optimizer_manager.json'
        if not os.path.isfile(os.path.join(path, metadata_file)):
            message = dedent('''
                    Could not find metadata file for partitions!
                    Make sure to call the `partitioner` tool first, then \
                    vectorize each partition using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        with open(os.path.join(path, metadata_file), 'r') as f:
            metadata = json.load(f)

        vectorized_partition_files = sorted(
            glob.glob(
                os.path.join(
                    path, optimizer_file_names)), key=lambda x: int(
                re.search(
                    r"partition_(\d+)_optimizer.cce", x).group(1)))

        if not vectorized_partition_files:
            message = dedent('''
                    Could not find any vectorized partition!
                    Make sure to vectorize each partition using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        if len(metadata) != len(vectorized_partition_files):
            message = dedent('''
                    The number of vectorized partitions does not match the \
                    total number of partitions that need to be vectorized!
                    Make sure to vectorize all partitions using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        vectorized_code = scalar_code.copy()
        offset = 0
        for i, (file_path, (k, m)) in enumerate(
                zip(vectorized_partition_files, metadata.items())):
            startline = m.get('startline') - 1 + offset
            endline = m.get('endline') + offset
            with open(file_path, 'r') as f:
                vector_partition_code = f.read()

            num_vec_scopes = len(re.findall(
                r'__VEC_SCOPE__\s*\{', vector_partition_code))
            if num_vec_scopes == 0:
                message = dedent(f'''
                    Could not find any __VEC_SCOPE__ in Partition_{i}!
                    Ask `optimizer` agent to optimize this partition before calling the `combiner` tool!
                    ''')

                return False, message

            # extract __VEC_SCOPE__
            vec_scope_code = ""
            start = 0
            while num_vec_scopes > 0:
                code_segment = vector_partition_code[start:]
                vec_scope = re.search(r'__VEC_SCOPE__\s*\{', code_segment)
                s, e = vec_scope.span(0)
                vec_scope_code += '\n' + code_segment[s:e]
                s += len(code_segment[s:e])
                open_count = 1
                close_count = 0
                while open_count != close_count:
                    if code_segment[e] == '}':
                        close_count += 1
                    elif code_segment[e] == '{':
                        open_count += 1
                    e += 1

                start = e
                num_vec_scopes -= 1
                vec_scope_code += textwrap.dedent(code_segment[s:e])

            before_partition = vectorized_code[:startline]
            partition = vectorized_code[startline:endline]
            after_partition = vectorized_code[endline:]

            # Add indentation to vec scope code
            indent = len(partition[0]) - len(partition[0].lstrip(' '))
            prefix = " " * indent
            vec_scope_code_indented = textwrap.indent(vec_scope_code, prefix)
            vec_scope_code_indented_lines = vec_scope_code_indented.splitlines(
                keepends=True)
            len_before_insertion = len(vectorized_code)
            vectorized_code = [*before_partition, *
                               vec_scope_code_indented_lines, *after_partition]
            len_after_insertion = len(vectorized_code)
            offset += len_after_insertion - len_before_insertion

        return True, ''.join(vectorized_code)

    def _combine_translated_partitions(self):
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_path = os.path.dirname(self.kernel_path)
        path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path)
        translator_file_names = f'{kernel_name}_partition_*_translator.cce'
        triton_file = os.path.join(DATASET_PATH, self.kernel_path)
        if not os.path.isfile(triton_file):
            message = dedent(f'''
                             Could not find original triton kernel file {triton_file}!
                             ''')

            return False, message

        with open(triton_file, 'r') as f:
            triton_code = f.read()

        metadata_file = 'metadata_translator_manager.json'
        if not os.path.isfile(os.path.join(path, metadata_file)):
            message = dedent('''
                    Could not find metadata file for partitions!
                    Make sure to call the `partitioner` tool first, then \
                    translate each partition using `translator` agent before calling `combiner` tool!
                    ''')

            return False, message

        with open(os.path.join(path, metadata_file), 'r') as f:
            metadata = json.load(f)

        translated_partition_files = sorted(
            glob.glob(
                os.path.join(
                    path, translator_file_names)), key=lambda x: int(
                re.search(
                    r"partition_(\d+)_translator.cce", x).group(1)))

        if not translated_partition_files:
            message = dedent('''
                    Could not find any translated partition!
                    Make sure to translate each partition using `translator` agent before calling `combiner` tool!
                    ''')

            return False, message

        if len(metadata) != len(translated_partition_files):
            message = dedent('''
                    The number of translated partitions does not match the \
                    total number of partitions that need to be translated!
                    Make sure to translate all partitions using `translator` agent before calling `combiner` tool!
                    ''')

            return False, message

        translated_code = bytes(triton_code, "utf-8")
        offset = 0
        for i, (file_path, (k, m)) in enumerate(
                zip(translated_partition_files, metadata.items())):
            startbyte = m.get('startbyte') + offset
            endbyte = m.get('endbyte') + offset
            with open(file_path, 'r') as f:
                translated_partition_code = f.read()

            pat = re.compile(
                r'extern\s+"C"\s+__global__\s+\[aicore\\?\]\s+void\s+\S+\s*\(.*?\)\s*\{',
                re.DOTALL)
            fb = pat.search(translated_partition_code)

            s, e = fb.span(0)
            function_body = ""
            s = e + 1
            open_count = 1
            close_count = 0
            while open_count != close_count:
                if translated_partition_code[e] == '}':
                    close_count += 1
                elif translated_partition_code[e] == '{':
                    open_count += 1
                e += 1

            # extract function body
            function_body = textwrap.dedent(translated_partition_code[s:e - 1])
            before_partition = translated_code[:startbyte]
            partition = translated_code[startbyte:endbyte]
            partition_lines = partition.splitlines()
            after_partition = translated_code[endbyte:]

            if len(partition_lines) > 1:
                indent = len(partition_lines[1]) - \
                    len(partition_lines[1].lstrip())
            else:
                indent = len(partition_lines[0]) - \
                    len(partition_lines[0].lstrip())

            # Add indentation to function body code
            prefix = " " * indent
            function_body_indented = textwrap.indent(function_body, prefix)
            function_body_indented_bytes = bytes(
                function_body_indented, "utf-8")
            len_before_insertion = len(translated_code)
            translated_code = before_partition + \
                function_body_indented_bytes + after_partition
            len_after_insertion = len(translated_code)
            offset += len_after_insertion - len_before_insertion

        return True, translated_code.decode()

    def _combine(self, agent: str):
        if agent == "optimizer_manager":
            status, message = self._combine_optimized_partitions()
        elif agent == "translator_manager":
            status, message = self._combine_translated_partitions()
        else:
            raise ValueError(f"Unknown agent {agent} is using combiner tool!")

        return status, message

    @property
    def tool_call(self):
        @tool(name_or_callable='combiner')
        def wrapped_tool_call(runtime: ToolRuntime,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that combines the vectorized partitions and replaces them in the scalar cce kernel.

            """
            agent = runtime.context["agent"]
            status, message = self._combine(agent)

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


class TritonCombinerTool(BaseTool):
    def __init__(self,
                 experiment: str,
                 kernel_path: str,
                 **kwargs
                 ):
        self.kernel_path = kernel_path
        self.experiment = experiment

    def _combine_optimized_partitions(self):
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_path = os.path.dirname(self.kernel_path)
        path = os.path.join(OUTPUT_PATH, self.experiment, kernel_path)
        optimizer_file_names = f'{kernel_name}_partition_*_optimizer.py'
        with open(os.path.join(DATASET_PATH, self.kernel_path), 'r') as f:
            original_kernel = f.read()

        metadata_file = 'metadata_optimizer_manager.json'
        if not os.path.isfile(os.path.join(path, metadata_file)):
            message = dedent('''
                    Could not find metadata file for partitions!
                    Make sure to call the `partitioner` tool first, \
                    then vectorize each partition using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        with open(os.path.join(path, metadata_file), 'r') as f:
            metadata = json.load(f)

        optimized_partition_files = sorted(
            glob.glob(
                os.path.join(
                    path, optimizer_file_names)), key=lambda x: int(
                re.search(
                    r"partition_(\d+)_optimizer.py", x).group(1)))

        if not optimized_partition_files:
            message = dedent('''
                    Could not find any optimized partition!
                    Make sure to optimize each partition using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        if len(metadata) != len(optimized_partition_files):
            message = dedent('''
                    The number of optimized partitions does not match the \
                    total number of partitions that need to be optimized!
                    Make sure to optimize all partitions using `optimizer` agent before calling `combiner` tool!
                    ''')

            return False, message

        optimized_code = bytes(original_kernel, "utf-8")
        offset = 0
        for i, (file_path, (k, m)) in enumerate(
                zip(optimized_partition_files, metadata.items())):
            startbyte = m.get('startbyte') + offset
            endbyte = m.get('endbyte') + offset
            with open(file_path, 'r') as f:
                optimized_partition_code = f.read()

            language = Language(tree_sitter_python.language())
            optimized_partition_code_bytes = bytes(
                optimized_partition_code, "utf-8")
            tree = Parser(language).parse(optimized_partition_code_bytes)
            query_text = b"""
            (
                decorated_definition
                    (decorator) @function.decorator
                    (
                        function_definition
                            (identifier) @function.name
                            (parameters) @function.parameters
                            (block) @function.body
                    ) @function
                    (#eq? @function.decorator "@triton.jit")
            )

            """
            query = Query(language, query_text)
            cursor = QueryCursor(query)
            patterns = cursor.captures(tree.root_node)
            if not patterns:
                raise Exception(
                    f"Could not find any jitted triton kernel in {f}!")
            if len(patterns['function.body']) != 1:
                raise Exception(
                    f"Found zero or more than one jitted triton kernel in {f}!")

            # extract function body
            function_body = textwrap.dedent(
                patterns['function.body'][0].text.decode())
            before_partition = optimized_code[:startbyte]
            partition = optimized_code[startbyte:endbyte]
            partition_lines = partition.splitlines()
            after_partition = optimized_code[endbyte:]

            if len(partition_lines) > 1:
                indent = len(partition_lines[1]) - \
                    len(partition_lines[1].lstrip())
            else:
                indent = len(partition_lines[0]) - \
                    len(partition_lines[0].lstrip())

            # Add indentation to function body code
            prefix = " " * indent
            function_body_indented = textwrap.indent(function_body, prefix)
            function_body_indented_bytes = bytes(
                function_body_indented, "utf-8")
            len_before_insertion = len(optimized_code)
            optimized_code = before_partition + b'\n' + \
                function_body_indented_bytes + after_partition
            len_after_insertion = len(optimized_code)
            offset += len_after_insertion - len_before_insertion

        return True, optimized_code.decode()

    def _combine(self, agent: str):
        if agent == "optimizer_manager":
            status, message = self._combine_optimized_partitions()
        else:
            raise ValueError(f"Unknown agent {agent} is using combiner tool!")

        return status, message

    @property
    def tool_call(self):
        @tool(name_or_callable='combiner')
        def wrapped_tool_call(runtime: ToolRuntime,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str:
            """
            This is a tool that combines the vectorized partitions and replaces them in the scalar cce kernel.

            """
            agent = runtime.context["agent"]
            status, message = self._combine(agent)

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

    combinator = CCECombinerTool(
        kernel_path='flash_attention/flash_attention_kernel.cce',
        experiment='flash_0')
    _, code = combinator._combine(agent='optimizer_manager')
    print(code)
