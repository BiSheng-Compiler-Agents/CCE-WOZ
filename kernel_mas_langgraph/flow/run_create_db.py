from kernel_mas_langgraph.src.utils import AscendHostConstructorTool, CudaHostConstructorTool
from kernel_mas_langgraph.src.register import AgentFactory
import yaml
import re
import json
from argparse import ArgumentParser
import glob
import os
from kernel_mas_langgraph.src.tools import (
    StoreInstructionRetrieverTool,
    StoreExampleRetrieverTool,
    StoreHostRetrieverTool
)
from kernel_mas_langgraph import DATABASE_PATH


def parse_host_code(host_code: str, dsl: str) -> str:
    # Extract init and reference functions
    if dsl == 'cce':
        match = re.search(r'^\s*#define\sgrid_dim\s.+',
                          host_code, re.MULTILINE)
        parsed_host_code = match.group(0) + '\n'
        init_function, _, _ = AscendHostConstructorTool.parse_init_function(
            host_code)
        reference_function = AscendHostConstructorTool.parse_reference_function(
            host_code)
        parsed_host_code += init_function
        parsed_host_code += reference_function
    elif dsl == 'triton':
        parsed_host_code = ''
        init_function, _ = CudaHostConstructorTool.parse_init_function(
            host_code)
        reference_function = CudaHostConstructorTool.parse_reference_function(
            host_code)
        parsed_host_code += init_function
        parsed_host_code += reference_function
    else:
        raise ValueError(f"Unknown dsl: {dsl}")

    return parsed_host_code


class StoreDataBase:
    def __init__(self, store_config: dict, dsl: str, prohibited_kernels: list[str]):
        if dsl == 'cce':
            self.kernels_folder = os.path.join(
                DATABASE_PATH, 'triton2cce', 'kernels')
            self.docs_folder = os.path.join(
                DATABASE_PATH, 'triton2cce', 'docs')
            self.kernel_file_extension = 'cce'
            self.host_file_extension = 'cpp'
            self.keyword = 'ascend'
        elif dsl == 'triton':
            self.kernels_folder = os.path.join(
                DATABASE_PATH, 'triton2triton', 'kernels')
            self.docs_folder = os.path.join(
                DATABASE_PATH, 'triton2triton', 'docs')
            self.kernel_file_extension = 'py'
            self.host_file_extension = 'py'
            self.keyword = 'cuda'
        else:
            raise ValueError(f"Unknown dsl: {dsl}")
        os.makedirs(self.kernels_folder, exist_ok=True)
        os.makedirs(self.docs_folder, exist_ok=True)

        self.store_factory = AgentFactory.register_store(store_config)
        self.dsl = dsl
        self.prohibited_kernels = prohibited_kernels

    def _update_translator_db(self):
        memory_manager = StoreExampleRetrieverTool(
            dsl=self.dsl,
            agent="translator",
            store=self.store_factory
        )
        # Update examples
        for kernel_name in os.listdir(self.kernels_folder):
            translated_file = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, f'*_translator.{self.kernel_file_extension}'), recursive=True)
            original_file_all = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, '*.py'), recursive=True)
            original_file = list(
                filter(lambda x: 'translator' not in os.path.basename(x), original_file_all))
            translator_partition_files = sorted(glob.glob(os.path.join(
                                                            self.kernels_folder,
                                                            kernel_name,
                                                            f'*_partition_*_translator.{self.kernel_file_extension}'),
                                                          recursive=True))
            original_partition_files = sorted(glob.glob(os.path.join(
                self.kernels_folder, kernel_name, 'partition_translator_manager_*.txt'), recursive=True))
            if translator_partition_files and original_partition_files:
                for i, (translator_partition_file, original_partition_file) in \
                        enumerate(zip(translator_partition_files, original_partition_files)):
                    with open(translator_partition_file, 'r') as f:
                        translated_partition = f.read()
                    with open(original_partition_file, 'r') as f:
                        original_partition = f.read()
                    new_item = (f"Kernel translation example using partitions from Triton to {self.dsl}. "
                                f"Original partition:\n{original_partition}\n"
                                f"Translated partition:\n{translated_partition}")
                    if kernel_name in self.prohibited_kernels:
                        memory_manager.invoke(
                            'put', key=f'{kernel_name}_partition_{i}')
                    else:
                        memory_manager.invoke(
                            'put', key=f'{kernel_name}_partition_{i}', value=new_item)
            elif translated_file:
                with open(translated_file[0], 'r') as f:
                    translated_kernel = f.read()
                new_item = f"Kernel translation example Triton to {self.dsl}:\n{translated_kernel}"
                if original_file:
                    with open(original_file[0], 'r') as f:
                        original_kernel = f.read()
                    new_item = (f"Kernel translation example Triton to {self.dsl}. "
                                f"Original kernel:\n{original_kernel}\n"
                                f"Translated kernel:\n{translated_kernel}\n")
                    if kernel_name in self.prohibited_kernels:
                        memory_manager.invoke('delete', key=kernel_name)
                    else:
                        memory_manager.invoke(
                            'put', key=kernel_name, value=new_item)

        memory_manager = StoreInstructionRetrieverTool(
            dsl=self.dsl,
            agent="translator",
            store=self.store_factory
        )
        # Update instructions
        inst_path = os.path.join(self.docs_folder, 'scalar_instructions.yaml')
        if os.path.exists(inst_path):
            with open(os.path.join(self.docs_folder, 'scalar_instructions.yaml')) as f:
                instructions = yaml.safe_load(f)

            for key, val in instructions.items():
                memory_manager.invoke('put', key=key, value=val)

    def _update_optimizer_db(self):
        memory_manager = StoreExampleRetrieverTool(
            dsl=self.dsl,
            agent="optimizer",
            store=self.store_factory
        )
        # Update examples
        for kernel_name in os.listdir(self.kernels_folder):
            optimized_file = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, f'*_optimizer.{self.kernel_file_extension}'), recursive=True)
            if self.dsl == 'triton':
                original_file = glob.glob(os.path.join(
                    self.kernels_folder, kernel_name, '*_translator.py'), recursive=True)
            elif self.dsl == 'cce':
                original_file = glob.glob(os.path.join(
                    self.kernels_folder, kernel_name, '*_memory_translator.cce'), recursive=True)
            optimized_partition_files = sorted(glob.glob(os.path.join(
                                                            self.kernels_folder,
                                                            kernel_name,
                                                            f'*_partition_*_optimizer.{self.kernel_file_extension}'),
                                                         recursive=True))
            original_partition_files = sorted(glob.glob(os.path.join(
                self.kernels_folder, kernel_name, 'partition_optimizer_manager_*.txt'), recursive=True))
            if optimized_partition_files and original_partition_files:
                for i, (optimized_partition_file, original_partition_file) in \
                        enumerate(zip(optimized_partition_files, original_partition_files)):
                    with open(optimized_partition_file, 'r') as f:
                        optimized_partition = f.read()
                    with open(original_partition_file, 'r') as f:
                        original_partition = f.read()
                    new_item = (f"Kernel optimization example using partitions in {self.dsl}. "
                                f"Original partition:\n{original_partition}\n"
                                f"Optimized partition:\n{optimized_partition}")
                    if kernel_name in self.prohibited_kernels:
                        memory_manager.invoke(
                            'delete', key=f'{kernel_name}_partition_{i}')
                    else:
                        memory_manager.invoke(
                            'put', key=f'{kernel_name}_partition_{i}', value=new_item)
            elif optimized_file:
                with open(optimized_file[0], 'r') as f:
                    optimized_kernel = f.read()
                    new_item = f"Kernel optimization in {self.dsl}:\n{optimized_kernel}"
                    if original_file:
                        with open(original_file[0], 'r') as f:
                            original_kernel = f.read()
                        new_item = (f"Kernel optimization example in {self.dsl}. Original kernel:\n"
                                    f"{original_kernel}\nOptimized kernel:\n{optimized_kernel}\n")
                    if kernel_name in self.prohibited_kernels:
                        memory_manager.invoke('delete', key=kernel_name)
                    else:
                        memory_manager.invoke(
                            'put', key=kernel_name, value=new_item)

        memory_manager = StoreInstructionRetrieverTool(
            dsl=self.dsl,
            agent="optimizer",
            store=self.store_factory
        )
        # Update instructions
        inst_path = os.path.join(self.docs_folder, 'vector_instructions.yaml')
        if os.path.exists(inst_path):
            with open(inst_path) as f:
                instructions = yaml.safe_load(f)

            for key, val in instructions.items():
                memory_manager.invoke('put', key=key, value=val)

    def _update_tester_db(self):
        memory_manager = StoreHostRetrieverTool(
            dsl=self.dsl,
            agent="tester",
            store=self.store_factory
        )
        for kernel_name in os.listdir(self.kernels_folder):
            # Optimizer partitions host codes
            host_files = sorted(glob.glob(os.path.join(
                                            self.kernels_folder,
                                            kernel_name,
                                            f'*_partition_*_optimizer_{self.keyword}_host.{self.host_file_extension}'),
                                          recursive=True))
            optimized_files = sorted(glob.glob(os.path.join(self.kernels_folder, kernel_name,
                                                            f'*_partition_*_optimizer.{self.kernel_file_extension}'),
                                               recursive=True))
            if host_files and optimized_files:
                for i, (host_file, optimized_file) in enumerate(zip(host_files, optimized_files)):
                    with open(host_file, 'r') as f:
                        host_code = f.read()

                    # Extract init and referecne functions
                    parsed_host_code = parse_host_code(host_code, dsl=self.dsl)

                    with open(optimized_file, 'r') as f:
                        optimized_code = f.read()
                    new_item = (f"Host code for {self.keyword} device:\n"
                                f"{parsed_host_code}\nKernel code in {self.dsl}:\n{optimized_code}")
                    memory_manager.invoke(
                        'put', key=f'{kernel_name}_partition_{i}_optimizer', value=new_item)

            # Translator partitions host codes
            host_files = sorted(glob.glob(os.path.join(
                                            self.kernels_folder,
                                            kernel_name,
                                            f'*_partition_*_translator_{self.keyword}_host.{self.host_file_extension}'),
                                          recursive=True))
            translated_files = sorted(glob.glob(os.path.join(
                                                            self.kernels_folder,
                                                            kernel_name,
                                                            f'*_partition_*_translator.{self.kernel_file_extension}'),
                                                recursive=True))
            if host_files and translated_files:
                for i, (host_file, translated_file) in enumerate(zip(host_files, translated_files)):
                    with open(host_file, 'r') as f:
                        host_code = f.read()

                    # Extract init and referecne functions
                    parsed_host_code = parse_host_code(host_code, dsl=self.dsl)

                    with open(translated_file, 'r') as f:
                        translated_code = f.read()
                    new_item = (f"Host code for {self.keyword} device:\n"
                                f"{parsed_host_code}\nKernel code in {self.dsl}:\n{translated_code}")
                    memory_manager.invoke(
                        'put', key=f'{kernel_name}_partition_{i}_translator', value=new_item)

    def update(self):
        # Update translator_cce_kernels db
        self._update_translator_db()

        # Update optimizer_cce_kernels db
        self._update_optimizer_db()

        # Update tester_host_codes db
        self._update_tester_db()


class FilesDataBase:
    def __init__(self, dsl: str, prohibited_kernels: list[str]):
        if dsl == 'cce':
            self.kernels_folder = os.path.join(
                DATABASE_PATH, 'triton2cce', 'kernels')
            self.kernel_file_extension = 'cce'
            self.host_file_extension = 'cpp'
            self.keyword = 'ascend'
        elif dsl == 'triton':
            self.kernels_folder = os.path.join(
                DATABASE_PATH, 'triton2triton', 'kernels')
            self.kernel_file_extension = 'py'
            self.host_file_extension = 'py'
            self.keyword = 'cuda'
        else:
            raise ValueError(f"Unknown dsl: {dsl}")
        os.makedirs(self.kernels_folder, exist_ok=True)
        self.prohibited_kernels = prohibited_kernels
        self.translator_db = []
        self.optimizer_db = []
        self.tester_db = []
        self.dsl = dsl
        self.translator_db_path = os.path.join(
            self.kernels_folder, "translator_example_kernels.jsonl")
        self.optimizer_db_path = os.path.join(
            self.kernels_folder, "optimizer_example_kernels.jsonl")
        self.tester_db_path = os.path.join(
            self.kernels_folder, "tester_example_host.jsonl")

    def _update_translator_db(self):
        for kernel_name in os.listdir(self.kernels_folder):
            if kernel_name in self.prohibited_kernels:
                continue
            translated_file = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, f'*_translator.{self.kernel_file_extension}'), recursive=True)
            original_file_all = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, '*.py'), recursive=True)
            original_file = list(
                filter(lambda x: 'translator' not in os.path.basename(x), original_file_all))
            translator_partition_files = sorted(glob.glob(os.path.join(
                                                            self.kernels_folder,
                                                            kernel_name,
                                                            f'*_partition_*_translator.{self.kernel_file_extension}'),
                                                          recursive=True))
            original_partition_files = sorted(glob.glob(os.path.join(
                self.kernels_folder, kernel_name, 'partition_translator_manager_*.txt'), recursive=True))
            if translator_partition_files and original_partition_files:
                for translator_partition_file, original_partition_file in \
                        zip(translator_partition_files, original_partition_files):
                    with open(translator_partition_file, 'r') as f:
                        translated_partition = f.read()
                    with open(original_partition_file, 'r') as f:
                        original_partition = f.read()
                    new_item = {"text": (f"Kernel translation example using partitions from Triton to {self.dsl}. "
                                         f"Original partition:\n{original_partition}\n"
                                         f"Translated partition:\n{translated_partition}")}
                    self.translator_db.append(new_item)
            elif translated_file:
                with open(translated_file[0], 'r') as f:
                    translated_kernel = f.read()
                new_item = {
                    "text": f"Kernel translation example Triton to {self.dsl}:\n{translated_kernel}"}
                if original_file:
                    with open(original_file[0], 'r') as f:
                        original_kernel = f.read()
                    new_item = {
                        "text": (f"Kernel translation example Triton to {self.dsl}. "
                                 f"Original kernel:\n{original_kernel}\nTranslated kernel:\n{translated_kernel}\n")}
                    self.translator_db.append(new_item)

        with open(self.translator_db_path, 'w') as f:
            for item in self.translator_db:
                f.write(json.dumps(item) + "\n")

    def _update_optimizer_db(self):
        for kernel_name in os.listdir(self.kernels_folder):
            if kernel_name in self.prohibited_kernels:
                continue
            optimized_file = glob.glob(os.path.join(
                self.kernels_folder, kernel_name, f'*_optimizer.{self.kernel_file_extension}'), recursive=True)
            if self.dsl == 'triton':
                original_file = glob.glob(os.path.join(
                    self.kernels_folder, kernel_name, '*_translator.py'), recursive=True)
            elif self.dsl == 'cce':
                original_file = glob.glob(os.path.join(
                    self.kernels_folder, kernel_name, '*_memory_translator.cce'), recursive=True)
            optimized_partition_files = sorted(glob.glob(os.path.join(
                                                        self.kernels_folder,
                                                        kernel_name,
                                                        f'*_partition_*_optimizer.{self.kernel_file_extension}'),
                                                    recursive=True))
            original_partition_files = sorted(glob.glob(os.path.join(
                self.kernels_folder, kernel_name, 'partition_optimizer_manager_*.txt'), recursive=True))
            if optimized_partition_files and original_partition_files:
                for optimized_partition_file, original_partition_file in \
                        zip(optimized_partition_files, original_partition_files):
                    with open(optimized_partition_file, 'r') as f:
                        optimized_partition = f.read()
                    with open(original_partition_file, 'r') as f:
                        original_partition = f.read()
                    new_item = {"text": (f"Kernel optimization example using partitions in {self.dsl}. "
                                         f"Original partition:\n{original_partition}\n"
                                         f"Optimized partition:\n{optimized_partition}")}
                    self.optimizer_db.append(new_item)
            elif optimized_file:
                with open(optimized_file[0], 'r') as f:
                    optimized_kernel = f.read()
                    new_item = {
                        "text": f"Kernel optimization in {self.dsl}:\n{optimized_kernel}"}
                    if original_file:
                        with open(original_file[0], 'r') as f:
                            original_kernel = f.read()
                        new_item = {
                            "text": (f"Kernel optimization example in {self.dsl}. Original kernel:\n"
                                     f"{original_kernel}\nOptimized kernel:\n{optimized_kernel}\n")}
                    self.optimizer_db.append(new_item)

        with open(self.optimizer_db_path, 'w') as f:
            for item in self.optimizer_db:
                f.write(json.dumps(item) + "\n")

    def _update_tester_db(self):
        for kernel_name in os.listdir(self.kernels_folder):
            # Optimizer partitions host codes
            host_files = sorted(glob.glob(os.path.join(
                                            self.kernels_folder,
                                            kernel_name,
                                            f'*_partition_*_optimizer_{self.keyword}_host.{self.host_file_extension}'),
                                          recursive=True))
            optimized_files = sorted(glob.glob(os.path.join(self.kernels_folder,
                                                            kernel_name,
                                                            f'*_partition_*_optimizer.{self.kernel_file_extension}'),
                                               recursive=True))
            if host_files and optimized_files:
                for host_file, optimized_file in zip(host_files, optimized_files):
                    with open(host_file, 'r') as f:
                        host_code = f.read()

                    # Extract init and referecne functions
                    parsed_host_code = parse_host_code(host_code, dsl=self.dsl)

                    with open(optimized_file, 'r') as f:
                        optimized_code = f.read()
                    new_item = {
                        "text": (f"Host code for {self.keyword} device:\n{parsed_host_code}\n"
                                 f"Kernel code in {self.dsl}:\n{optimized_code}")}
                    self.tester_db.append(new_item)

            # Translator partitions host codes
            host_files = sorted(glob.glob(os.path.join(
                                            self.kernels_folder,
                                            kernel_name,
                                            f'*_partition_*_translator_{self.keyword}_host.{self.host_file_extension}'),
                                          recursive=True))
            translated_files = sorted(glob.glob(os.path.join(self.kernels_folder,
                                                             kernel_name,
                                                             f'*_partition_*_translator.{self.kernel_file_extension}'),
                                                recursive=True))
            if host_files and translated_files:
                for host_file, translated_file in zip(host_files, translated_files):
                    with open(host_file, 'r') as f:
                        host_code = f.read()

                    # Extract init and referecne functions
                    parsed_host_code = parse_host_code(host_code, dsl=self.dsl)

                    with open(translated_file, 'r') as f:
                        translated_code = f.read()
                    new_item = {
                        "text": (f"Host code for {self.keyword} device:\n{parsed_host_code}\n"
                                 f"Kernel code in {self.dsl}:\n{translated_code}")}
                    self.tester_db.append(new_item)

        with open(self.tester_db_path, 'w') as f:
            for item in self.tester_db:
                f.write(json.dumps(item) + "\n")

    def update(self):
        # Update translator_cce_kernels db
        self._update_translator_db()

        # Update optimizer_cce_kernels db
        self._update_optimizer_db()

        # Update tester_host_codes db
        self._update_tester_db()


def main(args):
    # files_db = FilesDataBase(args.dsl, args.prohibited_kernels)
    files_db = StoreDataBase(args.dsl, args.prohibited_kernels)
    files_db.update()


if __name__ == "__main__":
    parser = ArgumentParser(
        description='Multi-Agent System CCE Kernel Generation DataBase Update')
    parser.add_argument('--prohibited_kernels', nargs='+', type=str, default=[],
                        help="List of prohibited kernels to not include in RAG databases.")
    parser.add_argument('--dsl', type=str, required=True, help="Target dsl.")
    args = parser.parse_args()

    main(args)
