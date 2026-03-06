import os
import asyncio

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from kernel_mas_langgraph import DATASET_PATH
import json
from argparse import ArgumentParser
from kernel_mas_langgraph.src.utils import set_logger, get_logger, AscendHostConstructorTool
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO, handlers=[])
logger = get_logger(__name__, enable_console=True)

def read_data(dataset_name: str = 'TritonBench_G_v1') -> dict[str, list[str]]:
    dataset_path = os.path.join(DATASET_PATH, dataset_name)
    output_path = os.path.join(dataset_path, 'kernels.json')
    metadata_file = os.path.join(dataset_path, f'{dataset_name}.json')
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    kernel_difficulties = list(map(lambda x: (x["file"], x["difficulty"]), metadata))
    kernel_difficulties = sorted(kernel_difficulties, key=lambda x: x[1])
    difficulties = [k[1] for k in kernel_difficulties]
    kernel_files = [k[0] for k in kernel_difficulties]
    kernel_folders = [f.split('.')[0] for f in kernel_files]
    kernel_paths = []
    for folder, file in zip(kernel_folders, kernel_files):
        original_file = os.path.join(dataset_path, folder, file)
        if not os.path.exists(original_file):
            raise Exception(f"Original python script {original_file} does not exist. Please check it!")
        file_name, file_ext = os.path.splitext(file)
        new_file_name = file_name + '_kernel' + file_ext
        new_file = os.path.join(dataset_name, folder, new_file_name)
        new_file_full = os.path.join(DATASET_PATH, new_file)
        if not os.path.exists(new_file_full):
            logger.warning(f"Triton kernel script {new_file_full} does not exist. Please create it!")
            continue
        kernel_paths += [new_file]

    stats = Counter(difficulties)
    kernels_dict = {}
    index = 0
    for d, n in stats.items():
        kernels_dict.update({f'difficulty_{d}': kernel_paths[index:index+n]})
        index += n
        logger.info(f"Found {n} kernels with difficulty {d} in {dataset_name}...")

    with open(output_path, 'w') as f:
        json.dump(kernels_dict, f, indent=4)
        logger.info(f"Metadata for dataset {dataset_name} saved successfully into {output_path}.")

def create_host_files(dataset_name: str = 'TritonBench_G_v1', epsilon=1e-3):
    dataset_path = os.path.join(DATASET_PATH, dataset_name)
    kernels = os.listdir(dataset_path)
    kernels.remove('data.sh')
    kernels.remove(f'{dataset_name}.json')
    kernels.remove('kernels.json')
    generator = AscendHostConstructorTool(kernel_path=kernel_path, agent_use=False)
    for kernel in kernels:
        logger.info(f"Creating host code for {kernel}...")
        kernel_dir = os.path.join(dataset_path, kernel)
        minimal_host_path = os.path.join(kernel_dir, f'{kernel}.cpp')
        kernel_file_name = kernel + '_kernel' + '.py'
        kernel_path = os.path.join(kernel_dir, kernel_file_name)
        host_path = os.path.join(kernel_dir, f'{kernel}_host.cpp')
        if not os.path.exists(minimal_host_path):
            # logger.warning(f"Minimal host script {minimal_host_file} does not exist. Please create it!")
            continue
        if not os.path.exists(kernel_path):
            # logger.warning(f"Triton kernel script {kernel_file} does not exist. Please create it!")
            continue
        
        with open(minimal_host_path, 'r') as f:
            minimal_host_code = f.read()

        generator = AscendHostConstructorTool(kernel_path=kernel_path, agent_use=False)
        host_code = generator.construct(minimal_host_code=minimal_host_code)
        with open(host_path, 'w') as f:
            f.write(host_code)

def main(args):
    read_data(args.dataset_name)
    create_host_files(args.dataset_name, args.epsilon)

if __name__ == "__main__":
    parser = ArgumentParser(description='TritonBench Dataset Preparation')
    parser.add_argument('--dataset-name', type=str, default='TritonBench_G_v1', help="Name of the TritonBench dataset")
    parser.add_argument('--epsilon', type=float, default=1e-3, help="Error threshold when verifying cce kernel output vs references.")

    args = parser.parse_args()

    main(args)
