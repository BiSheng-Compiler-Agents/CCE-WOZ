import sys
sys.path.insert(0, '.')
from kernel_mas_langgraph import KERNEL_PATH, DATABASE_PATH
import os
import glob
from argparse import ArgumentParser
import json
import yaml

def update_translator_db(prohibited_kernels: list[str]):
    kernels_folder = os.path.join(KERNEL_PATH, 'triton2cce') 
    database_folder = os.path.join(DATABASE_PATH, 'triton2cce') 
    os.makedirs(database_folder, exist_ok=True)
    os.makedirs(kernels_folder, exist_ok=True)
    translator_db = []
    for path in os.listdir(kernels_folder):
        if path in prohibited_kernels:
            continue
        cce_file = glob.glob(os.path.join(kernels_folder, path, '*_translator.cce'), recursive=True)
        triton_file = glob.glob(os.path.join(kernels_folder, path, '*.py'), recursive=True)
        translator_partition_files = sorted(glob.glob(os.path.join(kernels_folder, path, f'*_partition_*_translator.cce'), recursive=True))
        original_partition_files = sorted(glob.glob(os.path.join(kernels_folder, path, 'partition_translator_manager_*.txt'), recursive=True))
        if translator_partition_files:
            for translator_partition_file, original_partition_file in zip(translator_partition_files, original_partition_files):
                with open(translator_partition_file, 'r') as f:
                    translated_partition = f.read()
                with open(original_partition_file, 'r') as f:
                    original_partition = f.read()
                new_item = {"text": f"CCE kernel translation example using partitions. Original partition:\n{original_partition}\nTranslated partition:\n{translated_partition}"}
                translator_db.append(new_item)
        elif cce_file:
            with open(cce_file[0], 'r') as f:
                cce_kernel = f.read()
            new_item = {"text": f"Translated CCE kernel example:\n{cce_kernel}"}
            if triton_file:
                with open(triton_file[0], 'r') as f:
                    triton_kernel = f.read()
                new_item = {"text": f"Triton to CCE translation example. Triton kernel:\n{triton_kernel}\nCCE kernel:\n{cce_kernel}\n"}
            translator_db.append(new_item)

    translator_db_path = os.path.join(database_folder, "translator_cce_kernels.jsonl")
    with open(translator_db_path, 'w') as f:
        for item in translator_db:
            f.write(json.dumps(item) + "\n")

def update_optimizer_db(prohibited_kernels: list[str], dsl: str):
    if dsl == 'cce':
        kernels_folder = os.path.join(KERNEL_PATH, 'triton2cce') 
        database_folder = os.path.join(DATABASE_PATH, 'triton2cce') 
        kernel_file_extension = 'cce'
    elif dsl == 'triton':
        kernels_folder = os.path.join(KERNEL_PATH, 'triton2triton')
        database_folder = os.path.join(DATABASE_PATH, 'triton2triton') 
        kernel_file_extension = 'py'
    else:
        raise ValueError(f"Unknown dsl: {dsl}")
    os.makedirs(database_folder, exist_ok=True)
    os.makedirs(kernels_folder, exist_ok=True)
    optimizer_db = []
    for path in os.listdir(kernels_folder):
        if path in prohibited_kernels:
            continue
        cce_file = glob.glob(os.path.join(kernels_folder, path, '*_optimizer.cce'), recursive=True)
        optimized_partition_files = sorted(glob.glob(os.path.join(kernels_folder, path, f'*_partition_*_optimizer.{kernel_file_extension}'), recursive=True))
        original_partition_files = sorted(glob.glob(os.path.join(kernels_folder, path, 'partition_optimizer_manager_*.txt'), recursive=True))
        if optimized_partition_files:
            for optimized_partition_file, original_partition_file in zip(optimized_partition_files, original_partition_files):
                with open(optimized_partition_file, 'r') as f:
                    optimized_partition = f.read()
                with open(original_partition_file, 'r') as f:
                    original_partition = f.read()
                new_item = {"text": f"CCE kernel optimization example using partitions. Original partition:\n{original_partition}\nOptimized partition:\n{optimized_partition}"}
                optimizer_db.append(new_item)
        elif cce_file:
            with open(cce_file[0], 'r') as f:
                cce_kernel = f.read()
                new_item = {"text": f"Optimized CCE kernel example:\n{cce_kernel}"}
            optimizer_db.append(new_item)

    optimizer_db_path = os.path.join(database_folder, "optimizer_cce_kernels.jsonl")
    with open(optimizer_db_path, 'w') as f:
        for item in optimizer_db:
            f.write(json.dumps(item) + "\n")

def update_tester_db(dsl: str):
    if dsl == 'cce':
        kernels_folder = os.path.join(KERNEL_PATH, 'triton2cce') 
        database_folder = os.path.join(DATABASE_PATH, 'triton2cce') 
        keyword = 'ascend'
        kernel_file_extension = 'cce'
        host_file_extension = 'cpp'
    elif dsl == 'triton':
        kernels_folder = os.path.join(KERNEL_PATH, 'triton2triton')
        database_folder = os.path.join(DATABASE_PATH, 'triton2triton') 
        keyword = 'cuda'
        kernel_file_extension = 'py'
        host_file_extension = 'py'
    else:
        raise ValueError(f"Unknown dsl: {dsl}")
    os.makedirs(database_folder, exist_ok=True)
    os.makedirs(kernels_folder, exist_ok=True)
    tester_db = []
    for path in os.listdir(kernels_folder):
        host_files = sorted(glob.glob(os.path.join(kernels_folder, path, f'*_optimizer_{keyword}_host.{host_file_extension}'), recursive=True))
        optimized_files = sorted(glob.glob(os.path.join(kernels_folder, path, f'*_optimizer.{kernel_file_extension}'), recursive=True))
        if host_files:
            for host_file, optimized_file in zip(host_files, optimized_files):
                with open(host_file, 'r') as f:
                    host_code = f.read()
                with open(optimized_file, 'r') as f:
                    optimized_code = f.read()
                new_item = {"text": f"Host code:\n{host_code}\nCCE code:\n{optimized_code}"}
                tester_db.append(new_item)

    tester_db_path = os.path.join(database_folder, "tester_host_codes.jsonl")
    with open(tester_db_path, 'w') as f:
        for item in tester_db:
            f.write(json.dumps(item) + "\n")

def update_agents_db(prohibited_kernels: list[str], dsl: str):
    # Update translator_cce_kernels db
    update_translator_db(prohibited_kernels)

    # Update optimizer_cce_kernels db
    update_optimizer_db(prohibited_kernels, dsl)

    # Update tester_host_codes db
    update_tester_db(dsl)

def main(args):
    update_agents_db(args.prohibited_kernels, args.dsl)

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation DataBase Update')
    parser.add_argument('--prohibited_kernels', nargs='+', type=str, default=[], help="List of prohibited kernels to not include in RAG databases.")
    parser.add_argument('--dsl', type=str, required=True, help="Target dsl.")
    args = parser.parse_args()

    main(args)