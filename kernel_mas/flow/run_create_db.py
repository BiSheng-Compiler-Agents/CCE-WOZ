import sys
sys.path.insert(0, '.')
from kernel_mas import DOCUMENT_PATH, KERNEL_PATH, DATABASE_PATH
import os
import glob
from argparse import ArgumentParser
import json
import yaml

def create_kernel_db():
    os.makedirs(DATABASE_PATH, exist_ok=True)

    cce_files = glob.glob(os.path.join(KERNEL_PATH, '**/*.cce'), recursive=True)
    translator_cce_files = [f for f in cce_files if "translator" in os.path.basename(f)]
    translator_db = []
    for cce_file in translator_cce_files:
        with open(cce_file, 'r') as f:
            cce_kernel = f.read()
        new_item = {"text": f"Triton to CCE translation example: {cce_kernel}"}
        translator_db.append(new_item)

    optimizer_cce_files = [f for f in cce_files if "optimizer" in os.path.basename(f)]
    optimizer_db = []
    for cce_file in optimizer_cce_files:
        with open(cce_file, 'r') as f:
            cce_kernel = f.read()
        new_item = {"text": f"CCE kernel optimization example: {cce_kernel}"}
        optimizer_db.append(new_item)

    translator_db_path = os.path.join(DATABASE_PATH, "translator_cce_kernels.jsonl")
    with open(translator_db_path, 'w') as f:
        for item in translator_db:
            f.write(json.dumps(item) + "\n")

    optimizer_db_path = os.path.join(DATABASE_PATH, "optimizer_cce_kernels.jsonl")
    with open(optimizer_db_path, 'w') as f:
        for item in optimizer_db:
            f.write(json.dumps(item) + "\n")

def create_instruction_db():
    os.makedirs(DATABASE_PATH, exist_ok=True)
    instruction_file = os.path.join(DOCUMENT_PATH, 'vector_instructions.yaml')
    with open(instruction_file, 'r') as f:
        instructions = yaml.safe_load(f)
    instructions_db = []
    for key, value in instructions.items():
        new_item = {"text": f"Guide for instruction {key}: {value}"}
        instructions_db.append(new_item)
    instruction_db_path = os.path.join(DATABASE_PATH, "vector_instructions.jsonl")
    with open(instruction_db_path, 'w') as f:
        for item in instructions_db:
            f.write(json.dumps(item) + "\n")

def main(args):
    create_kernel_db()
    create_instruction_db()

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation DataBase Update')
    args = parser.parse_args()

    main(args)