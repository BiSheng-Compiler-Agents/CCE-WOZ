import sys
sys.path.insert(0, '.')
from kernel_mas_langgraph import KERNEL_PATH, DATABASE_PATH
import os
import glob
from argparse import ArgumentParser
import json
import yaml

def update_translator_db():
    os.makedirs(DATABASE_PATH, exist_ok=True)
    translator_db = []
    for path in os.listdir(KERNEL_PATH):
        cce_file = glob.glob(os.path.join(KERNEL_PATH, path, '*_translator.cce'), recursive=True)
        triton_file = glob.glob(os.path.join(KERNEL_PATH, path, '*.py'), recursive=True)
        if len(cce_file) != 0:
            with open(cce_file[0], 'r') as f:
                cce_kernel = f.read()
                new_item = {"text": f"Triton to CCE translation example: {cce_kernel}"}
            if len(triton_file) != 0:
                with open(triton_file[0], 'r') as f:
                    triton_kernel = f.read()
                    new_item = {"text": f"Triton to CCE translation example. Triton kernel:\n{triton_kernel}\nCCE kernel:\n{cce_kernel}\n"}
            translator_db.append(new_item)

    translator_db_path = os.path.join(DATABASE_PATH, "translator_cce_kernels.jsonl")
    with open(translator_db_path, 'w') as f:
        for item in translator_db:
            f.write(json.dumps(item) + "\n")

def update_optimizer_db():
    os.makedirs(DATABASE_PATH, exist_ok=True)
    optimizer_db = []
    for path in os.listdir(KERNEL_PATH):
        cce_file = glob.glob(os.path.join(KERNEL_PATH, path, '*_optimizer.cce'), recursive=True)
        if len(cce_file) != 0:
            with open(cce_file[0], 'r') as f:
                cce_kernel = f.read()
                new_item = {"text": f"CCE kernel optimization example: {cce_kernel}"}
            optimizer_db.append(new_item)

    optimizer_db_path = os.path.join(DATABASE_PATH, "optimizer_cce_kernels.jsonl")
    with open(optimizer_db_path, 'w') as f:
        for item in optimizer_db:
            f.write(json.dumps(item) + "\n")

def update_debugger_db():
    os.makedirs(DATABASE_PATH, exist_ok=True)
    debugger_db = []
    host_path = os.path.join(KERNEL_PATH, 'host_codes')
    for path in os.listdir(host_path):
        absolute_path = os.path.join(host_path, path) 
        with open(absolute_path, 'r') as f:
            host_code = f.read()
            new_item = {"text": f"Host code example: {host_code}"}
        debugger_db.append(new_item)

    debugger_db_path = os.path.join(DATABASE_PATH, "debugger_host_codes.jsonl")
    with open(debugger_db_path, 'w') as f:
        for item in debugger_db:
            f.write(json.dumps(item) + "\n")

def create_kernel_db():
    # Update translator_cce_kernels db
    update_translator_db()

    # Update optimizer_cce_kernels db
    update_optimizer_db()

    # Update debugger_host_codes db
    update_debugger_db()

def main(args):
    create_kernel_db()

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation DataBase Update')
    args = parser.parse_args()

    main(args)