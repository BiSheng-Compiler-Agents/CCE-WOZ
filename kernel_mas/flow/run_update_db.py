import sys
sys.path.insert(0, '.')
from kernel_mas import DOCUMENT_PATH, KERNEL_PATH
import os
import glob
from argparse import ArgumentParser
import json

def main(args):

    db_path = os.path.join(DOCUMENT_PATH, args.db_path)
    if os.path.exists(db_path):
        with open(db_path, 'r') as f:
            db = [json.loads(line) for line in f]
    else:
        db = []
        os.makedirs(DOCUMENT_PATH, exist_ok=True)

    cce_files = glob.glob(os.path.join(KERNEL_PATH, '**/*.cce'), recursive=True)
    for cce_file in cce_files:
        with open(cce_file, 'r') as f:
            cce_kernel = f.read()
        new_item = {"text": f"Triton to CCE translation example: {cce_kernel}"}
        if new_item not in db:
            db.append(new_item)

    with open(db_path, 'w') as f:
        for item in db:
            f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Generation DataBase Update')
    parser.add_argument('--db-path', required=True, type=str, help="Path to the db jsonl file")
    args = parser.parse_args()

    main(args)