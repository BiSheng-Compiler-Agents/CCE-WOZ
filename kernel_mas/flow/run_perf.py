import os

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

from kernel_mas import OUTPUT_PATH, CONFIG_PATH, DATASET_PATH
from argparse import ArgumentParser
import os
from kernel_mas.src.checkers import is_correct, is_compilable
from kernel_mas.src.utils import check_config, check_env, set_logger
import json
import glob
from tqdm import tqdm
import logging
import pandas as pd
import shutil
from pathlib import Path

def main(args):

    # Configure root logger 
    set_logger(dirname=args.experiment, name='log_test', level=logging.INFO)

    # Read config file 
    with open(os.path.join(CONFIG_PATH, 'perf.json'), 'r') as f:
        config = json.load(f)

    # Check config file
    check_config(config)

    # Check enironment variables
    check_env()

    # Get the performance of generated kernels in the args.experiment folder
    cce_path = os.path.join(OUTPUT_PATH, args.experiment)

    # list all generated cce kernels in cce_path
    cce_files = glob.glob(os.path.join(cce_path, '**/*.cce'), recursive=True)

    perf_df = pd.DataFrame(columns=["Experiment", "Kernel", "Compiled", "Correct", "Performance"])
    for cce_file in tqdm(cce_files):
        kernel_dir = Path(cce_file).parent.relative_to(cce_path)
        logging.info(f"Testing kernel in directory: {kernel_dir}...")

        # Copy kernel's metadata like host code and golden data to where it exists
        output_dir = os.path.join(OUTPUT_PATH, args.experiment, kernel_dir)
        shutil.copytree(os.path.join(DATASET_PATH, kernel_dir), output_dir, dirs_exist_ok=True)

        # Check if kernel compiles and it is correct
        correct_status = False
        compiled_status = False
        execution_time = 0.0
        try:
            is_compilable(cce_file, config["params"]["final_answer_checks"][0]["params"]["cce_flags"])
            compiled_status = True
            # must be called after is_compilable or the compiled binary of CCE kernel will not be there
            try:
                _, execution_time = is_correct(os.path.dirname(cce_file), config["params"]["final_answer_checks"][0]["params"]["gpp_flags"])
                correct_status = True
            except Exception as e:
                logging.error(e)
        except Exception as e:
            logging.error(e)

        row = pd.DataFrame({
            "Experiment": [args.experiment],
            "Kernel": [kernel_dir],
            "Compiled": [compiled_status],
            "Correct": [correct_status],
            "Performance": [execution_time]
        })
        perf_df = pd.concat([perf_df, row], ignore_index=True)
        logging.info(f"Testing kernel in directory: {kernel_dir} successfully completed.")

    perf_df.to_csv(os.path.join(OUTPUT_PATH, args.experiment, "perf_df.csv"), index=False)

if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Test')
    parser.add_argument('--experiment', required=True, type=str, help="Name of the experiment.")
    args = parser.parse_args()

    main(args)