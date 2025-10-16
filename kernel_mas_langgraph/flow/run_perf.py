import numpy as np
import subprocess
from pathlib import Path
import shutil
import pandas as pd
import logging
from tqdm import tqdm
import glob
import json
from kernel_mas.src.utils import check_env, set_logger, get_logger
from kernel_mas.src.checkers import is_correct, is_compilable
from argparse import ArgumentParser
from kernel_mas import OUTPUT_PATH, CONFIG_PATH, DATASET_PATH
import sys
import os

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

sys.path.insert(0, '.')


def main(args):

    # Configure root logger
    set_logger(dirname=args.experiment, name='log_test', level=logging.INFO)
    logger = get_logger(__name__)

    # Read config file
    with open(os.path.join(CONFIG_PATH, 'perf.json'), 'r') as f:
        config = json.load(f)

    # Check enironment variables
    check_env()

    # Get the performance of generated kernels in the args.experiment folder
    cce_path = os.path.join(OUTPUT_PATH, args.experiment)

    # list all generated cce kernels in cce_path
    cce_files = glob.glob(os.path.join(cce_path, '**/*.cce'), recursive=True)
    unwanted = config["unwanted"]
    filtered_cce_files = [f for f in cce_files if not any(
        u in os.path.basename(f) for u in unwanted)]

    columns = ["Experiment", "Size", "Kernel", "Compiled", "Correct"]
    columns += [f"runtime_{i}" for i in range(args.num_runs)]
    columns += ["runtime average", "runtime std"]
    perf_df = pd.DataFrame(columns=columns)
    for cce_file in tqdm(filtered_cce_files):
        for size in args.dataset_size:
            kernel_dir = Path(cce_file).parent.relative_to(cce_path)
            logger.info(
                f"Testing kernel {cce_file} with dataset size {size}...")

            # Run Triton host code to generate data with different sizes
            try:
                script_dir = os.path.join(DATASET_PATH, kernel_dir)
                python_files = glob.glob(os.path.join(
                    script_dir, '*.py'), recursive=True)
                triton_script_path = [
                    f for f in python_files if "kernel" not in os.path.basename(f)][-1]
            except IndexError:
                logger.error(
                    f"Could not find Triton kernel host script in {script_dir}!")
                raise Exception(
                    f"Could not find Triton kernel host script in {script_dir}!")
            process = subprocess.run(["python", triton_script_path, "--dataset-size", str(size)],
                                     capture_output=True,
                                     text=True)
            status = process.returncode == 0
            if not status:
                logger.error(
                    f"Running subprocess for Triton kernel host failed with error: {process.stderr}")
                raise Exception(
                    f"Running subprocess for Triton kernel host failed with error: {process.stderr}")

            # Copy kernel's code and its metadata like host code and golden data to temp directory
            temp_path = os.path.join(Path(__file__).parent.parent, 'temp')
            os.makedirs(temp_path, exist_ok=True)
            shutil.copytree(os.path.join(DATASET_PATH, kernel_dir),
                            temp_path, dirs_exist_ok=True)
            shutil.copy(cce_file, temp_path)
            temp_cce_dir = os.path.join(temp_path, os.path.basename(cce_file))

            # Check if kernel compiles and it is correct
            correct_status = False
            compiled_status = False
            run_times = [0.0] * args.num_runs
            avg_run_time = 0.0
            std_run_time = 0.0
            try:
                is_compilable(temp_cce_dir, config["cce_flags"])
                compiled_status = True
                # must be called after is_compilable or the compiled binary of CCE kernel will not be there
                for i in range(args.num_runs):
                    _, execution_time = is_correct(
                        temp_path, args.experiment, config["gpp_flags"])
                    run_times[i] = execution_time
                avg_run_time = np.array(run_times).mean()
                std_run_time = np.array(run_times).std()
                correct_status = True
            except Exception as e:
                logger.error(e)
            finally:
                # clean up temp directory
                shutil.rmtree(temp_path)

            row_elements = [
                args.experiment,
                size,
                cce_file,
                compiled_status,
                correct_status,
                *[run_times[i] for i in range(args.num_runs)],
                avg_run_time,
                std_run_time
            ]
            row = pd.DataFrame([row_elements], columns=columns)

            perf_df = pd.concat([perf_df, row], ignore_index=True)
            logger.info(
                f"Testing kernel {cce_file} with dataset size {size} successfully completed.")

    perf_df.to_csv(os.path.join(
        OUTPUT_PATH, args.experiment, "perf_df.csv"), index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description='Multi-Agent System CCE Kernel Test')
    parser.add_argument('--experiment', required=True,
                        type=str, help="Name of the experiment.")
    parser.add_argument('--dataset-size', required=True, nargs="+",
                        type=int, help="Size of the inputs for kernels.")
    parser.add_argument('--num-runs',
                        type=int,
                        default=5,
                        help="Number of runs per kernel per dataset size to average performance.")
    args = parser.parse_args()
    main(args)
