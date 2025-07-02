from pathlib import Path
import sys
import json
import traceback
import pandas as pd
import os
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict
import warnings

from utils.logger import LogLevel, BufferedLogger
from utils.compiler import Compiler, USAGE_MODE
from pipeline.setup import *
from pipeline.dataset import Dataset

warnings.filterwarnings("ignore")

CONFIGS_PATH = Path(__file__).parent.parent / 'configs'
RESULTS_PATH = Path(__file__).parent.parent / 'results'

results = pd.DataFrame()

def load_results(logger: Logger, config_file_name: str) -> None:
    results_file = f'{str(RESULTS_PATH)}/{config_file_name}.csv'
    if not os.path.exists(results_file):
        raise Exception(f'Pipeline results are missing. Please run the pipeline first. Filepath: {results_file}')
    global results
    results = pd.read_csv(results_file)
    logger.log('Pipeline results loaded.', LogLevel.INFO)

def run_compiler(logger: Logger, files: Dict[str, str], compiler: Compiler, dataset: Dataset):
    logger.log("############################################################")
    logger.log(f"############### Compiling ###############", print_to_console=True)
    logger.log("############################################################")
    binary_files = {}
    for name, file in files.items():
        try:
            logger.log(f"############### File: {name} ###############")
            compile_result = compiler.compile(USAGE_MODE.RUN, file, **dataset.get_compilation_requirements(test_name=name, mode='compile', file_path=file))
            results.loc[results['Test File'] == name, 'Compilation Successful'] = compile_result['status']
            if not compile_result["status"]:
                logger.log('Compilation failed!\n' + compile_result['compiler_stderr'], LogLevel.WARNING, print_to_console=True)
                continue
            results.loc[results['Test File'] == name, 'Compilation Time'] = round(compile_result['compile_time_secs'], 3)
            logger.log('\nCompiler result:\n')
            logger.log(compile_result)
            binary_files[name] = compile_result['output_filepath']
        except Exception as e:
            logger.log(str(e), LogLevel.ERROR)
            logger.log(traceback.format_exc(), LogLevel.ERROR)
            binary_files[name] = None
    return binary_files

def run_binary_executor(logger: Logger, config: Dict, execution_files: Dict[str, str]) -> None:
    bin_executor = get_binary_executor(config['dataset'])
    logger.log("############################################################")
    logger.log(f"############### Execution ###############", print_to_console=True)
    logger.log("############################################################")
    for i, (name, file) in enumerate(execution_files.items()):
        try:
            logger.log(f"############### File: {name} ({i+1}/{len(execution_files)}) ###############", print_to_console=True)
            test_result = bin_executor.run(file)
            results.loc[results['Test File'] == name, 'Execution Successful'] = test_result['status']
            if not test_result["status"]:
                logger.log('Test failed!\n' + test_result['error'], LogLevel.WARNING)
                continue
            logger.log(f'Test result: {test_result}')
            results.loc[results['Test File'] == name, 'Execution Time'] = round(test_result['runtime_secs'], 3)
        except Exception as e:
            logger.log(str(e), LogLevel.ERROR)
            logger.log(traceback.format_exc())

def run_output_validator_worker(name: str, file: str, index: int, config, dataset, transformed: bool) -> Tuple[str, List[Tuple[str, str]], bool]:
    b_logger = BufferedLogger()
    try:
        b_logger.log(f"############### File: {name} ({index+1}) ###############")
        if not transformed:
            b_logger.log("Skipping evaluation as it is not transformed.", LogLevel.WARNING)
            return name, b_logger.logs, True
        compiler = get_compiler(b_logger)
        output_validator = get_output_validator(config, compiler, b_logger)
        result = output_validator.validate(dataset, file, name, use_precomputed_original=config['evaluation'].get('use_precomputed_original', False))
        return name, b_logger.logs, result
    except Exception as e:
        b_logger.log(str(e), LogLevel.ERROR)
        b_logger.log(traceback.format_exc(), LogLevel.ERROR)
        return name, b_logger.logs, False

def run_output_validator(logger: Logger, config: Dict, files: List[str], dataset: Dataset) -> None:
    logger.log("############################################################")
    logger.log("############### Evaluation ###############", print_to_console=True)
    logger.log("############################################################")

    with ProcessPoolExecutor(max_workers=config['evaluation'].get('num_workers', 8)) as executor:
        futures = {
            executor.submit(run_output_validator_worker, name, file, i, config, dataset,
                            results.loc[results['Test File'] == name, 'Transformation Successful'].bool()):
            (i, name)
            for i, (name, file) in enumerate(files.items())
        }

        ordered_logs = OrderedDict()
        for future in as_completed(futures):
            name, logs, result = future.result()
            ordered_logs[name] = (logs, result)

    for i, name in enumerate(files.keys()):
        logs, result = ordered_logs.get(name, ([], False))
        for level, msg in logs:
            logger.log(msg, level, print_to_console=(level != LogLevel.INFO))
        results.loc[results['Test File'] == name, 'Test-based Verification Successful'] = result


def main():
    config_file_name = sys.argv[1]
    test_mode = sys.argv[2] if len(sys.argv) > 2 else 'both'

    with open(str(CONFIGS_PATH) + '/' + config_file_name + '.json', 'r') as file:
        config = json.load(file)

    logger = get_logger(config, config_file_name)
    dataset = get_data(config)
    compiler = get_compiler(logger)
    
    try:
        load_results(logger, config_file_name)
        results['Compilation Successful'] = None
        results['Compilation Time'] = None
        optimized_files = {}
        for name in results['Test File'].to_list():
            optimized_files[name] = results.loc[results['Test File'] == name, 'Optimized File Path'].to_list()[0]
        execution_files = run_compiler(logger, optimized_files, compiler, dataset)
        if test_mode == 'speedup' or test_mode == 'both':
            results['Execution Successful'] = None
            results['Execution Time'] = None
            run_binary_executor(logger, config, execution_files)
        if test_mode == 'correctness' or test_mode == 'both':
            results['Test-based Verification Successful'] = None
            run_output_validator(logger, config, optimized_files, dataset)
        
        logger.close()
        results.to_csv(f'{str(RESULTS_PATH)}/{config_file_name}.csv', index=False)
    except Exception as e:
        logger.log(str(e), LogLevel.ERROR)
        logger.log(traceback.format_exc())

if __name__ == '__main__':
    main()
