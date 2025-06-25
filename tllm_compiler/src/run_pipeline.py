"""
End-to-end flow/ pipeline of the loop transform system. The stages are;

1. Kernel Code Extractor
    Input: polybench benchmark source code file
    Output: extracted kernel code (to transform)

2. Loop Transformer

    2.1. Generator (Transform Code Generator)
        Input: original kernel code
        Output: transformed kernel code

    2.1. Verifier
        Input: original kernel code and transformed kernel code
        Output: verifications status (True/ False)
                other useful info (score, explanation of verification failure)
                transformed kernel code

    [Generator and Verifier can go back and forth until verification success or max_tries]
    [Generator can use feedback (eg: explanations) from Verifier to generate better code]

[If Loop Transformer fails after max_tries --> can end the pipeline here as 'unable to transform']
    
3. Kernel Code Replacer
    Input: transformed kernel code
    Output: transformed polybench benchmark source code file (original kernel replaced with transformed kernel)

4. Compiler
    Input: transformed polybench benchmark source code file
    Output: compilation status (True/ False)
            compiled executable

[If compilation fails --> consider this as a failed case]

5. Tester
    Input: compiled executable
    Output: test suite success rate
            perf numbers

Finally: report test suite success rate
         report speed up (compared to original)
"""

from pathlib import Path
import sys
import json
import traceback
import pandas as pd

from pipeline.code_segmentor import SEGMENT_TYPE
from utils.logger import LogLevel
from pipeline.setup import *
from typing import Dict
from pipeline.dataset import Dataset


CONFIGS_PATH = Path(__file__).parent.parent / 'configs'
RESULTS_PATH = Path(__file__).parent.parent / 'results'

results = pd.DataFrame()


def run_transformation_pipeline(logger: Logger, config: Dict, dataset: Dataset, optimizer_port: int, generator_port:int, verifier_port: int) -> Dict[str, str]:
    segmentor = None
    if config['dataset'].lower() != 'triton': 
        segmentor = get_segmentor()
    loop_transformer = get_loop_transformer(config, logger, optimizer_port, generator_port, verifier_port)
    optimized_files = {}
    logger.log("############################################################")
    logger.log(f"############### Optimization & Verification ###############", print_to_console=True)
    logger.log("############################################################")
    data = dataset.get_data(config['data'])
    for i, datapoint in enumerate(data):
        name, code = datapoint
        if loop_transformer.optimizer:
            loop_transformer.optimizer.reset_history()
        if loop_transformer.generator:
            loop_transformer.generator.reset_history()
        try:
            logger.log(f"############### File: {name} ({i+1}/{len(data)}) ###############", print_to_console=True)
            # ---------- Extract kernel code from Polybench file ----------
            if segmentor:
                code_segments = segmentor.segment(code, segment_type=SEGMENT_TYPE.LOOP)
            else:
                code_segments = [(code, 0, len(code))]
            logger.log("\n======= Extract code segments from c file =======\n", LogLevel.INFO)
            logger.log(f"# Code segments: {len(code_segments)}\n", LogLevel.INFO)
            results.loc[results['Test File'] == name,'# Segments'] = len(code_segments)
            for code_segment in code_segments:
                # -------------- Transform the code segment --------------
                segment_start, segment_end = code_segment[1], code_segment[2]
                logger.log(f"Original code segment:\n{code_segment[0]}", LogLevel.INFO)
                # This context information is needed in the SyntaxVerifier (to prepare a transformed code file, invoke compiler)
                context_info = {'original_full_code': code, 'segment_start': segment_start, 'segment_end': segment_end, 'test_name': name, 
                                'dataset_path': dataset.get_path(), 'file_path': dataset.get_filepath(name), 'file_dir': dataset.get_file_dir(name),
                                'syntax_check_requirements': dataset.get_compilation_requirements(test_name=name, mode='syntax check')}
                transform_result = loop_transformer.transform(code_segment[0], **context_info)
                results.loc[results['Test File'] == name,'Transformation Successful'] = transform_result['was transformed']
                results.loc[results['Test File'] == name,'# Attemps'] = transform_result['# tries']
                results.loc[results['Test File'] == name,'Overall Verification Successful Optimization'] = transform_result['verifier_status_optimization']
                results.loc[results['Test File'] == name,'Syntax Verification Successful Optimization'] = transform_result['syntax_verification_status_optimization']
                results.loc[results['Test File'] == name,'CBMC Verification Successful Optimization'] = transform_result['cbmc_verification_status_optimization']
                results.loc[results['Test File'] == name,'LLM Verification Successful Optimization'] = transform_result['llm_verification_status_optimization']
                results.loc[results['Test File'] == name,'Overall Verification Successful Generation'] = transform_result['verifier_status_generation']
                results.loc[results['Test File'] == name,'Syntax Verification Successful Generation'] = transform_result['syntax_verification_status_generation']
                results.loc[results['Test File'] == name,'CBMC Verification Successful Generation'] = transform_result['cbmc_verification_status_generation']
                results.loc[results['Test File'] == name,'LLM Verification Successful Generation'] = transform_result['llm_verification_status_generation']

                if transform_result["status"] == False:
                    logger.log("Unable to transform the code segment. Skipping this segment.", LogLevel.WARNING)
                    continue
                transformed_code = transform_result["transformed_code"]
                logger.log("Transformed code segment:\n", LogLevel.INFO)
                logger.log(transformed_code, LogLevel.INFO)
                # -------------- Replace the original source code with the transformed code --------------
                code = code[:segment_start] + transformed_code + code[segment_end:]
                logger.log("\n======= Replaced the original source code with the transformed code =======\n", LogLevel.INFO)
            # Write the transformed source code to a new file
            optimized_code_file = dataset.save_optimized_file(name, code, config['experiment_name'], str(dataset))
            logger.log(f"\nTransformed source code written to: {optimized_code_file}\n", LogLevel.INFO)
            optimized_files[name] = optimized_code_file
            results.loc[results['Test File'] == name, 'Optimized File Path'] = optimized_code_file
        except Exception as e:
            logger.log(str(e), LogLevel.ERROR)
            logger.log(traceback.format_exc(), LogLevel.ERROR)
            optimized_files[name] = None
            results.loc[results['Test File'] == name, 'Optimized File Path'] = None
        result_row = results[results["Test File"] == name].iloc[0].to_dict()
        logger.log(f'Kernel result: {result_row}', print_to_console=True)
    return optimized_files


def main():
    seed_everything()
    config_file_name = sys.argv[1]
    optimizer_port = DEFAULT_PORT
    generator_port = DEFAULT_PORT
    verifier_port = DEFAULT_PORT
    if len(sys.argv) > 2:
        optimizer_port = sys.argv[2]
        if len(sys.argv) > 3:
            verifier_port = sys.argv[3]
            if len(sys.argv) > 4:
                generator_port = sys.argv[4]

    with open(str(CONFIGS_PATH) + '/' + config_file_name + '.json', 'r') as file:
        config = json.load(file)

    logger = get_logger(config, config_file_name)
    dataset = get_data(config)

    data = dataset.get_data(config['data'])
    test_name = [data[i][0] for i in range(len(data))]

    # Set up results table
    results['Test File'] = test_name
    results['# Segments'] = None
    results['Transformation Successful'] = None
    results['# Attemps'] = None
    results['Overall Verification Successful Optimization'] = None
    results['Syntax Verification Successful Optimization'] = None
    results['Alive Verification Successful Optimization'] = None
    results['CBMC Verification Successful Optimization'] = None
    results['LLM Verification Successful Optimization'] = None
    results['Overall Verification Successful Generation'] = None
    results['Syntax Verification Successful Generation'] = None
    results['Alive Verification Successful Generation'] = None
    results['CBMC Verification Successful Generation'] = None
    results['LLM Verification Successful Generation'] = None
    results['Compilation Successful'] = None
    results['Compilation Time'] = None
    results['Optimized File Path'] = None

    logger.log(f'Dataset path: {dataset.get_path()}', print_to_console=True)
    # Run in a try catch block, so partial results will be saved in case of an error during the pipeline run
    try:
        optimized_files = run_transformation_pipeline(logger, config, dataset, optimizer_port, generator_port, verifier_port)
    finally:
        result_filepath = f'{str(RESULTS_PATH)}/{config_file_name}.csv'
        os.makedirs(os.path.dirname(result_filepath), exist_ok=True)
        results.to_csv(result_filepath, index=False)
        logger.log(f'Results saved to {result_filepath}', print_to_console=True)
        logger.close()

if __name__ == '__main__':
    main()
