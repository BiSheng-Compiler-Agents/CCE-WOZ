import concurrent.futures
import os
import random
import re
import shutil
import subprocess
from typing import Dict, List
from utils.compiler import Compiler, USAGE_MODE
from utils.logger import Logger, LogLevel


class Alive2Verifier:
    def __init__(self, logger: Logger) -> None:
        self.alive2_command = 'alive-tv'
        self.flags = ['--smt-stats', '--quiet', '--smt-to=5000', '--always-verify']
        self.repetitions = 4
        self.max_workers = 4
        self.logger = logger
        self.compiler = Compiler(logger, 'clang')
        self.default_result = {
                'correct_transformations': 0,
                'incorrect_transformations': 0,
                'failed_to_prove_transformations': 0,
                'total_queries': 0,
                'sat_queries': 0,
                'unsat_queries': 0,
                'status': True,    # Default decision is EQUIVALENT
                'explanation': ''
            }

        self.alive2_path = shutil.which(self.alive2_command)
        if self.alive2_path is None:
            raise Exception(f"Cannot find path to alive2 command: {self.alive2_command}")

    def verify(self, original_full_code: str, transformed_code: str, segment_start: int, segment_end: int, test_name: str, dataset_path: str, file_path: str) -> Dict:
        # Replace the original segment (kernel) with the transformed segment,
        # and write it to a temporary file to do invoke alive2 (compile to LLVM IR + alive2-tv)
        replaced_code = original_full_code[:segment_start] + transformed_code + original_full_code[segment_end:]

        source_file = file_path
        target_file = file_path.replace('.c', '_alive2_target.c')

        with open(target_file, 'w') as file:
            file.write(replaced_code)

        self.logger.log(f'Alive2Verifier. Invoking the LLVMIR compilation. source_file: {source_file}, target_file: {target_file}')

        assert source_file.endswith('.c')
        assert target_file.endswith('.c')
        assert os.path.exists(source_file)
        assert os.path.exists(target_file)

        # --------- Compile the source files to LLVM IR ---------
        try:
            source_ir_file = self.__compile_source_file_to_llvmir(dataset_path, source_file)
            target_ir_file = self.__compile_source_file_to_llvmir(dataset_path, target_file)
        except Exception as e:
            self.logger.log(f"Error compiling C files.\n\tError: {e}", LogLevel.ERROR)
            os.remove(target_file)  # Remove the temporary target file after running alive2
            return self.default_result

        # --------- Run alive2 command multiple times with different seeds ---------
        func_name = f'kernel_{test_name}'
        flags = self.flags + [f'--src-fn={func_name}', f'--tgt-fn={func_name}']
        alive_cmd = [self.alive2_command] + flags + [source_ir_file, target_ir_file]
        results = self.__run_parallel_iterations(alive_cmd)

        aggregate_result = self.__aggregate_results(results)
        return aggregate_result

    def __compile_source_file_to_llvmir(self, project_dir: str, source_file: str) -> str:
        output_file = source_file.replace('.c', '.ll')
        kwargs = {
            'project_dir': project_dir,
            'includes': ['utilities'],
            'flags': ['-S', '-emit-llvm', '-O0'],
            'macros': ['MINI_DATASET'],
            'output_file': output_file,
        }
        compile_result = self.compiler.compile(USAGE_MODE.RUN, source_file, **kwargs)

        if not compile_result['status']:
            raise Exception(f"Error compiling source file: {source_file}. compile_result: {compile_result}")
        return output_file

    def run_single_iteration(self, alive_cmd: List[str], iteration: int) -> str:
        cmd = alive_cmd.copy()
        seed = random.randint(0, 2 ** 32 - 1)   # Random seed for SMT solver (type uint)
        cmd.append(f'--smt-random-seed={seed}')
        try:
            # self.logger.log(f'Iteration {iteration + 1}/{self.repetitions}. Running alive2 command: {cmd}')   # Too verbose
            process = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return self.__parse_report(process.stdout)
        except Exception as e:
            self.logger.log(f"Iteration {iteration + 1}/{self.repetitions}. Error running alive2.\n\tError: {e}", LogLevel.ERROR)
            return None

    def __run_parallel_iterations(self, alive_cmd: List[str]) -> List:
        results = []
        self.logger.log(f'alive_cmd x {self.repetitions}: {alive_cmd}')
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Create futures for each iteration
            futures = [
                executor.submit(self.run_single_iteration, alive_cmd, i)
                for i in range(self.repetitions)
            ]

            # Collect results as they complete
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if result is not None:
                    results.append(result)
        return results

    def __parse_report(self, report: str) -> Dict:
        if not report:
            return self.default_result

        # Extract transformations
        correct_trans = int(re.search(r'(\d+) correct transformations', report).group(1))
        incorrect_trans = int(re.search(r'(\d+) incorrect transformations', report).group(1))
        failed_trans = int(re.search(r'(\d+) failed-to-prove transformations', report).group(1))

        # Extract SMT stats
        total_queries = int(re.search(r'Num queries:\s*(\d+)', report).group(1))
        sat_queries = int(re.search(r'Num SAT:\s*(\d+)', report).group(1))
        unsat_queries = int(re.search(r'Num UNSAT:\s*(\d+)', report).group(1))

        explanation = ''
        status = True
        if incorrect_trans > 0:
            status = False
            explanation = 'Incorrect transformations found by the alive2 translation validation tool'

        return {
            'correct_transformations': correct_trans,
            'incorrect_transformations': incorrect_trans,
            'failed_to_prove_transformations': failed_trans,
            'total_queries': total_queries,
            'sat_queries': sat_queries,
            'unsat_queries': unsat_queries,
            'status': status,
            'explanation': explanation
        }

    def __aggregate_results(self, results: List[Dict]) -> Dict:
        if not results:
            return self.default_result

        # Aggregate the results by totalling for each numeric field
        aggregate_result = {}
        for result in results:
            for key, val in result.items():
                if not isinstance(val, str):
                    aggregate_result[key] = aggregate_result.get(key, 0) + val

        # Make status based on the aggregate results
        status = True
        if aggregate_result['incorrect_transformations'] > 0:
            status = False
        aggregate_result['status'] = status

        return aggregate_result