from typing import Tuple
import regex as re
import numpy as np
from utils.compiler import Compiler, USAGE_MODE
from utils.logger import Logger, LogLevel
import subprocess
from typing import Dict, List
import os 
from pipeline.dataset import Dataset, PolyBenchC, TSVC

class OutputValidator:
    def __init__(self, compiler: Compiler, logger: Logger):
        self.compiler = compiler
        self.logger = logger

    def single_test_validation(self, original_file: str, transformed_file: str, original_file_evalualtion_requirements: Dict, transformed_file_evalualtion_requirements: Dict, precomputed_original: str = None) -> bool:
        self.logger.log(f"Comparing {original_file} and {transformed_file}", LogLevel.INFO)
        # ----- Compile the source files -----
        original_compile_result, transformed_compile_result = self.__compile(original_file, transformed_file, original_file_evalualtion_requirements, transformed_file_evalualtion_requirements)
        original_executable = original_compile_result['output_filepath']
        transformed_executable = transformed_compile_result['output_filepath']
        self.logger.log(f"Original executable: {original_executable}")
        self.logger.log(f"Transformed executable: {transformed_executable}")
        # ----- Run the executables -----
        original_output, transformed_output = self.__run(original_executable, transformed_executable, precomputed_original)
        if original_output is None or transformed_output is None:
            self.logger.log("Original and/ or transformed program did not run correctly", LogLevel.WARNING)
            return False
        # ----- Compare the outputs -----
        if not self._compare(original_output, transformed_output):
            self.logger.log("Output mismatch!", LogLevel.WARNING)
            return False
        self.logger.log('Original and transformed output matched successfully')
        return True

    def __compile(self, original_file: str, transformed_file: str, original_file_evalualtion_requirements: Dict, transformed_file_evalualtion_requirements: Dict) -> List[Dict]:
        # ----- Compile the original source file -----
        original_compile_result = self.compiler.compile(USAGE_MODE.RUN, original_file, **original_file_evalualtion_requirements)
        if not original_compile_result['status']:
            self.logger.log(original_compile_result)
            raise Exception(f"Error compiling original source file: {original_file}")
        # ----- Compile the transformed source file -----
        transformed_compile_result = self.compiler.compile(USAGE_MODE.RUN, transformed_file, **transformed_file_evalualtion_requirements)
        if not transformed_compile_result['status']:
            self.logger.log(transformed_compile_result['compiler_stderr'])
            raise Exception(f"Error compiling transformed source file: {transformed_file}")
        return original_compile_result, transformed_compile_result

    def __run(self, original_executable: str, transformed_executable: str, precomputed_original: str) -> Tuple[str, str]:
        try:
            # ----- Run the original executable -----
            if precomputed_original is None:
                process = subprocess.run([original_executable], capture_output=True, text=True, timeout=1200)
                os.system(f'rm {original_executable}')
                if process.returncode == 0:
                    original_output = process.stdout + process.stderr  # Polybench array dumps are written to stderr
                else:
                    self.logger.log("Error running original executable: {original_executable}", LogLevel.ERROR)
                    self.logger.log(f'Original stdout: {process.stdout}')
                    self.logger.log(f'Original stderr: {self._clean_error(process.stderr)}')
                    original_output = None
            else:
                with open(precomputed_original, 'r') as file:
                    original_output = file.read()
            # ----- Run the transformed executable -----
            process = subprocess.run([transformed_executable], capture_output=True, text=True, timeout=1200)
            os.system(f'rm {transformed_executable}')
            if process.returncode == 0:
                transformed_output = process.stdout + process.stderr # Polybench array dumps are written to stderr
            else:
                self.logger.log(f"Error running transformed executable: {transformed_executable}", LogLevel.ERROR)
                self.logger.log(f'Transformed stdout: {process.stdout}')
                self.logger.log('Transformed stderr: ' + self._clean_error(process.stderr))
                transformed_output = process.stdout + process.stderr
            return original_output, transformed_output
        except subprocess.TimeoutExpired as e:
            self.logger.log(f"Execution timed out after 5 minutes: {e}", LogLevel.WARNING)
            return '0', '1'
    
    def validate(self, dataset: Dataset, transformed_file: str, test_name:str, use_precomputed_original: bool = True) -> bool:
        raise NotImplementedError("This method should be implemented by subclasses")

    def _compare(self, original_output: str, transformed_output: str, used_precomputed: bool = True) -> bool:
        raise NotImplementedError("This method should be implemented by subclasses")

    def _clean_error(self, output: str) -> str:
        raise NotImplementedError("This method should be implemented by subclasses")


class PolyBenchCValidator(OutputValidator):
    def validate(self, dataset: PolyBenchC, transformed_file: str, test_name:str, use_precomputed_original: bool = True) -> bool:
        try:
            original_file = dataset.get_filepath(test_name)
            for size in ['sanitize_bounds', 'sanitize_uninitialized', 'odd', 'mini', 'small', 'medium', 'large', 'extralarge']: #'sanitize_bounds', 'sanitize_uninitialized', 
                precomputed_original = None
                if use_precomputed_original and size != 'sanitize_bounds' and size != 'sanitize_uninitialized':
                    precomputed_original = dataset.get_precomputed_output_path(test_name, test_size=size)
                is_output_same = self.single_test_validation(original_file, transformed_file, dataset.get_compilation_requirements(test_name=test_name, mode='evaluation', test_size=size, file_path=original_file), dataset.get_compilation_requirements(test_name=test_name, mode='evaluation', test_size=size, file_path=transformed_file), precomputed_original)
                if not is_output_same:
                    return False
            return True
        except Exception as e:
            raise Exception(f"Error during validation: {e}")

    def _clean_error(self, output: str) -> str:
        regex = r"==BEGIN\s*DUMP_ARRAYS==\s*(.*?)\s*==END\s*DUMP_ARRAYS=="
        matches = re.finditer(regex, output, re.MULTILINE)
        for _, match in enumerate(matches, start=1):
            output = output[:match.start()] + output[match.end():]
        return output
    
    def __extract_dumped_arrays(self, output: str) -> Dict[str, np.ndarray]:
        regex = r"begin\s*dump\s*:\s*(.*?)\s*end\s*dump"
        matches = re.finditer(regex, output, re.DOTALL)
        extracted_arrays = []
        for _, match in enumerate(matches, start=1):
            extracted_arrays.append(output[match.start():match.end()].replace('begin', '').replace('end', '').replace('dump', '').replace(':', '').strip())
        extracted_arrays = [extracted_arrays[i].split('\n') for i in range(len(extracted_arrays))]
        dumped_arrays = {}
        for i in range(len(extracted_arrays)):
            array_name = extracted_arrays[i][0].strip()
            array_values = []
            for j in range(1, len(extracted_arrays[i])):
                array_values.append([float(x) for x in extracted_arrays[i][j].split()])
            array_values = np.concatenate(array_values)
            dumped_arrays[array_name] = array_values
        return dumped_arrays
    
    def _compare(self, original_output: str, transformed_output: str) -> bool:
        original_dumped_arrays = self.__extract_dumped_arrays(original_output)
        transformed_dumped_arrays = self.__extract_dumped_arrays(transformed_output)
        equal = True
        for key in original_dumped_arrays.keys():
            if key not in transformed_dumped_arrays.keys():
                self.logger.log(f"Key {key} not found in transformed output", LogLevel.WARNING)
                equal = False
            if not np.abs(original_dumped_arrays[key] - transformed_dumped_arrays[key]).max() < 1e-4:
                self.logger.log(f"Array {key} does not match", LogLevel.WARNING)
                equal = False
        return equal
    

class TSVCValidator(OutputValidator):
    def validate(self, dataset: TSVC, transformed_file: str, test_name:str, use_precomputed_original: bool = True) -> bool:
        try:
            original_file = dataset.get_filepath(test_name)
            precomputed_original = None
            if use_precomputed_original:
                precomputed_original = dataset.get_precomputed_output_path(test_name)
            return self.single_test_validation(original_file, transformed_file, dataset.get_compilation_requirements(test_name=test_name, mode='evaluation', file_path=original_file), dataset.get_compilation_requirements(test_name=test_name, mode='evaluation', file_path=transformed_file), precomputed_original)
        except Exception as e:
            raise Exception(f"Error during validation: {e}")
        
    def _clean_error(self, output: str) -> str:
        return output
    
    def __extract_checksum(self, output: str) -> float:
        check_sum = output
        if '\n' in output:
            check_sum = output.split('\n')[-2].replace(' ', '').split('\t')[-1]
        if check_sum == 'inf' or check_sum == 'nan':
            return 0
        return float(check_sum)

    def _compare(self, original_output: str, transformed_output: str) -> bool:
        original_checksum = self.__extract_checksum(original_output)
        transformed_checksum = self.__extract_checksum(transformed_output)
        self.logger.log(f"Original checksum: {original_checksum}, Transformed checksum: {transformed_checksum}", LogLevel.INFO)
        return (abs(original_checksum - transformed_checksum) < 1e-4)
