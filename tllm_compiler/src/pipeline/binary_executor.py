import subprocess
import os
import time
import numpy as np
import re


class BinaryExecutor:
    """
    Class to run compiled executables and report test case success rate (accuracy) and time taken (perf)
    """
    def __init__(self, dataset: str):
        self.dataset = dataset
        self.NUM_RUNS = 5

    def run(self, executable: str) -> dict:
        if not os.path.exists(executable):
            raise Exception(f"Executable file not found: {executable}")
        try:
            process = subprocess.run([executable], capture_output=True, text=True, timeout=1200)
        except subprocess.TimeoutExpired as e:
            raise Exception(f"Execution timed out after 10 minute")
        if process.returncode != 0:
            return {'status': False, 'error': self.__remove_dumped_arrays(process.stderr)}
        avg_run_time = 0
        for _ in range(self.NUM_RUNS):
            process = subprocess.run([executable], capture_output=True, text=True, timeout=1200)
            if self.dataset.lower() == 'polybenchc':
                avg_run_time += float(process.stdout.strip())
            elif self.dataset.lower() == 'tsvc':
                avg_run_time += float(process.stdout.split('\n')[-2].replace(' ', '').split('\t')[-2])
            else:
                raise ValueError(f"Unsupported dataset: {self.dataset}")
        avg_run_time /= self.NUM_RUNS
        result = {
            'status': True,
            'runtime_secs': avg_run_time
        }
        os.system(f'rm {executable}')
        return result
    
    def __remove_dumped_arrays(self, output: str) -> str:
        regex = r"==BEGIN\s*DUMP_ARRAYS==\s*(([a-zA-Z:])*\s*)*\s*(([0-9]*\.[0-9]*)\s*)*(([a-zA-Z:])*\s*)*\s*==END\s*DUMP_ARRAYS=="
        matches = re.finditer(regex, output, re.DOTALL)
        for _, match in enumerate(matches, start=1):
            output = output[:match.start()] + output[match.end():]
        return output
    
