import os
from typing import *
from pathlib import Path
from glob import glob
from utils.polybench_constants import polybench_sizes_medium_odd
import time
import random

DATASET_PATH = Path(__file__).parent.parent.parent / 'datasets'
OPT_PATH = Path(__file__).parent.parent.parent / 'optimized_codes'

class Dataset:
    def __init__(self):
        self.files: Dict[str, str] = {}

    def get_data(self, test_name: Union[str, List[str]] = 'all') -> List[Tuple[str, str]]:
        dataset = []
        if isinstance(test_name, str):
            if test_name == 'all':
                for test_name in self.files.keys():
                    dataset.append((test_name, self.__read_original_file(test_name)))
            else:   # Single test case name given as a string
                dataset.append((test_name, self.__read_original_file(test_name)))
        elif isinstance(test_name, list):
            for name in test_name:
                dataset.append((name, self.__read_original_file(name)))
        return dataset
    
    def __read_original_file(self, test_name: str) -> str:
        with open(self.files[test_name], 'r') as file:
            return file.read()

    def get_filepath(self, test_name: str) -> str:
        return self.files[test_name]
    
    def get_file_dir(self, test_name: str) -> str:
        return os.path.dirname(self.files[test_name])
    
    def save_optimized_file(self, test_name: str, opt_code: str, experiment_name: str, dataset_name: str) -> str:
        if experiment_name.__contains__('no_llm'):
            return self.files[test_name]    # optimized code == original code
        opt_file_path = '{}/{}/{}/{}/{}.c'.format(OPT_PATH, dataset_name, experiment_name.split('/')[0], test_name, experiment_name.split('/')[1])
        os.makedirs(os.path.dirname(opt_file_path), exist_ok=True)
        with open(opt_file_path, 'w') as file:
            file.write(opt_code)
        return opt_file_path

    def get_path(self) -> str:
        pass

    def get_compilation_requirements(self, **kwargs) -> Dict:
        pass

    def get_precomputed_output_path(self, test_name: str, **kwargs) -> str:
        pass


class PolyBenchC(Dataset):
    def __init__(self):
        self.files = {
            'durbin': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/durbin/durbin.c',
            'lu': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/lu/lu.c',
            'gramschmidt': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/gramschmidt/gramschmidt.c',
            'ludcmp': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/ludcmp/ludcmp.c',
            'trisolv': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/trisolv/trisolv.c',
            'cholesky': f'{DATASET_PATH}/PolyBenchC/linear-algebra/solvers/cholesky/cholesky.c',
            'mvt': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/mvt/mvt.c',
            'doitgen': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/doitgen/doitgen.c',
            '3mm': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/3mm/3mm.c',
            '2mm': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/2mm/2mm.c',
            'bicg': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/bicg/bicg.c',
            'atax': f'{DATASET_PATH}/PolyBenchC/linear-algebra/kernels/atax/atax.c',
            'gesummv': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/gesummv/gesummv.c',
            'symm': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/symm/symm.c',
            'syr2k': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/syr2k/syr2k.c',
            'gemver': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/gemver/gemver.c',
            'syrk': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/syrk/syrk.c',
            'gemm': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/gemm/gemm.c',
            'trmm': f'{DATASET_PATH}/PolyBenchC/linear-algebra/blas/trmm/trmm.c',
            'adi': f'{DATASET_PATH}/PolyBenchC/stencils/adi/adi.c',
            'heat-3d': f'{DATASET_PATH}/PolyBenchC/stencils/heat-3d/heat-3d.c',
            'jacobi-2d': f'{DATASET_PATH}/PolyBenchC/stencils/jacobi-2d/jacobi-2d.c',
            'seidel-2d': f'{DATASET_PATH}/PolyBenchC/stencils/seidel-2d/seidel-2d.c',
            'fdtd-2d': f'{DATASET_PATH}/PolyBenchC/stencils/fdtd-2d/fdtd-2d.c',
            'jacobi-1d': f'{DATASET_PATH}/PolyBenchC/stencils/jacobi-1d/jacobi-1d.c',
            'floyd-warshall': f'{DATASET_PATH}/PolyBenchC/medley/floyd-warshall/floyd-warshall.c',
            'deriche': f'{DATASET_PATH}/PolyBenchC/medley/deriche/deriche.c',
            'nussinov': f'{DATASET_PATH}/PolyBenchC/medley/nussinov/nussinov.c',
            'correlation': f'{DATASET_PATH}/PolyBenchC/datamining/correlation/correlation.c',
            'covariance': f'{DATASET_PATH}/PolyBenchC/datamining/covariance/covariance.c'
        }

    def get_path(self) -> str:
        return f'{DATASET_PATH}/PolyBenchC/'
    
    def get_compilation_requirements(self, **kwargs) -> Dict:
        test_name = kwargs['test_name']
        mode = kwargs['mode']
        file_path = kwargs.get('file_path', self.get_filepath(test_name))
        test_size = kwargs.get('test_size', 'large')  # Default to 'large' if not specified
        requirements = {}
        requirements['includes'] = ['utilities', self.get_file_dir(test_name)]
        requirements['project_dir'] = f'{DATASET_PATH}/PolyBenchC/'
        if mode == 'compile':
            requirements['source_files'] = ['utilities/polybench.c']
            requirements['macros'] = ['POLYBENCH_TIME', 'POLYBENCH_DUMP_ARRAYS', 'STANDARD_DATASET']
            requirements['flags'] = ['-O3']
            requirements['output_file'] = file_path.replace('.c', f'_{test_size}_out')
            requirements['linker_flags'] = ['-lm']
        elif mode == 'evaluation':
            requirements['source_files'] = ['utilities/polybench.c']
            requirements['macros'] = ['POLYBENCH_TIME', 'POLYBENCH_DUMP_ARRAYS', test_size.upper() + '_DATASET']
            requirements['flags'] = ['-O3']
            requirements['output_file'] = file_path.replace('.c', f'_{test_size}_{int(time.time()) + random.randint(1e4, 1e8)}_out')
            requirements['linker_flags'] = ['-lm']
            if 'sanitize' in test_size:
                # Use a small, predefined set of array sizes (as used in the CBMCVerifier) instead of sizes defined in the header files
                data_sizes = polybench_sizes_medium_odd[test_name]
                data_size_macros = [item for var, size in data_sizes for item in [f'{var}={size}']]  # eg: ['M=5', 'N=7']
                requirements['macros'] = ['POLYBENCH_TIME', 'POLYBENCH_DUMP_ARRAYS'] + data_size_macros
                if test_size == 'sanitize_bounds':
                    # -Og adds debug info to binaries, so sanitize reports will have correct line numbers
                    # Note: we disable leak detection, because the original heat-3d kernel is flagged by it
                    requirements['flags'] = ['-Og', '-fsanitize=address', '-fno-sanitize=leak']
                elif test_size == 'sanitize_uninitialized':
                    requirements['flags'] = ['-Og', '-fsanitize=memory']

        elif mode == 'syntax check':
            requirements['flags'] = ['-fsyntax-only']
        return requirements
    
    def __str__(self):
        return "PolyBenchC"
    
    def get_precomputed_output_path(self, test_name: str, **kwargs) -> str:
        return self.files[test_name].replace('.c', '_{}_output.txt'.format(kwargs['test_size']))


class TSVC(Dataset):
    def __init__(self):
        self.files = {
            file.split('/')[-1].replace('.c', '') : file
            for file in sorted(glob(f"{DATASET_PATH}/TSVC/src/tsvc_functions/*.c")) if not (file.endswith('common.c') or file.endswith('dummy.c'))
        }

    def get_path(self) -> str:
        return f'{DATASET_PATH}/TSVC/src/tsvc_functions/'

    def get_compilation_requirements(self, **kwargs) -> Dict:
        test_name = kwargs['test_name']
        mode = kwargs['mode']
        file_path = kwargs.get('file_path', self.get_filepath(test_name))
        requirements = {}
        requirements['project_dir'] = f'{DATASET_PATH}/TSVC/src/tsvc_functions/'
        if mode != 'syntax check':
            requirements['source_files'] = ['dummy.c', 'common.c']
            requirements['flags'] = ['-O3', '-mavx', '-mfma']
            requirements['output_file'] = file_path.replace('.c', f'_{int(time.time()) + random.randint(1e4, 1e8)}_out')
            requirements['linker_flags'] = ['-lm']
        elif mode == 'syntax check':
            requirements['flags'] = ['-fsyntax-only']
        return requirements

    def __str__(self):
        return "TSVC"
    
    def get_precomputed_output_path(self, test_name: str, **kwargs) -> str:
        return self.files[test_name].replace('.c', '_output.txt')
    
class Triton(Dataset):
    def __init__(self):
        self.files = {
            'add': f'{DATASET_PATH}/Triton_kernels/01-vector-add/01-vector-add-kernel.py',
            'fused-softmax': f'{DATASET_PATH}/Triton_kernels/02-fused-softmax/02-fused-softmax-kernel.py',
            'matrix-multiplication': f'{DATASET_PATH}/Triton_kernels/03-matrix-multiplication/03-matrix-multiplication-kernel.py',
            'layer-norm-fwd': f'{DATASET_PATH}/Triton_kernels/05-layer-norm/05-layer-norm-kernel.py',
            'asin': f'{DATASET_PATH}/Triton_kernels/07-extern-functions/07-extern-functions-kernel.py',
            'conv2d': f'{DATASET_PATH}/Triton_kernels/11-conv2d/11-conv2d-kernel.py',
        }
    
    def save_optimized_file(self, test_name: str, opt_code: str, experiment_name: str, dataset_name: str) -> str:
        if experiment_name.__contains__('no_llm'):
            return self.files[test_name] 
        opt_file_path = '{}/{}/{}/{}/{}.cce'.format(OPT_PATH, dataset_name, experiment_name.split('/')[0], test_name, experiment_name.split('/')[1])
        os.makedirs(os.path.dirname(opt_file_path), exist_ok=True)
        with open(opt_file_path, 'w') as file:
            file.write(opt_code)
        return opt_file_path

    def get_path(self) -> str:
        return f'{DATASET_PATH}/Triton_kernels/'
    
    def __str__(self):
        return "Triton_kernels"
    
    def get_compilation_requirements(self, **kwargs) -> Dict:
        requirements = {}
        requirements['project_dir'] = f'{DATASET_PATH}/Triton_kernels/'
        requirements['includes'] = ['/usr/include/c++/12', '/usr/include/x86_64-linux-gnu/c++/12']
        requirements['flags'] = ['-c', '--cce-aicore-only', '-O2', '-std=c++17',
                                '--cce-aicore-arch=dav-m300', '-mllvm', '-cce-aicore-function-stack-size=16000',
                                '-mllvm', '-cce-aicore-fp-ceiling=2', '-mllvm', '-cce-aicore-record-overflow=false',
                                '--cce-auto-sync', '-mllvm', '-api-deps-filter']

        return requirements
