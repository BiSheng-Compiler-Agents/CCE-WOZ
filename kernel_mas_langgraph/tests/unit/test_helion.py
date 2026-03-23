from kernel_mas_langgraph.src.utils import Helion, check_env
from kernel_mas_langgraph import DATASET_PATH
import os
import pytest
import shutil
import tempfile
from pathlib import Path

@pytest.fixture(autouse=True, scope='module')
def check():
    check_env()


@pytest.fixture
def sample_helion_data1():
    # Test if there are errors when non constexpr vars are passed after constexpr vars  
    code = '''
import helion 
import helion.language as hl
import torch

@helion.kernel(config=helion.Config(block_sizes=[1]))
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: hl.constexpr,
                   num_stages: hl.constexpr):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # For simplicity, we'll assume row-wise processing
        # Load data for this row using direct tensor access
        input_row = input_ptr[row_idx.index, :]

        # Compute softmax manually - this is simplified but functional
        # Find maximum value for numerical stability
        max_val = torch.amax(input_row, dim=1, keepdim=True)

        # Subtract max for stability
        stable_vals = input_row - max_val

        # Exponentiate
        exp_vals = torch.exp(stable_vals)

        # Sum for normalization
        exp_sum = torch.sum(exp_vals, dim=1, keepdim=True)

        # Final softmax
        softmax_vals = exp_vals / exp_sum

        # Store result
        output_ptr[row_idx.index, :] = softmax_vals

def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: hl.constexpr,
               num_stages: hl.constexpr):
    softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)
'''

    flags = {
        "print_output_code": True,
        "force_autotune": True,
        "autotune_effort": 'full',
        "static_shapes": False,
    }
    kernel_path = 'Triton_kernels/fused_softmax/fused_softmax_kernel.py'
    experiment = 'test'

    return {'code': code, 'kernel_path': kernel_path, 'experiment': experiment, 'flags': flags}


def test_helion1(sample_helion_data1):
    # Helion chnages host code so copy the original files
    kernel_dir = os.path.dirname(sample_helion_data1['kernel_path'])
    basename = os.path.basename(sample_helion_data1['kernel_path'])
    original_path = os.path.join(DATASET_PATH, kernel_dir)
    temp_path = tempfile.mkdtemp(prefix="test_helion_", dir=DATASET_PATH)
    shutil.copytree(original_path, temp_path, dirs_exist_ok=True)
    sample_helion_data1['kernel_path'] = os.path.join(Path(temp_path).relative_to(DATASET_PATH),
                                                      basename)
    helion = Helion(
        sample_helion_data1['kernel_path'],
        sample_helion_data1['experiment'],
        sample_helion_data1['flags'])
    try:
        _ = helion.optimize(sample_helion_data1['code'])
    finally:
        shutil.rmtree(temp_path)
