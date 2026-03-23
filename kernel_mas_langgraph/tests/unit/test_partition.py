from kernel_mas_langgraph.src.tools import PartitionTool, TSPTool
from kernel_mas_langgraph.src.utils import check_env
import os
import pytest

@pytest.fixture(autouse=True, scope='module')
def check():
    check_env()

@pytest.fixture
def tsp():
    partitioner = TSPTool(
        language='python',
        partition_type="maxsize",
        query_type="function.body",
        kernel_path='test/test_kernel.py',
        max_length=500,
        experiment='test'
        )

    return partitioner

@pytest.fixture
def ccec():
    cce_flags = {
            "compiler_flags": [
                "-c",
                "--cce-aicore-only",
                "-O0",
                "-std=c++17",
                "--cce-aicore-arch=dav-m300",
                "-mllvm",
                "-cce-aicore-function-stack-size=16000",
                "-mllvm",
                "-cce-aicore-fp-ceiling=2",
                "-mllvm",
                "-cce-aicore-record-overflow=false",
                "--cce-auto-sync",
                "-mllvm",
                "-api-deps-filter"
            ],
            "includes": [
                "/usr/include/c++/12",
                "/usr/include/x86_64-linux-gnu/c++/12"
            ],
            "custom_includes": [
                "scalar_cce_kernels/expf.cce"
            ]
    }
    partitioner = PartitionTool(
        compiler_options=cce_flags,
        cover_mode='max',
        kfold=1,
        kernel_path='test/test_kernel.py',
        min_size=-1,
        experiment='test'
        )

    return partitioner

@pytest.fixture
def sample_triton_data1():
    # Test if there are errors when non constexpr vars are passed after constexpr vars  
    code = '''
import triton
import triton.language as tl

@triton.jit
def _helion_softmax_kernel(
    input_ptr, 
    output_ptr, 
    input_ptr_size_1, 
    output_ptr_size_0, 
    output_ptr_size_1,
    input_ptr_stride_0, 
    input_ptr_stride_1, 
    output_ptr_stride_0, 
    output_ptr_stride_1,
    _RDIM_SIZE_1: tl.constexpr
):
    # Get the row index
    pid_0 = tl.program_id(0)
    
    # Calculate row offsets
    offset_0 = pid_0
    indices_0 = offset_0 + tl.zeros([1], tl.int32)
    indices_1 = tl.arange(0, _RDIM_SIZE_1).to(tl.int32)
    mask_1 = indices_1 < input_ptr_size_1
    
    # Load the row data
    row = tl.load(input_ptr + (indices_0[:, None] * input_ptr_stride_0 + indices_1[None, :] * input_ptr_stride_1), 
                  mask_1[None, :], 
                  other=0, 
                  eviction_policy='evict_first')
    
    # Compute max value for numerical stability
    _mask_to = tl.where(tl.broadcast_to(mask_1[None, :], [1, _RDIM_SIZE_1]), row, tl.full([], float('-inf'), tl.float32))
    amax = tl.cast(tl.reshape(tl.max(_mask_to, 1), [1, 1]), tl.float32)
    v_0 = row - amax
    
    # Compute exp of centered values (using Triton's native exp instead of libdevice)
    v_1 = tl.exp(v_0)
    
    # Compute sum of exponentials
    _mask_to_1 = tl.where(tl.broadcast_to(mask_1[None, :], [1, _RDIM_SIZE_1]), v_1, tl.full([], 0, tl.float32))
    denominator = tl.cast(tl.reshape(tl.sum(_mask_to_1, 1), [1, 1]), tl.float32)
    
    # Compute softmax
    v_2 = v_1 / denominator
    
    # Store result using block pointer
    tl.store(tl.make_block_ptr(output_ptr, [output_ptr_size_0, output_ptr_size_1], [output_ptr_stride_0, output_ptr_stride_1], [offset_0, 0], [1, _RDIM_SIZE_1], [1, 0]), 
             tl.cast(v_2, tl.float32), 
             boundary_check=[0, 1])
 
'''
    return code


@pytest.fixture
def sample_cce_data1():
    # Test if the following kernel compiles with ccec
    code = '''
extern "C" __global__ [aicore] void softmax_kernel(
    __gm__ float* output_ptr,
    __gm__ float* input_ptr,
    uint64_t n_rows,
    uint64_t n_cols
) {
    // Get the current block index (program ID)
    uint64_t row_start = get_block_idx();
    uint64_t row_step = get_block_num();
    
    // Process rows in a grid-stride loop
    for (uint64_t row_idx = row_start; row_idx < n_rows; row_idx += row_step) {
        // Calculate the starting pointer for the current row
        uint64_t row_start_ptr = row_idx * n_cols;
        
        // Allocate unified buffers with dynamic sizing
        __ubuf__ float* row_ub = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* row_minus_max_ub = (__ubuf__ float*)get_imm(1 * n_cols * sizeof(float));
        __ubuf__ float* numerator_ub = (__ubuf__ float*)get_imm(2 * n_cols * sizeof(float));
        __ubuf__ float* softmax_output_ub = (__ubuf__ float*)get_imm(3 * n_cols * sizeof(float));
        
        // Load input data directly into unified buffer
        uint64_t elements_to_load = n_cols;
        
        // Load input data into unified buffer
        for (uint64_t i = 0; i < elements_to_load; i++) {
            row_ub[i] = input_ptr[row_start_ptr + i];
        }
        
        // Fill remaining elements with -inf if needed (shouldn't be needed since we're using n_cols)
        for (uint64_t i = elements_to_load; i < n_cols; i++) {
            row_ub[i] = -3.402823e38f; // -inf
        }
        
        // Find maximum value in the row
        float max_val = row_ub[0];
        for (uint64_t i = 1; i < n_cols; i++) {
            if (row_ub[i] > max_val) {
                max_val = row_ub[i];
            }
        }
        
        // Subtract maximum from all elements
        for (uint64_t i = 0; i < n_cols; i++) {
            row_minus_max_ub[i] = row_ub[i] - max_val;
        }
        
        // Compute numerator (exp of row_minus_max)
        for (uint64_t i = 0; i < n_cols; i++) {
            numerator_ub[i] = scalar_expf(row_minus_max_ub[i]);
        }
        
        // Compute sum of numerator (denominator)
        float sum_val = 0.0f;
        for (uint64_t i = 0; i < n_cols; i++) {
            sum_val += numerator_ub[i];
        }
        
        // Compute softmax output (numerator / denominator)
        for (uint64_t i = 0; i < n_cols; i++) {
            softmax_output_ub[i] = numerator_ub[i] / sum_val;
        }
        
        // Copy output back to global memory
        uint64_t output_row_start_ptr = row_idx * n_cols;
        
        // Store the result
        for (uint64_t i = 0; i < n_cols; i++) {
            output_ptr[output_row_start_ptr + i] = softmax_output_ub[i];
        }
    }
}
'''

    return code

def test_ccec1(sample_cce_data1, ccec):
    status, message = ccec.run(sample_cce_data1, agent='optimizer_manager')
    
    assert status, message

def test_tsp1(sample_triton_data1, tsp):
    status, message = tsp.run(sample_triton_data1, agent='translator_manager')
    
    assert status, message    

