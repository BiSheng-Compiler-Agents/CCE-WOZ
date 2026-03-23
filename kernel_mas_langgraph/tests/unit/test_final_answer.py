from kernel_mas_langgraph.src.tools import HelionFinalAnswerTool, TritonFinalAnswerTool, CCEFinalAnswerTool
from kernel_mas_langgraph.src.utils import check_env
import os
import pytest

@pytest.fixture(autouse=True, scope='module')
def check():
    check_env()

@pytest.fixture
def triton_verifier():
    bishengir_flags = {
        "flags": [
            "-enable-lir-compile=false",
            "-pure-simt=true",
            "-target=Ascend910_9589",
            "--enable-triton-ir-compile",
            "--num-warps=32",
            "--threads-per-warp=32"
        ]
    }
    verifier  = TritonFinalAnswerTool(experiment='test',
                                      kernel_path='Triton_kernels/fused_softmax/fused_softmax_kernel.py',
                                      bishengir_flags=bishengir_flags)

    return verifier

@pytest.fixture
def cce_verifier():
    cce_flags = {
        "compiler_flags": [
            "-v",
            "-c",
            "--cce-aicore-only",
            "-O2",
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
            "-api-deps-filter"],
        "includes": [
            "/usr/include/c++/12",
            "/usr/include/x86_64-linux-gnu/c++/12"],
    }
    gpp_flags = {
            "compiler_flags": ["-O2"],
            "includes": [
                "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include",
                "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/runtime",
                "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/include/experiment/msprof"
            ],
            "lib_paths": [
                "/home/HwHiAiUser/cann_install/CANN-7.3/runtime/lib64",
                "/home/HwHiAiUser/cann_install/CANN7.3/aarch64-linux/devlib/linux/aarch64",
                "/home/HwHiAiUser/cann_install/CANN-7.3/aarch64-linux/lib64/"
            ],
            "libs": ["-lerror_manager", "-lascend_trace", "-lruntime", "-lascendcl", "-lacl_op_compiler"]
    }
    verifier = CCEFinalAnswerTool(cce_flags=cce_flags,
                                  gpp_flags=gpp_flags,
                                  experiment='test', 
                                  kernel_path='Triton_kernels/fused_softmax/fused_softmax_kernel.py')

    return verifier

@pytest.fixture
def helion_verifier():
    verifier = HelionFinalAnswerTool(experiment='test', 
                                     kernel_path='Triton_kernels/fused_softmax/fused_softmax_kernel.py')

    return verifier

@pytest.fixture
def sample_triton_data1():
    # Check if everything is correct when kernel is correct
    code = r'''
import triton 
import triton.language as tl
from torch._inductor.runtime.triton_compat import libdevice

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):
    softmax_kernel[(n_rows,)](output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)

'''
    return code

@pytest.fixture
def sample_triton_data2():
    # Check if compilation errors are detected
    code = r'''
import triton 
import triton.language as tl
from torch._inductor.runtime.triton_compat import libdevice

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):
    softmax_kernel[(n_rows,)](output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)

'''
    return code

@pytest.fixture
def sample_triton_data3():
    # Check if output mismatches can be detected
    code = r'''
import triton 
import triton.language as tl
from torch._inductor.runtime.triton_compat import libdevice

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf')) * 0.0
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):
    softmax_kernel[(n_rows,)](output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)

'''
    return code


@pytest.fixture
def sample_helion_data1():
    # Check if everything is correct when kernel is correct
    code = r'''
import helion
import helion.language as hl
import torch

@helion.kernel(
    config=helion.Config(block_sizes=[128]),  # Tiling over rows
    static_shapes=True,
)
def softmax_kernel(
    output_ptr, 
    input_ptr, 
    input_row_stride, 
    output_row_stride, 
    n_rows, 
    n_cols, 
    BLOCK_SIZE: hl.constexpr,
    num_stages: hl.constexpr
):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # Directly access the row data using tensor indexing
        # The row is accessed through the tensor view
        row = input_ptr[row_idx, :]

        # Compute max value for numerical stability using torch.amax
        row_max = torch.amax(row, dim=1, keepdim=True)
        row_minus_max = row - row_max
        
        # Apply exponential
        numerator = torch.exp(row_minus_max)
        
        # Compute sum of exponentials using torch.sum
        denominator = torch.sum(numerator, dim=1, keepdim=True)
        
        # Compute softmax output
        softmax_output = numerator / denominator
        
        # Store output
        output_ptr[row_idx, :] = softmax_output


def run_kernel(output_ptr, 
               input_ptr, 
               input_row_stride, 
               output_row_stride, 
               n_rows, 
               n_cols, 
               BLOCK_SIZE, 
               num_stages):
    softmax_kernel(output_ptr, 
                   input_ptr, 
                   input_row_stride, 
                   output_row_stride, 
                   n_rows, 
                   n_cols, 
                   BLOCK_SIZE, 
                   num_stages)
'''
    return code

@pytest.fixture
def sample_helion_data2():
    # Check if compilation errors can be detected
    code = r'''
import helion
import helion.language as hl
import torch

@helion.kernel(
    config=helion.Config(block_sizes=[128]),  # Tiling over rows
    static_shapes=True,
)
def softmax_kernel(
    output_ptr, 
    input_ptr, 
    input_row_stride, 
    output_row_stride, 
    n_rows, 
    n_cols, 
    BLOCK_SIZE: hl.constexpr,
    num_stages: hl.constexpr
):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # Directly access the row data using tensor indexing
        # The row is accessed through the tensor view
        row = input_ptr[row_idx, :]
        
        # Apply exponential
        numerator = torch.exp(row_minus_max)
        
        # Compute sum of exponentials using torch.sum
        denominator = torch.sum(numerator, dim=1, keepdim=True)
        
        # Compute softmax output
        softmax_output = numerator / denominator
        
        # Store output
        output_ptr[row_idx, :] = softmax_output


def run_kernel(output_ptr, 
               input_ptr, 
               input_row_stride, 
               output_row_stride, 
               n_rows, 
               n_cols, 
               BLOCK_SIZE, 
               num_stages):
    softmax_kernel(output_ptr, 
                   input_ptr, 
                   input_row_stride, 
                   output_row_stride, 
                   n_rows, 
                   n_cols, 
                   BLOCK_SIZE, 
                   num_stages)
'''
    return code

@pytest.fixture
def sample_helion_data3():
    # Check if output mismatches can be detected
    code = r'''
import helion
import helion.language as hl
import torch

@helion.kernel(
    config=helion.Config(block_sizes=[128]),  # Tiling over rows
    static_shapes=True,
)
def softmax_kernel(
    output_ptr, 
    input_ptr, 
    input_row_stride, 
    output_row_stride, 
    n_rows, 
    n_cols, 
    BLOCK_SIZE: hl.constexpr,
    num_stages: hl.constexpr
):
    # Process each row
    for row_idx in hl.tile(n_rows):
        # Directly access the row data using tensor indexing
        # The row is accessed through the tensor view
        row = input_ptr[row_idx, :] * 0.0

        # Compute max value for numerical stability using torch.amax
        row_max = torch.amax(row, dim=1, keepdim=True)
        row_minus_max = row - row_max
        
        # Apply exponential
        numerator = torch.exp(row_minus_max)
        
        # Compute sum of exponentials using torch.sum
        denominator = torch.sum(numerator, dim=1, keepdim=True)
        
        # Compute softmax output
        softmax_output = numerator / denominator
        
        # Store output
        output_ptr[row_idx, :] = softmax_output


def run_kernel(output_ptr, 
               input_ptr, 
               input_row_stride, 
               output_row_stride, 
               n_rows, 
               n_cols, 
               BLOCK_SIZE, 
               num_stages):
    softmax_kernel(output_ptr, 
                   input_ptr, 
                   input_row_stride, 
                   output_row_stride, 
                   n_rows, 
                   n_cols, 
                   BLOCK_SIZE, 
                   num_stages)
'''
    return code


@pytest.fixture
def sample_cce_data1():
    # Check if both codes compile and kernel output is correct
    code = r'''
// Define the vector length constants as required
#define VL_t (256/sizeof(float))

extern "C" __global__ [aicore] void softmax_kernel(
    __gm__ float* output_ptr,
    __gm__ float* input_ptr,
    uint64_t input_row_stride,
    uint64_t output_row_stride,
    uint64_t n_rows,
    uint64_t n_cols,
    uint64_t BLOCK_SIZE, 
    uint64_t num_stages
) {
    uint64_t row_start = get_block_idx();
    uint64_t row_step = get_block_num();
    
    // Process rows in the range
    for (uint64_t row_idx = row_start; row_idx < n_rows; row_idx += row_step) {
        // Calculate the starting pointer for the current row
        uint64_t row_start_ptr = row_idx * n_cols;
        
        // Create unified buffers for all operations
        __ubuf__ float* row_data = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* row_minus_max = (__ubuf__ float*)get_imm(1 * n_cols * sizeof(float));
        __ubuf__ float* numerator = (__ubuf__ float*)get_imm(2 * n_cols * sizeof(float));
        __ubuf__ float* softmax_output = (__ubuf__ float*)get_imm(3 * n_cols * sizeof(float));
        __ubuf__ float* max_val = (__ubuf__ float*)get_imm(4 * n_cols * sizeof(float));
        __ubuf__ float* sum_val = (__ubuf__ float*)get_imm(5 * n_cols * sizeof(float));
        
        // Load data into unified buffer
        copy_gm_to_ubuf(row_data, input_ptr + row_start_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            
            // Initialize max value to negative infinity
            vector_f32 max_vec;
            vbr(max_vec, -3.4028238f);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min((uint64_t)VL_t, (uint64_t)(n_cols - i * VL_t));
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 temp_vec;
                vlds(temp_vec, row_data, i * VL_t, NORM);
                vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
            }
            
            // Reduce to single max value
            vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
            
            // Store the result
            vsts(max_vec, max_val, 0, NORM_B32, pred_all);
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Subtract maximum from each element
        __VEC_SCOPE__ {
            // Load max_val into a vector using vbr
            vector_f32 max_val_vec;
            vbr(max_val_vec, max_val[0]);
            
            // Process in chunks of VL_t elements
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pset_b32(PAT_ALL) : plt_b32(elements_to_process, POST_UPDATE);
                
                // Load row_data elements
                vector_f32 data_vec;
                vlds(data_vec, row_data, i * VL_t, NORM);
                
                // Perform vector subtraction
                vector_f32 result_vec;
                vsub(result_vec, data_vec, max_val_vec, pred);
                
                // Store result
                vsts(result_vec, row_minus_max, i * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute exponential of each element
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t j = 0; j < loop_count; ++j) {
                uint32_t elements_to_process = min(VL_t, n_cols - j * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_input;
                vector_f32 vreg_output;
                
                vlds(vreg_input, row_minus_max, j * VL_t, NORM);
                vexp(vreg_output, vreg_input, pred, MODE_ZEROING);
                vsts(vreg_output, numerator, j * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute sum of exponentials
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 sum_reg;
            vbr(sum_reg, 0.0f);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 data_reg;
                vlds(data_reg, numerator, i * VL_t, NORM);
                vadd(sum_reg, sum_reg, data_reg, pred, MODE_ZEROING);
            }
            
            // Reduce to single value
            vcadd(sum_reg, sum_reg, pred_all, MODE_ZEROING);
            
            // Store the result to unified buffer
            vsts(sum_reg, sum_val, 0, NORM_B32, pred_all);
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute softmax output
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 vreg_sum;
            vbr(vreg_sum, sum_val[0]);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_numerator;
                vlds(vreg_numerator, numerator, i * VL_t, NORM);
                vdiv(vreg_numerator, vreg_numerator, vreg_sum, pred, MODE_ZEROING);
                vsts(vreg_numerator, softmax_output, i * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Store result back to global memory
        copy_ubuf_to_gm(output_ptr + row_start_ptr, softmax_output, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    }
}
'''
    return code


@pytest.fixture
def sample_cce_data2():
    # Check if compilation errors can be detected
    code = r'''
// Define the vector length constants as required
#define VL_t (256/sizeof(float))

extern "C" __global__ [aicore] void softmax_kernel(
    __gm__ float* output_ptr,
    __gm__ float* input_ptr,
    uint64_t input_row_stride,
    uint64_t output_row_stride,
    uint64_t n_rows,
    uint64_t n_cols,
    uint64_t BLOCK_SIZE, 
    uint64_t num_stages
) {
    uint64_t row_start = get_block_idx();
    uint64_t row_step = get_block_num();
    
    // Process rows in the range
    for (uint64_t row_idx = row_start; row_idx < n_rows; row_idx += row_step) {
        // Calculate the starting pointer for the current row
        uint64_t row_start_ptr = row_idx * n_cols;
        
        // Create unified buffers for all operations
        __ubuf__ float* row_data = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* row_minus_max = (__ubuf__ float*)get_imm(1 * n_cols * sizeof(float));
        __ubuf__ float* numerator = (__ubuf__ float*)get_imm(2 * n_cols * sizeof(float));
        __ubuf__ float* softmax_output = (__ubuf__ float*)get_imm(3 * n_cols * sizeof(float));
        __ubuf__ float* max_val = (__ubuf__ float*)get_imm(4 * n_cols * sizeof(float));
        __ubuf__ float* sum_val = (__ubuf__ float*)get_imm(5 * n_cols * sizeof(float));
        
        // Load data into unified buffer
        copy_gm_to_ubuf(input_ptr + row_start_ptr, row_data, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            
            // Initialize max value to negative infinity
            vector_f32 max_vec;
            vbr(max_vec, -3.4028238f);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min((uint64_t)VL_t, (uint64_t)(n_cols - i * VL_t));
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 temp_vec;
                vlds(temp_vec, row_data, i * VL_t, NORM);
                vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
            }
            
            // Reduce to single max value
            vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
            
            // Store the result
            vsts(max_vec, max_val, 0, NORM_B32, pred_all);
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Subtract maximum from each element
        __VEC_SCOPE__ {
            // Load max_val into a vector using vbr
            vector_f32 max_val_vec;
            vbr(max_val_vec, max_val[0]);
            
            // Process in chunks of VL_t elements
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pset_b32(PAT_ALL) : plt_b32(elements_to_process, POST_UPDATE);
                
                // Load row_data elements
                vector_f32 data_vec;
                vlds(data_vec, row_data, i * VL_t, NORM);
                
                // Perform vector subtraction
                vector_f32 result_vec;
                vsub(result_vec, data_vec, max_val_vec, pred);
                
                // Store result
                vsts(result_vec, row_minus_max, i * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute exponential of each element
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t j = 0; j < loop_count; ++j) {
                uint32_t elements_to_process = min(VL_t, n_cols - j * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_input;
                vector_f32 vreg_output;
                
                vlds(vreg_input, row_minus_max, j * VL_t, NORM);
                vexp(vreg_output, vreg_input, pred, MODE_ZEROING);
                vsts(vreg_output, numerator, j * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute sum of exponentials
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 sum_reg;
            vbr(sum_reg, 0.0f);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 data_reg;
                vlds(data_reg, numerator, i * VL_t, NORM);
                vadd(sum_reg, sum_reg, data_reg, pred, MODE_ZEROING);
            }
            
            // Reduce to single value
            vcadd(sum_reg, sum_reg, pred_all, MODE_ZEROING);
            
            // Store the result to unified buffer
            vsts(sum_reg, sum_val, 0, NORM_B32, pred_all);
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute softmax output
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 vreg_sum;
            vbr(vreg_sum, sum_val[0]);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_numerator;
                vlds(vreg_numerator, numerator, i * VL_t, NORM);
                vdiv(vreg_numerator, vreg_numerator, vreg_sum, pred, MODE_ZEROING);
                vsts(vreg_numerator, softmax_output, i * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Store result back to global memory
        copy_ubuf_to_gm(output_ptr + row_start_ptr, softmax_output, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    }
}
'''
    return code

@pytest.fixture
def sample_cce_data3():
    # Check if output mimsatches can be detected
    code = r'''
// Define the vector length constants as required
#define VL_t (256/sizeof(float))

extern "C" __global__ [aicore] void softmax_kernel(
    __gm__ float* output_ptr,
    __gm__ float* input_ptr,
    uint64_t input_row_stride,
    uint64_t output_row_stride,
    uint64_t n_rows,
    uint64_t n_cols,
    uint64_t BLOCK_SIZE, 
    uint64_t num_stages
) {
    uint64_t row_start = get_block_idx();
    uint64_t row_step = get_block_num();
    
    // Process rows in the range
    for (uint64_t row_idx = row_start; row_idx < n_rows; row_idx += row_step) {
        // Calculate the starting pointer for the current row
        uint64_t row_start_ptr = row_idx * n_cols;
        
        // Create unified buffers for all operations
        __ubuf__ float* row_data = (__ubuf__ float*)get_imm(0);
        __ubuf__ float* row_minus_max = (__ubuf__ float*)get_imm(1 * n_cols * sizeof(float));
        __ubuf__ float* numerator = (__ubuf__ float*)get_imm(2 * n_cols * sizeof(float));
        __ubuf__ float* softmax_output = (__ubuf__ float*)get_imm(3 * n_cols * sizeof(float));
        __ubuf__ float* max_val = (__ubuf__ float*)get_imm(4 * n_cols * sizeof(float));
        __ubuf__ float* sum_val = (__ubuf__ float*)get_imm(5 * n_cols * sizeof(float));
        
        // Load data into unified buffer
        copy_gm_to_ubuf(row_data, input_ptr + row_start_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        
        // Compute exponential of each element
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t j = 0; j < loop_count; ++j) {
                uint32_t elements_to_process = min(VL_t, n_cols - j * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_input;
                vector_f32 vreg_output;
                
                vlds(vreg_input, row_minus_max, j * VL_t, NORM);
                vexp(vreg_output, vreg_input, pred, MODE_ZEROING);
                vsts(vreg_output, numerator, j * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute sum of exponentials
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 sum_reg;
            vbr(sum_reg, 0.0f);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 data_reg;
                vlds(data_reg, numerator, i * VL_t, NORM);
                vadd(sum_reg, sum_reg, data_reg, pred, MODE_ZEROING);
            }
            
            // Reduce to single value
            vcadd(sum_reg, sum_reg, pred_all, MODE_ZEROING);
            
            // Store the result to unified buffer
            vsts(sum_reg, sum_val, 0, NORM_B32, pred_all);
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Compute softmax output
        __VEC_SCOPE__ {
            vector_bool pred_all = pset_b32(PAT_ALL);
            vector_f32 vreg_sum;
            vbr(vreg_sum, sum_val[0]);
            
            uint16_t loop_count = (n_cols + VL_t - 1) / VL_t;
            for (uint16_t i = 0; i < loop_count; ++i) {
                uint32_t elements_to_process = min(VL_t, n_cols - i * VL_t);
                vector_bool pred = (elements_to_process == VL_t) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
                
                vector_f32 vreg_numerator;
                vlds(vreg_numerator, numerator, i * VL_t, NORM);
                vdiv(vreg_numerator, vreg_numerator, vreg_sum, pred, MODE_ZEROING);
                vsts(vreg_numerator, softmax_output, i * VL_t, NORM_B32, pred);
            }
        }
        
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        
        // Store result back to global memory
        copy_ubuf_to_gm(output_ptr + row_start_ptr, softmax_output, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    }
}
'''
    return code

def test_cce1(sample_cce_data1, cce_verifier):
    status, message = cce_verifier.verify(sample_cce_data1, partition_number=0, agent='optimizer')
    
    assert status, message

def test_cce2(sample_cce_data2, cce_verifier):
    status, _ = cce_verifier.verify(sample_cce_data2, partition_number=0, agent='optimizer')
    
    assert not status

def test_cce3(sample_cce_data3, cce_verifier):
    status, _ = cce_verifier.verify(sample_cce_data3, partition_number=0, agent='optimizer')
    
    assert not status

def test_triton1(sample_triton_data1, triton_verifier):
    status, message = triton_verifier.verify(sample_triton_data1, partition_number=0, agent='optimizer')
    
    assert status, message

def test_triton2(sample_triton_data2, triton_verifier):
    status, _ = triton_verifier.verify(sample_triton_data2, partition_number=0, agent='optimizer')
    
    assert not status

def test_triton3(sample_triton_data3, triton_verifier):
    status, _ = triton_verifier.verify(sample_triton_data3, partition_number=0, agent='optimizer')
    
    assert not status

def test_helion1(sample_helion_data1, helion_verifier):
    status, message = helion_verifier.verify(sample_helion_data1, partition_number=0, agent='translator')
    
    assert status, message

def test_helion2(sample_helion_data2, helion_verifier):
    status, _ = helion_verifier.verify(sample_helion_data2, partition_number=0, agent='translator')
    
    assert not status

def test_helion3(sample_helion_data3, helion_verifier):
    status, _ = helion_verifier.verify(sample_helion_data3, partition_number=0, agent='translator')
    
    assert not status