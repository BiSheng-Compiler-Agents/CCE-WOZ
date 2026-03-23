from kernel_mas_langgraph.src.tools import TritonCorrectnessTool, CCECorrectnessTool
from kernel_mas_langgraph.src.utils import check_env
import os
import pytest

@pytest.fixture(autouse=True, scope='module')
def check():
    check_env()

@pytest.fixture
def triton_verifier():
    verifier  = TritonCorrectnessTool(experiment='test', kernel_path='test/test_kernel.py')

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
    verifier = CCECorrectnessTool(cce_flags=cce_flags,
                                  gpp_flags=gpp_flags,
                                  experiment='test', 
                                  kernel_path='test/test_kernel.py')

    return verifier

@pytest.fixture
def sample_triton_data1():
    # Test if the following kernel and host code run without a problem
    host_code = r'''
import torch
import triton
import triton.language as tl
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def initialize():
    input_ptr = torch.randn(512, 256, device=DEVICE)
    n_rows, n_cols = input_ptr.shape
    output_ptr = torch.empty_like(input_ptr)
    input_row_stride = input_ptr.stride(0)
    output_row_stride = output_ptr.stride(0)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_stages = 4

    return output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages

def cpu_reference(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):

    output_ptr[:] = torch.softmax(input_ptr, axis=1)
'''

    triton_code = r'''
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
    return {'host_code': host_code, 'triton_code': triton_code}


@pytest.fixture
def sample_triton_data2():
    # Test if the wrong returned variables in initialize function can be detected
    host_code = r'''
import torch
import triton
import triton.language as tl
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def initialize():
    input_ptr = torch.randn(512, 256, device=DEVICE)
    n_rows, n_cols = input_ptr.shape
    output_ptr = torch.empty_like(input_ptr)
    input_row_stride = input_ptr.stride(0)
    output_row_stride = output_ptr.stride(0)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_stages = 4

    return output, input_ptr, input.stride(1), output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages

def cpu_reference(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):

    output_ptr[:] = torch.softmax(input_ptr, axis=1)
'''

    triton_code = r'''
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
    return {'host_code': host_code, 'triton_code': triton_code}

@pytest.fixture
def sample_triton_data3():
    # Test if cpu_refernece function has correct arguments
    host_code = r'''
import torch
import triton
import triton.language as tl
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def initialize():
    input_ptr = torch.randn(512, 256, device=DEVICE)
    n_rows, n_cols = input_ptr.shape
    output_ptr = torch.empty_like(input_ptr)
    input_row_stride = input_ptr.stride(0)
    output_row_stride = output_ptr.stride(0)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_stages = 4

    return output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages

def cpu_reference(input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):

    output_ptr[:] = torch.softmax(input_ptr, axis=1)
'''

    triton_code = r'''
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
    return {'host_code': host_code, 'triton_code': triton_code}


@pytest.fixture
def sample_triton_data4():
    # Test if output mismatches are detected
    host_code = r'''
import torch
import triton
import triton.language as tl
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def initialize():
    input_ptr = torch.randn(512, 256, device=DEVICE)
    n_rows, n_cols = input_ptr.shape
    output_ptr = torch.empty_like(input_ptr)
    input_row_stride = input_ptr.stride(0)
    output_row_stride = output_ptr.stride(0)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_stages = 4

    return output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages

def cpu_reference(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):

    output_ptr[:] = torch.softmax(input_ptr, axis=1)
'''

    triton_code = r'''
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
        softmax_output = numerator / denominator + 1
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


def run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):
    softmax_kernel[(n_rows,)](output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)

'''
    return {'host_code': host_code, 'triton_code': triton_code}


@pytest.fixture
def sample_cce_data1():
    # Check if both codes compile and kernel output is correct
    host_code = r'''
#include <random>
#include <cfloat>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1);

    // Initialize input array with random values
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, input_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, uint32_t n_cols)
{
    // Perform max reduction on CPU
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < n_cols; i++) {
        if (i == 0) {
            max_val = input_ptr[i];
        } else {
            max_val = (max_val > input_ptr[i]) ? max_val : input_ptr[i];
        }
    }
    output_ptr[0] = max_val;
}

'''

    cce_code = r'''
#ifndef VL_T
#define VL_T (256/sizeof(float))
#endif

extern "C" __global__ [aicore] void partition_1(__gm__ float* output_ptr, __gm__ float* input_ptr, uint64_t n_cols) {
    __ubuf__ float* data_in = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* data_out = (__ubuf__ float*)get_imm(256 * sizeof(float));
    
    copy_gm_to_ubuf(data_in, input_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    
    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);
        
        // Initialize max value to negative infinity
        vector_f32 max_vec;
        vbr(max_vec, -3.4028238f);
        
        uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;
        
        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process = min((uint64_t)VL_T, (uint64_t)(n_cols - i * VL_T));
            vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
            
            vector_f32 temp_vec;
            vlds(temp_vec, data_in, i * VL_T, NORM);
            vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
        }
        
        // Reduce to single max value
        vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
        
        // Store the result
        vsts(max_vec, data_out, 0, NORM_B32, pred_all);
    }
    
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    
    copy_ubuf_to_gm(output_ptr, data_out, 0, 1, (sizeof(float) + 31) / 32, 0, 0);
}
'''
    return {'host_code': host_code, 'cce_code': cce_code}

@pytest.fixture
def sample_cce_data2():
    # Check if wrong returned variables in initialize are detected
    host_code = r'''
#include <random>
#include <cfloat>
#define grid_dim 1

std::tuple<std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1);

    // Initialize input array with random values
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, uint32_t n_cols)
{
    // Perform max reduction on CPU
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < n_cols; i++) {
        if (i == 0) {
            max_val = input_ptr[i];
        } else {
            max_val = (max_val > input_ptr[i]) ? max_val : input_ptr[i];
        }
    }
    output_ptr[0] = max_val;
}

'''

    cce_code = r'''
#ifndef VL_T
#define VL_T (256/sizeof(float))
#endif

extern "C" __global__ [aicore] void partition_1(__gm__ float* output_ptr, __gm__ float* input_ptr, uint64_t n_cols) {
    __ubuf__ float* data_in = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* data_out = (__ubuf__ float*)get_imm(256 * sizeof(float));
    
    copy_gm_to_ubuf(data_in, input_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    
    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);
        
        // Initialize max value to negative infinity
        vector_f32 max_vec;
        vbr(max_vec, -3.4028238f);
        
        uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;
        
        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process = min((uint64_t)VL_T, (uint64_t)(n_cols - i * VL_T));
            vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
            
            vector_f32 temp_vec;
            vlds(temp_vec, data_in, i * VL_T, NORM);
            vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
        }
        
        // Reduce to single max value
        vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
        
        // Store the result
        vsts(max_vec, data_out, 0, NORM_B32, pred_all);
    }
    
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    
    copy_ubuf_to_gm(output_ptr, data_out, 0, 1, (sizeof(float) + 31) / 32, 0, 0);
}
'''
    return {'host_code': host_code, 'cce_code': cce_code}

@pytest.fixture
def sample_cce_data3():
    # Check if wrong cpu_reference arguments are detected
    host_code = r'''
#include <random>
#include <cfloat>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1);

    // Initialize input array with random values
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, input_ptr, n_cols);
}
void cpu_reference(std::vector<float>& input_ptr, uint32_t n_cols)
{
    // Perform max reduction on CPU
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < n_cols; i++) {
        if (i == 0) {
            max_val = input_ptr[i];
        } else {
            max_val = (max_val > input_ptr[i]) ? max_val : input_ptr[i];
        }
    }
    output_ptr[0] = max_val;
}

'''

    cce_code = r'''
#ifndef VL_T
#define VL_T (256/sizeof(float))
#endif

extern "C" __global__ [aicore] void partition_1(__gm__ float* output_ptr, __gm__ float* input_ptr, uint64_t n_cols) {
    __ubuf__ float* data_in = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* data_out = (__ubuf__ float*)get_imm(256 * sizeof(float));
    
    copy_gm_to_ubuf(data_in, input_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    
    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);
        
        // Initialize max value to negative infinity
        vector_f32 max_vec;
        vbr(max_vec, -3.4028238f);
        
        uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;
        
        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process = min((uint64_t)VL_T, (uint64_t)(n_cols - i * VL_T));
            vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
            
            vector_f32 temp_vec;
            vlds(temp_vec, data_in, i * VL_T, NORM);
            vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
        }
        
        // Reduce to single max value
        vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
        
        // Store the result
        vsts(max_vec, data_out, 0, NORM_B32, pred_all);
    }
    
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    
    copy_ubuf_to_gm(output_ptr, data_out, 0, 1, (sizeof(float) + 31) / 32, 0, 0);
}
'''
    return {'host_code': host_code, 'cce_code': cce_code}

@pytest.fixture
def sample_cce_data4():
    # Check if output mismatches are detected
    host_code = r'''
#include <random>
#include <cfloat>
#define grid_dim 1

std::tuple<std::vector<float>, std::vector<float>, uint32_t> initialize()
{
    uint32_t n_cols = 64;
    std::vector<float> input_ptr(n_cols);
    std::vector<float> output_ptr(1);

    // Initialize input array with random values
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (uint32_t i = 0; i < n_cols; i++) {
        input_ptr[i] = dist(rng);
    }

    return std::make_tuple(output_ptr, input_ptr, n_cols);
}
void cpu_reference(std::vector<float>& output_ptr, std::vector<float>& input_ptr, uint32_t n_cols)
{
    // Perform max reduction on CPU
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < n_cols; i++) {
        if (i == 0) {
            max_val = input_ptr[i];
        } else {
            max_val = (max_val > input_ptr[i]) ? max_val : input_ptr[i];
        }
    }
}

'''

    cce_code = r'''
#ifndef VL_T
#define VL_T (256/sizeof(float))
#endif

extern "C" __global__ [aicore] void partition_1(__gm__ float* output_ptr, __gm__ float* input_ptr, uint64_t n_cols) {
    __ubuf__ float* data_in = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* data_out = (__ubuf__ float*)get_imm(256 * sizeof(float));
    
    copy_gm_to_ubuf(data_in, input_ptr, 0, 1, (n_cols * sizeof(float) + 31) / 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    
    __VEC_SCOPE__ {
        vector_bool pred_all = pset_b32(PAT_ALL);
        
        // Initialize max value to negative infinity
        vector_f32 max_vec;
        vbr(max_vec, -3.4028238f);
        
        uint16_t loop_count = (n_cols + VL_T - 1) / VL_T;
        
        for (uint16_t i = 0; i < loop_count; ++i) {
            uint32_t elements_to_process = min((uint64_t)VL_T, (uint64_t)(n_cols - i * VL_T));
            vector_bool pred = (elements_to_process == VL_T) ? pred_all : plt_b32(elements_to_process, POST_UPDATE);
            
            vector_f32 temp_vec;
            vlds(temp_vec, data_in, i * VL_T, NORM);
            vmax(max_vec, max_vec, temp_vec, pred, MODE_ZEROING);
        }
        
        // Reduce to single max value
        vcmax(max_vec, max_vec, pred_all, MODE_ZEROING);
        
        // Store the result
        vsts(max_vec, data_out, 0, NORM_B32, pred_all);
    }
    
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    
    copy_ubuf_to_gm(output_ptr, data_out, 0, 1, (sizeof(float) + 31) / 32, 0, 0);
}
'''
    return {'host_code': host_code, 'cce_code': cce_code}


def test_cce1(sample_cce_data1, cce_verifier):
    status, _, correct, message = cce_verifier.run(sample_cce_data1['host_code'],
                                                   sample_cce_data1['cce_code'])
    
    assert status and correct, message

def test_cce2(sample_cce_data2, cce_verifier):
    status, _, _, _ = cce_verifier.run(sample_cce_data2['host_code'],
                                                   sample_cce_data2['cce_code'])
    
    assert not status 

def test_cce3(sample_cce_data3, cce_verifier):
    status, _, _, _ = cce_verifier.run(sample_cce_data3['host_code'],
                                                   sample_cce_data3['cce_code'])
    
    assert not status 

def test_cce4(sample_cce_data4, cce_verifier):
    status, _, correct, _ = cce_verifier.run(sample_cce_data4['host_code'],
                                                   sample_cce_data4['cce_code'])
    
    assert status and not correct

def test_triton1(sample_triton_data1, triton_verifier):
    status, _, correct, message = triton_verifier.run(sample_triton_data1['host_code'],
                                                      sample_triton_data1['triton_code'])
    
    assert status and correct, message
    
def test_triton2(sample_triton_data2, triton_verifier):
    status, _, _, _ = triton_verifier.run(sample_triton_data2['host_code'],
                                          sample_triton_data2['triton_code'])
    
    assert not status

def test_triton3(sample_triton_data3, triton_verifier):
    status, _, _, _ = triton_verifier.run(sample_triton_data3['host_code'],
                                          sample_triton_data3['triton_code'])
    
    assert not status


def test_triton4(sample_triton_data4, triton_verifier):
    status, _, correct, _ = triton_verifier.run(sample_triton_data4['host_code'],
                                                sample_triton_data4['triton_code'])
    
    assert status and not correct