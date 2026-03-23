from kernel_mas_langgraph.src.tools import BishengIRTool, CCECTool
from kernel_mas_langgraph.src.utils import check_env
import os
import pytest

@pytest.fixture(autouse=True, scope='module')
def check():
    check_env()

@pytest.fixture
def bishengir():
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
    compiler = BishengIRTool(compiler_flags=bishengir_flags)

    return compiler

@pytest.fixture
def ccec():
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
    compiler = CCECTool(compiler_flags=cce_flags)

    return compiler

@pytest.fixture
def sample_triton_data1():
    # Test if there are errors when non constexpr vars are passed after constexpr vars  
    code = '''
import triton
import triton.language as tl

@triton.jit
def triton_unk_fused__softmax_add_mul_rsub_3(
    in_out_ptr0,
    in_ptr0,
    x1_numel,
    r2_numel: tl.constexpr,
    x0_numel,
    X1BLOCK: tl.constexpr,
    X0BLOCK: tl.constexpr,
    X0BLOCK_SUB: tl.constexpr,
):
    R2BLOCK_SUB: tl.constexpr = r2_numel
    x1_offset = tl.program_id(0) * X1BLOCK
    x0_offset = tl.program_id(1) * X0BLOCK
    base_x0 = tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r2 = tl.arange(0, R2BLOCK_SUB)

    for x1 in range(x1_offset, min(x1_offset + X1BLOCK, x1_numel)):
        for loop_x0 in range(loops_x0):
            x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:, None]
            x0_mask = x0 < min(X0BLOCK + x0_offset, x0_numel)
            r2 = base_r2[None, :]
            r2_mask = r2 < r2_numel

            # Load input data
            tmp0 = tl.load(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1),
                r2_mask & x0_mask,
                other=0.0,
            )

            # Simplified computation - remove redundant parts
            tmp1 = (r2 - x0) * ((r2 - x0) < 0)
            tmp2 = 16
            tmp3 = tmp1 < tmp2
            tmp4 = tmp1.to(tl.float32)
            tmp5 = 0.0625
            tmp6 = tmp4 * tmp5
            tmp7 = tl.log(tmp6)
            tmp8 = 0.48089834696298783
            tmp9 = tmp7 * tmp8
            tmp10 = 16.0
            tmp11 = tmp9 * tmp10
            tmp12 = tmp11.to(tl.int64)
            tmp13 = tmp12 + tmp2
            tmp14 = 31
            tmp15 = tl.minimum(tmp13, tmp14)
            tmp16 = tl.where(tmp3, tmp1, tmp15)

            # More efficient computation
            tmp17 = 32
            tmp18 = tmp16 + tmp17
            tmp19 = tmp16 < 0
            tmp20 = tl.where(tmp19, tmp18, tmp16)

            # Load from second input
            tmp22 = tl.load(in_ptr0 + (x1 + 8 * tmp20), r2_mask & x0_mask)
            tmp23 = r2
            tmp24 = x0
            tmp25 = tmp23 <= tmp24
            tmp26 = tmp25.to(tl.float32)
            tmp27 = 1.0
            tmp28 = tmp27 - tmp26
            tmp29 = -3.4028234663852886e38
            tmp30 = tmp28 * tmp29
            tmp31 = tmp22 + tmp30
            tmp32 = tmp0 + tmp31

            # Softmax computation
            tmp35 = tl.max(tmp32, 1).reshape(X0BLOCK_SUB, 1)
            tmp36 = tmp32 - tmp35
            tmp37 = tl.exp(tmp36)
            tmp39 = tl.sum(tmp37, 1).reshape(X0BLOCK_SUB, 1)
            tmp40 = tmp37 / tmp39

            # Store result
            tl.store(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1), tmp40, r2_mask & x0_mask
            )

def run_kernel(in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB):
    GRID = lambda meta: (
        triton.cdiv(x1_numel, meta['X1BLOCK']),
        triton.cdiv(x0_numel, meta['X0BLOCK']),
    )
    triton_unk_fused__softmax_add_mul_rsub_3[GRID](
        in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB
    )
'''
    return code


@pytest.fixture
def sample_triton_data2():
    # Test if the following kernel compiles with BishengIR
    code = '''
import triton
import triton.language as tl

@triton.jit
def triton_unk_fused__softmax_add_mul_rsub_3(
    in_out_ptr0,
    in_ptr0,
    x1_numel,
    x0_numel,
    r2_numel: tl.constexpr, 
    X1BLOCK: tl.constexpr,
    X0BLOCK: tl.constexpr,
    X0BLOCK_SUB: tl.constexpr,
):
    R2BLOCK_SUB: tl.constexpr = r2_numel
    x1_offset = tl.program_id(0) * X1BLOCK
    x0_offset = tl.program_id(1) * X0BLOCK
    base_x0 = tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r2 = tl.arange(0, R2BLOCK_SUB)

    for x1 in range(x1_offset, min(x1_offset + X1BLOCK, x1_numel)):
        for loop_x0 in range(loops_x0):
            x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:, None]
            x0_mask = x0 < min(X0BLOCK + x0_offset, x0_numel)
            r2 = base_r2[None, :]
            r2_mask = r2 < r2_numel

            # Load input data
            tmp0 = tl.load(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1),
                r2_mask & x0_mask,
                other=0.0,
            )

            # Simplified computation - remove redundant parts
            tmp1 = (r2 - x0) * ((r2 - x0) < 0)
            tmp2 = 16
            tmp3 = tmp1 < tmp2
            tmp4 = tmp1.to(tl.float32)
            tmp5 = 0.0625
            tmp6 = tmp4 * tmp5
            tmp7 = tl.log(tmp6)
            tmp8 = 0.48089834696298783
            tmp9 = tmp7 * tmp8
            tmp10 = 16.0
            tmp11 = tmp9 * tmp10
            tmp12 = tmp11.to(tl.int64)
            tmp13 = tmp12 + tmp2
            tmp14 = 31
            tmp15 = tl.minimum(tmp13, tmp14)
            tmp16 = tl.where(tmp3, tmp1, tmp15)

            # More efficient computation
            tmp17 = 32
            tmp18 = tmp16 + tmp17
            tmp19 = tmp16 < 0
            tmp20 = tl.where(tmp19, tmp18, tmp16)

            # Load from second input
            tmp22 = tl.load(in_ptr0 + (x1 + 8 * tmp20), r2_mask & x0_mask)
            tmp23 = r2
            tmp24 = x0
            tmp25 = tmp23 <= tmp24
            tmp26 = tmp25.to(tl.float32)
            tmp27 = 1.0
            tmp28 = tmp27 - tmp26
            tmp29 = -3.4028234663852886e38
            tmp30 = tmp28 * tmp29
            tmp31 = tmp22 + tmp30
            tmp32 = tmp0 + tmp31

            # Softmax computation
            tmp35 = tl.max(tmp32, 1).reshape(X0BLOCK_SUB, 1)
            tmp36 = tmp32 - tmp35
            tmp37 = tl.exp(tmp36)
            tmp39 = tl.sum(tmp37, 1).reshape(X0BLOCK_SUB, 1)
            tmp40 = tmp37 / tmp39

            # Store result
            tl.store(
                in_out_ptr0 + (r2 + r2_numel * x0 + r2_numel * x0_numel * x1), tmp40, r2_mask & x0_mask
            )

def run_kernel(in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB):
    GRID = lambda meta: (
        triton.cdiv(x1_numel, meta['X1BLOCK']),
        triton.cdiv(x0_numel, meta['X0BLOCK']),
    )
    triton_unk_fused__softmax_add_mul_rsub_3[GRID](
        in_out_ptr0, in_ptr0, x1_numel, x0_numel, r2_numel, X1BLOCK, X0BLOCK, X0BLOCK_SUB
    )
'''
    return code

@pytest.fixture
def sample_cce_data1():
    # Test if the following kernel compiles with ccec
    code = '''
#define VL_t (256/sizeof(float))

extern "C" __global__ [aicore] void add_kernel(__gm__ float* x_ptr, __gm__ float* y_ptr, __gm__ float* output_ptr, uint64_t n_elements, uint64_t BLOCK_SIZE){
    uint64_t pid = block_idx;
    uint64_t block_start = pid * BLOCK_SIZE;
    uint64_t num_elements_to_process = min(BLOCK_SIZE, n_elements - block_start);

    __ubuf__ float* x_ubuf = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* y_ubuf = (__ubuf__ float*)get_imm(BLOCK_SIZE * sizeof(float));
    __ubuf__ float* output_ubuf = (__ubuf__ float*)get_imm(2 * BLOCK_SIZE * sizeof(float));

    copy_gm_to_ubuf(x_ubuf, x_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);
    copy_gm_to_ubuf(y_ubuf, y_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint16_t inner_loopcount = (num_elements_to_process + VL_t - 1) / VL_t;

    __VEC_SCOPE__{
        vector_bool preg_all = pset_b32(PAT_ALL);

        for (uint16_t j = 0; j < inner_loopcount; ++j)
        {
            vector_f32 vreg_x;
            vector_f32 vreg_y;
            vector_f32 vreg_result;
            uint32_t offset = j * VL_t;

            vlds(vreg_x, x_ubuf, offset, NORM);
            vlds(vreg_y, y_ubuf, offset, NORM);
            vadd(vreg_result, vreg_x, vreg_y, preg_all, MODE_ZEROING);
            vsts(vreg_result, output_ubuf, offset, NORM_B32, preg_all);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(output_ptr + block_start, output_ubuf, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

'''

    return code


@pytest.fixture
def sample_cce_data2():
    # Test if the following kernel compiles with ccec
    code = '''
#define VL_t (256/sizeof(float))

extern "C" __global__ [aicore] void add_kernel(__gm__ float* x_ptr, __gm__ float* y_ptr, __gm__ float* output_ptr, uint64_t n_elements, uint64_t BLOCK_SIZE){
    uint64_t pid = block_idx;
    uint64_t block_start = pid * BLOCK_SIZE;
    uint64_t num_elements_to_process = min(BLOCK_SIZE, n_elements - block_start);

    __ubuf__ float* x_ubuf = (__ubuf__ float*)get_imm(0);
    __ubuf__ float* y_ubuf = (__ubuf__ float*)get_imm(BLOCK_SIZE * sizeof(float));
    __ubuf__ float* output_ubuf = (__ubuf__ float*)get_imm(2 * BLOCK_SIZE * sizeof(float));

    copy_gm_to_ubuf(x_ubuf, x_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);
    copy_gm_to_ubuf(y_ubuf, y_ptr + block_start, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint16_t inner_loopcount = (num_elements_to_process + VL_t - 1) / VL_t;

    __VEC_SCOPE__{
        vector_bool preg_all = pset_b32(PAT_ALL);

        for (uint16_t j = 0; j < inner_loopcount; ++j)
        {
            vector_f32 vreg_x;
            vector_f32 vreg_y;
            vector_f32 vreg_result;
            uint32_t offset = j * VL_t;

            vlds(vreg_x, x_ubuf, offset, NORM);
            vlds(vreg_y, y_ubuf, offset, NORM);
            vadd(vreg_result, vreg_x, vreg_y, preg_all, MODE_ZEROING);
            vsts(vreg_result, output_ubuf, offset, NORM_B32, preg_all);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(output_ptr + block_start, output_ubuf, 0, 1, (num_elements_to_process * sizeof(float) + 31) / 32, 0, 0);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

'''

    return code


def test_ccec1(sample_cce_data1, ccec):
    status, compiler_message = ccec.run(sample_cce_data1)
    
    assert status, compiler_message

def test_bishengir1(sample_triton_data1, bishengir):
    status, compiler_message = bishengir.run(sample_triton_data1)
    
    assert not status
    
def test_bishengir2(sample_triton_data2, bishengir):
    status, compiler_message = bishengir.run(sample_triton_data2)
    
    assert status, compiler_message

