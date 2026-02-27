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

def run_kernel(input_ptr, output_ptr, input_ptr_size_1, output_ptr_size_0, output_ptr_size_1, input_ptr_stride_0, input_ptr_stride_1, output_ptr_stride_0, output_ptr_stride_1, _RDIM_SIZE_1):
    GRID = lambda meta: (
        triton.cdiv(output_ptr_size_0, 1),
    )
    _helion_softmax_kernel[GRID](input_ptr, output_ptr, input_ptr_size_1, output_ptr_size_0, output_ptr_size_1, input_ptr_stride_0, input_ptr_stride_1, output_ptr_stride_0, output_ptr_stride_1, _RDIM_SIZE_1=_RDIM_SIZE_1)