import torch
import triton
import triton.language as tl
import math

# Kernel function: Computes the cosine of each element in the input tensor.
@triton.jit
def cos_func(a, b, n_elements, BLOCK_SIZE: tl.constexpr):
    # Calculate the offset for each block and thread
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Determine which elements are valid within the block
    mask = offset < n_elements
    # Load elements from tensor `a` into `a_value`
    a_value = tl.load(a + offset, mask=mask)
    # Compute the cosine of each element in `a_value`
    b_value = tl.cos(a_value.to(tl.float32))
    # Store the result back to tensor `b`
    tl.store(b + offset, b_value, mask=mask)  

# Function to invoke the Triton kernel and perform the computation
def cos(A):
    # Prepare output tensor `B` with the same shape and type as `A`
    B = torch.empty_like(A)
    # Determine the total number of elements in the input tensor `A`
    n_elements = A.numel()
    # Calculate the optimal block size
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    # Determine the grid size needed to cover all elements
    grid_size = triton.cdiv(n_elements, block_size)
    # Launch the Triton kernel
    cos_func[(grid_size, 1, 1)](A, B, n_elements, block_size)
    return B




##################################################################################################################################################


def test_cos_function():
    # Create test cases with various input sizes
    test_cases = {
        'test_case_1': torch.rand(1024, device='cuda') * 2 * math.pi,
        'test_case_2': torch.rand(2048, device='cuda') * 2 * math.pi,
        'test_case_3': torch.rand(4096, device='cuda') * 2 * math.pi,
        'test_case_4': torch.rand(8192, device='cuda') * 2 * math.pi
    }
    
    results = {}
    
    for case_name, input_tensor in test_cases.items():
        # Compute cosine using Triton
        B_triton = cos(input_tensor)
        results[case_name] = B_triton
    
    return results

# Run the test
result_gold = test_cos_function()


def write_golden_data():
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)

    a = torch.rand(1024, device='cuda')
    n_elements = a.numel()
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    b_triton = cos(a)
    b_triton_empty = torch.empty_like(b_triton)

    input_list = [a, b_triton_empty, n_elements, block_size]
    io_names_list = ["a", "b", "n_elements", "block_size"]
    output_list = [a, b_triton, n_elements, block_size]
    for input, input_name in zip(input_list, io_names_list):
        if isinstance(input, torch.Tensor):
            with open(os.path.join(input_path, f'{input_name}.data'), 'wb') as f:
                f.write(input.cpu().numpy().tobytes())
        elif isinstance(input, int):
            with open(os.path.join(input_path, f'{input_name}.data'), 'wb') as f:
                f.write(struct.pack("<i", input))
        elif isinstance(input, float):
            with open(os.path.join(input_path, f'{input_name}.data'), 'wb') as f:
                f.write(struct.pack("<f", input))
        else:
            raise TypeError(f"Object type {type(input).__name__} is not supported!")

    for output, output_name in zip(output_list, io_names_list):
        if isinstance(output, torch.Tensor):
            with open(os.path.join(golden_path, f'{output_name}.data'), 'wb') as f:
                f.write(output.cpu().numpy().tobytes())
        elif isinstance(output, int):
            with open(os.path.join(golden_path, f'{output_name}.data'), 'wb') as f:
                f.write(struct.pack("<i", output))
        elif isinstance(output, float):
            with open(os.path.join(golden_path, f'{output_name}.data'), 'wb') as f:
                f.write(struct.pack("<f", output))
        else:
            raise TypeError(f"Object type {type(output).__name__} is not supported!")

write_golden_data()