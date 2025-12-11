
import torch
import triton
import triton.language as tl

# Kernel function using Triton
@triton.jit
def kernel_function(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # x_ptr: pointer to input data
    # output_ptr: pointer to output data
    # n_elements: number of elements to process
    # BLOCK_SIZE: block size for Triton kernel
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = tl.math.sin(x)
    tl.store(output_ptr + offsets, output, mask=mask)

# Function to call the Triton kernel
def call_kernel(x):
    # x: input tensor
    n_elements = x.numel()
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    kernel_function[grid](x, output, n_elements, BLOCK_SIZE=1024)
    return output




##################################################################################################################################################


import torch

# Function to test the Triton kernel
def test_call_kernel():
    results = {}
    
    # Test case 1: Small input tensor
    x1 = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32).cuda()
    output1 = call_kernel(x1)
    results['test_case_1'] = output1
    
    # Test case 2: Larger input tensor
    x2 = torch.linspace(0, 10, steps=1024, dtype=torch.float32).cuda()
    output2 = call_kernel(x2)
    results['test_case_2'] = output2

    # Test case 3: Edge case with zero elements
    x3 = torch.tensor([], dtype=torch.float32).cuda()
    output3 = call_kernel(x3)
    results['test_case_3'] = output3

    # Test case 4: Input tensor with negative values
    x4 = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32).cuda()
    output4 = call_kernel(x4)
    results['test_case_4'] = output4
    
    return results

# Run the test function
result_gold = test_call_kernel()

def write_golden_data():
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)

    x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32).cuda()  
    n_elements = x.numel()
    block_size = 1024
    output = call_kernel(x)
    output_empty = torch.empty_like(output)

    input_list = [x, output_empty, n_elements, block_size]
    io_names_list = ["x_ptr", "output_ptr", "n_elements", "block_size"]
    output_list = [x, output, n_elements, block_size]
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