import torch
import os
import triton
import triton.language as tl
import numpy as np
import sys
from vector_add_kernel import add_kernel

DEVICE = triton.runtime.driver.active.get_active_torch_device()
EPSILON = 1e-4

def initialize():
    size = 200
    x_ptr = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y_ptr = torch.rand(size, device=DEVICE, dtype=torch.float32)
    output_ptr = torch.empty_like(x_ptr)
    n_elements = output_ptr.numel()
    block_size =  1024

    return x_ptr, y_ptr, output_ptr, n_elements, block_size

def cpu_reference(x_ptr: torch.Tensor, y_ptr: torch.Tensor, output_ptr: torch.Tensor, n_elements, block_size):

    output_ptr[:] = x_ptr + y_ptr
        
def verify_tensors(output: torch.Tensor, expected: torch.Tensor):
    if output.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {output.shape} vs {expected.shape}")
    
    diff = torch.abs(output - expected)
    tol_mask = diff <= EPSILON 
    mismatches = (~tol_mask).nonzero(as_tuple=False)
    
    if mismatches.numel() == 0:
        return True
    
    for idx in mismatches:
        i = tuple(idx.tolist())
        print(f"Mismatch at index {i}: output={output[i]}, expected={expected[i]}", file=sys.stderr)
        break
    
    return False

def verify_scalars(output: int | float, expected: int | float):
    diff = output - expected
    match = diff <= EPSILON 
    
    if match:
        return True
    else:
        print(f"Mismatch: output={output}, expected={expected}", file=sys.stderr)
    
    return False

def verify(output, expected):
    if isinstance(output, torch.Tensor):
        status = verify_tensors(output, expected)
    else:
        status = verify_scalars(output, expected)

    return status

def make_copy(x):
    if isinstance(x, torch.Tensor):
        x_copy = x.clone()
    else:
        x_copy = x
    return x_copy

def write_golden_data(x_ptr, y_ptr, output_ptr, n_elements, block_size):
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)
    output_ptr_empty = torch.empty_like(output_ptr)

    input_list = [x_ptr, y_ptr, output_ptr_empty, n_elements, block_size]
    io_names_list = ["x_ptr", "y_ptr", "output_ptr", "n_elements", "block_size"]
    output_list = [x_ptr, y_ptr, output_ptr, n_elements, block_size]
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
        
def main():

    x_ptr, y_ptr, output_ptr, n_elements, block_size = initialize()

    x_ptr_copy = make_copy(x_ptr)
    y_ptr_copy = make_copy(y_ptr)
    output_ptr_copy = make_copy(output_ptr)
    n_elements_copy = make_copy(n_elements)
    block_size_copy = make_copy(block_size)

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    # tl.constexpr must be passed as keyword
    add_kernel[grid](x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE=block_size)

    cpu_reference(x_ptr_copy, y_ptr_copy, output_ptr_copy, n_elements_copy, block_size_copy)

    # Write stuff for reference to be used in the ascend host codes
    write_golden_data(x_ptr_copy, y_ptr_copy, output_ptr_copy, n_elements_copy, block_size_copy)

    assert verify(x_ptr, x_ptr_copy), "Mismatch in x_ptr!"
    assert verify(y_ptr, y_ptr_copy), "Mismatch in y_ptr!"
    assert verify(output_ptr, output_ptr_copy), "Mismatch in output_ptr!"
    assert verify(n_elements, n_elements_copy), "Mismatch in n_elements!"
    assert verify(block_size, block_size_copy), "Mismatch in block_size!"

    print("✅ Everything matches!\n")

if __name__ == "__main__":
    main()