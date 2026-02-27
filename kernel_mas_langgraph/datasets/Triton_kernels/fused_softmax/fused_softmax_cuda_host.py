import torch
import triton
import triton.language as tl
from fused_softmax_kernel import run_kernel
import sys
import time

DEVICE = triton.runtime.driver.active.get_active_torch_device()

EPSILON = 1e-2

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

def write_golden_data(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages):
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)
    output_ptr_empty = torch.empty_like(output_ptr)

    input_list = [output_ptr_empty, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages]
    io_names_list = ["output_ptr", "input_ptr", "input_row_stride", "output_row_stride", "n_rows", "n_cols", "BLOCK_SIZE", "num_stages"]
    output_list = [output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages]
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

    output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages = initialize()

    output_ptr_copy = make_copy(output_ptr)
    input_ptr_copy = make_copy(input_ptr)
    input_row_stride_copy = make_copy(input_row_stride)
    output_row_stride_copy = make_copy(output_row_stride)
    n_rows_copy = make_copy(n_rows)
    n_cols_copy = make_copy(n_cols)
    BLOCK_SIZE_copy = make_copy(BLOCK_SIZE)
    num_stages_copy = make_copy(num_stages)

    start_time = time.time()
    run_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 60
    print(f"Elapsed time: {elapsed_time:.2f}")

    cpu_reference(output_ptr_copy, input_ptr_copy, input_row_stride_copy, output_row_stride_copy, n_rows_copy, n_cols_copy, BLOCK_SIZE_copy, num_stages_copy)

    # Write stuff for reference to be used in the ascend host codes
    write_golden_data(output_ptr_copy, input_ptr_copy, input_row_stride_copy, output_row_stride_copy, n_rows_copy, n_cols_copy, BLOCK_SIZE_copy, num_stages_copy)

    assert verify(output_ptr, output_ptr_copy), "Mismatch in output_ptr!"
    assert verify(input_ptr, input_ptr_copy), "Mismatch in input_ptr!"
    assert verify(input_row_stride, input_row_stride_copy), "Mismatch in input_row_stride!"
    assert verify(output_row_stride, output_row_stride_copy), "Mismatch in output_row_stride!"
    assert verify(n_rows, n_rows_copy), "Mismatch in n_rows!"
    assert verify(n_cols, n_cols_copy), "Mismatch in n_cols!"
    assert verify(BLOCK_SIZE, BLOCK_SIZE_copy), "Mismatch in BLOCK_SIZE!"
    assert verify(num_stages, num_stages_copy), "Mismatch in num_stages!"

    print("✅ Everything matches!\n")

if __name__ == "__main__":
    main()

