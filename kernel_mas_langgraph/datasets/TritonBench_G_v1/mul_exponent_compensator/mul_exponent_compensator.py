import torch
import triton
import triton.language as tl

# Triton kernel to multiply each element in the source tensor by a constant exponent compensator
@triton.jit
def mul_kernel(src, dst, BLOCK_SIZE: tl.constexpr):
    # Define a constant exponent compensator
    exponent_compensator: tl.constexpr = 2.0 ** (5)
    # Calculate the indices for the current program ID
    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Load elements from the source tensor
    x = tl.load(src + idxs)
    # Multiply each element by the exponent compensator
    y = x * exponent_compensator
    # Store the result in the destination tensor
    tl.store(dst + idxs, y)

# Function to launch the Triton kernel
def launch_mul_kernel(src, BLOCK_SIZE=1):
    # Create an empty tensor for the result
    dst = torch.empty(src.shape, dtype=torch.float32, device='cuda')
    # Launch the Triton kernel
    mul_kernel[(src.shape[0] // BLOCK_SIZE,)](src, dst, BLOCK_SIZE)
    return dst




##################################################################################################################################################


def test_mul():
    src = torch.tensor([8323072], dtype=torch.int32, device='cuda').view(torch.float32)
    
    test_cases = {}
    
    # Test case 1
    dst_triton_1 = launch_mul_kernel(src, BLOCK_SIZE=1)
    test_cases['test_case_1'] = dst_triton_1

    # Test case 2
    dst_triton_2 = launch_mul_kernel(src, BLOCK_SIZE=2)
    test_cases['test_case_2'] = dst_triton_2
    
    # Test case 3
    dst_triton_3 = launch_mul_kernel(src, BLOCK_SIZE=4)
    test_cases['test_case_3'] = dst_triton_3
    
    # Test case 4
    dst_triton_4 = launch_mul_kernel(src, BLOCK_SIZE=8)
    test_cases['test_case_4'] = dst_triton_4

    return test_cases

result_gold = test_mul()


def write_golden_data():
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)

    src = torch.randn(1024, dtype=torch.float32, device='cuda')
    block_size = 32
    dst_triton = launch_mul_kernel(src, BLOCK_SIZE=block_size)
    dst_triton_empty = torch.empty_like(dst_triton)

    input_list = [src, dst_triton_empty, block_size]
    io_names_list = ["src", "dst", "block_size"]
    output_list = [src, dst_triton, block_size]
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