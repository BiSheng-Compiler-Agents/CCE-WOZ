
import torch
import triton
import triton.language as tl

@triton.jit
def k_kernel_per_block_int8(X, X_int8, BLK: tl.constexpr, Scale, L, C: tl.constexpr, scale_stride):
    # Triton kernel for processing block of key matrix in int8
    off_b = tl.program_id(1) 
    off_blk = tl.program_id(0)
    x_offset = off_b * L * C 
    offs_m = off_blk*BLK + tl.arange(0, BLK)
    offs_k = tl.arange(0, C)

    x_ptrs = X + x_offset + offs_m[:, None] * C + offs_k[None, :]
    x_int8_ptrs = X_int8 + x_offset + offs_m[:, None] * C + offs_k[None, :]
    scale_ptrs = Scale + off_b * scale_stride + off_blk  

    x = tl.load(x_ptrs, mask=offs_m[:, None] < L)
    scale = tl.max(tl.abs(x)) / 127.
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    tl.store(x_int8_ptrs, x_int8, mask=offs_m[:, None] < L)
    tl.store(scale_ptrs, scale)


def per_block_int8(k, BLKK=64):
    # Function to initialize and launch Triton kernels for processing q and k
    k_int8 = torch.empty_like(k, dtype=torch.float32)

    if k.dim() == 3:
        k_scale = torch.empty((k.shape[-3], (k.shape[-2] + BLKK - 1) // BLKK, 1), device=k.device, dtype=torch.float32)
    elif k.dim() == 4:
        k_scale = torch.empty((k.shape[-4], k.shape[-3], (k.shape[-2] + BLKK - 1) // BLKK, 1), device=k.device, dtype=torch.float32)

    k = k.view(-1, k.shape[-2], k.shape[-1])

    B, L, C = k.shape
    grid = ((L+BLKK-1)//BLKK, B, )
    k_kernel_per_block_int8[grid](
        k, 
        k_int8,
        BLKK,
        k_scale,
        L, C, k_scale.stride(0) if k_scale.dim() == 3 else k_scale.stride(1),
    )

    return k_int8, k_scale




##################################################################################################################################################


import torch

# Test function for per_block_int8
def test_per_block_int8():
    # Define the dimensions for the test
    B = 2  # Batch size
    L = 256  # Sequence length
    C = 64  # Feature dimension

    # Create random input tensors for q and k
    k = torch.randn((B, L, C), dtype=torch.float32, device='cuda')

    # Call the per_block_int8 function
    k_int8, k_scale = per_block_int8(k)

    # Store the results in a dictionary
    results = {
        "test_case_1": (k_int8.clone(), k_scale.clone()),
    }

    # Additional test cases with varied input dimensions
    B_new = 1
    L_new = 512
    C_new = 128

    k_new = torch.randn((B_new, L_new, C_new), dtype=torch.float32, device='cuda')

    k_int8_new, k_scale_new = per_block_int8(k_new)
    results["test_case_2"] = (k_int8_new.clone(), k_scale_new.clone())

    return results

# Run the test
result_gold = test_per_block_int8()


def write_golden_data():
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)

    B = 2  # Batch size
    L = 256  # Sequence length
    C = 64  # Feature dimension
    k = torch.randn((B, L, C), dtype=torch.float32, device='cuda')

    # Call the per_block_int8 function
    k_int8, k_scale = per_block_int8(k)
    BLK = 64
    k_int8_empty = torch.empty_like(k_int8)
    k_scale_empty = torch.empty_like(k_scale)
    scale_stride = k_scale.stride(0) if k_scale.dim() == 3 else k_scale.stride(1)
    grid_dim = (L+BLK-1)//BLK * B
    print(grid_dim)

    input_list = [k, k_int8_empty, BLK, k_scale_empty, L, C, scale_stride]
    io_names_list = ["X", "X_int8", "BLK", "Scale", "L", "C", "scale_stride"]
    output_list = [k, k_int8, BLK, k_scale, L, C, scale_stride]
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