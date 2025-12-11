import triton
import triton.language as tl
import torch

# Triton kernel
@triton.jit
def puzzle1_kernel(x_ptr, output_ptr, N, BLOCK_SIZE: tl.constexpr, value):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    output = x + value
    tl.store(output_ptr + offsets, output, mask=mask)

# Wrapper function to call the kernel
def puzzle1(x: torch.Tensor):
    output = torch.empty_like(x)
    assert x.is_cuda and output.is_cuda
    N = output.numel()
    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)
    puzzle1_kernel[grid](x, output, N, BLOCK_SIZE=1024, value=10)
    return output




##################################################################################################################################################


def reference_puzzle(x):
    return x + 10

def test_puzzle():
    import os
    from pathlib import Path

    input_dir = os.path.join(Path(__file__).parent, "input_data")
    output_dir = os.path.join(Path(__file__).parent, "golden_data")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Use a representative test case
    a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], device='cuda', dtype=torch.float32)

    # Save input
    a.clone().cpu().numpy().tofile(os.path.join(input_dir, "input1.data"))

    # Run Triton kernel
    triton_output = puzzle1(a.clone())

    # Run reference
    reference_output = reference_puzzle(a.clone())

    # Compare
    assert torch.allclose(triton_output, reference_output, rtol=1e-4, atol=1e-6), "Mismatch in output"

    # Save output
    triton_output.cpu().numpy().tofile(os.path.join(output_dir, "expected.data"))

    print("Test passed. Input saved as input1.data. Output saved as expected.data.")

if __name__ == "__main__":
    test_puzzle()

