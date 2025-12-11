
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    in_ptr0,
    in_ptr1,
    out_ptr,
    n_elements,
    BLOCK_SIZE: "tl.constexpr",
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)

def add_wrapper(x, y):
    out = torch.zeros_like(x)
    
    BLOCK_SIZE = 4
    n_elements = x.numel()

    # Calculate the number of blocks needed
    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Launch the kernel
    add_kernel[(num_blocks,)](x, y, out, n_elements, BLOCK_SIZE)

    return out




##################################################################################################################################################


def reference_add(x, y):
    return x + y

def test_add_kernel():
    import os
    from pathlib import Path

    input_dir = os.path.join(Path(__file__).parent, "input_data")
    output_dir = os.path.join(Path(__file__).parent, "golden_data")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Choose a representative test case
    x = torch.randn(32, device='cuda', dtype=torch.float32)
    y = torch.randn(32, device='cuda', dtype=torch.float32)

    # Save inputs
    x.clone().cpu().numpy().tofile(os.path.join(input_dir, "input1.data"))
    y.clone().cpu().numpy().tofile(os.path.join(input_dir, "input2.data"))

    # Triton kernel output
    out_triton = add_wrapper(x.clone(), y.clone())

    # Reference output
    out_ref = reference_add(x.clone(), y.clone())

    # Check correctness
    assert torch.allclose(out_triton, out_ref, rtol=1e-4, atol=1e-6), "Mismatch in addition result"

    # Save output
    out_triton.cpu().numpy().tofile(os.path.join(output_dir, "expected.data"))

    print("Test passed. Inputs saved as input1.data, input2.data. Output saved as expected.data.")

if __name__ == "__main__":
    test_add_kernel()
