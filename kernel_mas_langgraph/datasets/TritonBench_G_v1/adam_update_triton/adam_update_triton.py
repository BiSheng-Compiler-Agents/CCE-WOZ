import torch
import triton
import triton.language as tl

@triton.autotune(configs = [
    triton.Config({'BLOCK_SIZE': 128}, num_warps = 4),
    triton.Config({'BLOCK_SIZE': 1024}, num_warps = 8),
], key = ['n_elements'], restore_value=['p_ptr', 'exp_avg_ptr'])

# Triton CUDA kernel

@triton.jit
def update_fn_kernel(
    p_ptr,
    grad_ptr,
    exp_avg_ptr,
    lr,
    wd,
    beta1,
    beta2,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    # Offsetted pointers
    offset_p_ptr = p_ptr + offsets
    offset_grad_ptr = grad_ptr + offsets
    offset_exp_avg_ptr = exp_avg_ptr + offsets

    # Load
    p = tl.load(offset_p_ptr, mask=mask)
    grad = tl.load(offset_grad_ptr, mask=mask)
    exp_avg = tl.load(offset_exp_avg_ptr, mask=mask)

    # Stepweight decay
    p = p * (1 - lr * wd)

    # Diff between momentum running average and grad
    diff = exp_avg - grad

    # Weight update
    update = diff * beta1 + grad

    # torch.sign
    can_update = update != 0
    update_sign = tl.where(update > 0, -lr, lr)

    p = p + update_sign * can_update

    # Decay the momentum running average coefficient
    exp_avg = diff * beta2 + grad

    # Store new params and momentum running average coefficient
    tl.store(offset_p_ptr, p, mask=mask)
    tl.store(offset_exp_avg_ptr, exp_avg, mask=mask)

def update_fn(
    p: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    lr: float,
    wd: float,
    beta1: float,
    beta2: float
):
    assert all([t.is_cuda for t in (p, grad, exp_avg)])
    n_elements = p.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    update_fn_kernel[grid](
        p,
        grad,
        exp_avg,
        lr,
        wd,
        beta1,
        beta2,
        n_elements
    )




##################################################################################################################################################


def reference_update_fn(p, grad, exp_avg, lr, wd, beta1, beta2):
    p = p.clone()
    grad = grad.clone()
    exp_avg = exp_avg.clone()

    p = p * (1 - lr * wd)
    diff = exp_avg - grad
    update = diff * beta1 + grad

    can_update = update != 0
    update_sign = torch.where(update > 0, torch.tensor(-lr, device=p.device), torch.tensor(lr, device=p.device))
    p = p + update_sign * can_update

    exp_avg = diff * beta2 + grad

    return p, exp_avg

def test_update_fn():
    import os 
    from pathlib import Path

    input_dir = os.path.join(Path(__file__).parent, "input_data")
    output_dir = os.path.join(Path(__file__).parent, "golden_data")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    n_elements = 1024
    p = torch.randn(n_elements, device='cuda', dtype=torch.float32)
    grad = torch.randn(n_elements, device='cuda', dtype=torch.float32)
    exp_avg = torch.zeros(n_elements, device='cuda', dtype=torch.float32)

    # Save inputs as raw .data files
    p.clone().cpu().numpy().tofile(os.path.join(input_dir, "input1.data"))
    grad.clone().cpu().numpy().tofile(os.path.join(input_dir, "input2.data"))
    exp_avg.clone().cpu().numpy().tofile(os.path.join(input_dir, "input3.data"))

    lr = 0.01
    wd = 0.01
    beta1 = 0.9
    beta2 = 0.999

    p_triton = p.clone()
    grad_triton = grad.clone()
    exp_avg_triton = exp_avg.clone()

    p_ref = p.clone()
    grad_ref = grad.clone()
    exp_avg_ref = exp_avg.clone()

    update_fn(p_triton, grad_triton, exp_avg_triton, lr, wd, beta1, beta2)
    p_expected, exp_avg_expected = reference_update_fn(p_ref, grad_ref, exp_avg_ref, lr, wd, beta1, beta2)

    assert torch.allclose(p_triton, p_expected, rtol=1e-4, atol=1e-6), "Mismatch in p output"
    assert torch.allclose(exp_avg_triton, exp_avg_expected, rtol=1e-4, atol=1e-6), "Mismatch in exp_avg output"

    expected = torch.cat([p_triton, exp_avg_triton])
    expected.cpu().numpy().tofile(os.path.join(output_dir, "expected.data"))

    print("Test passed. Inputs saved as input1.data, input2.data, input3.data. Output saved as expected.data.")

if __name__ == "__main__":
    test_update_fn()