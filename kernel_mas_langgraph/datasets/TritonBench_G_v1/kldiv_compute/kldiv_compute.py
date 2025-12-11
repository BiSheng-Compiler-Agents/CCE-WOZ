import torch
import triton
import triton.language as tl

@triton.jit
def kldivergence_kernel(x_ptr,  # *Pointer* to first input vector.
                        y_ptr,  # *Pointer* to second input vector.
                        output_ptr,  # *Pointer* to output vector.
                        n_elements,  # Size of the vector.
                        BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                        # NOTE: `constexpr` so it can be used as a shape value.
                        ):

    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.

    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x * tl.log(x / y)

    tl.store(output_ptr + offsets, output, mask=mask)


def kldivergence(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    assert x.is_cuda and y.is_cuda and output.is_cuda
    n_elements = output.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    kldivergence_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)

    return output




##################################################################################################################################################


import torch

def test_kldivergence():
    size = 98432
    x = torch.rand(size, device='cuda')
    y = torch.rand(size, device='cuda')

    # 使用 Triton 计算 KL 散度
    output_triton = kldivergence(x, y)

    # 分支覆盖率【1/4】

    # 补全所有分支调用
    results = {}
    
    # Test case 1
    x1 = torch.rand(1024, device='cuda')
    y1 = torch.rand(1024, device='cuda')
    results['test_case_1'] = kldivergence(x1, y1)

    # Test case 2
    x2 = torch.rand(2048, device='cuda')
    y2 = torch.rand(2048, device='cuda')
    results['test_case_2'] = kldivergence(x2, y2)

    # Test case 3
    x3 = torch.rand(4096, device='cuda')
    y3 = torch.rand(4096, device='cuda')
    results['test_case_3'] = kldivergence(x3, y3)

    # Test case 4
    x4 = torch.rand(8192, device='cuda')
    y4 = torch.rand(8192, device='cuda')
    results['test_case_4'] = kldivergence(x4, y4)

    return results

result_gold = test_kldivergence()


def write_golden_data():
    from pathlib import Path
    import os
    import struct

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)

    x_ptr = torch.rand(1024, device='cuda')
    y_ptr = torch.rand(1024, device='cuda')
    output_ptr = kldivergence(x_ptr, y_ptr)
    block_size = 1024
    n_elements = output_ptr.numel()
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

write_golden_data()