import torch
import torch.nn.functional as F
import triton.language as tl
import triton
import os

@triton.jit
def conv2d_kernel1(
    input_ptr,      # float32[N, C, H, W]
    weight_ptr,     # float32[F, C, KH, KW]
    output_ptr,     # float32[N, F, OH, OW]
    N, C, H, W,
    F, KH, KW,
    OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr
):
    pid_n = tl.program_id(0)  # batch
    pid_f = tl.program_id(1)  # output channel (filter)
    pid_ohow = tl.program_id(2)  # output row block
    pid_oh = pid_ohow // tl.cdiv(OW, BLOCK_W) * BLOCK_H
    pid_ow = pid_ohow % tl.cdiv(OW, BLOCK_W) * BLOCK_W

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for c in range(C):
        for kh in range(KH):
            for kw in range(KW):
                ih = pid_oh + offs_h + kh
                iw = pid_ow + offs_w + kw

                mask_h = ih < H
                mask_w = iw < W
                mask = mask_h[:, None] & mask_w[None, :]

                input_idx = pid_n * C * H * W  + c * H * W + ih[:, None] * W + iw[None, :]
                input_vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)

                weight_idx = pid_f * C * KH * KW + c * KH * KW + kh * KW + kw
                w = tl.load(weight_ptr + weight_idx)

                acc += input_vals * w

    oh_valid = pid_oh + offs_h < OH
    ow_valid = pid_ow + offs_w < OW
    valid_mask = oh_valid[:, None] & ow_valid[None, :]

    out_idx = pid_n * F * OH * OW + pid_f * OH * OW + (pid_oh + offs_h[:, None]) * OW + (pid_ow + offs_w[None, :])
    tl.store(output_ptr + out_idx, acc, mask=valid_mask)


@triton.jit
def conv2d_kernel2(
    input_ptr,      # float32[N, C, H, W]
    weight_ptr,     # float32[F, C, KH, KW]
    output_ptr,     # float32[N, F, OH, OW]
    N, C, H, W,
    F, KH, KW,
    OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr
):
    # Painful part, program Id mapping mapping
    pid_n = tl.program_id(0)  # batch
    pid_f = tl.program_id(1)  # output channel (filter)
    pid_ohowic = tl.program_id(2)  # output row block
    pid_ic = pid_ohowic // (tl.cdiv(OW, BLOCK_W) * tl.cdiv(OH, BLOCK_H))
    pid_ohow = pid_ohowic % (tl.cdiv(OW, BLOCK_W) * tl.cdiv(OH, BLOCK_H))
    pid_oh = pid_ohow // tl.cdiv(OW, BLOCK_W)
    pid_ow = pid_ohow % tl.cdiv(OW, BLOCK_W) 
    start_oh = pid_oh * BLOCK_H
    start_ow = pid_ow * BLOCK_W

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for kh in range(KH):
        for kw in range(KW):
            ih = start_oh + offs_h + kh
            iw = start_ow + offs_w + kw

            mask_h = (ih < H) & (ih >= 0) 
            mask_w = (iw < W) & (iw >= 0)
            mask = mask_h[:, None] & mask_w[None, :]

            input_idx = pid_n * C * H * W  + pid_ic * H * W + ih[:, None] * W + iw[None, :]
            input_vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)

            weight_idx = pid_f * C * KH * KW + pid_ic * KH * KW + kh * KW + kw
            w = tl.load(weight_ptr + weight_idx)

            acc += input_vals * w

    oh_valid = start_oh + offs_h < OH
    ow_valid = start_ow + offs_w < OW
    valid_mask = oh_valid[:, None] & ow_valid[None, :]

    out_idx = pid_n * F * OH * OW + pid_f * OH * OW + (start_oh + offs_h[:, None]) * OW + (start_ow + offs_w[None, :])
    tl.atomic_add(output_ptr + out_idx, acc, mask=valid_mask)

def main():
    batch_size = 1
    in_channels = 3
    input_width = 64
    input_height = 64
    out_channels = 2
    filter_width = 3
    filter_height = 3
    BLOCK_SIZE_H = 32 # instead of 1 output pixel per thread, process BLOCK_H * BLOCK_W pixels per thread
    BLOCK_SIZE_W = 32
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    input = torch.randn(batch_size, in_channels, input_height, input_width, device=DEVICE, dtype=torch.float32)
    weights = torch.randn(out_channels, in_channels, filter_height, filter_width, device=DEVICE, dtype=torch.float32)

    torch_output = F.conv2d(input, weights)
    output_height = input_height - filter_height + 1
    output_width = input_width - filter_width + 1
    triton_output1 = torch.empty(batch_size, out_channels, output_height, output_width, device=DEVICE, dtype=torch.float32)
    triton_output2 = torch.empty(batch_size, out_channels, output_height, output_width, device=DEVICE, dtype=torch.float32)
    # This kernel parallelize samples, output channels, rows, and columns
    triton_output1.zero_()
    grid = (batch_size, out_channels, triton.cdiv(output_height, BLOCK_SIZE_H) * triton.cdiv(output_width, BLOCK_SIZE_W))
    conv2d_kernel1[grid](input, weights, triton_output1,
                        batch_size, in_channels, input_height, input_width,
                        out_channels, filter_height, filter_width,
                        output_height, output_width,
                        BLOCK_SIZE_H, BLOCK_SIZE_W)
    
    if torch.allclose(torch_output, triton_output1, atol=1e-2):
        print("✅ Triton1 and Torch match")
    else:
        print("❌ Triton1 and Torch differ")
    
    triton_output2.zero_()
    grid = (batch_size, out_channels, triton.cdiv(output_height, BLOCK_SIZE_H) * triton.cdiv(output_width, BLOCK_SIZE_W) * in_channels)
    conv2d_kernel2[grid](input, weights, triton_output2,
                        batch_size, in_channels, input_height, input_width,
                        out_channels, filter_height, filter_width,
                        output_height, output_width,
                        BLOCK_SIZE_H, BLOCK_SIZE_W)
    
    if torch.allclose(torch_output, triton_output2, atol=1e-2):
        print("✅ Triton2 and Torch match")
    else:
        print("❌ Triton2 and Torch differ")

    os.makedirs('input_data', exist_ok=True)
    os.makedirs('golden_data', exist_ok=True)
    with open(os.path.join('input_data', 'input.data'), 'wb') as f:
        f.write(input.detach().cpu().numpy())
    with open(os.path.join('input_data', 'weights.data'), 'wb') as f:
        f.write(weights.detach().cpu().numpy())
    with open(os.path.join('golden_data', 'expected.data'), 'wb') as f:
        f.write(triton_output1.detach().cpu().numpy())

if __name__ == "__main__":
    main()



