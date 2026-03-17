@triton.jit
def conv2d_kernel(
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