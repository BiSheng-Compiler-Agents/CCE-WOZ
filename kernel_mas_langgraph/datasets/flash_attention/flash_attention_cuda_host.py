import triton
import triton.language as tl

import math
import torch
import os
from pathlib import Path
import sys
import struct
from flash_attention_kernel import run_kernel

DEVICE = triton.runtime.driver.active.get_active_torch_device()
EPSILON = 1e-4

def initialize():
    batch, nheads, seqlen_q, seqlen_k, d = 1, 1, 2048, 2048, 64
    Q = torch.rand(batch, nheads, seqlen_q, d, device = DEVICE, dtype=torch.float32) + 1
    K = torch.rand(batch, nheads, seqlen_k, d, device = DEVICE, dtype=torch.float32) + 1
    V = torch.rand(batch, nheads, seqlen_k, d, device = DEVICE, dtype=torch.float32) + 1
    Out = torch.empty_like(Q, device=Q.device)
    stride_qb, stride_qh, stride_qm = Q.stride(0), Q.stride(1), Q.stride(2)
    stride_kb, stride_kh, stride_kn = K.stride(0), K.stride(1), K.stride(2)
    stride_vb, stride_vh, stride_vn = V.stride(0), V.stride(1), V.stride(2)
    stride_ob, stride_oh, stride_om = Out.stride(0), Out.stride(1), Out.stride(2)
    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 0)
    BLOCK_M = 64
    BLOCK_N = 64
    softmax_scale = 1.0 / math.sqrt(d)

    return (
        Q, K, V, Out,
        stride_qb, stride_qh, stride_qm,
        stride_kb, stride_kh, stride_kn,
        stride_vb, stride_vh, stride_vn,
        stride_ob, stride_oh, stride_om,
        nheads,
        seqlen_k,
        softmax_scale,
        BLOCK_HEADDIM, BLOCK_M, BLOCK_N
    )

def cpu_reference(Q, K, V, Out,
                stride_qb, stride_qh, stride_qm,
                stride_kb, stride_kh, stride_kn,
                stride_vb, stride_vh, stride_vn,
                stride_ob, stride_oh, stride_om,
                nheads,
                seqlen_k,
                softmax_scale,
                BLOCK_HEADDIM, BLOCK_M, BLOCK_N):
    # Q,K,V: [B,H,L,D]
    # output: [B,H,L,D]
    # compute attention for each batch and head (vectorized)
    # [B,H,Lq,Lk] = Q @ K.transpose(-1,-2) * scale
    logits = torch.einsum('bhqd,bhkd->bhqk', Q.to(torch.float32), K.to(torch.float32)) * softmax_scale
    Lq, Lk = logits.shape[-2], logits.shape[-1]
    # mask out future positions
    mask = torch.triu(torch.ones(Lq, Lk, device=logits.device, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float('-inf'))
    weights = torch.softmax(logits, dim=-1)
    Out[:] = torch.einsum('bhqk,bhkd->bhqd', weights, V.to(torch.float32))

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

def write_golden_data(Q, K, V, Out,
                    stride_qb, stride_qh, stride_qm,
                    stride_kb, stride_kh, stride_kn,
                    stride_vb, stride_vh, stride_vn,
                    stride_ob, stride_oh, stride_om,
                    nheads,
                    seqlen_k,
                    softmax_scale,
                    BLOCK_HEADDIM, BLOCK_M, BLOCK_N):

    input_path = Path(__file__).parent / 'input_data'
    golden_path = Path(__file__).parent / 'golden_data'
    os.makedirs(golden_path, exist_ok=True)
    os.makedirs(input_path, exist_ok=True)
    Out_empty = torch.empty_like(Out)

    input_list = [Q, K, V, Out_empty,
                stride_qb, stride_qh, stride_qm,
                stride_kb, stride_kh, stride_kn,
                stride_vb, stride_vh, stride_vn,
                stride_ob, stride_oh, stride_om,
                nheads,
                seqlen_k,
                softmax_scale,
                BLOCK_HEADDIM, BLOCK_M, BLOCK_N]
    io_names_list = ["Q", "K", "V", "Out",
                "stride_qb", "stride_qh", "stride_qm",
                "stride_kb", "stride_kh", "stride_kn",
                "stride_vb", "stride_vh", "stride_vn",
                "stride_ob", "stride_oh", "stride_om",
                "nheads",
                "seqlen_k",
                "softmax_scale",
                "BLOCK_HEADDIM", "BLOCK_M", "BLOCK_N"]
    output_list = [Q, K, V, Out,
                stride_qb, stride_qh, stride_qm,
                stride_kb, stride_kh, stride_kn,
                stride_vb, stride_vh, stride_vn,
                stride_ob, stride_oh, stride_om,
                nheads,
                seqlen_k,
                softmax_scale,
                BLOCK_HEADDIM, BLOCK_M, BLOCK_N]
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
    (
        Q, K, V, Out,
        stride_qb, stride_qh, stride_qm,
        stride_kb, stride_kh, stride_kn,
        stride_vb, stride_vh, stride_vn,
        stride_ob, stride_oh, stride_om,
        nheads,
        seqlen_k,
        softmax_scale,
        BLOCK_HEADDIM, BLOCK_M, BLOCK_N
    ) = initialize()

    Q_copy = make_copy(Q)
    K_copy = make_copy(K)
    V_copy = make_copy(V)
    Out_copy = make_copy(Out)
    stride_qb_copy = make_copy(stride_qb)
    stride_qh_copy = make_copy(stride_qh)
    stride_qm_copy = make_copy(stride_qm)
    stride_kb_copy = make_copy(stride_kb)
    stride_kh_copy = make_copy(stride_kh)
    stride_kn_copy = make_copy(stride_kn)
    stride_vb_copy = make_copy(stride_vb)
    stride_vh_copy = make_copy(stride_vh)
    stride_vn_copy = make_copy(stride_vn)
    stride_ob_copy = make_copy(stride_ob)
    stride_oh_copy = make_copy(stride_oh)
    stride_om_copy = make_copy(stride_om)
    nheads_copy = make_copy(nheads)
    seqlen_k_copy = make_copy(seqlen_k)
    softmax_scale_copy = make_copy(softmax_scale)
    BLOCK_HEADDIM_copy = make_copy(BLOCK_HEADDIM)
    BLOCK_M_copy = make_copy(BLOCK_M)
    BLOCK_N_copy = make_copy(BLOCK_N)

    run_kernel(Q, K, V, Out,
               stride_qb, stride_qh, stride_qm,
               stride_kb, stride_kh, stride_kn,
               stride_vb, stride_vh, stride_vn,
               stride_ob, stride_oh, stride_om,
               nheads,
               seqlen_k,
               softmax_scale,
               BLOCK_HEADDIM, BLOCK_M, BLOCK_N)

    cpu_reference(Q_copy, K_copy, V_copy, Out_copy,
                stride_qb_copy, stride_qh_copy, stride_qm_copy,
                stride_kb_copy, stride_kh_copy, stride_kn_copy,
                stride_vb_copy, stride_vh_copy, stride_vn_copy,
                stride_ob_copy, stride_oh_copy, stride_om_copy,
                nheads_copy,
                seqlen_k_copy,
                softmax_scale_copy,
                BLOCK_HEADDIM_copy, BLOCK_M_copy, BLOCK_N_copy)

    # Write stuff for reference to be used in the ascend host codes
    write_golden_data(Q_copy, K_copy, V_copy, Out_copy,
                    stride_qb_copy, stride_qh_copy, stride_qm_copy,
                    stride_kb_copy, stride_kh_copy, stride_kn_copy,
                    stride_vb_copy, stride_vh_copy, stride_vn_copy,
                    stride_ob_copy, stride_oh_copy, stride_om_copy,
                    nheads_copy,
                    seqlen_k_copy,
                    softmax_scale_copy,
                    BLOCK_HEADDIM_copy, BLOCK_M_copy, BLOCK_N_copy)

    assert verify(Q, Q_copy), "Mismatch in Q!"
    assert verify(K, K_copy), "Mismatch in K!"
    assert verify(V, V_copy), "Mismatch in V!"
    assert verify(Out, Out_copy), "Mismatch in Out!"

    print("✅ Everything matches!\n")

if __name__ == "__main__":
    main()

