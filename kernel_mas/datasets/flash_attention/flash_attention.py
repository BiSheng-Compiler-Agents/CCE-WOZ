import triton
import triton.language as tl

import math
import torch
import os
from pathlib import Path

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def flash_attention_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_om,
    nheads,
    seqlen_k,
    softmax_scale,
    BLOCK_HEADDIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hb = tl.program_id(1)

    off_b = off_hb // nheads
    off_h = off_hb % nheads
    # start_m = 0, off_b = 0, off_h = 0,given only 1 seq, 1 head and BLOCK == D_head == 16

    offs_m = start_m*BLOCK_M + tl.arange(0, BLOCK_M)
    #offs_m: [0, 15], one block for Q

    offs_n = tl.arange(0, BLOCK_N)
    #offs_n: [0, 15], one block for K

    offs_d = tl.arange(0, BLOCK_HEADDIM)
    #offs_d: [0, 15]

    # initialize pointers to Q, K, and V
    q_ptrs = (
        Q + off_b*stride_qb + off_h*stride_qh + offs_m[:, None]*stride_qm + offs_d[None, :]
    )
    # q_ptrs: (16, 16)
    k_ptrs = (
        K + off_b*stride_kb + off_h*stride_kh + offs_n[:, None]*stride_kn + offs_d[None, :]
    )
    # k_ptrs: (16, 16)

    v_ptrs = (
        V + off_b*stride_vb + off_h*stride_vh + offs_n[:, None]*stride_vn + offs_d[None, :]
    )
    # v_ptrs: (16, 16)

    # initialize pointer to m and l
    lse_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    acc_o = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    # load q
    q = tl.load(q_ptrs)

    # loop over k, v and update accmulator
    end_n = tl.minimum((start_m + 1) * BLOCK_M, seqlen_k)

    for start_n in range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # compute qk
        k = tl.load(k_ptrs + start_n * stride_kn)

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        qk += tl.dot(q, k.T)

        qk += tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], 0, float("-inf"))

        qk = qk * softmax_scale

        m_ij = tl.maximum(tl.max(qk, 1), lse_i)
        p = tl.exp(qk - m_ij[:, None])

        l_ij = tl.sum(p, 1)

        # scale acc_o
        acc_o_scale = tl.exp(m_i - m_ij)

        acc_o = acc_o * acc_o_scale[:, None]

        v = tl.load(v_ptrs + start_n * stride_vn)

        p = p.to(v.dtype)
        acc_o += tl.dot(p, v)

        m_i = m_ij
        l_i_new = tl.exp(lse_i - m_ij) + l_ij
        lse_i = m_ij + tl.log(l_i_new)

    o_scale = tl.exp(m_i - lse_i)
    acc_o = acc_o * o_scale[:, None]
    # rematerialize offsets to save registers
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # initialize pointers to output
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    out_ptrs = (
        Out
        + off_b * stride_ob
        + off_h * stride_oh
        + (offs_m[:, None] * stride_om + offs_d[None, :])
    )
    tl.store(out_ptrs, acc_o)


def flash_attention_forward(q, k, v, causal = False, softmax_scale = None):
    batch, nheads, seqlen_q, d = q.shape
    _, _, seqlen_k, _ = k.shape
    assert k.shape == (batch, nheads, seqlen_k, d)
    assert v.shape == (batch, nheads, seqlen_k, d)
    
    softmax_scale = softmax_scale or 1.0 / math.sqrt(d)

    seqlen_q_rounded = math.ceil(seqlen_q / 128) * 128
    lse = torch.empty((batch, seqlen_q_rounded, nheads), device=q.device)
    o = torch.empty_like(q, device=q.device)

    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 0)
    BLOCK = 16
    # num_warps = 4 if d <= 64 else 8
    grid = lambda META: (triton.cdiv(seqlen_q, META["BLOCK_M"]), batch*nheads)
    print("grid: ", (triton.cdiv(seqlen_q, 64), batch*nheads))
    flash_attention_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        nheads,
        seqlen_k,
        1.0 / math.sqrt(d),
        BLOCK_HEADDIM, BLOCK, BLOCK
    )
    return o, lse


def reference_attention(Q, K, V):
    # Q,K,V: [B,H,L,D]
    # output: [B,H,L,D]
    scale = 1.0 / math.sqrt(Q.shape[-1])
    # compute attention for each batch and head (vectorized)
    # [B,H,Lq,Lk] = Q @ K.transpose(-1,-2) * scale

    logits = torch.einsum('bhqd,bhkd->bhqk', Q.to(torch.float32), K.to(torch.float32)) * scale
    Lq, Lk = logits.shape[-2], logits.shape[-1]
    # mask out future positions
    mask = torch.triu(torch.ones(Lq, Lk, device=logits.device, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float('-inf'))
    weights = torch.softmax(logits, dim=-1)
    out = torch.einsum('bhqk,bhkd->bhqd', weights, V.to(torch.float32))
    return out.to(Q.dtype)

if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    batch, nheads, seqlen_q, seqlen_k, d = 1, 1, 16, 16, 16
    q = torch.rand(batch, nheads, seqlen_q, d, device = device, dtype=torch.float32) + 1
    k = torch.rand(batch, nheads, seqlen_k, d, device = device, dtype=torch.float32) + 1
    v = torch.rand(batch, nheads, seqlen_k, d, device = device, dtype=torch.float32) + 1
    out_triton, lse = flash_attention_forward(q, k, v)
    out_ref = reference_attention(q, k, v)
    input_path = os.path.join(Path(__file__).parent, 'input_data')
    golden_path = os.path.join(Path(__file__).parent, 'golden_data')  
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(golden_path, exist_ok=True)
    with open(os.path.join(input_path, 'q.data'), 'wb') as f:
        f.write(q.cpu().numpy().tobytes())
    with open(os.path.join(input_path, 'k.data'), 'wb') as f:
        f.write(k.cpu().numpy().tobytes())
    with open(os.path.join(input_path, 'v.data'), 'wb') as f:
        f.write(v.cpu().numpy().tobytes())
    with open(os.path.join(golden_path, 'expected.data'), 'wb') as f:
        f.write(out_triton.cpu().numpy().tobytes())
    diff = (out_ref - out_triton).abs().max().item()
    print(f"max difference: {diff}")
    print("PASS" if diff < 1e-2 else "MISMATCH")