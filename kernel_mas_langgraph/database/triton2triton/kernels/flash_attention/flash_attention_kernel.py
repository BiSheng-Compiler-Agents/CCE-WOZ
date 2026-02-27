import triton
import triton.language as tl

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
    BLOCK_HEADDIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    off_hb = tl.program_id(1)

    off_b = off_hb // nheads
    off_h = off_hb % nheads
    offs_m = start_m*BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)

    # initialize pointers to Q, K, and V
    q_ptrs = (
        Q + off_b*stride_qb + off_h*stride_qh + offs_m[:, None]*stride_qm + offs_d[None, :]
    )
    k_ptrs = (
        K + off_b*stride_kb + off_h*stride_kh + offs_n[:, None]*stride_kn + offs_d[None, :]
    )

    v_ptrs = (
        V + off_b*stride_vb + off_h*stride_vh + offs_n[:, None]*stride_vn + offs_d[None, :]
    )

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


def run_kernel(Q, K, V, Out,
               stride_qb, stride_qh, stride_qm,
               stride_kb, stride_kh, stride_kn,
               stride_vb, stride_vh, stride_vn,
               stride_ob, stride_oh, stride_om,
               nheads,
               seqlen_k,
               softmax_scale,
               BLOCK_HEADDIM, BLOCK_M, BLOCK_N):
     
    _, _, seqlen_k, _ = K.shape
    batch, nheads, seqlen_q, d = Q.shape
    grid = lambda META: (triton.cdiv(seqlen_q, META["BLOCK_M"]), batch*nheads)
    print("Grid dim:", triton.cdiv(seqlen_q, BLOCK_M)*batch*nheads)
    flash_attention_fwd_kernel[grid](Q, K, V, Out,
                                stride_qb, stride_qh, stride_qm,
                                stride_kb, stride_kh, stride_kn,
                                stride_vb, stride_vh, stride_vn,
                                stride_ob, stride_oh, stride_om,
                                nheads,
                                seqlen_k,
                                softmax_scale,
                                BLOCK_HEADDIM, BLOCK_M, BLOCK_N)


