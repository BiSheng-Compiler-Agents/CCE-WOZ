import helion 
import helion.language as hl 
import torch
import math

@helion.kernel(
    config=helion.Config(block_sizes=[1, 64, 64]),
    static_shapes=True,
)
def flash_attention_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_om,
    nheads,
    seqlen_k,
    softmax_scale,
    BLOCK_HEADDIM, BLOCK_M: hl.constexpr, BLOCK_N):

    m_dim = Q.size(-2)
    n_dim = K.size(-2)
    head_dim = hl.specialize(Q.size(-1))
    q_view = Q.reshape([-1, m_dim, head_dim])
    out_view = Out.reshape([-1, m_dim, head_dim])
    v_view = V.reshape([-1, n_dim, head_dim])
    k_view = K.reshape([-1, n_dim, head_dim]).transpose(1, 2)
    indices_b = torch.zeros([q_view.size(0)], dtype=torch.float32, device=q_view.device)
    indices_m = torch.zeros([q_view.size(1)], dtype=torch.float32, device=q_view.device)
    indices_n = torch.zeros([v_view.size(1)], dtype=torch.float32, device=q_view.device)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32) - float("inf")
        lse_i = torch.zeros_like(m_i) - float("inf")
        acc_o = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q = q_view[tile_b, tile_m, :]
        end_n = torch.minimum(torch.tensor((tile_m.id + 1) * tile_m.block_size, device=v_view.device), torch.tensor(v_view.size(1), device=v_view.device))
        for tile_n in hl.tile(end_n):
            k = k_view[tile_b, :, tile_n]
            qk = torch.bmm(q, k)
            indices_m[tile_m] = tile_m.index
            indices_b[tile_b] = tile_b.index
            indices_n[tile_n] = tile_n.index
            temp1 = indices_b[tile_b][:, None] + indices_m[tile_m][None, :]
            temp2 = indices_b[tile_b][:, None] + indices_n[tile_n][None, :]
            qk += torch.where(temp1[:, :, None] >= temp2[:, None, :], 0, float("-inf"))
            qk *= softmax_scale
            m_ij = torch.maximum(lse_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            acc_o_scale = torch.exp(m_i - m_ij)
            acc_o = acc_o * acc_o_scale[:, :, None]
            v = v_view[tile_b, tile_n, :]
            p = p.to(v.dtype)
            acc_o = torch.baddbmm(acc_o, p, v)
            m_i = m_ij
            l_i_new = torch.exp(lse_i - m_ij) + l_ij
            lse_i = m_ij + torch.log(l_i_new)
        o_scale = torch.exp(m_i - lse_i)
        acc_o = acc_o * o_scale[:, :, None]
        out_view[tile_b, tile_m, :] = acc_o.to(Out.dtype)

    Out[:] = out_view.view(Q.size())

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
    flash_attention_fwd_kernel(Q, K, V, Out,
                                stride_qb, stride_qh, stride_qm,
                                stride_kb, stride_kh, stride_kn,
                                stride_vb, stride_vh, stride_vn,
                                stride_ob, stride_oh, stride_om,
                                nheads,
                                seqlen_k,
                                softmax_scale,
                                BLOCK_HEADDIM, BLOCK_M, BLOCK_N)
    

