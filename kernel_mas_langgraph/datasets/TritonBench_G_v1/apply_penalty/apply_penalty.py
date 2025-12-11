
import triton
import triton.language as tl
import torch

@triton.jit
def _fwd_kernel_apply_penalty(
    Logits, presence_penalty, freqency_penalty, repetition_penalty,
    p_token_ids, p_token_counts, p_cumsum_seq_len, 
    stride_logit_b, stride_logit_s,
    BLOCK_P: tl.constexpr
):
    cur_batch = tl.program_id(0)
    cur_freqency = tl.load(freqency_penalty + cur_batch)
    cur_presence = tl.load(presence_penalty + cur_batch)
    cur_repetition = tl.load(repetition_penalty + cur_batch)

    cur_batch_start_index = tl.load(p_cumsum_seq_len + cur_batch)
    cur_batch_end_index = tl.load(p_cumsum_seq_len + cur_batch + 1)

    cur_batch_id_offset = cur_batch_start_index + tl.arange(0, BLOCK_P)
    batch_ids = tl.load(p_token_ids + cur_batch_id_offset, mask=cur_batch_id_offset<cur_batch_end_index, other=0)
    batch_ids_count = tl.load(p_token_counts + cur_batch_id_offset, mask=cur_batch_id_offset<cur_batch_end_index, other=0)
    
    row_start_ptr = Logits + cur_batch * stride_logit_b
    cur_offset = row_start_ptr + batch_ids
    cur_logits = tl.load(cur_offset, mask=cur_batch_id_offset<cur_batch_end_index, other=0.0)
    rep_logits = tl.where(cur_logits > 0, cur_logits / cur_repetition, cur_logits * cur_repetition)
    freq_logits = rep_logits - batch_ids_count * cur_freqency
    pre_logits = freq_logits - cur_presence
    output_ptr = Logits + cur_batch * stride_logit_b + batch_ids
    tl.store(output_ptr, pre_logits, mask=cur_batch_id_offset<cur_batch_end_index)

    return

@torch.no_grad()
def apply_penalty(Logits, presence_penalty, freqency_penalty, repetition_penalty, p_token_ids, p_token_counts, p_cumsum_seq_len, p_max_len_in_batch):
    assert Logits.is_contiguous()
    BLOCK = triton.next_power_of_2(p_max_len_in_batch)
    if BLOCK <= 512:
        BLOCK = 512
    elif BLOCK <= 1024:
        BLOCK = 1024
    num_warps = 8
    _fwd_kernel_apply_penalty[(Logits.shape[0], )](
        Logits, presence_penalty, freqency_penalty, repetition_penalty,
        p_token_ids, p_token_counts, p_cumsum_seq_len,
        Logits.stride(0), Logits.stride(1),
        num_warps=num_warps,
        BLOCK_P=BLOCK
    )
    return




##################################################################################################################################################


import os
from pathlib import Path
import torch

def reference_apply_penalty(Logits, presence_penalty, freqency_penalty, repetition_penalty, token_ids, token_counts, cumsum_seq_len):
    Logits_ref = Logits.clone()
    Logits_orig = Logits.clone()  # keep original for consistent reads
    batch_size = Logits.shape[0]

    for b in range(batch_size):
        start_idx = cumsum_seq_len[b].item()
        end_idx = cumsum_seq_len[b + 1].item()
        freq_penalty = freqency_penalty[b].item()
        pres_penalty = presence_penalty[b].item()
        rep_penalty = repetition_penalty[b].item()

        final_logits = {}

        for i in range(start_idx, end_idx):
            token_id = token_ids[i].item()
            count = token_counts[i].item()
            logit = Logits_orig[b, token_id].item()  # always read from original
            rep_logit = logit / rep_penalty if logit > 0 else logit * rep_penalty
            freq_logit = rep_logit - count * freq_penalty
            pre_logit = freq_logit - pres_penalty
            final_logits[token_id] = pre_logit

        for token_id, new_val in final_logits.items():
            Logits_ref[b, token_id] = new_val

    return Logits_ref

def test_apply_penalty():
    torch.manual_seed(0)

    input_dir = Path(__file__).parent / "input_data"
    output_dir = Path(__file__).parent / "golden_data"
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # Dummy inputs
    B, S = 4, 32
    V = 64
    total_tokens = B * S

    Logits = torch.randn(B, V, dtype=torch.float32, device='cuda')
    presence_penalty = torch.rand(B, dtype=torch.float32, device='cuda')
    freqency_penalty = torch.rand(B, dtype=torch.float32, device='cuda')
    repetition_penalty = torch.rand(B, dtype=torch.float32, device='cuda') * 2 + 0.5  # avoid division by 0

    token_counts = torch.randint(1, 5, (total_tokens,), dtype=torch.float32, device='cuda')
    cumsum_seq_len = torch.zeros(B + 1, dtype=torch.int32, device='cuda')
    lengths = torch.randint(1, S + 1, (B,), dtype=torch.int32, device='cuda')
    cumsum_seq_len[1:] = torch.cumsum(lengths, dim=0)
    max_len = lengths.max().item()
    token_ids = torch.empty(total_tokens, dtype=torch.int32, device='cuda')
    for b in range(B):
        start = cumsum_seq_len[b].item()
        end = cumsum_seq_len[b + 1].item()
        num_tokens = end - start
        # sample without replacement so each token_id is unique within batch
        token_ids[start:end] = torch.randperm(V, device='cuda')[:num_tokens].to(torch.int32)

    # Save inputs (excluding hyperparameters)
    Logits.cpu().numpy().tofile(input_dir / "input1.data")
    presence_penalty.cpu().numpy().tofile(input_dir / "input2.data")
    freqency_penalty.cpu().numpy().tofile(input_dir / "input3.data")
    repetition_penalty.cpu().numpy().tofile(input_dir / "input4.data")
    token_ids.cpu().numpy().tofile(input_dir / "input5.data")
    token_counts.cpu().numpy().tofile(input_dir / "input6.data")
    cumsum_seq_len.cpu().numpy().tofile(input_dir / "input7.data")

    # Triton output
    Logits_triton = Logits.clone()
    apply_penalty(
        Logits_triton,
        presence_penalty,
        freqency_penalty,
        repetition_penalty,
        token_ids,
        token_counts,
        cumsum_seq_len,
        max_len
    )

    # PyTorch reference output
    Logits_ref = reference_apply_penalty(
        Logits.clone(),
        presence_penalty,
        freqency_penalty,
        repetition_penalty,
        token_ids,
        token_counts,
        cumsum_seq_len
    )

    # Compare
    assert torch.allclose(Logits_triton, Logits_ref, rtol=1e-4, atol=1e-5), "Mismatch in Logits output"

    # Save expected output
    Logits_triton.cpu().numpy().tofile(output_dir / "expected.data")

    print("Test passed. Inputs saved in input_data/. Output saved to golden_data/expected.data")

if __name__ == "__main__":
    test_apply_penalty()
