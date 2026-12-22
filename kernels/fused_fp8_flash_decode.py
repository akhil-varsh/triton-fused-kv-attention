import math
import torch
import triton
import triton.language as tl


@triton.jit
def flash_decode_fp8_gqa_stage1(
    Q_ptr, K_ptr, Ks_ptr, V_ptr, Vs_ptr,
    Mid_ptr, Lse_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_ks,
    stride_sb, stride_sh,
    stride_mbh, stride_ms,
    S, sm_scale,
    H_Q: tl.constexpr, H_KV: tl.constexpr, GQA_RATIO: tl.constexpr,
    D: tl.constexpr, BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    bkv = tl.program_id(0)
    split_id = tl.program_id(1)
    b = bkv // H_KV
    hkv = bkv % H_KV

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA_RATIO
    hq_offs = hkv * GQA_RATIO + g_offs
    d_offs = tl.arange(0, D)

    q_ptrs = Q_ptr + b * stride_qb + hq_offs[:, None] * stride_qh + d_offs[None, :]
    q = (tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)

    tokens_per_split = tl.cdiv(S, NUM_SPLITS)
    split_start = split_id * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, S)

    k_base  = K_ptr  + b * stride_kb + hkv * stride_kh
    v_base  = V_ptr  + b * stride_kb + hkv * stride_kh
    ks_base = Ks_ptr + b * stride_sb + hkv * stride_sh
    vs_base = Vs_ptr + b * stride_sb + hkv * stride_sh

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, D], dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < split_end
        kv_ptrs = n_offs[:, None] * stride_ks + d_offs[None, :]

        k_fp8 = tl.load(k_base + kv_ptrs, mask=n_mask[:, None], other=0.0)
        k_sc  = tl.load(ks_base + n_offs, mask=n_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k_fp8.to(tl.float16))) * k_sc[None, :]
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        v_fp8 = tl.load(v_base + kv_ptrs, mask=n_mask[:, None], other=0.0)
        v_sc  = tl.load(vs_base + n_offs, mask=n_mask, other=0.0)
        v_max = tl.maximum(tl.max(v_sc, axis=0), 1e-6)
        p_scaled = (p * (v_sc / v_max)[None, :]).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(p_scaled, v_fp8.to(tl.float16)) * v_max
        m_i, l_i = m_new, l_new

    valid = l_i > 0.0
    inv_l = tl.where(valid, 1.0 / tl.where(valid, l_i, 1.0), 0.0)
    lse   = tl.where(valid, m_i + tl.log(tl.where(valid, l_i, 1.0)), -1e9)

    bh_offs = b * H_Q + hq_offs
    mid_ptrs = bh_offs[:, None] * stride_mbh + split_id * stride_ms + d_offs[None, :]
    tl.store(Mid_ptr + mid_ptrs, acc * inv_l[:, None], mask=g_mask[:, None])
    tl.store(Lse_ptr + bh_offs * NUM_SPLITS + split_id, lse, mask=g_mask)


@triton.jit
def flash_decode_fp8_reduce_stage2(
    Mid_ptr, Lse_ptr, Out_ptr,
    stride_mbh, stride_ms, stride_obh,
    D: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, D)

    lse = tl.load(Lse_ptr + bh * NUM_SPLITS + s_offs)
    w = tl.exp(lse - tl.max(lse, axis=0))
    w_norm = w / tl.sum(w, axis=0)
    mid = tl.load(Mid_ptr + bh * stride_mbh + s_offs[:, None] * stride_ms + d_offs[None, :])
    out = tl.sum(mid * w_norm[:, None], axis=0)
    tl.store(Out_ptr + bh * stride_obh + d_offs, out.to(tl.float16))


def triton_fp8_flash_decode(q, k_fp8, k_sc, v_fp8, v_sc, num_splits=16):
    B, H_q, D = q.shape
    _, H_kv, S, _ = k_fp8.shape
    bh_total = B * H_q
    mid = torch.empty((bh_total, num_splits, D), device=q.device, dtype=torch.float32)
    lse = torch.empty((bh_total, num_splits), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)

    flash_decode_fp8_gqa_stage1[(B * H_kv, num_splits)](
        q, k_fp8, k_sc, v_fp8, v_sc, mid, lse,
        q.stride(0), q.stride(1),
        k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2),
        k_sc.stride(0), k_sc.stride(1),
        mid.stride(0), mid.stride(1),
        S, 1.0 / math.sqrt(D),
        H_Q=H_q, H_KV=H_kv, GQA_RATIO=H_q // H_kv,
        D=D, BLOCK_N=64, NUM_SPLITS=num_splits, num_warps=4, num_stages=2,
    )
    flash_decode_fp8_reduce_stage2[(bh_total,)](
        mid, lse, out.view(bh_total, D),
        mid.stride(0), mid.stride(1), D,
        D=D, NUM_SPLITS=num_splits, num_warps=2,
    )
    return out
