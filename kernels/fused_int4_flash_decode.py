import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def flash_decode_int4_stage1(
    Q_ptr,
    Kp_ptr, Ks_ptr, Kz_ptr,
    Vp_ptr, Vs_ptr, Vz_ptr,
    Mid_even_ptr, Mid_odd_ptr, Lse_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_ks,
    stride_sb, stride_sh, stride_ss,
    stride_mbh, stride_ms,
    S, sm_scale,
    H_Q: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HALF_D: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)        # 0 .. B * H_Q - 1
    split_id = tl.program_id(1)  # 0 .. NUM_SPLITS - 1

    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // GQA_RATIO

    offs_h = tl.arange(0, HALF_D)
    grp_offs = offs_h // HALF_GROUP

    # Load Q once into registers (even/odd channels match INT4 nibble packing)
    q_base = Q_ptr + b * stride_qb + hq * stride_qh
    q_even = tl.load(q_base + 2 * offs_h).to(tl.float32) * sm_scale
    q_odd  = tl.load(q_base + 2 * offs_h + 1).to(tl.float32) * sm_scale

    # Partition sequence length S across NUM_SPLITS
    tokens_per_split = tl.cdiv(S, NUM_SPLITS)
    split_start = split_id * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, S)

    k_base = Kp_ptr + b * stride_kb + hkv * stride_kh
    v_base = Vp_ptr + b * stride_kb + hkv * stride_kh
    ks_base = Ks_ptr + b * stride_sb + hkv * stride_sh
    kz_base = Kz_ptr + b * stride_sb + hkv * stride_sh
    vs_base = Vs_ptr + b * stride_sb + hkv * stride_sh
    vz_base = Vz_ptr + b * stride_sb + hkv * stride_sh

    m_i = -float("inf")
    l_i = 0.0
    acc_even = tl.zeros([HALF_D], dtype=tl.float32)
    acc_odd  = tl.zeros([HALF_D], dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < split_end

        # 1. Load packed INT4 K [BLOCK_N, HALF_D] + scales/zeros -> dequant in registers
        kv_ptrs = n_offs[:, None] * stride_ks + offs_h[None, :]
        sc_ptrs = n_offs[:, None] * stride_ss + grp_offs[None, :]

        k_u8 = tl.load(k_base + kv_ptrs, mask=n_mask[:, None], other=0)
        ks   = tl.load(ks_base + sc_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        kz   = tl.load(kz_base + sc_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

        k_even = (k_u8 & 0x0F).to(tl.float32) * ks + kz
        k_odd  = ((k_u8 >> 4) & 0x0F).to(tl.float32) * ks + kz

        # 2. Exact QK^T dot product + online softmax update
        qk = tl.sum(k_even * q_even[None, :] + k_odd * q_odd[None, :], axis=1)
        qk = tl.where(n_mask, qk, -float("inf"))

        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=0)

        # 3. Load packed INT4 V + dequant in registers -> accumulate weighted sum
        v_u8 = tl.load(v_base + kv_ptrs, mask=n_mask[:, None], other=0)
        vs   = tl.load(vs_base + sc_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        vz   = tl.load(vz_base + sc_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

        v_even = (v_u8 & 0x0F).to(tl.float32) * vs + vz
        v_odd  = ((v_u8 >> 4) & 0x0F).to(tl.float32) * vs + vz

        acc_even = acc_even * alpha + tl.sum(p[:, None] * v_even, axis=0)
        acc_odd  = acc_odd  * alpha + tl.sum(p[:, None] * v_odd,  axis=0)
        m_i = m_new
        l_i = l_new

    # Store partial normalized output + log-sum-exp for Stage 2 reduction
    valid = l_i > 0.0
    inv_l = tl.where(valid, 1.0 / tl.where(valid, l_i, 1.0), 0.0)
    lse = tl.where(valid, m_i + tl.log(tl.where(valid, l_i, 1.0)), -1e9)

    mid_off = bh * stride_mbh + split_id * stride_ms + offs_h
    tl.store(Mid_even_ptr + mid_off, acc_even * inv_l)
    tl.store(Mid_odd_ptr  + mid_off, acc_odd  * inv_l)
    tl.store(Lse_ptr + bh * NUM_SPLITS + split_id, lse)


@triton.jit
def flash_decode_reduce_stage2(
    Mid_even_ptr, Mid_odd_ptr, Lse_ptr, Out_ptr,
    stride_mbh, stride_ms, stride_obh,
    HALF_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    s_offs = tl.arange(0, NUM_SPLITS)
    offs_h = tl.arange(0, HALF_D)

    lse = tl.load(Lse_ptr + bh * NUM_SPLITS + s_offs)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w_norm = w / tl.sum(w, axis=0)

    mid_ptrs = bh * stride_mbh + s_offs[:, None] * stride_ms + offs_h[None, :]
    me = tl.load(Mid_even_ptr + mid_ptrs)
    mo = tl.load(Mid_odd_ptr  + mid_ptrs)

    out_even = tl.sum(me * w_norm[:, None], axis=0)
    out_odd  = tl.sum(mo * w_norm[:, None], axis=0)

    o_base = Out_ptr + bh * stride_obh
    tl.store(o_base + 2 * offs_h,     out_even.to(tl.float16))
    tl.store(o_base + 2 * offs_h + 1, out_odd.to(tl.float16))


def triton_int4_flash_decode(q, kp, ks, kz, vp, vs, vz, group_size=32, num_splits=16):
    # q: [B, H_q, D] FP16; kp/vp: [B, H_kv, S, D//2] uint8; ks/kz/vs/vz: [B, H_kv, S, D//G] FP16
    B, H_q, D = q.shape
    _, H_kv, S, half_D = kp.shape
    assert H_q % H_kv == 0
    gqa = H_q // H_kv
    bh_total = B * H_q

    mid_even = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    mid_odd  = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    lse      = torch.empty((bh_total, num_splits), device=q.device, dtype=torch.float32)
    out      = torch.empty_like(q)

    flash_decode_int4_stage1[(bh_total, num_splits)](
        q, kp, ks, kz, vp, vs, vz,
        mid_even, mid_odd, lse,
        q.stride(0), q.stride(1),
        kp.stride(0), kp.stride(1), kp.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        mid_even.stride(0), mid_even.stride(1),
        S, 1.0 / math.sqrt(D),
        H_Q=H_q, GQA_RATIO=gqa, HALF_D=half_D, HALF_GROUP=group_size // 2,
        BLOCK_N=64, NUM_SPLITS=num_splits, num_warps=4,
    )
    flash_decode_reduce_stage2[(bh_total,)](
        mid_even, mid_odd, lse, out.view(bh_total, D),
        mid_even.stride(0), mid_even.stride(1), D,
        HALF_D=half_D, NUM_SPLITS=num_splits, num_warps=2,
    )
    return out



@triton.jit
def flash_decode_int4_gqa_v2_stage1(
    Q_ptr,
    Kp_ptr, Ks_ptr, Kz_ptr,
    Vp_ptr, Vs_ptr, Vz_ptr,
    Mid_even_ptr, Mid_odd_ptr, Lse_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_ks,
    stride_sb, stride_sh, stride_ss,
    stride_mbh, stride_ms,
    S, sm_scale,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    # 1 block per (B, H_KV, split) -> reads K/V ONCE for all GQA_RATIO query heads!
    bkv = tl.program_id(0)
    split_id = tl.program_id(1)

    b = bkv // H_KV
    hkv = bkv % H_KV

    # Pad GQA dimension to 16 for T4 FP16 Tensor Core tl.dot alignment
    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA_RATIO
    hq_offs = hkv * GQA_RATIO + g_offs
    offs_h = tl.arange(0, HALF_D)
    grp_ids = tl.arange(0, NUM_GROUPS)

    # Load all GQA_RATIO query heads once into registers [16, HALF_D]
    q_ptrs_e = Q_ptr + b * stride_qb + hq_offs[:, None] * stride_qh + (2 * offs_h[None, :])
    q_even = (tl.load(q_ptrs_e,     mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)
    q_odd  = (tl.load(q_ptrs_e + 1, mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)

    tokens_per_split = tl.cdiv(S, NUM_SPLITS)
    split_start = split_id * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, S)

    k_base  = Kp_ptr + b * stride_kb + hkv * stride_kh
    v_base  = Vp_ptr + b * stride_kb + hkv * stride_kh
    ks_base = Ks_ptr + b * stride_sb + hkv * stride_sh
    kz_base = Kz_ptr + b * stride_sb + hkv * stride_sh
    vs_base = Vs_ptr + b * stride_sb + hkv * stride_sh
    vz_base = Vz_ptr + b * stride_sb + hkv * stride_sh

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_even = tl.zeros([16, HALF_D], dtype=tl.float32)
    acc_odd  = tl.zeros([16, HALF_D], dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < split_end

        kv_ptrs = n_offs[:, None] * stride_ks + offs_h[None, :]
        sc_ptrs = n_offs[:, None] * stride_ss + grp_ids[None, :]

        # 1. Coalesced [BLOCK_N, HALF_D] uint8 + [BLOCK_N, 4] FP16 scale/zero loads
        k_u8 = tl.load(k_base + kv_ptrs, mask=n_mask[:, None], other=0)
        ks   = tl.load(ks_base + sc_ptrs, mask=n_mask[:, None], other=0.0)
        kz   = tl.load(kz_base + sc_ptrs, mask=n_mask[:, None], other=0.0)

        # Register dequantization (broadcast [BLOCK_N, 4, 1] across [BLOCK_N, 4, 16])
        k_3d  = tl.reshape(k_u8, [BLOCK_N, NUM_GROUPS, HALF_GROUP])
        ks_3d = tl.reshape(ks,   [BLOCK_N, NUM_GROUPS, 1])
        kz_3d = tl.reshape(kz,   [BLOCK_N, NUM_GROUPS, 1])
        k_even = tl.reshape((k_3d & 0x0F).to(tl.float16) * ks_3d + kz_3d, [BLOCK_N, HALF_D])
        k_odd  = tl.reshape(((k_3d >> 4) & 0x0F).to(tl.float16) * ks_3d + kz_3d, [BLOCK_N, HALF_D])

        # 2. Tensor Core QK^T: [16, 64] @ [64, BLOCK_N] -> [16, BLOCK_N] FP32
        qk = tl.dot(q_even, tl.trans(k_even)) + tl.dot(q_odd, tl.trans(k_odd))
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        # 3. Online Softmax across all GQA heads in parallel
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        # 4. Coalesced V load + register dequant + Tensor Core P @ V
        v_u8 = tl.load(v_base + kv_ptrs, mask=n_mask[:, None], other=0)
        vs   = tl.load(vs_base + sc_ptrs, mask=n_mask[:, None], other=0.0)
        vz   = tl.load(vz_base + sc_ptrs, mask=n_mask[:, None], other=0.0)

        v_3d  = tl.reshape(v_u8, [BLOCK_N, NUM_GROUPS, HALF_GROUP])
        vs_3d = tl.reshape(vs,   [BLOCK_N, NUM_GROUPS, 1])
        vz_3d = tl.reshape(vz,   [BLOCK_N, NUM_GROUPS, 1])
        v_even = tl.reshape((v_3d & 0x0F).to(tl.float16) * vs_3d + vz_3d, [BLOCK_N, HALF_D])
        v_odd  = tl.reshape(((v_3d >> 4) & 0x0F).to(tl.float16) * vs_3d + vz_3d, [BLOCK_N, HALF_D])

        p_f16 = p.to(tl.float16)
        acc_even = acc_even * alpha[:, None] + tl.dot(p_f16, v_even)
        acc_odd  = acc_odd  * alpha[:, None] + tl.dot(p_f16, v_odd)
        m_i = m_new
        l_i = l_new

    valid = l_i > 0.0
    inv_l = tl.where(valid, 1.0 / tl.where(valid, l_i, 1.0), 0.0)
    lse   = tl.where(valid, m_i + tl.log(tl.where(valid, l_i, 1.0)), -1e9)

    bh_offs = b * H_Q + hq_offs
    mid_ptrs = bh_offs[:, None] * stride_mbh + split_id * stride_ms + offs_h[None, :]
    tl.store(Mid_even_ptr + mid_ptrs, acc_even * inv_l[:, None], mask=g_mask[:, None])
    tl.store(Mid_odd_ptr  + mid_ptrs, acc_odd  * inv_l[:, None], mask=g_mask[:, None])
    tl.store(Lse_ptr + bh_offs * NUM_SPLITS + split_id, lse, mask=g_mask)


def triton_int4_flash_decode_v2(q, kp, ks, kz, vp, vs, vz, group_size=32, num_splits=16):
    B, H_q, D = q.shape
    _, H_kv, S, half_D = kp.shape
    gqa = H_q // H_kv
    bh_total = B * H_q

    mid_even = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    mid_odd  = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    lse      = torch.empty((bh_total, num_splits), device=q.device, dtype=torch.float32)
    out      = torch.empty_like(q)

    flash_decode_int4_gqa_v2_stage1[(B * H_kv, num_splits)](
        q, kp, ks, kz, vp, vs, vz,
        mid_even, mid_odd, lse,
        q.stride(0), q.stride(1),
        kp.stride(0), kp.stride(1), kp.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        mid_even.stride(0), mid_even.stride(1),
        S, 1.0 / math.sqrt(D),
        H_Q=H_q, H_KV=H_kv, GQA_RATIO=gqa, HALF_D=half_D,
        NUM_GROUPS=D // group_size, HALF_GROUP=group_size // 2,
        BLOCK_N=64, NUM_SPLITS=num_splits, num_warps=4,
    )
    flash_decode_reduce_stage2[(bh_total,)](
        mid_even, mid_odd, lse, out.view(bh_total, D),
        mid_even.stride(0), mid_even.stride(1), D,
        HALF_D=half_D, NUM_SPLITS=num_splits, num_warps=2,
    )
    return out



@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 16}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["S", "HALF_D"],
)
@triton.jit
def flash_decode_int4_gqa_v3_stage1(
    Q_ptr,
    Kp_ptr, Ks_ptr, Kz_ptr,
    Vp_ptr, Vs_ptr, Vz_ptr,
    Mid_even_ptr, Mid_odd_ptr, Lse_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_ks,
    stride_sb, stride_sh, stride_ss,
    stride_mbh, stride_ms,
    S, sm_scale,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bkv = tl.program_id(0)
    split_id = tl.program_id(1)
    b = bkv // H_KV
    hkv = bkv % H_KV

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA_RATIO
    hq_offs = hkv * GQA_RATIO + g_offs
    offs_h = tl.arange(0, HALF_D)
    grp_ids = tl.arange(0, NUM_GROUPS)

    q_ptrs_e = Q_ptr + b * stride_qb + hq_offs[:, None] * stride_qh + (2 * offs_h[None, :])
    q_even = (tl.load(q_ptrs_e,     mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)
    q_odd  = (tl.load(q_ptrs_e + 1, mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)

    tokens_per_split = tl.cdiv(S, NUM_SPLITS)
    split_start = split_id * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, S)

    k_base  = Kp_ptr + b * stride_kb + hkv * stride_kh
    v_base  = Vp_ptr + b * stride_kb + hkv * stride_kh
    ks_base = Ks_ptr + b * stride_sb + hkv * stride_sh
    kz_base = Kz_ptr + b * stride_sb + hkv * stride_sh
    vs_base = Vs_ptr + b * stride_sb + hkv * stride_sh
    vz_base = Vz_ptr + b * stride_sb + hkv * stride_sh

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_even = tl.zeros([16, HALF_D], dtype=tl.float32)
    acc_odd  = tl.zeros([16, HALF_D], dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < split_end
        kv_ptrs = n_offs[:, None] * stride_ks + offs_h[None, :]
        sc_ptrs = n_offs[:, None] * stride_ss + grp_ids[None, :]

        k_u8 = tl.load(k_base + kv_ptrs, mask=n_mask[:, None], other=0)
        ks   = tl.load(ks_base + sc_ptrs, mask=n_mask[:, None], other=0.0)
        kz   = tl.load(kz_base + sc_ptrs, mask=n_mask[:, None], other=0.0)

        k_3d  = tl.reshape(k_u8, [BLOCK_N, NUM_GROUPS, HALF_GROUP])
        ks_3d = tl.reshape(ks,   [BLOCK_N, NUM_GROUPS, 1])
        kz_3d = tl.reshape(kz,   [BLOCK_N, NUM_GROUPS, 1])
        k_even = tl.reshape((k_3d & 0x0F).to(tl.float16) * ks_3d + kz_3d, [BLOCK_N, HALF_D])
        k_odd  = tl.reshape(((k_3d >> 4) & 0x0F).to(tl.float16) * ks_3d + kz_3d, [BLOCK_N, HALF_D])

        qk = tl.dot(q_even, tl.trans(k_even)) + tl.dot(q_odd, tl.trans(k_odd))
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        v_u8 = tl.load(v_base + kv_ptrs, mask=n_mask[:, None], other=0)
        vs   = tl.load(vs_base + sc_ptrs, mask=n_mask[:, None], other=0.0)
        vz   = tl.load(vz_base + sc_ptrs, mask=n_mask[:, None], other=0.0)

        v_3d  = tl.reshape(v_u8, [BLOCK_N, NUM_GROUPS, HALF_GROUP])
        vs_3d = tl.reshape(vs,   [BLOCK_N, NUM_GROUPS, 1])
        vz_3d = tl.reshape(vz,   [BLOCK_N, NUM_GROUPS, 1])
        v_even = tl.reshape((v_3d & 0x0F).to(tl.float16) * vs_3d + vz_3d, [BLOCK_N, HALF_D])
        v_odd  = tl.reshape(((v_3d >> 4) & 0x0F).to(tl.float16) * vs_3d + vz_3d, [BLOCK_N, HALF_D])

        p_f16 = p.to(tl.float16)
        acc_even = acc_even * alpha[:, None] + tl.dot(p_f16, v_even)
        acc_odd  = acc_odd  * alpha[:, None] + tl.dot(p_f16, v_odd)
        m_i = m_new
        l_i = l_new

    valid = l_i > 0.0
    inv_l = tl.where(valid, 1.0 / tl.where(valid, l_i, 1.0), 0.0)
    lse   = tl.where(valid, m_i + tl.log(tl.where(valid, l_i, 1.0)), -1e9)

    bh_offs = b * H_Q + hq_offs
    mid_ptrs = bh_offs[:, None] * stride_mbh + split_id * stride_ms + offs_h[None, :]
    tl.store(Mid_even_ptr + mid_ptrs, acc_even * inv_l[:, None], mask=g_mask[:, None])
    tl.store(Mid_odd_ptr  + mid_ptrs, acc_odd  * inv_l[:, None], mask=g_mask[:, None])
    tl.store(Lse_ptr + bh_offs * NUM_SPLITS + split_id, lse, mask=g_mask)


def triton_int4_flash_decode_v3(q, kp, ks, kz, vp, vs, vz, group_size=32, num_splits=32):
    B, H_q, D = q.shape
    _, H_kv, S, half_D = kp.shape
    gqa = H_q // H_kv
    bh_total = B * H_q
    mid_even = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    mid_odd  = torch.empty((bh_total, num_splits, half_D), device=q.device, dtype=torch.float32)
    lse      = torch.empty((bh_total, num_splits), device=q.device, dtype=torch.float32)
    out      = torch.empty_like(q)

    flash_decode_int4_gqa_v3_stage1[(B * H_kv, num_splits)](
        q, kp, ks, kz, vp, vs, vz,
        mid_even, mid_odd, lse,
        q.stride(0), q.stride(1),
        kp.stride(0), kp.stride(1), kp.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        mid_even.stride(0), mid_even.stride(1),
        S, 1.0 / math.sqrt(D),
        H_Q=H_q, H_KV=H_kv, GQA_RATIO=gqa, HALF_D=half_D,
        NUM_GROUPS=D // group_size, HALF_GROUP=group_size // 2,
        NUM_SPLITS=num_splits,
    )
    flash_decode_reduce_stage2[(bh_total,)](
        mid_even, mid_odd, lse, out.view(bh_total, D),
        mid_even.stride(0), mid_even.stride(1), D,
        HALF_D=half_D, NUM_SPLITS=num_splits, num_warps=2,
    )
    return out
