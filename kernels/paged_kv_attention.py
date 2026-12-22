import math
import torch
import triton
import triton.language as tl


@triton.jit
def paged_int4_decode_kernel(
    Q_ptr, Kp_pool, Ks_pool, Kz_pool, Vp_pool, Vs_pool, Vz_pool,
    Block_tables_ptr, Context_lens_ptr, Out_ptr,
    stride_qb, stride_qh,
    stride_pb, stride_ph, stride_ps,
    stride_sb, stride_sh, stride_ss,
    stride_bt_b,
    sm_scale,
    H_Q: tl.constexpr, H_KV: tl.constexpr, GQA_RATIO: tl.constexpr,
    HALF_D: tl.constexpr, NUM_GROUPS: tl.constexpr, HALF_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    bkv = tl.program_id(0)
    b = bkv // H_KV
    hkv = bkv % H_KV

    ctx_len = tl.load(Context_lens_ptr + b)
    num_pages = tl.cdiv(ctx_len, PAGE_SIZE)

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA_RATIO
    hq_offs = hkv * GQA_RATIO + g_offs
    offs_h = tl.arange(0, HALF_D)
    grp_ids = tl.arange(0, NUM_GROUPS)

    q_ptrs_e = Q_ptr + b * stride_qb + hq_offs[:, None] * stride_qh + (2 * offs_h[None, :])
    q_even = (tl.load(q_ptrs_e,     mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)
    q_odd  = (tl.load(q_ptrs_e + 1, mask=g_mask[:, None], other=0.0).to(tl.float32) * sm_scale).to(tl.float16)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_even = tl.zeros([16, HALF_D], dtype=tl.float32)
    acc_odd  = tl.zeros([16, HALF_D], dtype=tl.float32)

    for page_idx in range(0, num_pages):
        phys_block = tl.load(Block_tables_ptr + b * stride_bt_b + page_idx)
        tok_offs = tl.arange(0, PAGE_SIZE)
        tok_mask = (page_idx * PAGE_SIZE + tok_offs) < ctx_len

        kv_ptrs = phys_block * stride_pb + hkv * stride_ph + tok_offs[:, None] * stride_ps + offs_h[None, :]
        sc_ptrs = phys_block * stride_sb + hkv * stride_sh + tok_offs[:, None] * stride_ss + grp_ids[None, :]

        k_u8 = tl.load(Kp_pool + kv_ptrs, mask=tok_mask[:, None], other=0)
        ks   = tl.load(Ks_pool + sc_ptrs, mask=tok_mask[:, None], other=0.0)
        kz   = tl.load(Kz_pool + sc_ptrs, mask=tok_mask[:, None], other=0.0)

        k_even = tl.reshape((tl.reshape(k_u8, [PAGE_SIZE, NUM_GROUPS, HALF_GROUP]) & 0x0F).to(tl.float16) * tl.reshape(ks, [PAGE_SIZE, NUM_GROUPS, 1]) + tl.reshape(kz, [PAGE_SIZE, NUM_GROUPS, 1]), [PAGE_SIZE, HALF_D])
        k_odd  = tl.reshape(((tl.reshape(k_u8, [PAGE_SIZE, NUM_GROUPS, HALF_GROUP]) >> 4) & 0x0F).to(tl.float16) * tl.reshape(ks, [PAGE_SIZE, NUM_GROUPS, 1]) + tl.reshape(kz, [PAGE_SIZE, NUM_GROUPS, 1]), [PAGE_SIZE, HALF_D])

        qk = tl.dot(q_even, tl.trans(k_even)) + tl.dot(q_odd, tl.trans(k_odd))
        qk = tl.where(tok_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(tok_mask[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        v_u8 = tl.load(Vp_pool + kv_ptrs, mask=tok_mask[:, None], other=0)
        vs   = tl.load(Vs_pool + sc_ptrs, mask=tok_mask[:, None], other=0.0)
        vz   = tl.load(Vz_pool + sc_ptrs, mask=tok_mask[:, None], other=0.0)

        v_even = tl.reshape((tl.reshape(v_u8, [PAGE_SIZE, NUM_GROUPS, HALF_GROUP]) & 0x0F).to(tl.float16) * tl.reshape(vs, [PAGE_SIZE, NUM_GROUPS, 1]) + tl.reshape(vz, [PAGE_SIZE, NUM_GROUPS, 1]), [PAGE_SIZE, HALF_D])
        v_odd  = tl.reshape(((tl.reshape(v_u8, [PAGE_SIZE, NUM_GROUPS, HALF_GROUP]) >> 4) & 0x0F).to(tl.float16) * tl.reshape(vs, [PAGE_SIZE, NUM_GROUPS, 1]) + tl.reshape(vz, [PAGE_SIZE, NUM_GROUPS, 1]), [PAGE_SIZE, HALF_D])

        p_f16 = p.to(tl.float16)
        acc_even = acc_even * alpha[:, None] + tl.dot(p_f16, v_even)
        acc_odd  = acc_odd  * alpha[:, None] + tl.dot(p_f16, v_odd)
        m_i, l_i = m_new, l_new

    out_e = (acc_even / l_i[:, None]).to(tl.float16)
    out_o = (acc_odd  / l_i[:, None]).to(tl.float16)
    o_ptrs_e = Out_ptr + b * stride_qb + hq_offs[:, None] * stride_qh + (2 * offs_h[None, :])
    tl.store(o_ptrs_e,     out_e, mask=g_mask[:, None])
    tl.store(o_ptrs_e + 1, out_o, mask=g_mask[:, None])



def triton_paged_int4_decode(
    q, kp_pool, ks_pool, kz_pool, vp_pool, vs_pool, vz_pool,
    block_tables, ctx_lens, group_size=32, page_size=16,
):
    B, H_q, D = q.shape
    H_kv = kp_pool.shape[1]
    out = torch.empty_like(q)
    paged_int4_decode_kernel[(B * H_kv,)](
        q, kp_pool, ks_pool, kz_pool, vp_pool, vs_pool, vz_pool,
        block_tables, ctx_lens, out,
        q.stride(0), q.stride(1),
        kp_pool.stride(0), kp_pool.stride(1), kp_pool.stride(2),
        ks_pool.stride(0), ks_pool.stride(1), ks_pool.stride(2),
        block_tables.stride(0), 1.0 / math.sqrt(D),
        H_Q=H_q, H_KV=H_kv, GQA_RATIO=H_q // H_kv,
        HALF_D=D // 2, NUM_GROUPS=D // group_size,
        HALF_GROUP=group_size // 2, PAGE_SIZE=page_size,
        num_warps=4,
    )
    return out
