#!/usr/bin/env python3
"""
Native Hardware FP8 (tl.float8e4nv) 2-Stage Split-K GQA Flash-Decoding Benchmark
Target: NVIDIA L40S / L4 (Ada Lovelace sm_89, 864 GB/s GDDR6 on L40S)
Matches exact triton-fused-kv-attention shapes (B=4, H_q=32, H_kv=8, D=128)
for direct apples-to-apples T4 (sm_75 INT4) vs. L40S (sm_89 Native FP8) comparison.

Ran on AWS EC2 g6e.xlarge 
"""
import os
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA required"
cc = torch.cuda.get_device_capability(0)
gpu_name = torch.cuda.get_device_name(0)
print(f"GPU: {gpu_name} | Compute Capability: sm_{cc[0]}{cc[1]} | Triton: {triton.__version__} | PyTorch: {torch.__version__}")
assert (cc[0] > 8) or (cc[0] == 8 and cc[1] >= 9), f"Native FP8 Tensor Cores require sm_89+, got sm_{cc[0]}{cc[1]}"

# L40S peak HBM bandwidth = 864 GB/s (L4 = 300 GB/s)
PEAK_BW_GBS = 864.0 if "L40" in gpu_name else 300.0


@triton.jit
def flash_decode_fp8_gqa_stage1(
    Q_ptr, K_ptr, V_ptr,
    Mid_out_ptr, Lse_ptr,
    sm_scale, q_scale, k_scale, v_scale,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_mb, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lh, stride_ls,
    SEQLEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    PAD_M: tl.constexpr,       # 16 for Tensor Core alignment
    HEAD_DIM: tl.constexpr,    # 128
    BLOCK_N: tl.constexpr,     # 64
    NUM_SPLITS: tl.constexpr,  # 16 or 32
):
    pid_bhkv = tl.program_id(0)
    pid_split = tl.program_id(1)

    b = pid_bhkv // H_KV
    h_kv = pid_bhkv % H_KV

    # Load all GQA_RATIO query heads for this KV head once into registers [PAD_M, HEAD_DIM]
    offs_m = tl.arange(0, PAD_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < GQA_RATIO
    q_ptrs = Q_ptr + b * stride_qb + (h_kv * GQA_RATIO + offs_m[:, None]) * stride_qh + offs_d[None, :] * stride_qd
    q_fp8 = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)  # already float8e4nv

    # Split range over SEQLEN
    split_size = (SEQLEN + NUM_SPLITS - 1) // NUM_SPLITS
    start_n = pid_split * split_size
    end_n = tl.minimum(start_n + split_size, SEQLEN)

    m_i = tl.full([PAD_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_M], dtype=tl.float32)
    acc = tl.zeros([PAD_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * q_scale * k_scale

    for cur_n in range(start_n, end_n, BLOCK_N):
        offs_n = cur_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end_n

        # Coalesced 1-byte FP8 loads: K as [HEAD_DIM, BLOCK_N], V as [BLOCK_N, HEAD_DIM]
        k_ptrs = K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[None, :] * stride_ks + offs_d[:, None] * stride_kd
        v_ptrs = V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd

        k_fp8 = tl.load(k_ptrs, mask=n_mask[None, :], other=0.0)
        v_fp8 = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

        # Native sm_89 FP8 Tensor Core GEMM #1: Q [16, 128] @ K^T [128, 64] -> FP32 [16, 64]
        qk = tl.dot(q_fp8, k_fp8, out_dtype=tl.float32) * qk_scale
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        # Online softmax update
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])  # [16, 64] in [0, 1]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        # Native sm_89 FP8 Tensor Core GEMM #2: P [16, 64] (fp8) @ V [64, 128] (fp8) -> FP32 [16, 128]
        p_fp8 = p.to(tl.float8e4nv)
        acc += tl.dot(p_fp8, v_fp8, out_dtype=tl.float32) * v_scale
        m_i = m_new

    # Normalize partial output and write Mid_out + Lse
    out = tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0)
    lse = tl.where(l_i > 0, m_i + tl.log(l_i), -float("inf"))

    mid_ptrs = Mid_out_ptr + b * stride_mb + (h_kv * GQA_RATIO + offs_m[:, None]) * stride_mh + pid_split * stride_ms + offs_d[None, :] * stride_md
    lse_ptrs = Lse_ptr + b * stride_lb + (h_kv * GQA_RATIO + offs_m) * stride_lh + pid_split * stride_ls
    tl.store(mid_ptrs, out, mask=m_mask[:, None])
    tl.store(lse_ptrs, lse, mask=m_mask)


@triton.jit
def flash_decode_fp8_gqa_stage2(
    Mid_out_ptr, Lse_ptr, Out_ptr,
    stride_mb, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lh, stride_ls,
    stride_ob, stride_oh, stride_od,
    H_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_Q
    h = pid % H_Q

    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)

    lse = tl.load(Lse_ptr + b * stride_lb + h * stride_lh + offs_s * stride_ls)
    max_lse = tl.max(lse, axis=0)
    w = tl.exp(lse - max_lse)
    w = w / tl.sum(w, axis=0)

    mid_ptrs = Mid_out_ptr + b * stride_mb + h * stride_mh + offs_s[:, None] * stride_ms + offs_d[None, :] * stride_md
    mid = tl.load(mid_ptrs)
    out = tl.sum(mid * w[:, None], axis=0).to(tl.float16)

    out_ptrs = Out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od
    tl.store(out_ptrs, out)


def quantize_fp8(x: torch.Tensor):
    max_abs = x.abs().amax().clamp(min=1e-6).float()
    scale = (max_abs / 448.0).item()  # FP8 E4M3 max finite = 448.0
    x_fp8 = (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_fp8, scale


def run_triton_fp8_decode(q_fp8, k_fp8, v_fp8, q_s, k_s, v_s, num_splits=16, block_n=64):
    B, H_q, D = q_fp8.shape
    _, H_kv, S, _ = k_fp8.shape
    gqa_ratio = H_q // H_kv
    mid = torch.empty((B, H_q, num_splits, D), device="cuda", dtype=torch.float32)
    lse = torch.empty((B, H_q, num_splits), device="cuda", dtype=torch.float32)
    out = torch.empty((B, H_q, D), device="cuda", dtype=torch.float16)

    flash_decode_fp8_gqa_stage1[(B * H_kv, num_splits)](
        q_fp8, k_fp8, v_fp8, mid, lse,
        1.0 / math.sqrt(D), q_s, k_s, v_s,
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
        k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2), k_fp8.stride(3),
        v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2), v_fp8.stride(3),
        mid.stride(0), mid.stride(1), mid.stride(2), mid.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        SEQLEN=S, H_KV=H_kv, GQA_RATIO=gqa_ratio, PAD_M=16, HEAD_DIM=D,
        BLOCK_N=block_n, NUM_SPLITS=num_splits, num_warps=4, num_stages=2,
    )
    flash_decode_fp8_gqa_stage2[(B * H_q,)](
        mid, lse, out,
        mid.stride(0), mid.stride(1), mid.stride(2), mid.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        H_Q=H_q, HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=4,
    )
    return out


def main():
    torch.manual_seed(42)
    B, H_q, H_kv, D = 4, 32, 8, 128
    seq_lens = [1024, 2048, 4096, 8192, 16384]

    rows = []
    print(f"\nBenchmarking Native FP8 (sm_{cc[0]}{cc[1]}) vs PyTorch FP16 SDPA | B={B}, H_q={H_q}, H_kv={H_kv}, D={D}\n")
    for S in seq_lens:
        q = torch.randn((B, H_q, D), device="cuda", dtype=torch.float16) * 0.5
        k = torch.randn((B, H_kv, S, D), device="cuda", dtype=torch.float16) * 0.5
        v = torch.randn((B, H_kv, S, D), device="cuda", dtype=torch.float16) * 0.5

        q_fp8, qs = quantize_fp8(q)
        k_fp8, ks = quantize_fp8(k)
        v_fp8, vs = quantize_fp8(v)

        # Dequantized reference for exact parity check
        k_ref = (k_fp8.float() * ks).to(torch.float16).repeat_interleave(H_q // H_kv, dim=1)
        v_ref = (v_fp8.float() * vs).to(torch.float16).repeat_interleave(H_q // H_kv, dim=1)
        ref = F.scaled_dot_product_attention(q.unsqueeze(2), k_ref, v_ref).squeeze(2)

        num_splits = 32 if S >= 8192 else 16
        tri = run_triton_fp8_decode(q_fp8, k_fp8, v_fp8, qs, ks, vs, num_splits=num_splits)
        max_err = (tri - ref).abs().max().item()

        # Benchmark PyTorch FP16 SDPA (with GQA enable_gqa=True when available)
        def bench_sdpa():
            return F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True)

        ms_sdpa = triton.testing.do_bench(bench_sdpa, warmup=25, rep=100)
        ms_fp8  = triton.testing.do_bench(
            lambda: run_triton_fp8_decode(q_fp8, k_fp8, v_fp8, qs, ks, vs, num_splits=num_splits),
            warmup=25, rep=100
        )

        # Effective HBM bytes read (K_fp8 + V_fp8 = 2 bytes/elem total across H_kv) & FLOPs (4 * B * H_q * S * D)
        bytes_fp8 = 2.0 * B * H_kv * S * D
        bw_gbs = (bytes_fp8 / (ms_fp8 * 1e-3)) / 1e9
        bw_pct = (bw_gbs / PEAK_BW_GBS) * 100.0
        tflops = (4.0 * B * H_q * S * D / (ms_fp8 * 1e-3)) / 1e12

        rows.append((S, ms_sdpa, ms_fp8, ms_sdpa / ms_fp8, bw_gbs, bw_pct, tflops, max_err))

    header = "| SeqLen | PyTorch FP16 SDPA | Triton Native FP8 (`sm_89`) | Speedup | Eff. HBM BW (% Peak) | TFLOPS | Max Err |"
    sep    = "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines  = [f"### Native FP8 GQA Flash-Decode on {gpu_name} (`sm_{cc[0]}{cc[1]}`)\n", header, sep]
    for S, ms_s, ms_f, sp, bw, pct, tf, err in rows:
        lines.append(f"| {S} | {ms_s:.3f} ms | **{ms_f:.3f} ms** | **{sp:.2f}x** | {bw:.1f} GB/s ({pct:.1f}%) | {tf:.2f} | `{err:.6f}` |")

    md = "\n".join(lines)
    print(md)
    out_path = os.path.expanduser("~/niti_work/out_35b/l40s_fp8_sm89_results.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(md + "\n")
    print(f"\nSaved markdown table to {out_path}")


if __name__ == "__main__":
    main()