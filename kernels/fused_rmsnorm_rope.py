import torch
import triton
import triton.language as tl

@triton.jit
def fused_qk_rmsnorm_rope_kernel(
    X_ptr, W_ptr, COS_ptr, SIN_ptr, OUT_ptr,
    stride_xn, stride_on, stride_cs,
    S, H, eps,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    # Each program handles one head vector of length D (N = B * S * H)
    pid = tl.program_id(0)
    seq_idx = (pid // H) % S
    offs = tl.arange(0, HALF_D)

    # 1. Coalesced HBM load (FP16 -> FP32 registers for numerical stability on T4)
    x_row = X_ptr + pid * stride_xn
    x0 = tl.load(x_row + offs).to(tl.float32)
    x1 = tl.load(x_row + HALF_D + offs).to(tl.float32)

    # 2. Per-head RMSNorm in SRAM/registers (zero HBM write-back)
    mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
    rstd = tl.rsqrt(mean_sq + eps)

    w0 = tl.load(W_ptr + offs).to(tl.float32)
    w1 = tl.load(W_ptr + HALF_D + offs).to(tl.float32)
    nx0 = x0 * rstd * w0
    nx1 = x1 * rstd * w1

    # 3. Half-split RoPE rotation in registers
    cs_row = seq_idx * stride_cs + offs
    cos = tl.load(COS_ptr + cs_row).to(tl.float32)
    sin = tl.load(SIN_ptr + cs_row).to(tl.float32)

    out0 = nx0 * cos - nx1 * sin
    out1 = nx1 * cos + nx0 * sin

    # 4. Single coalesced HBM store back to FP16
    o_row = OUT_ptr + pid * stride_on
    tl.store(o_row + offs, out0.to(tl.float16))
    tl.store(o_row + HALF_D + offs, out1.to(tl.float16))


def triton_fused_rmsnorm_rope(x, weight, cos, sin, eps=1e-6):
    # x: [B, S, H, D] contiguous FP16; weight: [D]; cos/sin: [S, D//2]
    B, S, H, D = x.shape
    assert D & (D - 1) == 0, "D must be a power of 2 (e.g., 64 or 128)"
    x_2d = x.contiguous().view(-1, D)
    out = torch.empty_like(x_2d)
    grid = (B * S * H,)
    fused_qk_rmsnorm_rope_kernel[grid](
        x_2d, weight, cos, sin, out,
        x_2d.stride(0), out.stride(0), cos.stride(0),
        S, H, eps, D=D, HALF_D=D // 2,
    )
    return out.view(B, S, H, D)


def torch_ref_rmsnorm_rope(x, weight, cos, sin, eps=1e-6):
    x_f = x.float()
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    nx = x_f * rstd * weight.float()
    half = x.shape[-1] // 2
    x0, x1 = nx[..., :half], nx[..., half:]
    c = cos.float()[None, :, None, :]
    s = sin.float()[None, :, None, :]
    return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).to(torch.float16)




@triton.autotune(
    configs=[
        triton.Config({"ROWS_PER_BLOCK": 8},  num_warps=4),
        triton.Config({"ROWS_PER_BLOCK": 16}, num_warps=4),
        triton.Config({"ROWS_PER_BLOCK": 16}, num_warps=8),
        triton.Config({"ROWS_PER_BLOCK": 32}, num_warps=8),
    ],
    key=["N", "D"],
)
@triton.jit
def fused_qk_rmsnorm_rope_v2_kernel(
    X_ptr, W_ptr, COS_ptr, SIN_ptr, OUT_ptr,
    stride_xn, stride_on, stride_cs,
    N, S, H, eps,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ids = pid * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_ids < N
    offs = tl.arange(0, HALF_D)

    # 2D coalesced load: [ROWS_PER_BLOCK, HALF_D]
    x_ptrs0 = X_ptr + row_ids[:, None] * stride_xn + offs[None, :]
    x0 = tl.load(x_ptrs0, mask=row_mask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(x_ptrs0 + HALF_D, mask=row_mask[:, None], other=0.0).to(tl.float32)

    # RMSNorm per row in registers
    mean_sq = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
    rstd = tl.rsqrt(mean_sq + eps)[:, None]

    w0 = tl.load(W_ptr + offs).to(tl.float32)[None, :]
    w1 = tl.load(W_ptr + HALF_D + offs).to(tl.float32)[None, :]
    nx0 = x0 * rstd * w0
    nx1 = x1 * rstd * w1

    # RoPE in registers
    seq_ids = (row_ids // H) % S
    cs_ptrs = seq_ids[:, None] * stride_cs + offs[None, :]
    cos = tl.load(COS_ptr + cs_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    sin = tl.load(SIN_ptr + cs_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)

    out0 = nx0 * cos - nx1 * sin
    out1 = nx1 * cos + nx0 * sin

    o_ptrs0 = OUT_ptr + row_ids[:, None] * stride_on + offs[None, :]
    tl.store(o_ptrs0, out0.to(tl.float16), mask=row_mask[:, None])
    tl.store(o_ptrs0 + HALF_D, out1.to(tl.float16), mask=row_mask[:, None])


def triton_fused_rmsnorm_rope_v2(x, weight, cos, sin, eps=1e-6):
    B, S, H, D = x.shape
    N = B * S * H
    x_2d = x.contiguous().view(N, D)
    out = torch.empty_like(x_2d)
    grid = lambda meta: (triton.cdiv(N, meta["ROWS_PER_BLOCK"]),)
    fused_qk_rmsnorm_rope_v2_kernel[grid](
        x_2d, weight, cos, sin, out,
        x_2d.stride(0), out.stride(0), cos.stride(0),
        N, S, H, eps, D=D, HALF_D=D // 2,
    )
    return out.view(B, S, H, D)
